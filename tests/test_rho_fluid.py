"""Tests for the continuous apparent fluid density (RHO_FL) iterative solver."""

import time

import numpy as np
import pytest

from quick_pp.porosity import (
    RHO_FL_TIER_RXO,
    RHO_FL_TIER_SW_FALLBACK,
    RHO_FL_TIER_ZONAL,
    estimate_continuous_rho_fluid,
    salinity_from_rmf,
    solve_continuous_rho_fluid_and_phid,
)

RHO_MA = 2.65


def _phid(rhob, rho_fl, rho_ma=RHO_MA):
    return (rho_ma - rhob) / (rho_ma - rho_fl)


# --------------------------------------------------------------------------- salinity
def test_salinity_from_rmf_monotonic_and_bounded():
    fresh = salinity_from_rmf(1.0, 25.0)
    saline = salinity_from_rmf(0.05, 25.0)
    assert 0.0 <= fresh < saline <= 350_000.0
    # A lower Rmf at the same temperature implies a higher salinity
    assert salinity_from_rmf(0.2, 25.0) > salinity_from_rmf(0.5, 25.0)
    with pytest.raises(ValueError, match="rmf"):
        salinity_from_rmf(0.0)


# --------------------------------------------------------------------------- tier 1
def test_high_salinity_wbm_aquifer():
    """180,000 ppm WBM in a water zone yields rho_fl ~ 1.10 and lifts PHID ~2 p.u."""
    n = 200
    rhob = np.full(n, 2.14)
    result = solve_continuous_rho_fluid_and_phid(
        rhob=rhob,
        rhoma=RHO_MA,
        tvd=np.arange(n, dtype=float),
        mud_type="WBM",
        rho_mf=1.10,
        rho_w=1.10,
        fluid_zone=np.array(["WATER"] * n),
    )
    assert np.allclose(result["RHO_FL"], 1.10, atol=1e-6)
    assert np.allclose(result["SXO_EST"], 1.0, atol=1e-6)
    assert np.allclose(result["RHO_FL_TIER"], RHO_FL_TIER_ZONAL)

    phid_corr = result["PHID"][0]
    phid_raw = result["PHID_RAW_100"][0]
    assert phid_corr == pytest.approx(_phid(2.14, 1.10), abs=1e-6)
    assert phid_raw == pytest.approx(_phid(2.14, 1.0), abs=1e-6)
    # ~2 p.u. uplift versus the static 1.0 g/cc assumption
    assert (phid_corr - phid_raw) * 100 == pytest.approx(2.0, abs=0.2)


def test_tier1_rxo_archie_sxo():
    """A valid Rxo + Rmf routes to Tier 1 and honours Archie's Sxo."""
    n = 50
    rhob = np.full(n, 2.30)
    rxo = np.full(n, 5.0)
    rmf = np.full(n, 0.05)
    result = solve_continuous_rho_fluid_and_phid(
        rhob=rhob,
        rhoma=RHO_MA,
        tvd=np.arange(n, dtype=float),
        mud_type="WBM",
        rho_mf=1.0,
        rho_w=1.02,
        rho_h_app=0.7,
        rxo=rxo,
        rmf_downhole=rmf,
        fluid_zone=np.array(["OIL"] * n),
    )
    assert np.allclose(result["RHO_FL_TIER"], RHO_FL_TIER_RXO)
    sxo = result["SXO_EST"][0]
    phid = result["PHID"][0]
    # Tier 1 must not collapse to Sxo = 1 when Rt is unavailable
    assert 0.0 < sxo < 1.0
    # Reported Sxo, rho_fl, and PHID must be mutually consistent
    assert result["RHO_FL"][0] == pytest.approx(sxo * 1.0 + (1 - sxo) * 0.7, abs=1e-6)
    assert phid == pytest.approx(_phid(2.30, result["RHO_FL"][0]), abs=1e-6)
    # Archie Sxo from Rxo/Rmf, clipped to the zonal residual lower bound
    archie_sxo = ((1.0 * 0.05) / (max(phid, 0.01) ** 2 * 5.0)) ** 0.5
    assert sxo == pytest.approx(np.clip(archie_sxo, 0.85, 1.0), abs=1e-6)


# --------------------------------------------------------------------------- tier 2
def test_obm_oil_leg_coupling():
    """OBM (rho_mf=0.80) with Sw=0.15 converges near 0.83 g/cc and lowers PHID."""
    n = 100
    rhob = np.full(n, 2.35)
    # Choose Rt/Rw so the Archie Sw lands on 0.15 at the converged porosity.
    phid_guess = _phid(2.35, 0.83)
    rw = 0.05
    rt = (1.0 * rw) / (max(phid_guess, 0.01) ** 2 * 0.15**2)
    result = solve_continuous_rho_fluid_and_phid(
        rhob=rhob,
        rhoma=RHO_MA,
        tvd=np.arange(n, dtype=float),
        mud_type="OBM",
        rho_mf=0.80,
        rho_w=1.02,
        rt=np.full(n, rt),
        rw_downhole=np.full(n, rw),
        fluid_zone=np.array(["OIL"] * n),
    )
    assert np.allclose(result["RHO_FL_TIER"], RHO_FL_TIER_SW_FALLBACK)
    assert result["SXO_EST"][0] == pytest.approx(0.15, abs=0.02)
    assert result["RHO_FL"][0] == pytest.approx(0.83, abs=0.02)

    phid_corr = result["PHID"][0]
    phid_raw = result["PHID_RAW_100"][0]
    # Lower fluid density -> lower density porosity than the 1.0 g/cc assumption
    assert phid_corr < phid_raw
    assert (phid_raw - phid_corr) * 100 == pytest.approx(2.5, abs=1.0)


def test_wbm_tier2_poupon_coupling():
    n = 40
    rhob = np.full(n, 2.30)
    rw = 0.05
    rt = np.full(n, 20.0)
    result = solve_continuous_rho_fluid_and_phid(
        rhob=rhob,
        rhoma=RHO_MA,
        tvd=np.arange(n, dtype=float),
        mud_type="WBM",
        rho_mf=1.0,
        rho_w=1.02,
        rho_h_app=0.7,
        rt=rt,
        rw_downhole=np.full(n, rw),
        flush_exponent=0.2,
        fluid_zone=np.array(["OIL"] * n),
    )
    assert np.allclose(result["RHO_FL_TIER"], RHO_FL_TIER_SW_FALLBACK)
    phid = result["PHID"][0]
    sw = np.clip(((1.0 * rw) / (max(phid, 0.01) ** 2 * 20.0)) ** 0.5, 0.02, 1.0)
    assert result["SXO_EST"][0] == pytest.approx(np.clip(sw**0.2, sw, 1.0), abs=1e-4)


# --------------------------------------------------------------------------- tier 3
def test_tier3_zonal_residual_saturation():
    n = 30
    rhob = np.full(n, 2.30)
    zone = np.array(["GAS"] * 10 + ["OIL"] * 10 + ["WATER"] * 10)
    result = solve_continuous_rho_fluid_and_phid(
        rhob=rhob,
        rhoma=RHO_MA,
        tvd=np.arange(n, dtype=float),
        mud_type="WBM",
        rho_mf=1.0,
        rho_w=1.02,
        rho_h_app=0.7,
        fluid_zone=zone,
        default_shr_gas=0.25,
        default_shr_oil=0.15,
    )
    assert np.allclose(result["RHO_FL_TIER"], RHO_FL_TIER_ZONAL)
    assert result["SXO_EST"][0] == pytest.approx(0.75)
    assert result["SXO_EST"][10] == pytest.approx(0.85)
    assert result["SXO_EST"][20] == pytest.approx(1.0)
    # Water zone collapses the hydrocarbon term to formation water
    assert result["RHO_FL"][20] == pytest.approx(1.0)
    # Gas zone mixes filtrate with the apparent hydrocarbon density
    assert result["RHO_FL"][0] == pytest.approx(0.75 * 1.0 + 0.25 * 0.7, abs=1e-6)


# --------------------------------------------------------------------------- degradation
def test_badhole_rxo_graceful_degradation():
    """A washout flagged BADHOLE=1 must drop Tier 1 -> Tier 2 without NaN spikes."""
    n = 100
    rhob = np.full(n, 2.32)
    rxo = np.full(n, 2.0)
    rmf = np.full(n, 0.05)
    rt = np.full(n, 20.0)
    rw = np.full(n, 0.05)
    badhole = np.zeros(n, dtype=bool)
    badhole[40:60] = True  # 10 m washout at 0.5 m sampling

    result = solve_continuous_rho_fluid_and_phid(
        rhob=rhob,
        rhoma=RHO_MA,
        tvd=np.arange(n, dtype=float),
        mud_type="WBM",
        rho_mf=1.0,
        rho_w=1.02,
        rho_h_app=0.7,
        rxo=rxo,
        rmf_downhole=rmf,
        rt=rt,
        rw_downhole=rw,
        badhole_flag=badhole,
        fluid_zone=np.array(["OIL"] * n),
    )
    tier = result["RHO_FL_TIER"]
    assert np.all(tier[:40] == RHO_FL_TIER_RXO)
    assert np.all(tier[40:60] == RHO_FL_TIER_SW_FALLBACK)
    assert np.all(tier[60:] == RHO_FL_TIER_RXO)
    assert np.all(np.isfinite(result["RHO_FL"]))
    assert np.all(np.isfinite(result["PHID"]))
    # No discontinuity in rho_fl across the washout boundary
    assert abs(result["RHO_FL"][39] - result["RHO_FL"][40]) < 0.05


def test_missing_resistivity_falls_back_to_tier3():
    n = 20
    result = solve_continuous_rho_fluid_and_phid(
        rhob=np.full(n, 2.3),
        rhoma=RHO_MA,
        tvd=np.arange(n, dtype=float),
        mud_type="WBM",
        rho_mf=1.0,
        fluid_zone=np.array(["OIL"] * n),
    )
    assert np.all(result["RHO_FL_TIER"] == RHO_FL_TIER_ZONAL)
    assert np.all(np.isfinite(result["RHO_FL"]))


# --------------------------------------------------------------------------- convergence
def test_iteration_convergence_speed_and_no_division_warnings():
    n = 10_000
    rng = np.random.default_rng(42)
    rhob = rng.uniform(2.0, 2.6, n)
    # Force rhob -> rhoma at a few samples to exercise the divide-by-zero guard
    rhob[:5] = RHO_MA
    rxo = rng.uniform(0.5, 5.0, n)
    rmf = np.full(n, 0.05)
    rt = rng.uniform(5.0, 50.0, n)
    rw = np.full(n, 0.05)

    with np.errstate(all="raise"):
        start = time.perf_counter()
        result = solve_continuous_rho_fluid_and_phid(
            rhob=rhob,
            rhoma=RHO_MA,
            tvd=np.arange(n, dtype=float),
            mud_type="WBM",
            rho_mf=1.0,
            rho_w=1.02,
            rho_h_app=0.7,
            rxo=rxo,
            rmf_downhole=rmf,
            rt=rt,
            rw_downhole=rw,
            fluid_zone=np.array(["OIL"] * n),
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert elapsed_ms < 150.0
    assert np.all(np.isfinite(result["PHID"]))
    assert np.all(np.isfinite(result["RHO_FL"]))
    assert np.all(result["PHID"] >= 0.0)
    assert np.all(result["PHID"] <= 0.60)


def test_empty_input_returns_empty_arrays():
    result = solve_continuous_rho_fluid_and_phid(
        rhob=np.array([]), rhoma=RHO_MA, tvd=np.array([])
    )
    assert result["PHID"].size == 0
    assert result["RHO_FL_TIER"].size == 0


# --------------------------------------------------------------------------- wrapper
def test_estimate_continuous_rho_fluid_wbm_salinity_profile():
    n = 50
    tvd = np.linspace(1000.0, 3000.0, n)
    temp = 25.0 + 30.0 * tvd / 1000.0
    pres = 0.1013 + 10.2 * tvd / 1000.0
    result = estimate_continuous_rho_fluid(
        rhob=np.full(n, 2.35),
        rhoma=RHO_MA,
        tvd=tvd,
        temp_c=temp,
        pressure_mpa=pres,
        mud_type="WBM",
        salinity_ppm=180000.0,
        fluid_zone=np.array(["WATER"] * n),
    )
    assert np.allclose(result["SALINITY_PPM"], 180000.0)
    # Downhole brine density decreases with temperature along the profile
    assert result["RHO_MF"][0] > result["RHO_MF"][-1]
    assert np.all(result["RHO_MF"] > 1.0)


def test_estimate_continuous_rho_fluid_obm_profile():
    n = 50
    tvd = np.linspace(1000.0, 3000.0, n)
    temp = 25.0 + 30.0 * tvd / 1000.0
    pres = 0.1013 + 10.2 * tvd / 1000.0
    result = estimate_continuous_rho_fluid(
        rhob=np.full(n, 2.35),
        rhoma=RHO_MA,
        tvd=tvd,
        temp_c=temp,
        pressure_mpa=pres,
        mud_type="OBM",
        obm_base_density=0.82,
        fluid_zone=np.array(["OIL"] * n),
    )
    assert np.allclose(result["SALINITY_PPM"], 0.0)
    assert np.all((result["RHO_MF"] > 0.75) & (result["RHO_MF"] < 0.85))


def test_estimate_continuous_rho_fluid_rmf_fallback():
    n = 20
    tvd = np.linspace(1000.0, 2000.0, n)
    temp = 25.0 + 30.0 * tvd / 1000.0
    pres = 0.1013 + 10.2 * tvd / 1000.0
    result = estimate_continuous_rho_fluid(
        rhob=np.full(n, 2.35),
        rhoma=RHO_MA,
        tvd=tvd,
        temp_c=temp,
        pressure_mpa=pres,
        mud_type="WBM",
        rmf=0.05,
        rmf_temp_c=25.0,
        fluid_zone=np.array(["WATER"] * n),
    )
    assert np.all(result["SALINITY_PPM"] > 100_000.0)
    assert np.all(result["RHO_MF"] > 1.0)


def test_workspace_continuous_rho_fluid_arps_rmf_and_salinity_bateman_konen():
    """Verify _compute_continuous_rho_fluid uses Arps Rmf(T) and Bateman-Konen Rmf(salinity, T)."""
    import pandas as pd

    from quick_pp.app.backend.schemas.fluid_density import FluidDensityConfig
    from quick_pp.app.backend.services.workspace import _compute_continuous_rho_fluid
    from quick_pp.environment import arps_resistivity, rw_from_salinity

    n = 10
    tvd = np.full(n, 2500.0)  # temp = 25 + 30 * 2.5 = 100 degC
    temp_c = 100.0
    rhob = np.full(n, 2.30)
    rxo = np.full(n, 4.0)
    rt = np.full(n, 40.0)
    df = pd.DataFrame({"DEPTH": tvd, "TVD": tvd, "RXO": rxo, "RT": rt})

    # Case 1: Surface Rmf=0.25 @ 25 degC must be Arps-corrected to 100 degC (~0.0956 ohm.m)
    cfg_rmf = FluidDensityConfig(
        mode="iterative_sxo",
        mud_type="WBM",
        rmf_surface=0.25,
        rmf_meas_temp_c=25.0,
        rxo_curve="RXO",
        rt_curve="RT",
        temp_grad=30.0,
        surf_temp=25.0,
    )
    res_rmf = _compute_continuous_rho_fluid(
        df=df,
        depth=df["DEPTH"],
        rhob_v=rhob,
        rho_ma=np.full(n, RHO_MA),
        cfg=cfg_rmf,
    )
    expected_rmf_dh = float(arps_resistivity(0.25, 25.0, temp_c))
    phid_rmf = float(res_rmf["PHID"][0])
    expected_sxo_arps = float(
        np.clip(((1.0 * expected_rmf_dh) / (phid_rmf**2 * 4.0)) ** 0.5, 0.0, 1.0)
    )
    uncorrected_sxo = float(
        np.clip(((1.0 * 0.25) / (phid_rmf**2 * 4.0)) ** 0.5, 0.0, 1.0)
    )
    assert expected_sxo_arps < uncorrected_sxo - 0.1
    assert res_rmf["SXO_EST"][0] == pytest.approx(expected_sxo_arps, abs=0.02)

    # Case 2: High-salinity WBM (150,000 ppm) without Rmf must use Bateman-Konen (~0.025 ohm.m),
    # NOT the broken 0.9 / rho_mf (~0.84 ohm.m) that would saturate Sxo at 1.0.
    cfg_sal = FluidDensityConfig(
        mode="iterative_sxo",
        mud_type="WBM",
        mud_salinity_ppm=150_000.0,
        rxo_curve="RXO",
        rt_curve="RT",
        temp_grad=30.0,
        surf_temp=25.0,
    )
    res_sal = _compute_continuous_rho_fluid(
        df=df,
        depth=df["DEPTH"],
        rhob_v=rhob,
        rho_ma=np.full(n, RHO_MA),
        cfg=cfg_sal,
    )
    expected_rmf_sal = float(rw_from_salinity(temp_c, 150_000.0))
    assert expected_rmf_sal < 0.05
    assert res_sal["SXO_EST"][0] < 0.85

    # Case 3: WBM Hole Section filtrate_density overrides RHO_MF directly
    res_hs = _compute_continuous_rho_fluid(
        df=df,
        depth=df["DEPTH"],
        rhob_v=rhob,
        rho_ma=np.full(n, RHO_MA),
        cfg=cfg_sal,
        hole_sections=[
            {
                "top": 0.0,
                "bottom": 4000.0,
                "mud_type": "WBM",
                "mud_salinity": 50_000.0,
                "filtrate_density": 1.12,
            }
        ],
    )
    assert np.allclose(res_hs["RHO_MF"], 1.12, atol=1e-6)


def test_workspace_porosity_auto_routes_pre_hc_rhob_for_continuous_rho_fl(monkeypatch):
    """Enabling both use_hc_corrected and continuous fluid_density must not double-correct RHOB."""
    import pandas as pd

    from quick_pp.app.backend.services import workspace as ws_service
    from quick_pp.app.backend.services.workspace import (
        WorkspacePorosityRequest,
        workspace_porosity,
    )

    n = 15
    depths = np.linspace(2000.0, 2014.0, n)
    # Raw gas sand RHOB = 2.1625 (phi=0.25 at rho_fl=0.70); HC-corrected RHOB_HC = 2.2375 (at rho_w=1.0)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "GR": np.full(n, 20.0),
            "NPHI": np.full(n, 0.12),
            "RHOB": np.full(n, 2.1625),
            "NPHI_HC": np.full(n, 0.25),
            "RHOB_HC": np.full(n, 2.2375),
            "RT": np.full(n, 50.0),
            "GAS_FLAG": np.full(n, 1.0),
            "VSAND": np.full(n, 1.0),
            "VCLAY": np.full(n, 0.0),
        }
    )
    monkeypatch.setattr(
        ws_service, "_get_filtered_well_df", lambda *args, **kwargs: df.copy()
    )
    monkeypatch.setattr(
        ws_service, "_update_in_memory_well_cache", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        ws_service, "_record_well_model_config", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        ws_service, "_load_well_hole_sections", lambda *args, **kwargs: []
    )

    payload_base = {
        "method": "den",
        "lithology_model": "sand_shale",
        "fluid_density": {
            "mode": "iterative_sxo",
            "mud_type": "WBM",
            "mud_salinity_ppm": 30000.0,
            "rt_curve": "RT",
            "default_shr_gas": 0.25,
        },
        "confidence_weighting": False,
        "use_env_corrected": False,
        "save": False,
    }
    body_raw = workspace_porosity(
        1,
        "W-AR",
        WorkspacePorosityRequest(**{**payload_base, "use_hc_corrected": False}),
    )
    body_hc = workspace_porosity(
        1,
        "W-AR",
        WorkspacePorosityRequest(**{**payload_base, "use_hc_corrected": True}),
    )

    assert body_raw["rho_fl_pre_hc_rerouted"] is False
    assert body_hc["rho_fl_pre_hc_rerouted"] is True
    # Auto-routing ensures continuous PHID matches pre-HC RHOB (no double-correction bias!)
    np.testing.assert_allclose(
        body_hc["data"]["PHID"], body_raw["data"]["PHID"], atol=1e-5
    )
    np.testing.assert_allclose(
        body_hc["data"]["RHO_FL"], body_raw["data"]["RHO_FL"], atol=1e-5
    )


def test_phase2_backend_wiring_pef_masking_env_temp_and_sxo_hc(monkeypatch):
    """Verify _apply_qc_weighted_inputs preserves PEF/DT masks, Sxo HC mode works, and saturation uses ENV_TEMP_C."""
    import pandas as pd

    from quick_pp.app.backend.services import workspace as ws_service
    from quick_pp.app.backend.services.workspace import (
        QcWeightedInputsMixin,
        WorkspaceHCCorrectionRequest,
        WorkspaceSaturationRequest,
        _apply_qc_weighted_inputs,
        workspace_hc_correction,
        workspace_saturation,
    )

    n = 12
    depths = np.linspace(2000.0, 2011.0, n)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "TVDSS": depths,
            "GR": np.full(n, 20.0),
            "NPHI": np.full(n, 0.12),
            "RHOB": np.full(n, 2.18),
            "PEF": np.full(n, 25.0),
            "PEF_ENV_CORR": np.full(n, np.nan),
            "PEF_QC_STATUS": np.full(n, 2.0),
            "PEF_QC_CONF": np.full(n, 0.0),
            "DTC": np.full(n, 189.0),
            "DT_ENV_CORR": np.full(n, np.nan),
            "DT_QC_STATUS": np.full(n, 2.0),
            "DT_QC_CONF": np.full(n, 0.0),
            "RT": np.full(n, 40.0),
            "RXO_EST": np.full(n, 4.0),
            "ENV_RMF": np.full(n, 0.08),
            "ENV_RW": np.full(n, 0.04),
            "ENV_TEMP_C": np.full(n, 55.0),  # Offshore cold profile vs linear ~85 C
            "GAS_FLAG": np.full(n, 1.0),
            "PHIT": np.full(n, 0.25),
            "PHIE": np.full(n, 0.24),
            "VCLAY": np.full(n, 0.05),
        }
    )

    # 1. _apply_qc_weighted_inputs must preserve NaN masking on unreliable PEF/DT
    req_qc = QcWeightedInputsMixin(use_env_corrected=True, confidence_weighting=True)
    conditioned = _apply_qc_weighted_inputs(df, req_qc)
    assert conditioned["PEF"].isna().all()
    assert conditioned["DTC"].isna().all()

    # 2. workspace_hc_correction in sxo_flushed_zone mode derives Sxo from RXO_EST + ENV_RMF
    monkeypatch.setattr(
        ws_service, "_get_filtered_well_df", lambda *args, **kwargs: df.copy()
    )
    monkeypatch.setattr(
        ws_service, "_update_in_memory_well_cache", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        ws_service, "_record_well_model_config", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        ws_service, "_load_well_hole_sections", lambda *args, **kwargs: []
    )

    hc_res = workspace_hc_correction(
        1,
        "W-P2",
        WorkspaceHCCorrectionRequest(
            correction_method="sxo_flushed_zone",
            mode="dynamic",
            rho_hc=0.20,
            hi_hc=0.45,
            use_env_corrected=True,
            confidence_weighting=False,
        ),
    )
    assert np.allclose(hc_res["data"]["TEMP_FL"], 55.0, atol=0.1)
    assert np.all(np.asarray(hc_res["data"]["NPHI_HC"]) > 0.12)
    assert np.all(np.asarray(hc_res["data"]["RHOB_HC"]) > 2.18)
    assert "SHC_INV" in hc_res["data"]

    # 3. workspace_saturation reuses ENV_TEMP_C when use_env_corrected=True
    sat_env = workspace_saturation(
        1,
        "W-P2",
        WorkspaceSaturationRequest(
            use_env_corrected=True,
            confidence_weighting=False,
            surface_temp=25.0,
            temp_gradient=30.0,
        ),
    )
    sat_lin = workspace_saturation(
        1,
        "W-P2",
        WorkspaceSaturationRequest(
            use_env_corrected=False,
            confidence_weighting=False,
            surface_temp=25.0,
            temp_gradient=30.0,
        ),
    )
    assert np.allclose(sat_env["data"]["TEMP_GRAD"], 55.0, atol=0.1)
    assert np.mean(sat_lin["data"]["TEMP_GRAD"]) > 80.0


def test_env_outputs_wire_into_continuous_rho_fluid_sxo_hc_and_multi_mineral_pef(
    monkeypatch,
):
    """Verify ENV_TEMP_C/RXO_EST/ENV_RMF feed downstream and barite PEF is excluded in multi-mineral."""
    import pandas as pd

    from quick_pp.app.backend.schemas.fluid_density import FluidDensityConfig
    from quick_pp.app.backend.services import workspace as ws_service
    from quick_pp.app.backend.services.workspace import (
        WorkspaceHCCorrectionRequest,
        WorkspaceLithologyRequest,
        _compute_continuous_rho_fluid,
        workspace_hc_correction,
        workspace_lithology,
    )

    n = 12
    depths = np.linspace(2000.0, 2011.0, n)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "GR": np.full(n, 25.0),
            "NPHI": np.full(n, 0.12),
            "RHOB": np.full(n, 2.18),
            "PEF": np.full(n, 22.0),  # barite-corrupted off-scale PEF
            "RT": np.full(n, 45.0),
            "RXO_EST": np.full(n, 5.0),
            "ENV_TEMP_C": np.full(n, 95.0),
            "ENV_RMF": np.full(n, 0.08),
            "ENV_RW": np.full(n, 0.04),
            "ENV_QC_REASON": np.full(n, 2048, dtype=int),
        }
    )

    # 1. _compute_continuous_rho_fluid picks up RXO_EST + ENV_RMF + ENV_TEMP_C -> Tier 1
    cfg = FluidDensityConfig(mode="iterative_sxo", mud_type="WBM", rt_curve="RT")
    res_rf = _compute_continuous_rho_fluid(
        df=df,
        depth=df["DEPTH"],
        rhob_v=df["RHOB"].to_numpy(),
        rho_ma=np.full(n, RHO_MA),
        cfg=cfg,
    )
    assert np.all(res_rf["RHO_FL_TIER"] == RHO_FL_TIER_RXO)
    assert np.all((res_rf["SXO_EST"] > 0.0) & (res_rf["SXO_EST"] <= 1.0))

    # 2. workspace_hc_correction supports sxo_flushed_zone using RXO_EST + ENV_RMF
    monkeypatch.setattr(ws_service, "_get_filtered_well_df", lambda *a, **k: df.copy())
    monkeypatch.setattr(
        ws_service, "_update_in_memory_well_cache", lambda *a, **k: None
    )
    monkeypatch.setattr(ws_service, "_record_well_model_config", lambda *a, **k: None)
    monkeypatch.setattr(ws_service, "_load_well_hole_sections", lambda *a, **k: [])

    hc_res = workspace_hc_correction(
        1,
        "W-P2",
        WorkspaceHCCorrectionRequest(
            correction_method="sxo_flushed_zone",
            rho_hc=0.20,
            hi_hc=0.44,
            confidence_weighting=False,
            use_env_corrected=False,
        ),
    )
    assert hc_res["hc_summary"]["correction_method"] == "sxo_flushed_zone"
    assert hc_res["hc_summary"]["hc_flagged_count"] == n
    assert np.mean(hc_res["data"]["RHOB_HC"]) > 2.18
    assert np.mean(hc_res["data"]["NPHI_HC"]) > 0.12

    # 3. workspace_lithology multi_mineral excludes barite-corrupted PEF (> 10 / bit 2048) cleanly
    mm_res = workspace_lithology(
        1,
        "W-P2",
        WorkspaceLithologyRequest(
            model="multi_mineral",
            minerals=["QUARTZ", "CALCITE", "SHALE"],
            input_logs=["GR", "NPHI", "RHOB", "PEF"],
            confidence_weighting=False,
            use_env_corrected=False,
        ),
    )
    assert all(v is None for v in mm_res["data"]["PEF_RECONSTRUCTED"])
    assert np.allclose(mm_res["data"]["VSAND"], 1.0, atol=0.05)


def test_continuous_rho_fluid_auto_selects_raw_rxo_and_honors_explicit_none():
    """rxo_curve=None auto-selects raw RXO/MSFL; rxo_curve='NONE' explicitly disables Tier 1."""
    import pandas as pd

    from quick_pp.app.backend.schemas.fluid_density import FluidDensityConfig
    from quick_pp.app.backend.services.workspace import _compute_continuous_rho_fluid
    from quick_pp.porosity import RHO_FL_TIER_SW_FALLBACK

    n = 10
    tvd = np.full(n, 2400.0)
    df = pd.DataFrame(
        {
            "DEPTH": tvd,
            "TVD": tvd,
            "RHOB": np.full(n, 2.25),
            "RT": np.full(n, 50.0),
            "RXO": np.full(n, 4.5),
            "RXO_EST": np.full(n, 4.2),
        }
    )

    cfg_auto = FluidDensityConfig(
        mode="iterative_sxo",
        mud_type="WBM",
        rmf_surface=0.30,
        rxo_curve=None,
        rt_curve="RT",
    )
    res_auto = _compute_continuous_rho_fluid(
        df=df,
        depth=df["DEPTH"],
        rhob_v=df["RHOB"].to_numpy(),
        rho_ma=np.full(n, RHO_MA),
        cfg=cfg_auto,
    )
    assert np.all(res_auto["RHO_FL_TIER"] == RHO_FL_TIER_RXO)

    cfg_none = FluidDensityConfig(
        mode="iterative_sxo",
        mud_type="WBM",
        rmf_surface=0.30,
        rxo_curve="NONE",
        rt_curve="RT",
    )
    res_none = _compute_continuous_rho_fluid(
        df=df,
        depth=df["DEPTH"],
        rhob_v=df["RHOB"].to_numpy(),
        rho_ma=np.full(n, RHO_MA),
        cfg=cfg_none,
    )
    assert np.all(res_none["RHO_FL_TIER"] == RHO_FL_TIER_SW_FALLBACK)


def test_dynamic_fluid_properties_convert_feet_tvd_to_meters(monkeypatch):
    """Imperial (ft) TVD/TVDSS produces the exact same P-T fluid properties as metric (m)."""
    import pandas as pd

    import quick_pp.app.backend.services.workspace as ws_service
    from quick_pp.app.backend.schemas.fluid_density import FluidDensityConfig
    from quick_pp.app.backend.services.workspace import (
        WorkspaceHCCorrectionRequest,
        _compute_continuous_rho_fluid,
        workspace_hc_correction,
    )

    n = 10
    tvd_m = np.linspace(1200.0, 1600.0, n)
    tvd_ft = tvd_m / 0.3048

    def _make_df(depths: np.ndarray, tvdss_vals: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "DEPTH": depths,
                "TVDSS": tvdss_vals,
                "GR": np.full(n, 25.0),
                "NPHI": np.full(n, 0.16),
                "RHOB": np.full(n, 2.22),
                "RT": np.full(n, 35.0),
                "RXO": np.full(n, 4.0),
            }
        )

    df_m = _make_df(tvd_m, tvd_m)
    df_ft = _make_df(tvd_ft, tvd_ft)
    df_ft_neg = _make_df(tvd_ft, -tvd_ft)

    monkeypatch.setattr(
        ws_service, "_update_in_memory_well_cache", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        ws_service, "_record_well_model_config", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        ws_service, "_load_well_hole_sections", lambda *args, **kwargs: []
    )

    req = WorkspaceHCCorrectionRequest(
        correction_method="crossplot",
        mode="dynamic",
        temp_grad=30.0,
        surf_temp=25.0,
        pres_grad=10.2,
        surf_pres=0.1013,
        gas_gravity=0.65,
        oil_api=35.0,
        gor=100.0,
        salinity_ppm=16000.0,
    )

    monkeypatch.setattr(
        ws_service, "_get_filtered_well_df", lambda *args, **kwargs: df_m.copy()
    )
    monkeypatch.setattr(
        ws_service,
        "_load_well_depth_and_curve_units",
        lambda *args, **kwargs: ("m", {}),
    )
    res_m = workspace_hc_correction(1, "W-M", req)

    monkeypatch.setattr(
        ws_service, "_get_filtered_well_df", lambda *args, **kwargs: df_ft.copy()
    )
    monkeypatch.setattr(
        ws_service,
        "_load_well_depth_and_curve_units",
        lambda *args, **kwargs: ("ft", {}),
    )
    res_ft = workspace_hc_correction(1, "W-FT", req)

    monkeypatch.setattr(
        ws_service, "_get_filtered_well_df", lambda *args, **kwargs: df_ft_neg.copy()
    )
    res_ft_neg = workspace_hc_correction(1, "W-FT-NEG", req)

    assert res_m["hc_summary"]["tvd_unit"] == "m"
    assert res_ft["hc_summary"]["tvd_unit"] == "ft"
    assert res_ft_neg["hc_summary"]["tvd_unit"] == "ft"
    assert res_ft["hc_summary"]["corr_angle"] == pytest.approx(
        res_m["hc_summary"]["corr_angle"], abs=1e-4
    )
    for key in (
        "TEMP_FL",
        "PRES_FL",
        "RHO_W",
        "RHO_O",
        "RHO_G",
        "HI_W",
        "HI_O",
        "HI_G",
    ):
        np.testing.assert_allclose(res_ft["data"][key], res_m["data"][key], rtol=1e-6)
        np.testing.assert_allclose(
            res_ft_neg["data"][key], res_m["data"][key], rtol=1e-6
        )

    # Same invariance in _compute_continuous_rho_fluid
    cfg = FluidDensityConfig(
        mode="iterative_sxo",
        mud_type="WBM",
        mud_salinity_ppm=20000.0,
        temp_grad=30.0,
        surf_temp=25.0,
        pres_grad=10.2,
        surf_pres=0.1013,
    )
    rf_m = _compute_continuous_rho_fluid(
        df=df_m,
        depth=df_m["DEPTH"],
        rhob_v=df_m["RHOB"].to_numpy(),
        rho_ma=np.full(n, RHO_MA),
        cfg=cfg,
        well_header={"depth_unit": "m"},
    )
    rf_ft = _compute_continuous_rho_fluid(
        df=df_ft,
        depth=df_ft["DEPTH"],
        rhob_v=df_ft["RHOB"].to_numpy(),
        rho_ma=np.full(n, RHO_MA),
        cfg=cfg,
        well_header={"depth_unit": "ft"},
    )
    np.testing.assert_allclose(rf_ft["RHO_MF"], rf_m["RHO_MF"], rtol=1e-6)
    np.testing.assert_allclose(rf_ft["RHO_FL"], rf_m["RHO_FL"], rtol=1e-6)


def test_resolve_fluid_zone_array_prefixed_contacts_tvdss_vs_md_and_zones():
    """Prefixed contacts ('[B1 - S2] GOC', '[B1 - S2] OWC / FWL') match cleanly using TVDSS vs TVDSS."""
    import pandas as pd

    from quick_pp.app.backend.services.workspace import _resolve_fluid_zone_array

    # MD is offset by +90 ft relative to TVDSS (similar to deviated well)
    tvdss = np.array([4880.0, 4900.0, 4950.0, 5020.0, 5050.0, 5100.0])
    md = tvdss + 90.0
    df = pd.DataFrame({"DEPTH": md, "TVDSS": tvdss})

    contacts = [
        {
            "name": "[B1 - S2] GOC",
            "contact_type": "GOC",
            "depth": 4996.2,  # MD
            "tvdss": 4906.2,  # TVDSS
        },
        {
            "name": "[B1 - S2] OWC / FWL",
            "contact_type": "OWC",
            "depth": 5122.8,  # MD
            "tvdss": 5032.8,  # TVDSS
        },
    ]
    zones = _resolve_fluid_zone_array(df, df["DEPTH"], contacts)
    assert list(zones) == ["GAS", "GAS", "OIL", "OIL", "WATER", "WATER"]

    # When contact only has MD (no tvdss), compare MD against MD — never MD against TVDSS!
    contacts_md_only = [
        {"name": "B1-S2 GOC", "depth": 4996.2},
        {"name": "B1-S2 OWC", "depth": 5122.8},
    ]
    zones_md = _resolve_fluid_zone_array(df, df["DEPTH"], contacts_md_only)
    assert list(zones_md) == ["GAS", "GAS", "OIL", "OIL", "WATER", "WATER"]


def test_resolve_fluid_zone_array_does_not_equate_fwl_to_owc_and_respects_wut_odt():
    """FWL (Pc = 0) must not force OIL in wet poor sand above FWL; WUT marks WATER and ODT caps proved OIL."""
    import pandas as pd

    from quick_pp.app.backend.services.workspace import _resolve_fluid_zone_array

    # Depths (TVDSS ft): 4890 (gas), 4930 (S7.4 oil <= ODT 4955), 4975 (shale gap),
    # 5005 (S7.7 poor wet sand >= WUT 4995, still above FWL 5032.8), 5050 (below FWL)
    tvdss = np.array([4890.0, 4930.0, 4975.0, 5005.0, 5050.0])
    md = tvdss + 90.0
    df = pd.DataFrame({"DEPTH": md, "TVDSS": tvdss})

    # Case 1: GOC + FWL + ODT + WUT (no identifiable OWC)
    contacts = [
        {
            "name": "[B1 - S2] GOC",
            "contact_type": "GOC",
            "tvdss": 4906.2,
            "depth": 4996.2,
        },
        {"name": "S7.4 ODT", "contact_type": "ODT", "tvdss": 4955.0, "depth": 5045.0},
        {"name": "S7.7 WUT", "contact_type": "WUT", "tvdss": 4995.0, "depth": 5085.0},
        {
            "name": "[B1 - S2] FWL",
            "contact_type": "FWL",
            "tvdss": 5032.8,
            "depth": 5122.8,
        },
    ]
    zones = _resolve_fluid_zone_array(df, df["DEPTH"], contacts)
    assert list(zones) == ["GAS", "OIL", "", "WATER", "WATER"]

    # Case 2: Only GOC + FWL (no OWC, no ODT/WUT) — above FWL below GOC stays unconstrained ("")
    contacts_fwl_only = [
        {
            "name": "[B1 - S2] GOC",
            "contact_type": "GOC",
            "tvdss": 4906.2,
            "depth": 4996.2,
        },
        {
            "name": "[B1 - S2] FWL",
            "contact_type": "FWL",
            "tvdss": 5032.8,
            "depth": 5122.8,
        },
    ]
    zones_fwl = _resolve_fluid_zone_array(df, df["DEPTH"], contacts_fwl_only)
    assert list(zones_fwl) == ["GAS", "", "", "", "WATER"]


def test_zonal_coupled_mode_forces_tier3_and_passes_rho_w_for_obm():
    """mode='zonal_coupled' forces Tier 3, and OBM receives real formation brine RHO_W."""
    import pandas as pd

    from quick_pp.app.backend.schemas.fluid_density import FluidDensityConfig
    from quick_pp.app.backend.services.workspace import _compute_continuous_rho_fluid

    n = 12
    tvd = np.linspace(1500.0, 1555.0, n)
    df = pd.DataFrame(
        {
            "DEPTH": tvd,
            "TVDSS": tvd,
            "RHOB": np.full(n, 2.25),
            "RXO": np.full(n, 4.0),
            "RT": np.where(tvd > 1540.0, 1.0, 25.0),
        }
    )
    contacts = [
        {"name": "[Z1] GOC", "contact_type": "GOC", "depth": 1520.0, "tvdss": 1520.0},
        {"name": "[Z1] OWC", "contact_type": "OWC", "depth": 1540.0, "tvdss": 1540.0},
    ]

    # 1. WBM zonal_coupled must stay strictly on Tier 3 even though RXO and RT exist
    cfg_zonal = FluidDensityConfig(
        mode="zonal_coupled",
        mud_type="WBM",
        mud_salinity_ppm=30_000.0,
        rxo_curve="RXO",
        rt_curve="RT",
        default_shr_gas=0.25,
        default_shr_oil=0.15,
    )
    res_z = _compute_continuous_rho_fluid(
        df=df,
        depth=df["DEPTH"],
        rhob_v=df["RHOB"].to_numpy(),
        rho_ma=np.full(n, RHO_MA),
        cfg=cfg_zonal,
        contacts=contacts,
    )
    assert np.all(res_z["RHO_FL_TIER"] == RHO_FL_TIER_ZONAL)
    # Above GOC: GAS (Sxo = 0.75); Oil leg: 0.85; Below OWC: WATER (Sxo = 1.0, RHO_FL == RHO_MF)
    assert res_z["SXO_EST"][0] == pytest.approx(0.75)
    assert res_z["SXO_EST"][6] == pytest.approx(0.85)
    assert res_z["SXO_EST"][-1] == pytest.approx(1.0)
    assert res_z["RHO_FL"][-1] == pytest.approx(res_z["RHO_MF"][-1], abs=1e-6)
    # Gas zone apparent density must be lower than oil zone apparent density via contact routing
    assert res_z["RHO_FL"][0] < res_z["RHO_FL"][6] < res_z["RHO_FL"][-1]

    # 2. OBM receives real formation brine density RHO_W (~1.0+ g/cc) so RHO_FL > RHO_MF
    cfg_obm = FluidDensityConfig(
        mode="iterative_sxo",
        mud_type="OBM",
        obm_filtrate_density=0.80,
        water_salinity_ppm=100_000.0,
        rt_curve="RT",
    )
    res_obm = _compute_continuous_rho_fluid(
        df=df,
        depth=df["DEPTH"],
        rhob_v=df["RHOB"].to_numpy(),
        rho_ma=np.full(n, RHO_MA),
        cfg=cfg_obm,
        contacts=contacts,
    )
    # Below OWC (water leg), Sw is higher and brine (~1.05 g/cc) lifts RHO_FL clearly above OBM filtrate (~0.78 g/cc)
    assert res_obm["RHO_FL"][-1] > res_obm["RHO_MF"][-1] + 0.05


def test_rho_fluid_shale_guard_simandoux_min_sxo_and_non_negative_gas_app():
    """Verify non-negative RHO_G_APP, shale guard, Simandoux correction, and min_sxo_wbm floor."""
    from quick_pp.fluid_type import estimate_fluid_properties

    # Shallow/low-pressure gas (15 MPa, 70 C): Ellis & Singer (2007) density-tool
    # apparent electron density is legitimately negative down to -0.1883 g/cc.
    fl = estimate_fluid_properties(
        tvd=1500.0,
        surf_temp=25.0,
        temp_grad=30.0,
        surf_pres=0.1013,
        pres_grad=10.2,
        gas_gravity=0.65,
    )
    assert -0.1883 <= float(fl["RHO_G_APP"]) < float(fl["RHO_G"])

    # Shale guard forces Sxo = 1.0 and RHO_FL = RHO_MF in shale (vshale >= 0.5)
    n = 10
    vsh = np.array([0.05] * 5 + [0.75] * 5)
    res_guard = solve_continuous_rho_fluid_and_phid(
        rhob=np.full(n, 2.25),
        rhoma=RHO_MA,
        tvd=np.full(n, 1500.0),
        mud_type="WBM",
        rho_mf=1.0,
        rho_w=1.02,
        rho_h_app=0.05,
        rxo=np.full(n, 30.0),
        rmf_downhole=np.full(n, 0.05),
        rt=np.full(n, 60.0),
        rw_downhole=np.full(n, 0.05),
        fluid_zone=np.array(["GAS"] * n),
        vshale=vsh,
        shale_vsh_cutoff=0.50,
        min_sxo_wbm=0.40,
    )
    # Clean gas sand respects min_sxo_wbm floor (no unphysical drop to 0.15-0.20)
    assert np.all(res_guard["SXO_EST"][:5] >= 0.40 - 1e-9)
    assert np.all(res_guard["RHO_FL"][:5] >= 0.40 * 1.0 + 0.60 * 0.05 - 1e-6)
    # Shale interval is guarded to clay-bound/filtrate density
    assert np.allclose(res_guard["SXO_EST"][5:], 1.0, atol=1e-6)
    assert np.allclose(res_guard["RHO_FL"][5:], 1.0, atol=1e-6)

    # Simandoux shaly-sand conductivity (rsh=2.0) in a shaly oil sand (vsh=0.35)
    res_archie = solve_continuous_rho_fluid_and_phid(
        rhob=np.full(4, 2.30),
        rhoma=RHO_MA,
        tvd=np.full(4, 2000.0),
        mud_type="WBM",
        rho_mf=1.0,
        rho_w=1.02,
        rho_h_app=0.65,
        rxo=np.full(4, 5.0),
        rmf_downhole=np.full(4, 0.10),
        rt=np.full(4, 10.0),
        rw_downhole=np.full(4, 0.05),
        fluid_zone=np.array(["OIL"] * 4),
        vshale=np.full(4, 0.35),
        rsh=None,
    )
    res_sim = solve_continuous_rho_fluid_and_phid(
        rhob=np.full(4, 2.30),
        rhoma=RHO_MA,
        tvd=np.full(4, 2000.0),
        mud_type="WBM",
        rho_mf=1.0,
        rho_w=1.02,
        rho_h_app=0.65,
        rxo=np.full(4, 5.0),
        rmf_downhole=np.full(4, 0.10),
        rt=np.full(4, 10.0),
        rw_downhole=np.full(4, 0.05),
        fluid_zone=np.array(["OIL"] * 4),
        vshale=np.full(4, 0.35),
        rsh=2.0,
    )
    # Clay conductivity accounts for part of measured conductivity, lowering apparent Sw/Sxo
    assert np.all(res_sim["SXO_EST"] < res_archie["SXO_EST"])


def test_porosity_comparison_honors_hole_sections_during_isolated_evaluation(
    monkeypatch,
):
    """workspace_porosity_comparison must still load Hole Sections instead of dropping them in _IsolatedEvaluation."""
    import pandas as pd

    from quick_pp.app.backend.services import workspace as ws_service
    from quick_pp.app.backend.services.workspace import (
        WorkspacePorosityRequest,
        workspace_porosity_comparison,
    )

    depths = np.linspace(1000.0, 2000.0, 11)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "GR": np.full(11, 25.0),
            "NPHI": np.full(11, 0.20),
            "RHOB": np.full(11, 2.30),
            "RT": np.full(11, 15.0),
            "VSAND": np.full(11, 0.9),
            "VSILT": np.full(11, 0.05),
            "VCLAY": np.full(11, 0.05),
        }
    )
    monkeypatch.setattr(
        ws_service, "_get_filtered_well_df", lambda *args, **kwargs: df.copy()
    )
    monkeypatch.setitem(
        ws_service._ephemeral_well_configs,
        (999, "Well-HS-Iso"),
        {
            "hole_sections": [
                {
                    "top": 900.0,
                    "bottom": 1500.0,
                    "mud_type": "WBM",
                    "mud_salinity": 50_000.0,
                },
                {
                    "top": 1500.1,
                    "bottom": 2100.0,
                    "mud_type": "OBM",
                    "filtrate_density": 0.80,
                },
            ]
        },
    )

    body = workspace_porosity_comparison(
        999,
        "Well-HS-Iso",
        WorkspacePorosityRequest(
            method="den",
            lithology_model="ssc",
            fluid_density={
                "mode": "zonal_coupled",
                "use_hole_sections": True,
                "mud_type": "WBM",
                "mud_salinity_ppm": 30_000.0,
            },
            confidence_weighting=False,
            use_env_corrected=False,
            save=False,
        ),
    )
    rho_mf = body["rho_fl_diagnostics"]["RHO_MF"]
    # Upper section WBM (> 0.98 g/cc) vs lower section OBM (< 0.85 g/cc) must both be reflected!
    assert rho_mf[0] > 0.98
    assert rho_mf[-1] < 0.85
    # avg_weighted should also differ from static 1.0 in the lower OBM section
    assert body["curves"]["avg_weighted"][-1] < body["curves"]["avg_weighted"][0]


def test_workspace_filtrate_primary_and_rmf_temp_precedence():
    """Single primary filtrate input and config > header precedence for the Rmf temperature."""
    import pandas as pd

    from quick_pp.app.backend.schemas.fluid_density import FluidDensityConfig
    from quick_pp.app.backend.services.workspace import _compute_continuous_rho_fluid
    from quick_pp.porosity import salinity_from_rmf

    n = 10
    tvd = np.full(n, 2500.0)
    df = pd.DataFrame(
        {"DEPTH": tvd, "TVD": tvd, "RXO": np.full(n, 4.0), "RT": np.full(n, 40.0)}
    )

    def run(**kw):
        cfg = FluidDensityConfig(
            mode="iterative_sxo",
            mud_type="WBM",
            rxo_curve="RXO",
            rt_curve="RT",
            **kw,
        )
        return _compute_continuous_rho_fluid(
            df=df,
            depth=df["DEPTH"],
            rhob_v=np.full(n, 2.30),
            rho_ma=np.full(n, RHO_MA),
            cfg=cfg,
        )

    # primary='rmf': salinity is derived from Rmf @ T, the salinity field is ignored.
    res = run(
        rmf_surface=0.25,
        rmf_meas_temp_c=25.0,
        mud_salinity_ppm=150000.0,
        filtrate_primary="rmf",
    )
    assert res["SALINITY_PPM"][0] == pytest.approx(
        salinity_from_rmf(0.25, 25.0), rel=1e-6
    )

    # primary='salinity': the salinity field is used as-is.
    res = run(
        rmf_surface=0.25,
        rmf_meas_temp_c=25.0,
        mud_salinity_ppm=150000.0,
        filtrate_primary="salinity",
    )
    assert res["SALINITY_PPM"][0] == pytest.approx(150000.0)

    # Legacy (None): salinity drives density exactly as before.
    res = run(rmf_surface=0.25, mud_salinity_ppm=150000.0)
    assert res["SALINITY_PPM"][0] == pytest.approx(150000.0)

    # Rmf temperature: an explicit config value beats the header; None falls back to it.
    hdr = {"rmf_temp": 60.0}
    cfg_kwargs = {"rmf_surface": 0.25, "filtrate_primary": "rmf"}

    def run_hdr(temp):
        cfg = FluidDensityConfig(
            mode="iterative_sxo",
            mud_type="WBM",
            rxo_curve="RXO",
            rt_curve="RT",
            rmf_meas_temp_c=temp,
            **cfg_kwargs,
        )
        return _compute_continuous_rho_fluid(
            df=df,
            depth=df["DEPTH"],
            rhob_v=np.full(n, 2.30),
            rho_ma=np.full(n, RHO_MA),
            cfg=cfg,
            well_header=hdr,
        )

    assert run_hdr(25.0)["SALINITY_PPM"][0] == pytest.approx(
        salinity_from_rmf(0.25, 25.0), rel=1e-6
    )
    assert run_hdr(None)["SALINITY_PPM"][0] == pytest.approx(
        salinity_from_rmf(0.25, 60.0), rel=1e-6
    )


def test_canonical_meter_depth_not_double_converted_when_header_says_ft(monkeypatch):
    """Imperial LAS wells converted to meters on ingest must not be multiplied by 0.3048 again.

    Reproduces Heather Well 2-5-3: DEPTH is stored in meters (3350-3390 m), while
    header_data retains raw LAS depth_unit='ft', datum_unit='ft', stop_depth=11440.0,
    and curve_lineage records stored_unit='m' for DEPTH. Previously, _compute_continuous_rho_fluid
    multiplied 3375 m * 0.3048 = 1029 m (56 C instead of 126 C), doubling downhole Rmf
    and clamping SXO_EST to 1.0 across lower-Rxo hydrocarbon sands above the coal.
    """
    import pandas as pd

    import quick_pp.app.backend.services.workspace as ws_service
    from quick_pp.app.backend.schemas.fluid_density import FluidDensityConfig
    from quick_pp.app.backend.services.workspace import (
        WorkspaceHCCorrectionRequest,
        _compute_continuous_rho_fluid,
        workspace_hc_correction,
    )

    n = 12
    depth_m = np.linspace(3355.0, 3385.0, n)
    df = pd.DataFrame(
        {
            "DEPTH": depth_m,
            "TVD": np.full(n, np.nan),
            "TVDSS": np.full(n, np.nan),
            "GR": np.full(n, 22.0),
            "NPHI": np.full(n, 0.095),
            "RHOB": np.full(n, 2.40),
            "RT": np.full(n, 5.8),
            "RXO": np.full(n, 3.9),
        }
    )
    cfg = FluidDensityConfig(
        mode="iterative_sxo",
        mud_type="WBM",
        mud_salinity_ppm=35000.0,
        filtrate_primary="salinity",
        temp_grad=30.0,
        surf_temp=25.0,
        pres_grad=10.2,
        surf_pres=0.1013,
        water_salinity_ppm=28000.0,
        a=1.0,
        m=2.0,
        n=2.0,
        rsh=2.0,
    )

    ref_m = _compute_continuous_rho_fluid(
        df=df,
        depth=df["DEPTH"],
        rhob_v=df["RHOB"].to_numpy(),
        rho_ma=np.full(n, RHO_MA),
        cfg=cfg,
        well_header={"depth_unit": "m"},
        vshale=np.full(n, 0.08),
    )

    # Case 1: curve_lineage explicitly records DEPTH stored_unit='m'
    hdr_lineage = {
        "depth_unit": "ft",
        "datum_unit": "ft",
        "curve_lineage": [
            {
                "stored_curve": "DEPTH",
                "source_mnemonic": "DEPTH",
                "source_unit": "ft",
                "stored_unit": "m",
            }
        ],
    }
    res_lineage = _compute_continuous_rho_fluid(
        df=df,
        depth=df["DEPTH"],
        rhob_v=df["RHOB"].to_numpy(),
        rho_ma=np.full(n, RHO_MA),
        cfg=cfg,
        well_header=hdr_lineage,
        vshale=np.full(n, 0.08),
    )
    np.testing.assert_allclose(res_lineage["RHO_MF"], ref_m["RHO_MF"], rtol=1e-6)
    np.testing.assert_allclose(res_lineage["SXO_EST"], ref_m["SXO_EST"], rtol=1e-6)
    # At ~126 C, 35,000 ppm WBM has RHO_MF ~ 0.98 g/cc (NOT 1.014 at 56 C) and SXO < 0.90
    assert float(np.median(res_lineage["RHO_MF"])) < 0.99
    assert float(np.median(res_lineage["SXO_EST"])) < 0.90

    # Case 2: No curve_lineage, but raw LAS stop_depth (11440 ft) vs stored max DEPTH (3385 m)
    hdr_stop = {
        "depth_unit": "ft",
        "datum_unit": "ft",
        "stop_depth": 11440.0,
    }
    res_stop = _compute_continuous_rho_fluid(
        df=df,
        depth=df["DEPTH"],
        rhob_v=df["RHOB"].to_numpy(),
        rho_ma=np.full(n, RHO_MA),
        cfg=cfg,
        well_header=hdr_stop,
        vshale=np.full(n, 0.08),
    )
    np.testing.assert_allclose(res_stop["RHO_MF"], ref_m["RHO_MF"], rtol=1e-6)
    np.testing.assert_allclose(res_stop["SXO_EST"], ref_m["SXO_EST"], rtol=1e-6)

    # Case 3: End-to-end workspace_hc_correction (sxo_flushed_zone) flags & corrects the sand
    monkeypatch.setattr(
        ws_service, "_get_filtered_well_df", lambda *args, **kwargs: df.copy()
    )
    monkeypatch.setattr(
        ws_service, "_update_in_memory_well_cache", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        ws_service, "_record_well_model_config", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        ws_service, "_load_well_hole_sections", lambda *args, **kwargs: []
    )
    monkeypatch.setattr(
        ws_service,
        "_load_well_depth_and_curve_units",
        lambda *args, **kwargs: ("ft", {"DEPTH": "m"}),
    )
    monkeypatch.setitem(ws_service._ephemeral_well_headers, (1, "W-253"), hdr_lineage)
    req = WorkspaceHCCorrectionRequest(
        correction_method="sxo_flushed_zone",
        mode="dynamic",
        mud_type="WBM",
        mud_filtrate_salinity=35000.0,
        fluid_density=cfg,
        temp_grad=30.0,
        surf_temp=25.0,
        pres_grad=10.2,
        surf_pres=0.1013,
        allow_md_as_tvd=True,
    )
    hc_res = workspace_hc_correction(1, "W-253", req)
    hc_flags = np.asarray(hc_res["data"]["HC_FLAG"], dtype=float)
    assert np.all(hc_flags >= 0.5)
    assert np.all(np.asarray(hc_res["data"]["SHC_INV"], dtype=float) > 0.10)
