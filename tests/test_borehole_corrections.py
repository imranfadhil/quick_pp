"""Tests for the unified environment model and generic borehole corrections."""

import numpy as np
import pandas as pd
import pytest

from quick_pp.borehole_corrections import (
    ENV_QC_REASON_BITS,
    apply_environmental_corrections,
    build_qc_weighting_exclude_mask,
    classify_invasion_profile,
    confidence_weighted_curve,
    detect_flatline,
    detect_sonic_cycle_skip,
    detect_spikes,
    invert_invasion_profile,
    resistivity_borehole_correction,
)
from quick_pp.environment import (
    Environment,
    MudInterval,
    arps_resistivity,
    environment_from_config,
)


def _well(n=60, cali=8.5):
    depth = np.linspace(2000.0, 2000.0 + 0.5 * (n - 1), n)
    return pd.DataFrame(
        {
            "DEPTH": depth,
            "BS": 8.5,
            "CALI": cali,
            "GR": 60.0 + 10 * np.sin(depth),
            "NPHI": 0.22 + 0.02 * np.sin(depth / 3),
            "RHOB": 2.35 + 0.03 * np.cos(depth / 2),
            "DRHO": 0.02,
        }
    )


# ---------------------------------------------------------------- environment
def test_onshore_vs_offshore_temperature():
    on = environment_from_config({"surface_temp": 25.0, "temp_gradient_c_per_km": 30.0})
    off = environment_from_config(
        {"water_depth": 1000.0, "kb_elev": 25.0, "temp_gradient_c_per_km": 30.0}
    )
    assert np.isclose(on.temperature_c(2000.0), 25.0 + 60.0)
    # Offshore: 4 degC at seabed (1025 m), gradient only below the mudline.
    assert np.isclose(off.temperature_c(1025.0), 4.0)
    assert np.isclose(off.temperature_c(2025.0), 34.0)
    assert off.temperature_c(2025.0) < on.temperature_c(2025.0)
    # Formation pressure offshore uses seawater above the mudline.
    assert off.formation_pressure_psi(2025.0) < on.formation_pressure_psi(2025.0)


def test_water_depth_header_unit_and_overrides():
    # Header water_depth in feet (datum_unit='ft') converts to metres even when log depth_unit='m'
    off_ft_hdr = environment_from_config(
        {"water_depth": 384.0, "kb_elev": 82.0, "datum_unit": "ft"},
        depth_unit="m",
    )
    assert off_ft_hdr.offshore
    assert np.isclose(off_ft_hdr.water_depth_m, 384.0 * 0.3048, rtol=1e-4)
    assert np.isclose(off_ft_hdr.air_gap_m, 82.0 * 0.3048, rtol=1e-4)

    # Explicit water_depth_unit='m' override wins over ft header and ft log unit
    off_m_ovr = environment_from_config(
        {"water_depth": 384.0, "datum_unit": "ft"},
        overrides={"water_depth": 117.0, "water_depth_unit": "m"},
        depth_unit="ft",
    )
    assert np.isclose(off_m_ovr.water_depth_m, 117.0)

    # Explicit water_depth=0 override switches offshore header back to onshore
    on_ovr = environment_from_config(
        {"water_depth": 384.0, "datum_unit": "ft"},
        overrides={"water_depth": 0.0, "water_depth_unit": "m"},
        depth_unit="m",
    )
    assert not on_ovr.offshore
    assert on_ovr.water_depth_m == 0.0

    # DFE works identically to KB as offshore air gap above MSL, and subsea/UKCS GL conventions resolve
    ukcs_murdoch = environment_from_config(
        {"kb_elev": 109.0, "gl_elev": 117.0, "datum_unit": "ft"},
        depth_unit="m",
    )
    assert ukcs_murdoch.offshore
    assert np.isclose(ukcs_murdoch.water_depth_m, 117.0 * 0.3048, rtol=1e-4)
    assert np.isclose(ukcs_murdoch.air_gap_m, 109.0 * 0.3048, rtol=1e-4)

    ukcs_subsea = environment_from_config(
        {"df_elev": 98.0, "gl_elev": -255.0, "datum_unit": "ft"},
        depth_unit="m",
    )
    assert ukcs_subsea.offshore
    assert np.isclose(ukcs_subsea.water_depth_m, 255.0 * 0.3048, rtol=1e-4)
    assert np.isclose(ukcs_subsea.air_gap_m, 98.0 * 0.3048, rtol=1e-4)

    # Onshore well with GL <= KB stays strictly onshore
    onshore_gl = environment_from_config(
        {"kb_elev": 520.0, "gl_elev": 500.0, "datum_unit": "ft"},
        depth_unit="m",
    )
    assert not onshore_gl.offshore
    assert onshore_gl.water_depth_m == 0.0


def test_bht_calibration_and_assumptions():
    env = environment_from_config(
        {"surface_temp": 20.0, "bht": 110.0, "bht_unit": "degC", "bht_depth": 3000.0}
    )
    assert np.isclose(env.gradient_c_per_km, 30.0, atol=0.01)
    assert any("BHT" in a for a in env.assumptions)
    env2 = environment_from_config({})
    assert any("gradient" in a for a in env2.assumptions)
    assert any("Mud weight" in a for a in env2.assumptions)


def test_arps_and_mud_program_obm():
    assert arps_resistivity(1.0, 25.0, 100.0) < 1.0
    env = Environment(
        mud_program=[
            MudInterval(
                top=0,
                bottom=1500,
                bit_size_in=12.25,
                mud_type="WBM",
                rmf=0.5,
                rmf_temp_c=25.0,
            ),
            MudInterval(
                top=1500,
                bottom=4000,
                bit_size_in=8.5,
                mud_type="OBM",
                mud_weight_ppg=12.0,
            ),
        ]
    )
    d = np.array([1000.0, 2000.0])
    m = env.mud_arrays(d, env.temperature_c(d))
    assert list(m["bit_size_in"]) == [12.25, 8.5]
    assert list(m["is_oil"]) == [False, True]
    assert m["rmf"][0] < 0.5 and np.isnan(m["rmf"][1])
    assert m["salinity_ppm"][1] == 0.0
    with pytest.raises(ValueError, match="mud_type"):
        MudInterval.from_dict({"top": 0, "bottom": 1, "mud_type": "XYZ"})


# ---------------------------------------------------------------- resistivity
def test_invasion_inversion_recovers_step_profile():
    rt_true, rxo_true, di = 40.0, 4.0, 30.0
    radii = {"shallow": 10.0, "medium": 30.0, "deep": 80.0}

    def app(r):
        j = 1 - np.exp(-((di / r) ** 2))
        return 1.0 / ((1 - j) / rt_true + j / rxo_true)

    inv = invert_invasion_profile(
        np.array([app(radii["deep"])]),
        rm=np.array([app(radii["medium"])]),
        rxo=np.array([app(radii["shallow"])]),
    )
    assert inv["state"][0] == 1
    assert np.isclose(inv["rt"][0], rt_true, rtol=0.1)
    assert np.isclose(inv["rxo"][0], rxo_true, rtol=0.1)
    assert 20 <= inv["di_in"][0] <= 45


def test_borehole_correction_skips_obm():
    r = np.array([10.0, 10.0])
    out = resistivity_borehole_correction(
        r,
        np.array([12.0, 12.0]),
        np.array([0.05, np.nan]),
        0.015,
        np.array([False, True]),
    )
    assert out[0] > 10.0  # conductive mud lowered the reading
    assert out[1] == 10.0  # OBM: unchanged


def test_invasion_profile_classification():
    # Fresh mud (Rmf/Rw = 10): water zone shows Rxo/Rt ~ 10, HC zone much lower.
    res = classify_invasion_profile(
        rt=np.array([1.0, 20.0, 1.0, 1.0]),
        rxo=np.array([10.0, 60.0, 80.0, 1.0]),
        rmf=1.0,
        rw=0.1,
    )
    assert list(res["code"]) == [1, 2, 3, 4]
    # Rmf ~ Rw: uninformative
    assert (
        classify_invasion_profile(np.array([1.0]), np.array([3.0]), 0.1, 0.1)["code"][0]
        == 0
    )


# ---------------------------------------------------------------- flags
def test_signal_flags():
    v = np.full(50, 60.0) + np.random.default_rng(0).normal(0, 0.5, 50)
    v[20] = 160.0
    assert detect_spikes(v, tol=15.0)[20] and detect_spikes(v, tol=15.0).sum() == 1
    f = np.arange(50, dtype=float)
    f[10:30] = 5.0
    flat = detect_flatline(f)
    assert flat[10:30].all() and not flat[:9].any() and not flat[31:].any()
    dt = np.full(40, 80.0)
    dt[15] = 130.0
    assert detect_sonic_cycle_skip(dt)[15]


# ---------------------------------------------------------------- pipeline
def test_no_caliper_reduces_confidence():
    df = _well()
    with_cali = apply_environmental_corrections(df, depth_unit="m")
    no_cali = apply_environmental_corrections(
        df.drop(columns=["CALI", "DRHO"]), depth_unit="m"
    )
    for log in ("GR", "NPHI", "RHOB"):
        assert no_cali[f"{log}_QC_CONF"].mean() < with_cali[f"{log}_QC_CONF"].mean()
    assert (no_cali["ENV_QC_REASON"] & ENV_QC_REASON_BITS["NO_CALIPER"]).all()
    assert any(
        "Caliper missing for all samples (100%" in a
        for a in no_cali.attrs["env_assumptions"]
    )
    df_partial = df.copy()
    df_partial.loc[:5, "CALI"] = np.nan
    partial_cali = apply_environmental_corrections(df_partial, depth_unit="m")
    assert any(
        "Caliper missing for 10.0% of samples (6/60)" in a
        for a in partial_cali.attrs["env_assumptions"]
    )


def test_sigma_columns_wl_vs_lwd_and_obm():
    df = _well(cali=np.r_[np.full(30, 8.5), np.full(30, 12.5)])
    wl = apply_environmental_corrections(df, depth_unit="m", tool_type="WL")
    lwd = apply_environmental_corrections(df, depth_unit="m", tool_type="LWD")
    for out in (wl, lwd):
        for log in ("GR", "NPHI", "RHOB"):
            assert f"{log}_SIGMA" in out.columns
            assert (out[f"{log}_SIGMA"] > 0).all()
        assert out["HOLE_SEVERITY"].iloc[-1] > out["HOLE_SEVERITY"].iloc[0]
    assert lwd.attrs["env_tool_profile"] == "LWD"
    # Washout reduces density confidence
    assert wl["RHOB_QC_CONF"].iloc[-1] < wl["RHOB_QC_CONF"].iloc[0]
    with pytest.raises(ValueError, match="tool_type"):
        apply_environmental_corrections(df, tool_type="XYZ")


def test_environment_object_and_resistivity_outputs():
    df = _well()
    df["RT"] = 30.0
    df["RM"] = 12.0
    df["RXO"] = 3.0
    env = environment_from_config(
        {
            "water_depth": 500.0,
            "mud_type": "WBM",
            "rmf": 0.3,
            "rmf_temp": 24.0,
            "mud_density": 1.2,
        }
    )
    out = apply_environmental_corrections(
        df, depth_unit="m", environment=env, formation_salinity_ppm=60000
    )
    for col in (
        "RT_ENV_CORR",
        "RXO_EST",
        "DI_EST",
        "INVASION_FLAG",
        "INVASION_PROFILE",
        "RT_SIGMA",
        "ENV_TEMP_C",
        "ENV_BS",
        "ENV_RM",
        "ENV_RMF",
        "ENV_RW",
    ):
        assert col in out.columns
    assert (out["RT_ENV_CORR"] > 30.0).all()
    assert (out["INVASION_FLAG"] == 1).all()
    # Offshore: seabed 4 degC + 30 degC/km * ~1.5 km
    assert 40 < out["ENV_TEMP_C"].iloc[0] < 55
    # WBM: ENV_RM > ENV_RMF > ENV_RW (60000 ppm saline formation water vs 0.3 ohm.m @ 24C Rmf)
    assert (
        out["ENV_RM"].notna().all()
        and out["ENV_RMF"].notna().all()
        and out["ENV_RW"].notna().all()
    )
    assert (out["ENV_RM"] > out["ENV_RMF"]).all()
    assert (out["ENV_RMF"] > out["ENV_RW"]).all()

    obm = apply_environmental_corrections(
        df, depth_unit="m", mud_type="OBM", res_tool="laterolog"
    )
    assert (obm["INVASION_PROFILE"] == 0).all()
    assert (
        obm["ENV_RM"].isna().all()
        and obm["ENV_RMF"].isna().all()
        and obm["ENV_RW"].notna().all()
    )
    assert (obm["ENV_QC_REASON"] & ENV_QC_REASON_BITS["RES_MUD_MISMATCH"]).all()
    assert obm["RT_QC_CONF"].mean() < out["RT_QC_CONF"].mean()


def test_confidence_weighted_curve():
    v = np.full(50, 2.40)
    v[20:25] = 2.00  # washout-affected
    conf = np.ones(50)
    conf[20:25] = 0.1
    out = confidence_weighted_curve(v, conf, depth=np.arange(50.0))
    assert np.allclose(out[20:25], 2.40)
    assert np.allclose(out[:20], 2.40)
    mid = confidence_weighted_curve(
        v, np.where(conf < 1, 0.5, 1.0), depth=np.arange(50.0)
    )
    assert 2.0 < mid[22] < 2.4


def test_in_gauge_two_curve_wbm_does_not_inflate_rt_or_invent_invasion():
    """Regression test for well 44-22-1: in-gauge WBM hole with matching RT & RM."""
    df = _well(n=40, cali=8.69).drop(columns=["BS"])
    df["RT"] = 11.0
    df["RM"] = 11.1  # agrees within ~0.9% (< 0.03 decades)
    out = apply_environmental_corrections(
        df,
        depth_unit="m",
        mud_type="WBM",
        mud_weight=9.5,
        salinity_ppm=20000.0,
        formation_salinity_ppm=35000.0,
    )
    # Auto-detected bit size from CALI P10 (~8.69") snaps to nearest standard API bit size (8.75")
    assert np.allclose(out["ENV_BS"], 8.75)
    # In-gauge WBM hole with matching RT/RM must NOT shift RT by 5x or flag invasion
    assert np.allclose(out["RT_ENV_CORR"], 11.0, rtol=0.02)
    assert (out["INVASION_FLAG"] == 0).all()
    assert out["DI_EST"].isna().all()
    assert out["RXO_EST"].isna().all()


def test_mud_program_uses_measured_depth_on_deviated_wells_and_overrides_stale_bs():
    md = np.array([1000.0, 1400.0, 1600.0, 2200.0])
    tvd = np.array(
        [950.0, 1250.0, 1380.0, 1480.0]
    )  # TVD stays < 1500m while MD crosses 1500m!
    df = pd.DataFrame(
        {
            "DEPTH": md,
            "TVD": tvd,
            "BS": [6.0, 6.0, 6.0, 6.0],  # stale BS column
            "CALI": [12.3, 12.3, 8.6, 8.6],
            "GR": [55.0, 60.0, 65.0, 70.0],
            "NPHI": [0.22, 0.21, 0.20, 0.19],
            "RHOB": [2.30, 2.32, 2.35, 2.38],
            "RT": [15.0, 18.0, 25.0, 30.0],
        }
    )
    env = environment_from_config(
        {
            "surface_temp": 20.0,
            "temp_gradient_c_per_km": 30.0,
            "mud_program": [
                {
                    "top": 0.0,
                    "bottom": 1500.0,
                    "bit_size": 12.25,
                    "mud_type": "WBM",
                    "mud_weight": 9.5,
                    "salinity_ppm": 25000.0,
                },
                {
                    "top": 1500.0,
                    "bottom": 2500.0,
                    "bit_size": 8.5,
                    "mud_type": "OBM",
                    "mud_weight": 12.0,
                },
            ],
        }
    )
    assert not any("Mud weight not provided" in a for a in env.assumptions)

    out = apply_environmental_corrections(df, depth_unit="m", environment=env)
    # MD < 1500 -> 12.25" WBM; MD >= 1500 (even though TVD < 1500!) -> 8.5" OBM
    assert list(out["ENV_BS"]) == [12.25, 12.25, 8.5, 8.5]
    assert out["ENV_RMF"].iloc[0] > 0 and out["ENV_RMF"].iloc[1] > 0
    assert np.isnan(out["ENV_RMF"].iloc[2]) and np.isnan(out["ENV_RMF"].iloc[3])
    # Temperature still uses TVD (20 + 30 * 1.480 = 64.4 C at last sample)
    assert np.isclose(out["ENV_TEMP_C"].iloc[-1], 20.0 + 30.0 * 1.480)


def test_gr_kcl_stoichiometry_and_order_of_operations():
    from quick_pp.borehole_corrections import K_FRACTION_IN_KCL, gr_borehole_correction

    # 5% KCl contains 5 * 0.5244% elemental K -> must match mud_potassium_pct
    gr_from_kcl = gr_borehole_correction(
        100.0, cali=11.0, bitsize=8.5, mud_weight=14.0, mud_kcl_pct=5.0
    )
    gr_from_k = gr_borehole_correction(
        100.0,
        cali=11.0,
        bitsize=8.5,
        mud_weight=14.0,
        mud_potassium_pct=5.0 * K_FRACTION_IN_KCL,
    )
    assert gr_from_kcl == pytest.approx(gr_from_k, abs=1e-9)

    # Verify borehole KCl is subtracted BEFORE multiplying by mud attenuation cf (> 1)
    d_hole, d_tool = 11.0, 3.625
    annulus = (d_hole**2 - d_tool**2) / d_hole**2
    k_api = 16.0 * (5.0 * K_FRACTION_IN_KCL) * annulus
    gr_no_kcl = gr_borehole_correction(
        100.0, cali=d_hole, bitsize=8.5, mud_weight=14.0, mud_kcl_pct=0.0
    )
    cf = gr_no_kcl / 100.0
    assert cf > 1.0
    expected_before_att = (100.0 - k_api) * cf
    assert gr_from_kcl == pytest.approx(expected_before_att, abs=1e-9)


def test_environment_from_config_honors_top_level_las_mud_chemistry():
    df = _well(n=20, cali=10.5).drop(columns=["DRHO"])
    env_plain = environment_from_config(
        {"surface_temp": 20.0, "temp_gradient_c_per_km": 30.0, "mud_density": 10.5}
    )
    env_hdr = environment_from_config(
        {
            "surface_temp": 20.0,
            "temp_gradient_c_per_km": 30.0,
            "mud_density": 10.5,
            "mud_filtrate_salinity": 85000.0,
            "kcl_pct": 4.0,
            "barite": True,
            "mud_filtrate_density": 1.06,
        }
    )
    mud = env_hdr.mud_arrays(df["DEPTH"].to_numpy(), np.full(len(df), 80.0))
    assert np.allclose(mud["salinity_ppm"], 85000.0)
    assert np.allclose(mud["kcl_pct"], 4.0)
    assert mud["barite"].all()
    assert np.allclose(mud["filtrate_density"], 1.06)

    res_plain = apply_environmental_corrections(
        df, depth_unit="m", environment=env_plain
    )
    res_hdr = apply_environmental_corrections(df, depth_unit="m", environment=env_hdr)
    assert res_hdr["GR_ENV_CORR"].mean() < res_plain["GR_ENV_CORR"].mean()
    assert res_hdr["RHOB_ENV_CORR"].mean() < res_plain["RHOB_ENV_CORR"].mean()
    assert any("Barite-weighted mud" in a for a in res_hdr.attrs["env_assumptions"])
    assert any("KCl mud potassium" in a for a in res_hdr.attrs["env_assumptions"])


def test_pef_barite_masking_and_spike_flagging():
    df = _well(n=12, cali=8.5)
    df["PEF"] = np.full(12, 2.2)
    df.loc[8:11, "PEF"] = 18.5  # Barite-like PEF spike without barite flag

    # Case 1: Unflagged barite spikes (>10 b/e-) are masked and flagged
    res_spike = apply_environmental_corrections(df, depth_unit="m")
    assert res_spike["PEF_ENV_CORR"].iloc[:8].notna().all()
    assert res_spike["PEF_ENV_CORR"].iloc[8:].isna().all()
    assert (res_spike["PEF_QC_STATUS"].iloc[8:] == 2).all()
    assert (res_spike["PEF_QC_CONF"].iloc[8:] == 0.0).all()
    assert (
        res_spike["ENV_QC_REASON"].iloc[8:] & ENV_QC_REASON_BITS["BARITE_PEF_INVALID"]
    ).all()
    assert not (
        res_spike["ENV_QC_REASON"].iloc[:8] & ENV_QC_REASON_BITS["BARITE_PEF_INVALID"]
    ).any()

    # Case 2: Explicit barite=True masks entire interval
    env_barite = environment_from_config({"barite": True, "mud_density": 12.0})
    res_barite = apply_environmental_corrections(
        df, depth_unit="m", environment=env_barite
    )
    assert res_barite["PEF_ENV_CORR"].isna().all()
    assert (res_barite["PEF_QC_STATUS"] == 2).all()
    assert (
        res_barite["ENV_QC_REASON"] & ENV_QC_REASON_BITS["BARITE_PEF_INVALID"]
    ).all()


def test_vendor_corrected_detection_and_skip_curves_bypass():
    from quick_pp.borehole_corrections import detect_vendor_corrected_curves

    detected = detect_vendor_corrected_curves(
        {
            "curve_mappings": {
                "GR_EDTC": "GR",
                "TNPH": "NPHI",
                "RHOZ": "RHOB",
                "AT90": "RT",
            }
        }
    )
    assert detected == {
        "GR": ["GR_EDTC"],
        "NPHI": ["TNPH"],
        "RHOB": ["RHOZ"],
        "RT": ["AT90"],
    }

    df = _well(n=20, cali=12.0)
    res = apply_environmental_corrections(
        df, depth_unit="m", mud_weight=14.0, skip_curves=["GR", "NPHI"]
    )
    np.testing.assert_allclose(res["GR_ENV_CORR"], df["GR"])
    np.testing.assert_allclose(res["NPHI_ENV_CORR"], df["NPHI"])
    assert any(
        "GR borehole correction bypassed" in a for a in res.attrs["env_assumptions"]
    )
    assert any(
        "NPHI borehole correction bypassed" in a for a in res.attrs["env_assumptions"]
    )


def test_nphi_matrix_conversion_and_porosity_scaled_env():
    from quick_pp.borehole_corrections import (
        nphi_environmental_correction,
        nphi_matrix_conversion,
    )

    ls_vals = np.array([-0.04, 0.0, 0.20, 0.40, 1.0])
    ss_vals = nphi_matrix_conversion(ls_vals, "limestone", "sandstone")
    assert ss_vals[0] == pytest.approx(0.0, abs=1e-9)
    assert ss_vals[-1] == pytest.approx(1.0, abs=1e-9)
    assert ss_vals[1] > ls_vals[1]
    rt_ls = nphi_matrix_conversion(ss_vals, "sandstone", "limestone")
    np.testing.assert_allclose(rt_ls, ls_vals, atol=1e-9)

    # Higher porosity gets larger temperature correction than tight rock
    d_tight = nphi_environmental_correction(
        0.02, temp=225.0
    ) - nphi_environmental_correction(0.02, temp=75.0)
    d_porous = nphi_environmental_correction(
        0.30, temp=225.0
    ) - nphi_environmental_correction(0.30, temp=75.0)
    assert d_porous > d_tight > 0.0

    # Standoff and mudcake both reduce NPHI
    base_n = nphi_environmental_correction(0.25)
    assert nphi_environmental_correction(0.25, standoff=0.5) < base_n
    assert nphi_environmental_correction(0.25, mudcake_thickness_in=0.5) < base_n


def test_laterolog_resistivity_space_inversion_and_porous_hc_classification():
    rt_true, rxo_true, di = 50.0, 5.0, 28.0
    radii = {"shallow": 10.0, "medium": 30.0, "deep": 80.0}

    def app_laterolog(r):
        j = 1.0 - np.exp(-((di / r) ** 2))
        return (1.0 - j) * rt_true + j * rxo_true

    inv = invert_invasion_profile(
        np.array([app_laterolog(radii["deep"])]),
        rm=np.array([app_laterolog(radii["medium"])]),
        rxo=np.array([app_laterolog(radii["shallow"])]),
        res_tool="laterolog",
    )
    assert inv["state"][0] == 1
    assert np.isclose(inv["rt"][0], rt_true, rtol=0.1)
    assert np.isclose(inv["rxo"][0], rxo_true, rtol=0.15)

    # Fresh mud (Rmf/Rw = 10), Rxo == Rt: porous HC zone stays code 2; tight zone is code 4
    prof = classify_invasion_profile(
        rt=np.array([20.0, 20.0]),
        rxo=np.array([20.0, 20.0]),
        rmf=1.0,
        rw=0.1,
        phi=np.array([0.22, 0.02]),
    )
    assert list(prof["code"]) == [2, 4]


def test_sonic_cycle_skip_washout_mud_arrival_and_metric():
    dt = np.full(40, 80.0)
    rhob = np.full(40, 2.35)
    wash = np.zeros(40, dtype=bool)
    # Single cycle skip in a washout where RHOB drops to mud density (1.5 g/cc)
    dt[10] = 135.0
    rhob[10] = 1.50
    wash[10] = True
    # Sustained mud arrival (189 us/ft) across 15 samples in a severe washout
    dt[20:35] = 189.0
    rhob[20:35] = 1.45
    wash[20:35] = True

    cs = detect_sonic_cycle_skip(dt, rhob=rhob, washout=wash)
    assert cs[10]
    assert cs[20:35].all()
    assert not cs[:9].any()

    # Metric us/m log auto-detected and flagged identically
    cs_metric = detect_sonic_cycle_skip(dt * 3.28084, rhob=rhob, washout=wash)
    np.testing.assert_array_equal(cs_metric, cs)


def test_four_curve_invasion_inversion_with_distinct_rs_and_rxo():
    """Verify 4-curve (RT + RM + RS + RXO) radial inversion recovers Rt, Rxo, and di."""
    rt_true, rxo_true, di = 45.0, 3.5, 24.0
    radii = {"micro": 4.0, "shallow": 10.0, "medium": 30.0, "deep": 80.0}

    def app(r):
        j = 1.0 - np.exp(-((di / r) ** 2))
        return 1.0 / ((1.0 - j) / rt_true + j / rxo_true)

    inv = invert_invasion_profile(
        np.array([app(radii["deep"])]),
        rm=np.array([app(radii["medium"])]),
        rs=np.array([app(radii["shallow"])]),
        rxo=np.array([app(radii["micro"])]),
    )
    assert inv["state"][0] == 1
    assert np.isclose(inv["rt"][0], rt_true, rtol=0.1)
    assert np.isclose(inv["rxo"][0], rxo_true, rtol=0.1)
    assert 16.0 <= inv["di_in"][0] <= 34.0

    # End-to-end apply_environmental_corrections with all 4 curves present (RT, RM, RS, RXO)
    n = 10
    df = pd.DataFrame(
        {
            "DEPTH": np.linspace(2000.0, 2004.5, n),
            "CALI": np.full(n, 8.5),
            "BS": np.full(n, 8.5),
            "GR": np.full(n, 30.0),
            "NPHI": np.full(n, 0.22),
            "RHOB": np.full(n, 2.30),
            "RT": np.full(n, app(radii["deep"])),
            "RM": np.full(n, app(radii["medium"])),
            "RS": np.full(n, app(radii["shallow"])),
            "RXO": np.full(n, app(radii["micro"])),
        }
    )
    out = apply_environmental_corrections(df)
    assert (out["INVASION_FLAG"] == 1).all()
    assert np.allclose(out["RT_ENV_CORR"], rt_true, rtol=0.12)
    assert np.allclose(out["RXO_EST"], rxo_true, rtol=0.12)
    assert np.all((out["DI_EST"] >= 16.0) & (out["DI_EST"] <= 34.0))


def test_confidence_weighting_isolates_coal_and_cross_lithology_from_washed_out_shale():
    """Regression test for BAYAN-005 (4410-4413.5 ft): in-gauge coal and clean sand
    adjacent to a washed-out shale must NEVER bleed into the shale's RHOB or turn
    shale into clean sand in SSC lithology.
    """
    from quick_pp.app.backend.services.workspace import (
        QcWeightedInputsMixin,
        _apply_qc_weighted_inputs,
    )
    from quick_pp.lithology.sand_silt_clay import SandSiltClay

    # Depth layout (0.5 ft step):
    #  0..19 : in-gauge clean sand (GR=40, RHOB=2.22, NPHI=0.23, conf=0.95)
    # 20..39 : in-gauge coal seam  (GR=65, RHOB=1.55, NPHI=0.45, conf=0.95)
    # 40..59 : washed-out shale    (GR=130, RHOB=2.38, NPHI=0.35, conf=0.15)
    # 60..79 : in-gauge clean sand (GR=42, RHOB=2.24, NPHI=0.22, conf=0.95)
    n = 80
    depth = 4390.0 + 0.5 * np.arange(n)
    gr = np.concatenate(
        [np.full(20, 40.0), np.full(20, 65.0), np.full(20, 130.0), np.full(20, 42.0)]
    )
    rhob = np.concatenate(
        [np.full(20, 2.22), np.full(20, 1.55), np.full(20, 2.38), np.full(20, 2.24)]
    )
    nphi = np.concatenate(
        [np.full(20, 0.23), np.full(20, 0.45), np.full(20, 0.35), np.full(20, 0.22)]
    )
    conf = np.concatenate(
        [np.full(20, 0.95), np.full(20, 0.95), np.full(20, 0.15), np.full(20, 0.95)]
    )
    df = pd.DataFrame(
        {
            "DEPTH": depth,
            "GR": gr,
            "GR_ENV_CORR": gr,
            "RHOB": rhob,
            "RHOB_ENV_CORR": rhob,
            "RHOB_QC_CONF": conf,
            "NPHI": nphi,
            "NPHI_ENV_CORR": nphi,
            "NPHI_QC_CONF": conf,
        }
    )

    excl = build_qc_weighting_exclude_mask(df)
    assert excl[20:40].all(), "Coal seam must be excluded from QC trend donors"
    assert not excl[40:60].any(), (
        "Washed-out shale must not be falsely excluded as coal"
    )

    req = QcWeightedInputsMixin(use_env_corrected=True, confidence_weighting=True)
    weighted = _apply_qc_weighted_inputs(df, req)

    # Washed-out shale immediately below coal (indices 40..59) must keep shale RHOB (~2.38),
    # never dragged down toward coal (1.55) or clean sand (2.22).
    assert np.allclose(weighted["RHOB"].iloc[40:60], 2.38, atol=1e-6)
    assert np.allclose(weighted["NPHI"].iloc[40:60], 0.35, atol=1e-6)
    # Coal seam itself remains intact for downstream coal flagging
    assert np.allclose(weighted["RHOB"].iloc[20:40], 1.55, atol=1e-6)

    # SSC lithology on the washed-out shale must evaluate as shale (VCLAY/VSILT), NOT clean sand
    ssc = SandSiltClay(
        dry_sand_point=(-0.02, 2.65),
        dry_silt_point=(None, 2.68),
        dry_clay_point=(0.33, 2.70),
        fluid_point=(1.0, 1.0),
        silt_line_angle=119.0,
    )
    vsand, vsilt, vclay, _ = ssc.estimate_lithology(weighted["NPHI"], weighted["RHOB"])
    assert np.all(vsand[40:60] < 0.05), (
        f"Shale falsely evaluated as sand: {vsand[40:48]}"
    )
    assert np.all(vclay[40:60] > 0.60), f"Shale VCLAY collapsed: {vclay[40:48]}"
    assert np.all((vclay[40:60] + vsilt[40:60]) > 0.95), (
        f"Shale VSHALE (VCLAY+VSILT) collapsed: {(vclay + vsilt)[40:48]}"
    )


def test_confidence_weighting_preserves_washed_out_coal_and_repairs_same_lithology():
    """Washed-out coal must not be overwritten by adjacent shale, while a short washout
    inside a uniform shale bed still repairs cleanly using same-GR shale neighbors.
    """
    n = 60
    depth = 2000.0 + 0.5 * np.arange(n)
    gr = np.full(n, 125.0)
    rhob = np.full(n, 2.42)
    nphi = np.full(n, 0.34)
    conf = np.full(n, 0.95)

    # Washed-out coal bed at 10..15 (low conf): must stay coal (1.50), not overwritten to 2.42
    rhob[10:16] = 1.50
    nphi[10:16] = 0.48
    conf[10:16] = 0.10

    # Short washout inside uniform shale at 35..38: should repair up to ~2.42 using shale neighbors
    rhob[35:39] = 2.05
    conf[35:39] = 0.10

    df = pd.DataFrame({"DEPTH": depth, "GR": gr, "RHOB": rhob, "NPHI": nphi})
    excl = build_qc_weighting_exclude_mask(df)
    out = confidence_weighted_curve(
        rhob, conf, depth=depth, exclude_mask=excl, guide=gr
    )
    assert np.allclose(out.iloc[10:16], 1.50, atol=1e-6)
    assert np.allclose(out.iloc[35:39], 2.42, atol=1e-6)
