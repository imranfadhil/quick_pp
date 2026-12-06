"""Unit tests for the Formation Pressure Test (FPT) fluid gradient & contact analyzer."""

import numpy as np
import pandas as pd
import pytest

from quick_pp.fluid_type import (
    FormationPressureAnalyzer,
    InvalidFluidGradientError,
    density_to_gradient,
    gradient_to_density,
)


def _three_phase_df(noise: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Synthetic gas / oil / water column (psi, ft) with GOC=5000 ft and OWC=5300 ft."""
    rng = np.random.default_rng(seed)
    m_g, m_o, m_w = 0.08, 0.33, 0.45
    p_owc = 2400.0
    owc, goc = 5300.0, 5000.0
    c_w = p_owc - m_w * owc
    c_o = p_owc - m_o * owc
    p_goc = m_o * goc + c_o
    c_g = p_goc - m_g * goc
    rows = []
    for z in np.arange(4850, 4990, 20):
        rows.append((z, m_g * z + c_g, "GAS"))
    for z in np.arange(5020, 5290, 30):
        rows.append((z, m_o * z + c_o, "OIL"))
    for z in np.arange(5320, 5500, 30):
        rows.append((z, m_w * z + c_w, "WATER"))
    df = pd.DataFrame(rows, columns=["TVDSS", "PRESSURE", "FLUID_TYPE"])
    if noise:
        df["PRESSURE"] += rng.normal(0, noise, len(df))
    df["TEST_QUALITY"] = "VALID"
    return df


def test_density_conversions_match_spec_constants():
    assert gradient_to_density(0.433527, "psi", "ft") == pytest.approx(1.0, rel=1e-4)
    assert gradient_to_density(1.42233, "psi", "m") == pytest.approx(1.0, rel=1e-4)
    assert gradient_to_density(0.0980665, "bar", "m") == pytest.approx(1.0, rel=1e-6)
    assert gradient_to_density(9.80665, "kPa", "m") == pytest.approx(1.0, rel=1e-6)
    assert density_to_gradient(
        gradient_to_density(0.33, "psi", "ft"), "psi", "ft"
    ) == pytest.approx(0.33)


def test_three_phase_contacts_exact():
    fpa = FormationPressureAnalyzer(
        _three_phase_df(), pressure_unit="psi", depth_unit="ft"
    )
    fpa.fit_all()
    assert fpa.gradients["OIL"].gradient == pytest.approx(0.33, abs=1e-9)
    contacts = fpa.estimate_contacts(n_simulations=500)
    assert set(contacts) == {
        "GOC",
        "FWL",
    }  # Gas-Water suppressed when oil present; water intersection is FWL
    assert contacts["GOC"].tvdss_p50 == pytest.approx(5000.0, abs=1e-6)
    assert contacts["FWL"].tvdss_p50 == pytest.approx(5300.0, abs=1e-6)
    assert contacts["FWL"].fluid_pair == "OIL_WATER"
    assert contacts["FWL"].to_dict()["label"] == "FWL"
    assert contacts["FWL"].is_bracketed is True
    assert contacts["FWL"].is_extrapolated is False
    assert contacts["FWL"].pressure_at_contact == pytest.approx(2400.0, abs=1e-6)


def test_noisy_contacts_have_ordered_uncertainty_band():
    fpa = FormationPressureAnalyzer(_three_phase_df(noise=1.5, seed=3), "psi", "ft")
    fpa.fit_all()
    fwl = fpa.estimate_contacts(n_simulations=2000)["FWL"]
    assert fwl.tvdss_p10 < fwl.tvdss_p50 < fwl.tvdss_p90
    assert abs(fwl.tvdss_p50 - 5300.0) < 40.0
    assert fwl.std_tvdss > 0


def test_inverted_gradient_raises_and_is_skipped():
    df = _three_phase_df()
    # Swap labels so 'WATER' is lighter than 'OIL'
    df["FLUID_TYPE"] = df["FLUID_TYPE"].replace({"OIL": "WATER", "WATER": "OIL"})
    df = df[df["FLUID_TYPE"] != "GAS"]
    fpa = FormationPressureAnalyzer(df, "psi", "ft")
    fpa.fit_all()
    with pytest.raises(InvalidFluidGradientError):
        fpa.solve_contact(fpa.gradients["OIL"], fpa.gradients["WATER"])
    assert "FWL" not in fpa.estimate_contacts()
    assert any("FWL" in w for w in fpa.warnings)


def test_single_water_point_with_fixed_gradient_anchor():
    df = _three_phase_df()
    water_idx = df.index[df["FLUID_TYPE"] == "WATER"]
    df = df.drop(water_idx[1:])  # keep a single aquifer point
    fpa = FormationPressureAnalyzer(df, "psi", "ft")
    fpa.fit_all(overrides={"WATER": {"gradient": 0.45}})
    assert fpa.gradients["WATER"].method == "fixed_gradient"
    assert fpa.estimate_contacts()["FWL"].tvdss_p50 == pytest.approx(5300.0, abs=1e-6)


def test_manual_regional_aquifer_line_without_water_points():
    df = _three_phase_df()
    df = df[df["FLUID_TYPE"] != "WATER"]
    fpa = FormationPressureAnalyzer(df, "psi", "ft")
    fpa.fit_all(
        overrides={
            "WATER": {
                "gradient": 0.45,
                "anchor_tvdss": 5400.0,
                "anchor_pressure": 2445.0,
            }
        }
    )
    assert fpa.gradients["WATER"].method == "manual"
    fwl = fpa.estimate_contacts()["FWL"]
    assert fwl.tvdss_p50 == pytest.approx(5300.0, abs=1e-6)
    assert fwl.is_extrapolated is True


def test_supercharged_outlier_flagged_and_excluded():
    df = _three_phase_df()
    oil_idx = df.index[df["FLUID_TYPE"] == "OIL"]
    df.loc[oil_idx[2], "PRESSURE"] += 60.0  # supercharged point
    fpa = FormationPressureAnalyzer(df, "psi", "ft")
    fpa.auto_classify_points(ransac_residual_threshold=5.0, assign_unassigned=False)
    assert fpa.df.loc[oil_idx[2], "TEST_QUALITY"] == "SUPERCHARGED"
    fpa.fit_all()
    assert fpa.gradients["OIL"].gradient == pytest.approx(0.33, abs=1e-6)


def test_auto_assign_phases_and_tight_flag():
    df = _three_phase_df()
    df["MOBILITY"] = 50.0
    df.loc[df.index[0], "MOBILITY"] = 0.05
    df["FLUID_TYPE"] = "UNASSIGNED"
    fpa = FormationPressureAnalyzer(df, "psi", "ft")
    fpa.auto_classify_points(min_mobility=0.5)
    assert fpa.df.loc[df.index[0], "TEST_QUALITY"] == "TIGHT"
    # Interior points (away from contacts) should be classified correctly
    assigned = fpa.df["FLUID_TYPE"]
    assert assigned.iloc[3] == "GAS"
    assert assigned.iloc[11] == "OIL"
    assert assigned.iloc[-2] == "WATER"


def test_excess_pressure_zero_on_water_line_and_metric_units():
    df = _three_phase_df()
    # Convert to bar + m
    df["TVDSS"] = df["TVDSS"] * 0.3048
    df["PRESSURE"] = df["PRESSURE"] * 0.0689476
    fpa = FormationPressureAnalyzer(df, "bar", "m")
    fpa.fit_all()
    assert fpa.gradients["WATER"].density_gcc == pytest.approx(
        gradient_to_density(0.45, "psi", "ft"), rel=1e-4
    )
    fwl = fpa.estimate_contacts()["FWL"]
    assert fwl.tvdss_p50 == pytest.approx(5300.0 * 0.3048, abs=1e-3)
    exc = fpa.calculate_excess_pressure()
    water_mask = fpa.df["FLUID_TYPE"] == "WATER"
    assert np.allclose(exc[water_mask], 0.0, atol=1e-6)
    assert (exc[fpa.df["FLUID_TYPE"] == "OIL"] > 0).all()


def test_plot_formation_pressure_renders():
    import matplotlib

    matplotlib.use("Agg")
    from quick_pp.plotter.plotter import plot_formation_pressure

    df = _three_phase_df(noise=1.0)
    df["WELL_NAME"] = ["W1" if i % 2 else "W2" for i in range(len(df))]
    df.loc[df.index[4], "TEST_QUALITY"] = "TIGHT"
    fpa = FormationPressureAnalyzer(df, "psi", "ft")
    fpa.fit_all()
    fpa.estimate_contacts(n_simulations=200)
    fig = plot_formation_pressure(fpa, show_excess=True)
    assert len(fig.axes) == 2


def test_allowed_fluids_constrains_auto_classify_and_contacts():
    df = _three_phase_df()
    # Mask all as unassigned
    df["FLUID_TYPE"] = "UNASSIGNED"
    fpa = FormationPressureAnalyzer(df, "psi", "ft")
    # Auto-classify with ONLY Oil + Water allowed
    fpa.auto_classify_points(allowed_fluids=["OIL", "WATER"])
    assigned = set(fpa.df["FLUID_TYPE"])
    assert "GAS" not in assigned, (
        "GAS should never be assigned when allowed_fluids=[OIL, WATER]"
    )
    assert "OIL" in assigned
    assert "WATER" in assigned

    # Fit all and estimate contacts
    fpa.fit_all(allowed_fluids=["OIL", "WATER"])
    assert set(fpa.gradients.keys()) == {"OIL", "WATER"}
    contacts = fpa.estimate_contacts(n_simulations=100, allowed_fluids=["OIL", "WATER"])
    assert set(contacts.keys()) == {"FWL"}
    assert contacts["FWL"].fluid_pair == "OIL_WATER"
    assert "GOC" not in contacts


def test_water_above_fwl_extrapolation_and_capillary_buoyancy_diagnostic():
    """Poor sand water points above FWL (e.g. WUT ~4995 ft vs FWL ~5032.8 ft, rho_o=0.84, rho_w=1.03)
    must flag is_extrapolated=True and report buoyancy pressure."""
    m_o = density_to_gradient(0.84, "psi", "ft")
    m_w = density_to_gradient(1.03, "psi", "ft")
    fwl_true = 5032.8
    p_fwl = 2300.0
    rows = [
        (4915.0, p_fwl + m_o * (4915.0 - fwl_true), "OIL"),
        (4935.0, p_fwl + m_o * (4935.0 - fwl_true), "OIL"),
        (4950.0, p_fwl + m_o * (4950.0 - fwl_true), "OIL"),
        (4995.0, p_fwl + m_w * (4995.0 - fwl_true), "WATER"),
        (5020.0, p_fwl + m_w * (5020.0 - fwl_true), "WATER"),
        (5060.0, p_fwl + m_w * (5060.0 - fwl_true), "WATER"),
    ]
    df = pd.DataFrame(rows, columns=["TVDSS", "PRESSURE", "FLUID_TYPE"])
    fpa = FormationPressureAnalyzer(df, "psi", "ft")
    fpa.fit_all()
    fwl = fpa.estimate_contacts(n_simulations=200)["FWL"]
    assert fwl.tvdss_p50 == pytest.approx(fwl_true, abs=0.2)
    assert fwl.is_bracketed is False
    assert fwl.is_extrapolated is True
    assert fwl.water_above_fwl == pytest.approx(5032.8 - 4995.0, abs=0.2)
    assert fwl.buoyancy_pressure_at_shallowest_water == pytest.approx(
        (m_w - m_o) * (5032.8 - 4995.0), abs=0.1
    )
    assert any("capillary entry pressure" in w for w in fwl.warnings)
    resids = fpa.calculate_fit_residuals()
    assert np.allclose(resids.to_numpy(), 0.0, atol=1e-6)


def test_two_point_fit_with_gauge_uncertainty_yields_realistic_p10_p90():
    """2-point fits with gauge_uncertainty > 0 propagate covariance into P10–P90 instead of zero spread."""
    m_o = density_to_gradient(0.84, "psi", "ft")
    m_w = density_to_gradient(1.03, "psi", "ft")
    fwl_true = 5032.8
    p_fwl = 2300.0
    rows = [
        (4915.0, p_fwl + m_o * (4915.0 - fwl_true), "OIL"),
        (4950.0, p_fwl + m_o * (4950.0 - fwl_true), "OIL"),
        (5040.0, p_fwl + m_w * (5040.0 - fwl_true), "WATER"),
        (5080.0, p_fwl + m_w * (5080.0 - fwl_true), "WATER"),
    ]
    df = pd.DataFrame(rows, columns=["TVDSS", "PRESSURE", "FLUID_TYPE"])

    # With zero gauge uncertainty, 2-point fit warns that uncertainty is understated
    fpa_zero = FormationPressureAnalyzer(df, "psi", "ft", gauge_uncertainty=0.0)
    fpa_zero.fit_all()
    c_zero = fpa_zero.estimate_contacts(n_simulations=500)["FWL"]
    assert c_zero.std_tvdss == 0.0
    assert any(
        "zero gauge uncertainty" in w for w in fpa_zero.gradients["OIL"].warnings
    )

    # With 1.0 psi gauge uncertainty, realistic P10 < P50 < P90 spread is propagated
    fpa_unc = FormationPressureAnalyzer(df, "psi", "ft", gauge_uncertainty=1.0)
    fpa_unc.fit_all()
    c_unc = fpa_unc.estimate_contacts(n_simulations=2000)["FWL"]
    assert c_unc.std_tvdss > 5.0
    assert c_unc.tvdss_p10 < c_unc.tvdss_p50 < c_unc.tvdss_p90
    assert c_unc.tvdss_p50 == pytest.approx(fwl_true, abs=5.0)
