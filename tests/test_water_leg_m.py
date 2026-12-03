import numpy as np
import pytest

from quick_pp.saturation import (
    calibrate_water_leg_m,
    compute_continuous_m,
    estimate_m_borai,
    estimate_m_byrnes_cluff,
    estimate_m_humble,
    estimate_m_sethi,
    estimate_m_shell,
    estimate_m_shell_lucia,
    estimate_m_tixier,
    estimate_m_unconsolidated,
    is_unit_a_continuous_m_model,
)


def test_estimate_m_borai():
    phi = np.array([0.10, 0.20, 0.30])
    m_borai = estimate_m_borai(phi)
    assert len(m_borai) == 3
    # Borai formula: 2.2 - 0.035 / (phi + 0.042)
    assert np.all(m_borai > 1.8)
    assert np.all(m_borai < 2.2)


def test_estimate_m_shell_lucia():
    phi = np.array([0.05, 0.10, 0.20])
    m_shell = estimate_m_shell_lucia(phi)
    assert len(m_shell) == 3
    # Shell / Lucia formula: 1.87 + 0.019 / phi
    # phi = 0.05 -> m = 1.87 + 0.38 = 2.25
    # phi = 0.20 -> m = 1.87 + 0.095 = 1.965
    assert pytest.approx(m_shell[0], abs=0.01) == 2.25
    assert pytest.approx(m_shell[2], abs=0.01) == 1.965
    # Test m increases at low porosity
    assert m_shell[0] > m_shell[1] > m_shell[2]


def test_compute_continuous_m():
    phi = np.array([0.15, 0.25])
    m_cal = compute_continuous_m(phi, method="calibrated", slope=1.5, intercept=1.7)
    assert pytest.approx(m_cal[0], abs=0.01) == 1.5 * 0.15 + 1.7

    m_bor = compute_continuous_m(phi, method="borai")
    assert np.all(m_bor > 1.9) and np.all(m_bor < 2.2)

    m_sh = compute_continuous_m(phi, method="shell_lucia")
    m_sh_alias = compute_continuous_m(phi, method="shell")
    assert np.allclose(m_sh, m_sh_alias)
    assert np.all(m_sh > 1.9) and np.all(m_sh < 2.1)

    m_sethi = compute_continuous_m(phi, method="sethi")
    assert np.allclose(m_sethi, [1.90, 1.80])

    m_humble = compute_continuous_m(phi, method="humble")
    assert np.allclose(m_humble, m_sethi, atol=0.015)

    m_tixier = compute_continuous_m(phi, method="tixier")
    assert np.allclose(m_tixier, estimate_m_tixier(phi))

    m_uncons = compute_continuous_m(phi, method="unconsolidated")
    assert np.allclose(m_uncons, [1.73, 1.65])

    m_bc = compute_continuous_m(phi, method="byrnes_cluff", salinity_ppm=200000.0)
    assert np.allclose(m_bc, estimate_m_byrnes_cluff(phi, salinity_ppm=200000.0))


def test_sandstone_m_models():
    phi = np.array([0.03, 0.08, 0.18, 0.30, 0.38])

    # Sethi (1979) decreases linearly with porosity and matches Humble a=1 equivalent closely
    m_sethi = estimate_m_sethi(phi)
    m_humble = estimate_m_humble(phi)
    assert np.all(np.diff(m_sethi) < 0)
    assert np.allclose(m_sethi, m_humble, atol=0.015)

    # Exact algebraic equivalence: F = a * phi^(-m0) == phi^(-m_eq)
    assert np.allclose(0.62 * phi ** (-2.15), phi ** (-m_humble), rtol=1e-6)
    m_tixier = estimate_m_tixier(phi)
    assert np.allclose(0.81 * phi ** (-2.0), phi ** (-m_tixier), rtol=1e-6)

    # Unconsolidated loose sand yields lower m (1.53–1.65) in high-porosity sands
    m_uncons = estimate_m_unconsolidated(np.array([0.25, 0.30, 0.35, 0.40]))
    assert np.allclose(m_uncons, [1.65, 1.61, 1.57, 1.53])

    # Byrnes & Cluff (2009) tight gas sandstone drops at low phi and plateaus at 1.95
    m_bc_high = estimate_m_byrnes_cluff(
        np.array([0.03, 0.06, 0.12, 0.25]), salinity_ppm=200000.0
    )
    m_bc_low = estimate_m_byrnes_cluff(
        np.array([0.03, 0.06, 0.12, 0.25]), salinity_ppm=20000.0
    )
    assert m_bc_high[0] < m_bc_high[1] <= m_bc_high[2] == pytest.approx(1.95)
    assert m_bc_high[3] == pytest.approx(1.95)
    # Lower salinity gives lower apparent m at low porosity
    assert m_bc_low[0] < m_bc_high[0]
    assert pytest.approx(m_bc_high[0], abs=0.01) == 0.16 * np.log(3.0) + 1.57
    assert pytest.approx(m_bc_low[0], abs=0.01) == 0.23 * np.log(3.0) + 1.25

    # Shell alias parity and unit-a classification
    assert np.allclose(estimate_m_shell(phi), estimate_m_shell_lucia(phi))
    assert not is_unit_a_continuous_m_model("calibrated")
    for meth in (
        "sethi",
        "humble",
        "tixier",
        "unconsolidated",
        "byrnes_cluff",
        "borai",
        "shell",
        "shell_lucia",
    ):
        assert is_unit_a_continuous_m_model(meth)


def test_calibrate_water_leg_m_tortuosity_factor():
    n = 60
    phit = np.linspace(0.15, 0.30, n)
    rw, a, true_m = 0.05, 0.81, 2.0
    rt = a * rw / (phit**true_m)

    # Archie: ignoring a biases m; passing a recovers the true value
    biased = calibrate_water_leg_m(rt=rt, rw=rw, phit=phit, method="archie")
    fixed = calibrate_water_leg_m(rt=rt, rw=rw, phit=phit, method="archie", a=a)
    assert abs(fixed["mean_m"] - true_m) < 0.01
    assert abs(biased["mean_m"] - true_m) > 0.05

    # Indonesian with Vsh=0 reduces to Archie, so `a` must be honoured there too
    indo = calibrate_water_leg_m(
        rt=rt, rw=rw, phit=phit, vsh=np.zeros(n), method="indonesian", a=a
    )
    assert abs(indo["mean_m"] - true_m) < 0.01

    # Invalid `a` falls back to 1.0
    assert (
        calibrate_water_leg_m(rt=rt, rw=rw, phit=phit, a=-1.0)["mean_m"]
        == biased["mean_m"]
    )


def test_calibrate_water_leg_m():
    # Synthetic clean water zone
    n = 100
    phit = np.linspace(0.15, 0.30, n)
    rw = 0.05
    # True m = 2.0 -> Ro = a * Rw / phi^m
    a = 1.0
    true_m = 2.0
    rt = a * rw / (phit**true_m)
    vsh = np.full(n, 0.05)

    res = calibrate_water_leg_m(rt=rt, rw=rw, phit=phit, vsh=vsh, method="archie")
    assert res["count"] == n
    assert pytest.approx(res["mean_m"], abs=0.05) == true_m
    assert res["slope"] is not None
    assert res["intercept"] is not None
