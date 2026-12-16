"""NMR porosity partitioning, Schmoker-Halley porosity trend and shale-corrected density porosity."""

import numpy as np
import pytest

from quick_pp.porosity import (
    density_porosity,
    nmr_bin_porosities,
    nmr_porosity,
    porosity_trend,
    shale_corrected_density_porosity,
)


def test_nmr_porosity_per_depth_and_bin_split():
    bins = np.array([1.0, 10.0, 100.0, 1000.0])
    t2 = np.array([[0.01, 0.02, 0.05, 0.1], [0.0, 0.01, 0.02, 0.03]])
    phit, phie = nmr_porosity(t2, bins)
    np.testing.assert_allclose(phit, [0.18, 0.06])
    np.testing.assert_allclose(phie, [0.17, 0.06])
    parts = nmr_bin_porosities(t2[0], bins, cbw_cutoff=3.0, bvi_cutoff=33.0)
    assert parts["MCBW"] == pytest.approx(0.01)
    assert parts["MBVI"] == pytest.approx(0.02)
    assert parts["MFFI"] == pytest.approx(0.15)
    assert parts["MPHI"] == pytest.approx(parts["TCMR"] - parts["MCBW"])


def test_schmoker_trend_is_fraction():
    np.testing.assert_allclose(
        porosity_trend(np.array([0.0, 8197.0]), "ft"), [0.4173, 0.4173 / np.e]
    )
    assert porosity_trend(2498.0, "m") == pytest.approx(0.4173 / np.e)


def test_shale_corrected_density_porosity():
    rhob, rho_ma, vsh, rho_sh = 2.35, 2.65, 0.3, 2.45
    expected = density_porosity(rhob, rho_ma) - vsh * (rho_ma - rho_sh) / (rho_ma - 1.0)
    assert shale_corrected_density_porosity(rhob, rho_ma, vsh, rho_sh) == pytest.approx(
        expected
    )
