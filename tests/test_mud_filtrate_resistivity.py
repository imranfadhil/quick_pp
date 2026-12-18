"""Overton-Lipson mud filtrate (Rmf) and mudcake (Rmc) resistivity from Rm and mud weight."""

import pytest

from quick_pp.environment import rmf_rmc_overton_lipson


def test_overton_lipson():
    rmf, rmc = rmf_rmc_overton_lipson(1.0, 12.0)
    assert rmf == pytest.approx(0.584)
    assert rmc == pytest.approx(0.69 * 0.584 * (1.0 / 0.584) ** 2.65)
    # g/cc input is converted to ppg (1.2 g/cc ~ 10.0 ppg)
    rmf_gcc, _ = rmf_rmc_overton_lipson(1.0, 1.2)
    assert rmf_gcc == pytest.approx(0.847, abs=0.01)
