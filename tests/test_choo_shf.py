"""Choo (2010) dual-water saturation-height function (SPWLA-2010-68417, eqs. 16-23)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quick_pp.constants import LEVERETT_J_CONST
from quick_pp.core.errors import PhysicalBoundsError
from quick_pp.core_analysis import CHOO_SWB_MIN, sw_shf_choo

GAS = {"ift": 26.0, "theta": 0.0, "gw": 1.0, "ghc": 0.25}
FWL_FT = 10_000.0


def _paper_sw(perm, phit, phie, h_ft, b0, ift, theta, gw, ghc):
    """Independent evaluation of Choo (2010) eqs. 16-23 in field units."""
    swb = min(max(1.0 - phie / phit, 0.001), 1.0)
    pc = h_ft * (gw - ghc) * 0.433
    j = (
        LEVERETT_J_CONST
        * pc
        / (ift * math.cos(math.radians(theta)))
        * math.sqrt(perm / phit)
    )
    log_je = (2 * b0 - 1) * math.log10(1 + 1 / swb) + math.log10(1 + swb)
    b = b0 * math.log10(1 + 1 / swb) / 3
    return min(10**log_je / j**b, 1.0)


@pytest.mark.parametrize("swb", [0.001, 0.05, 0.2, 0.6])
def test_matches_paper_equations(swb):
    phit = 0.25
    phie = phit * (1 - swb)
    sw = sw_shf_choo(500.0, phit, phie, FWL_FT - 200.0, FWL_FT, b0=0.4, **GAS)
    assert sw == pytest.approx(
        _paper_sw(500.0, phit, phie, 200.0, 0.4, **GAS), rel=1e-9
    )


def test_clean_rock_uses_baseline_exponent_b0():
    # Eq. 22 floor: Swb = 0.001 gives log10(1 + 1/Swb) ~= 3, so b == b0 (eq. 20).
    assert CHOO_SWB_MIN == 0.001
    assert 0.4 * math.log10(1 + 1 / CHOO_SWB_MIN) / 3 == pytest.approx(0.4, abs=1e-4)
    clean = sw_shf_choo(500.0, 0.25, 0.25, FWL_FT - 200.0, FWL_FT, **GAS)
    floor = sw_shf_choo(500.0, 0.25, 0.25 * (1 - 0.001), FWL_FT - 200.0, FWL_FT, **GAS)
    assert clean == pytest.approx(floor, rel=1e-9)
    # Regression: the former 1e-6 floor doubled b and gave Sw ~0.005 here.
    assert clean == pytest.approx(0.0703, abs=5e-4)


def test_at_and_below_fwl_is_fully_water_saturated():
    sw = sw_shf_choo(
        np.full(3, 500.0),
        np.full(3, 0.25),
        np.full(3, 0.22),
        np.array([FWL_FT, FWL_FT + 10.0, FWL_FT - 0.01]),
        FWL_FT,
        **GAS,
    )
    assert sw[0] == 1.0 and sw[1] == 1.0
    assert sw[2] == 1.0  # just above FWL: below entry height, Je/J^b > 1


def test_monotonic_with_height_and_clay_bound_water():
    depths = FWL_FT - np.array([20.0, 50.0, 100.0, 300.0, 800.0])
    sw = sw_shf_choo(
        np.full(5, 300.0), np.full(5, 0.22), np.full(5, 0.20), depths, FWL_FT, **GAS
    )
    assert np.all(np.diff(sw) <= 0.0)
    clean = sw_shf_choo(300.0, 0.22, 0.22, FWL_FT - 300.0, FWL_FT, **GAS)
    shaly = sw_shf_choo(300.0, 0.22, 0.15, FWL_FT - 300.0, FWL_FT, **GAS)
    assert shaly > clean


def test_metric_depths_match_imperial():
    h_m = 60.0
    sw_m = sw_shf_choo(300.0, 0.22, 0.20, 3000.0 - h_m, 3000.0, unit="metric", **GAS)
    sw_ft = sw_shf_choo(300.0, 0.22, 0.20, FWL_FT - h_m * 3.28084, FWL_FT, **GAS)
    assert sw_m == pytest.approx(sw_ft, rel=1e-9)


def test_nan_and_invalid_inputs_propagate_as_nan():
    sw = sw_shf_choo(
        np.array([300.0, np.nan, 0.0, 300.0, 300.0, 300.0]),
        np.array([0.22, 0.22, 0.22, np.nan, 0.22, 1.2]),
        np.array([0.20, 0.20, 0.20, 0.20, 0.30, 0.20]),
        np.array([FWL_FT - 100.0] * 5 + [FWL_FT - 100.0]),
        FWL_FT,
        **GAS,
    )
    assert np.isfinite(sw[0])
    assert np.all(np.isnan(sw[1:]))
    depth_nan = sw_shf_choo(300.0, 0.22, 0.20, np.nan, FWL_FT, **GAS)
    assert math.isnan(depth_nan)


@pytest.mark.parametrize(
    "override",
    [
        {"ift": 0.0},
        {"theta": 90.0},
        {"theta": -5.0},
        {"ghc": 1.0},
        {"gw": float("inf")},
        {"ghc": float("-inf")},
        {"b0": 0.0},
    ],
)
def test_invalid_parameters_raise(override):
    params = {**GAS, "b0": 0.4, **override}
    with pytest.raises(PhysicalBoundsError):
        sw_shf_choo(300.0, 0.22, 0.20, FWL_FT - 100.0, FWL_FT, **params)
