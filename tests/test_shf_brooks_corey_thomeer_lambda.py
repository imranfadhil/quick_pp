"""Brooks-Corey, Thomeer and Lambda capillary-pressure saturation-height models.

Each model is checked for its entry-pressure / FWL behaviour, a fit round-trip on
synthetic data, and the height-above-FWL form (Pc = h * dRho * 0.433 psi/ft).
"""

import numpy as np
import pytest

from quick_pp.core_analysis import (
    brooks_corey_pc_func,
    fit_brooks_corey_pc,
    fit_lambda_curve,
    fit_thomeer,
    lambda_func,
    sw_shf_brooks_corey,
    sw_shf_lambda,
    sw_shf_thomeer,
    thomeer_func,
)

PC = np.array([2, 5, 10, 20, 50, 100, 200.0])
PC_100FT = 100 * 0.3 * 0.433  # 100 ft above FWL, dRho = 0.3 g/cc


def test_brooks_corey_pc_roundtrip():
    sw = brooks_corey_pc_func(PC, 0.15, 3.0, 1.2)
    assert sw[0] == 1.0  # below entry pressure
    np.testing.assert_allclose(fit_brooks_corey_pc(sw, PC), (0.15, 3.0, 1.2), rtol=1e-3)
    sw_h = sw_shf_brooks_corey(900.0, 1000.0, 1.0, 0.7, 0.15, 3.0, 1.2)
    assert sw_h == pytest.approx(brooks_corey_pc_func(PC_100FT, 0.15, 3.0, 1.2))
    assert sw_shf_brooks_corey(1000.0, 1000.0, 1.0, 0.7, 0.15, 3.0, 1.2) == 1.0


def test_thomeer_roundtrip():
    bv = thomeer_func(PC, 0.2, 1.5, 0.4)
    assert thomeer_func(1.0, 0.2, 1.5, 0.4) == 0.0  # below entry pressure
    np.testing.assert_allclose(fit_thomeer(bv, PC), (0.2, 1.5, 0.4), rtol=1e-3)
    sw = sw_shf_thomeer(0.25, 900.0, 1000.0, 1.0, 0.7, 0.2, 1.5, 0.4)
    assert sw == pytest.approx(1 - thomeer_func(PC_100FT, 0.2, 1.5, 0.4) / 0.25)


def test_lambda_roundtrip():
    sw = lambda_func(PC, 0.8, 0.6, 0.1)
    np.testing.assert_allclose(fit_lambda_curve(sw, PC), (0.8, 0.6, 0.1), rtol=1e-3)
    assert sw_shf_lambda(1000.0, 1000.0, 1.0, 0.7, 0.8, 0.6, 0.1) == 1.0
