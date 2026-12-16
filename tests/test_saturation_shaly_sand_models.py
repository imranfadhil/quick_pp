"""Shaly-sand saturation models and Qv estimators.

Covers Hill-Shirley-Klein and Ward Qv, the Waxman-Smits B/Qv defaults, the Simandoux
variants (Simandoux 1963, Bardon & Pied 1969, modified), and the shared rule that every
resistivity solver returns NaN for invalid inputs. Reference values are hand-calculated
from the equations cited in each function's docstring.
"""

import warnings

import numpy as np
import pytest

from quick_pp.saturation import (
    archie_saturation,
    dual_water_saturation,
    estimate_b_waxman_smits,
    estimate_qv_hill,
    estimate_qv_ward,
    indonesian_saturation,
    nacl_ppm_to_normality,
    normalized_waxman_smits_saturation,
    simandoux_saturation,
    waxman_smits_saturation,
)

# ---------------------------------------------------------------- Qv estimators


def test_nacl_ppm_to_normality():
    # 58,443 ppm NaCl with rho_w = 1.0 g/cc -> 1.0 eq/L
    assert nacl_ppm_to_normality(58443.0, brine_density_gcc=1.0) == pytest.approx(1.0)


def test_hill_qv_uses_normality():
    swb = 0.25  # vclb / phit = 0.05 / 0.20
    c0 = nacl_ppm_to_normality(10000.0)
    expected = swb / (0.084 * c0**-0.5 + 0.22)
    qv = estimate_qv_hill(0.05, 0.20, 10000.0)
    assert qv == pytest.approx(expected)
    # ~0.59 meq/cc at 10,000 ppm (passing ppm directly would give ~1.13)
    assert 0.55 < qv < 0.63
    assert np.isnan(estimate_qv_hill(0.05, 0.0, 10000.0))


def test_ward_qv_includes_a():
    # Water zone built from Waxman-Smits at Sw=1 with a=0.8
    a, m, rw, b, qv, phi = 0.8, 2.0, 0.05, 5.0, 0.3, 0.2
    rt = a / (phi**m * (1 / rw + b * qv))
    assert estimate_qv_ward(rt, phi, b, rw, m, a=a) == pytest.approx(qv)


# ---------------------------------------------------------------- Waxman-Smits


def test_waxman_smits_uses_juhasz_b_when_temp_given():
    b90 = estimate_b_waxman_smits(90.0, 0.05)
    explicit = waxman_smits_saturation(10.0, 0.05, 0.2, Qv=0.2, B=b90)
    via_temp = waxman_smits_saturation(10.0, 0.05, 0.2, Qv=0.2, temp_c=90.0)
    assert via_temp == pytest.approx(explicit)


def test_waxman_smits_warns_on_defaulted_b_and_qv():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        waxman_smits_saturation(10.0, 0.05, 0.2)
    messages = " ".join(str(w.message) for w in rec)
    assert "B not supplied" in messages
    assert "Qv not supplied" in messages


# ---------------------------------------------------------------- invalid inputs


def test_solvers_return_nan_for_invalid_inputs():
    rt = np.array([10.0, np.nan, -1.0])
    assert np.all(np.isnan(archie_saturation(rt, 0.05, 0.2)[1:]))
    assert np.all(np.isnan(waxman_smits_saturation(rt, 0.05, 0.2, Qv=0.2, B=5.0)[1:]))
    assert np.all(
        np.isnan(normalized_waxman_smits_saturation(rt, 0.05, 0.2, 0.2, 0.25, 2.0)[1:])
    )
    assert np.all(np.isnan(dual_water_saturation(rt, 0.05, 0.2, 1, 2, 2, 0.1, 0.1)[1:]))
    assert np.all(np.isnan(indonesian_saturation(rt, 0.05, 0.2, 0.2, 2.0, 1, 2, 2)[1:]))
    assert np.all(np.isnan(simandoux_saturation(rt, 0.05, 0.2, 0.2, 2.0, 1, 2)[1:]))
    assert np.isfinite(archie_saturation(rt, 0.05, 0.2)[0])


# ---------------------------------------------------------------- Simandoux


def test_simandoux_original_closed_form():
    rt, rw, phi, vsh, rsh = 5.0, 0.05, 0.2, 0.3, 2.0
    expected = ((1 / rt - vsh / rsh) * rw / phi**2) ** 0.5
    assert simandoux_saturation(rt, rw, phi, vsh, rsh, 1.0, 2.0) == pytest.approx(
        expected
    )
    # Shale term alone exceeds measured conductivity -> model lower bound 0
    assert simandoux_saturation(20.0, rw, phi, vsh, rsh, 1.0, 2.0) == 0.0
    # Clean sand reduces to Archie for every variant
    for variant in ("original", "bardon_pied", "modified"):
        assert simandoux_saturation(
            5.0, rw, phi, 0.0, rsh, 1.0, 2.0, variant=variant
        ) == pytest.approx(archie_saturation(5.0, rw, phi))


def test_simandoux_modified_and_bad_variant():
    rt, rw, phi, vsh, rsh = 5.0, 0.05, 0.2, 0.3, 2.0
    sw = simandoux_saturation(rt, rw, phi, vsh, rsh, 1.0, 2.0, variant="modified")
    lhs = phi**2 * sw**2 / (rw * (1 - vsh)) + vsh * sw / rsh
    assert lhs == pytest.approx(1 / rt)
    with pytest.raises(ValueError):
        simandoux_saturation(rt, rw, phi, vsh, rsh, 1.0, 2.0, variant="nope")
