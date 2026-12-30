"""Tier 3 Property-Based Physical Invariant Fuzzing (Hypothesis).

Tests fundamental petrophysical, rock-physics, upscaling, unit-conversion, and
simulator-table invariants under arbitrary bounded float perturbations.

Profile selection via ``QPP_HYPOTHESIS_PROFILE``:
  - ``dev`` (default locally): 100 examples per property
  - ``ci`` (enabled in ``.github/workflows/ci.yml``): 1,000 examples per property
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from quick_pp.core.units import convert_unit
from quick_pp.deliverables.validators import validate_simulator_deck_ascii
from quick_pp.lithology.thin_beds import ThinBeds
from quick_pp.porosity import (
    effective_porosity,
    normalize_volumetric,
    unnormalize_volumetric,
)
from quick_pp.rock_physics.rpm import gassmann_fluid_substitution
from quick_pp.saturation import archie_saturation, waxman_smits_saturation
from quick_pp.scal import generate_swof_table
from quick_pp.upscaling import (
    arith_upscale,
    geom_upscale,
    harm_upscale,
    upscale_logs,
)

pytestmark = pytest.mark.slow

settings.register_profile(
    "dev",
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile(
    "ci",
    max_examples=1000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile(os.environ.get("QPP_HYPOTHESIS_PROFILE", "dev"))


# ---------------------------------------------------------------------------
# 1. Volumetric Closure: sum(V_minerals) + PHIT == 1.0, 0 <= PHIE <= PHIT <= 1
# ---------------------------------------------------------------------------


@given(
    vsand=st.floats(
        min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
    vsilt=st.floats(
        min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
    vclay=st.floats(
        min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
    phit=st.floats(
        min_value=0.0, max_value=0.45, allow_nan=False, allow_infinity=False
    ),
    phi_sh=st.floats(
        min_value=0.01, max_value=0.25, allow_nan=False, allow_infinity=False
    ),
)
def test_volumetric_closure_and_effective_porosity_bounds(
    vsand, vsilt, vclay, phit, phi_sh
):
    total_raw = vsand + vsilt + vclay
    assume(total_raw > 1e-6)
    # Matrix-relative mineral fractions summing to 1.0 on the solid simplex
    m_sand, m_silt, m_clay = vsand / total_raw, vsilt / total_raw, vclay / total_raw
    norm = normalize_volumetric(phit, vsand=m_sand, vsilt=m_silt, vclay=m_clay)
    total_solid = float(norm["vsand"] + norm["vsilt"] + norm["vclay"])
    assert np.isclose(total_solid + phit, 1.0, atol=1e-6)
    for k in ("vsand", "vsilt", "vclay"):
        assert -1e-9 <= float(norm[k]) <= 1.0 + 1e-9

    # Exact inverse unnormalize_volumetric round-trip
    unnorm = unnormalize_volumetric(phit, **norm)
    assert np.isclose(float(unnorm["vsand"]), m_sand, atol=1e-6)
    assert np.isclose(float(unnorm["vclay"]), m_clay, atol=1e-6)

    raw_phie = float(
        effective_porosity(phit, phi_shale=phi_sh, vshale=float(norm["vclay"]))
    )
    expected_phie = phit - float(norm["vclay"]) * phi_sh
    assert np.isclose(raw_phie, expected_phie, atol=1e-9)
    assert raw_phie <= phit + 1e-9
    if phit >= float(norm["vclay"]) * phi_sh:
        assert 0.0 <= raw_phie <= phit + 1e-9


# ---------------------------------------------------------------------------
# 2. Archie & Waxman-Smits Bounds, Monotonicity & Clay Conductivity Inequality
# ---------------------------------------------------------------------------


@given(
    rt=st.floats(min_value=0.2, max_value=500.0, allow_nan=False, allow_infinity=False),
    rw=st.floats(min_value=0.01, max_value=0.50, allow_nan=False, allow_infinity=False),
    phit=st.floats(
        min_value=0.05, max_value=0.40, allow_nan=False, allow_infinity=False
    ),
    qv=st.floats(min_value=0.01, max_value=2.0, allow_nan=False, allow_infinity=False),
    B=st.floats(min_value=1.0, max_value=15.0, allow_nan=False, allow_infinity=False),
    m=st.floats(min_value=1.5, max_value=2.5, allow_nan=False, allow_infinity=False),
    n=st.floats(min_value=1.5, max_value=2.5, allow_nan=False, allow_infinity=False),
)
def test_saturation_bounds_monotonicity_and_waxman_smits_inequality(
    rt, rw, phit, qv, B, m, n
):
    sw_a = float(archie_saturation(rt=rt, rw=rw, phit=phit, a=1.0, m=m, n=n))
    sw_ws = float(
        waxman_smits_saturation(rt=rt, rw=rw, phit=phit, Qv=qv, B=B, m=m, n=n, a=1.0)
    )

    # Non-negative finite saturations; strictly in [0, 1] whenever Rt >= Ro = Rw / phi^m
    assert np.isfinite(sw_a) and sw_a >= 0.0
    assert np.isfinite(sw_ws) and sw_ws >= 0.0
    ro = rw / (phit**m)
    if rt >= ro:
        assert sw_a <= 1.0 + 1e-6
        assert sw_ws <= 1.0 + 1e-6

    # Fundamental shaly-sand inequality: positive clay conductivity Qv > 0 lowers computed Sw vs Archie
    assert sw_ws <= sw_a + 1e-6

    # Monotonicity: higher Rt -> lower or equal Sw; higher Rw -> higher or equal Sw
    sw_higher_rt = float(
        archie_saturation(rt=rt * 1.5, rw=rw, phit=phit, a=1.0, m=m, n=n)
    )
    sw_higher_rw = float(
        archie_saturation(rt=rt, rw=rw * 1.5, phit=phit, a=1.0, m=m, n=n)
    )
    assert sw_higher_rt <= sw_a + 1e-9
    assert sw_higher_rw >= sw_a - 1e-9


# ---------------------------------------------------------------------------
# 3. Thomas-Stieber Partition Identity & Simplex Closure
# ---------------------------------------------------------------------------


@given(
    phi_sd=st.floats(
        min_value=0.18, max_value=0.40, allow_nan=False, allow_infinity=False
    ),
    phi_sh=st.floats(
        min_value=0.02, max_value=0.15, allow_nan=False, allow_infinity=False
    ),
    phit=st.floats(
        min_value=0.0, max_value=0.45, allow_nan=False, allow_infinity=False
    ),
    vsh=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_thomas_stieber_simplex_partition_invariants(phi_sd, phi_sh, phit, vsh):
    assume(phi_sd > phi_sh + 0.05)
    tb = ThinBeds(dry_sand_poro=phi_sd, dry_shale_poro=phi_sh)
    vlam, vdis, vsd, phi_sand, vstr, _, phie = tb.litho_poro_fraction(phit, vsh)

    # All components remain finite and in [0, 1] even for OOB points (which are projected)
    for val in (vlam, vdis, vsd, phi_sand, vstr, phie):
        assert np.isfinite(val)
        assert -1e-6 <= val <= 1.0 + 1e-6
    assert vlam + vdis + vstr <= 1.0 + 1e-6


# ---------------------------------------------------------------------------
# 4. Gassmann Fluid Substitution Voigt-Reuss-Hill Physical Bounds
# ---------------------------------------------------------------------------


@given(
    vp=st.floats(
        min_value=1800.0, max_value=6800.0, allow_nan=False, allow_infinity=False
    ),
    vp_vs_ratio=st.floats(
        min_value=1.45, max_value=2.8, allow_nan=False, allow_infinity=False
    ),
    rhob=st.floats(
        min_value=1.9, max_value=2.65, allow_nan=False, allow_infinity=False
    ),
    phi=st.floats(
        min_value=0.05, max_value=0.38, allow_nan=False, allow_infinity=False
    ),
)
def test_gassmann_vrh_bounds_and_no_unphysical_moduli(vp, vp_vs_ratio, rhob, phi):
    vs = vp / vp_vs_ratio
    out = gassmann_fluid_substitution(
        vp=np.array([vp]),
        vs=np.array([vs]),
        rhob=np.array([rhob]),
        phi=np.array([phi]),
        k_mineral_gpa=37.0,
        k_fluid_in_gpa=2.5,
        rho_fluid_in_gcc=1.03,
        k_fluid_out_gpa=0.10,
        rho_fluid_out_gcc=0.22,
    )
    if out["VRH_VIOLATION_FLAG"][0] == 0:
        assert np.isfinite(out["K_DRY"][0]) and 0.0 <= out["K_DRY"][0] <= 37.0 + 1e-6
        assert np.isfinite(out["K_SAT_OUT"][0]) and out["K_SAT_OUT"][0] > 0.0
        assert np.isfinite(out["VP_OUT"][0]) and out["VP_OUT"][0] > 0.0
        assert 0.0 <= out["POISSON_OUT"][0] < 0.5
    else:
        assert np.isnan(out["K_SAT_OUT"][0])
        assert np.isnan(out["VP_OUT"][0])


# ---------------------------------------------------------------------------
# 5. Upscaling HCPV Conservation & Cardwell-Parsons Permeability Ordering
# ---------------------------------------------------------------------------


@given(
    phis=st.lists(
        st.floats(
            min_value=0.05, max_value=0.35, allow_nan=False, allow_infinity=False
        ),
        min_size=12,
        max_size=24,
    ),
    sws=st.lists(
        st.floats(min_value=0.10, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=12,
        max_size=24,
    ),
    perms=st.lists(
        st.floats(
            min_value=0.1, max_value=2000.0, allow_nan=False, allow_infinity=False
        ),
        min_size=12,
        max_size=24,
    ),
)
def test_upscaling_hcpv_conservation_and_cardwell_parsons_ordering(phis, sws, perms):
    n = min(len(phis), len(sws), len(perms))
    phi_a = np.asarray(phis[:n], dtype=float)
    sw_a = np.asarray(sws[:n], dtype=float)
    k_a = np.asarray(perms[:n], dtype=float)

    # Cardwell-Parsons inequality: k_harm <= k_geom <= k_arith
    k_h = harm_upscale(k_a)
    k_g = geom_upscale(k_a)
    k_ar = arith_upscale(k_a)
    assert k_h <= k_g + 1e-7
    assert k_g <= k_ar + 1e-7

    # Exact HCPV conservation across cellular blocking
    df = pd.DataFrame(
        {
            "DEPTH": np.arange(n, dtype=float) * 0.5,
            "PHIT": phi_a,
            "SWT": sw_a,
            "PERM": k_a,
            "VSHALE": np.full(n, 0.10),
        }
    )
    up = upscale_logs(df, cell_size=2.0, net_only=False)
    assert up.attrs["hcpv_conservation"]["conserved"] is True
    assert up.attrs["hcpv_conservation"]["rel_error"] < 1e-6


# ---------------------------------------------------------------------------
# 6. Eclipse SWOF ASCII Monotonicity & GATE-11 Compiler Invariant
# ---------------------------------------------------------------------------


@given(
    swirr=st.floats(
        min_value=0.05, max_value=0.35, allow_nan=False, allow_infinity=False
    ),
    sor=st.floats(
        min_value=0.05, max_value=0.35, allow_nan=False, allow_infinity=False
    ),
    krw_max=st.floats(
        min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
    kro_max=st.floats(
        min_value=0.10, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
    nw=st.floats(min_value=1.0, max_value=6.0, allow_nan=False, allow_infinity=False),
    no=st.floats(min_value=1.0, max_value=6.0, allow_nan=False, allow_infinity=False),
)
def test_swof_ascii_compiler_gate_invariant(swirr, sor, krw_max, kro_max, nw, no):
    assume(swirr + sor <= 0.85)
    swof = generate_swof_table(
        n_points=15,
        model="corey",
        swirr=swirr,
        sor=sor,
        krw_max=krw_max,
        kro_max=kro_max,
        nw=nw,
        no=no,
    )
    gate = validate_simulator_deck_ascii(swof["swof_keyword"])
    assert gate.status == "PASS", f"SWOF compiler gate failed: {gate.metrics['errors']}"


# ---------------------------------------------------------------------------
# 7. Canonical Unit Conversion Round-Trip Identity
# ---------------------------------------------------------------------------


@given(
    val=st.floats(
        min_value=1.0, max_value=5000.0, allow_nan=False, allow_infinity=False
    ),
    pair=st.sampled_from(
        [
            ("ft", "m", "length"),
            ("us/m", "us/ft", "slowness"),
            ("kg/m3", "g/cm3", "density"),
            ("%", "v/v", "porosity"),
            ("bar", "psi", "pressure"),
            ("degF", "degC", "temperature"),
        ]
    ),
)
def test_canonical_unit_conversion_roundtrip_identity(val, pair):
    u1, u2, dim = pair
    forward = float(convert_unit(val, u1, u2, dimension=dim))
    back = float(convert_unit(forward, u2, u1, dimension=dim))
    assert np.isclose(back, val, rtol=1e-9, atol=1e-9)
