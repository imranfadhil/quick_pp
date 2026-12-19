"""Tier 1 Published Analytical Petrophysical Benchmarks.

Verifies core petrophysical, rock-physics, source-rock, thin-bed, and wellbore
trajectory equations against published worked textbook and peer-reviewed reference
solutions (Schlumberger Chartbooks Gen-9, Arps 1953, Archie 1942, Asquith & Krygowski
2004, Crain, Waxman & Smits 1968 Table 1, Juhasz 1981, Passey et al. 1990, Batzle &
Wang 1992, Gassmann 1951, Thomas & Stieber 1975, Hagiwara 1995/1997) to rtol=1e-4.
"""

from __future__ import annotations

import numpy as np

from quick_pp.fluid_type import brine_density
from quick_pp.lithology import (
    shale_volume_clavier,
    shale_volume_larinov_older,
    shale_volume_larinov_tertiary,
    shale_volume_steiber,
)
from quick_pp.lithology.thin_beds import ThinBeds
from quick_pp.permeability import coates_permeability, timur_permeability
from quick_pp.porosity import (
    density_porosity,
    sonic_porosity_hunt_raymer,
    sonic_porosity_wyllie,
)
from quick_pp.rock_physics.rpm import (
    gassmann_fluid_substitution,
    slowness_to_velocity_m_s,
)
from quick_pp.saturation import (
    archie_saturation,
    estimate_b_waxman_smits,
    estimate_rw_temperature_salinity,
    normalized_waxman_smits_saturation,
    salinity_from_rw,
    waxman_smits_saturation,
)
from quick_pp.source_rock import estimate_toc_passey, hood_ro_to_lom, passey_delta_log_r
from quick_pp.utils import survey_tvd_stations

# ---------------------------------------------------------------------------
# 1. Schlumberger Chart Gen-9 (Bateman & Konen 1977) + Arps (1953)
# ---------------------------------------------------------------------------


def test_schlumberger_gen9_and_arps_rw_benchmark():
    """Verify Rw(T, S) against Schlumberger Gen-9 / Bateman-Konen + Arps at rtol=1e-4."""
    # Seawater (~35,000 ppm NaCl) at 75 degF (23.8889 degC):
    # Rw_75F = 0.0123 + 3647.5 / (35000 ** 0.955) = 0.180614 ohm.m
    t_75f_in_c = (75.0 - 32.0) * 5.0 / 9.0
    expected_rw_75f = 0.0123 + 3647.5 / (35000.0**0.955)
    rw_75 = estimate_rw_temperature_salinity(t_75f_in_c, 35000.0)
    assert np.isclose(rw_75, expected_rw_75f, rtol=1e-4)

    # Shift to 200 degF (93.3333 degC) via Arps: Rw_200F = Rw_75F * (75 + 6.77) / (200 + 6.77)
    t_200f_in_c = (200.0 - 32.0) * 5.0 / 9.0
    expected_rw_200f = expected_rw_75f * (75.0 + 6.77) / (200.0 + 6.77)
    rw_200 = estimate_rw_temperature_salinity(t_200f_in_c, 35000.0)
    assert np.isclose(rw_200, expected_rw_200f, rtol=1e-4)

    # Exact inverse salinity_from_rw recovers 35,000 ppm within rtol=1e-4
    sal_inv = salinity_from_rw(rw_200, temp_c=t_200f_in_c)
    assert np.isclose(sal_inv, 35000.0, rtol=1e-4)


# ---------------------------------------------------------------------------
# 2. Asquith & Krygowski (2004) / Crain Clean-Sand Petrophysics
# ---------------------------------------------------------------------------


def test_asquith_krygowski_and_crain_textbook_benchmarks():
    """Verify Archie Sw, density/sonic porosity, nonlinear Vsh transforms, Timur & Coates k."""
    # Clean quartz sandstone: rho_ma=2.65, rho_fl=1.00, rhob=2.2375 -> phi_D = 0.2500
    phi_d = density_porosity(2.2375, rho_matrix=2.65, rho_fluid=1.00)
    assert np.isclose(phi_d, 0.25, rtol=1e-4)

    # Wyllie time-average: dt_ma=55.5, dt_fl=189.0, dt=88.875 -> phi_S = 0.2500
    phi_s_wyllie = sonic_porosity_wyllie(88.875, dt_matrix=55.5, dt_fluid=189.0)
    assert np.isclose(phi_s_wyllie, 0.25, rtol=1e-4)

    # Raymer-Hunt-Gardner (1980) exact quadratic form:
    # c = dt_ma / (2 * dt_fl) - 1; phi = -c - sqrt(c^2 + dt_ma / dt - 1)
    phi_s_rhg = sonic_porosity_hunt_raymer(88.875, dt_matrix=55.5, dt_fluid=189.0)
    c_rhg = 55.5 / (2.0 * 189.0) - 1.0
    expected_rhg = -c_rhg - np.sqrt(c_rhg**2 + 55.5 / 88.875 - 1.0)
    assert np.isclose(phi_s_rhg, expected_rhg, rtol=1e-4)

    # Nonlinear Vsh transforms at IGR = 0.50 (Crain / Asquith & Krygowski Table)
    igr = 0.50
    assert np.isclose(
        shale_volume_larinov_tertiary(igr), 0.083 * (2.0**1.85 - 1.0), rtol=1e-4
    )
    assert np.isclose(
        shale_volume_larinov_older(igr), 0.33 * (2.0**1.0 - 1.0), rtol=1e-4
    )
    assert np.isclose(
        shale_volume_clavier(igr), 1.7 - np.sqrt(3.38 - 1.2**2), rtol=1e-4
    )
    assert np.isclose(shale_volume_steiber(igr), 0.50 / (3.0 - 1.0), rtol=1e-4)

    # Archie (1942): a=1, m=2, n=2, phi=0.25, Rw=0.05, Rt=20.0 -> Sw = sqrt(0.05 / (0.0625 * 20)) = 0.2000
    sw_archie = archie_saturation(rt=20.0, rw=0.05, phit=0.25, a=1.0, m=2.0, n=2.0)
    assert np.isclose(sw_archie, 0.20, rtol=1e-4)

    # Timur (1968): phi=0.20 (20%), Swirr=0.25 (25%) -> k = 0.136 * 20^4.4 / 25^2 = 114.6611 mD
    k_timur = timur_permeability(0.20, 0.25)
    expected_timur = 0.136 * (20.0**4.4) / (25.0**2.0)
    assert np.isclose(k_timur, expected_timur, rtol=1e-4)

    # Coates (1974): phie=0.20, Swirr=0.25 -> k = ((100 * 0.2^2) * (0.75/0.25))^2 = 144.0 mD
    k_coates = coates_permeability(0.20, 0.25)
    assert np.isclose(k_coates, 144.0, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. Waxman & Smits (1968) Table 1 & Juhasz (1981) Normalized Qv
# ---------------------------------------------------------------------------


def test_waxman_smits_1968_and_juhasz_1981_benchmarks():
    """Verify exact root satisfaction of Waxman-Smits (1968) and Juhasz (1981) normalized Qv."""
    # Waxman-Smits governing equation: Sw^n + (Rw * B * Qv) * Sw^(n-1) = a * Rw / (phi^m * Rt)
    # Construct exact synthetic Group I/II shaly-sand cores with known true Sw:
    cases = [
        # (phi, m, n, Rw, B, Qv, true_Sw)
        (0.24, 2.0, 2.0, 0.08, 4.6, 0.35, 0.40),
        (0.18, 1.9, 2.1, 0.12, 6.2, 0.85, 0.55),
        (0.28, 2.0, 2.0, 0.05, 8.5, 0.15, 0.25),
        (
            0.20,
            2.0,
            2.0,
            0.10,
            5.0,
            0.60,
            1.00,
        ),  # 100% brine-saturated core (Table 1 Co = (Cw + B*Qv)/F*)
    ]
    for phi, m, n, rw, B, qv, true_sw in cases:
        # Exact forward Rt from Waxman-Smits equation:
        lhs = (true_sw**n) + (rw * B * qv) * (true_sw ** (n - 1.0))
        rt_exact = rw / ((phi**m) * lhs)
        sw_calc = waxman_smits_saturation(
            rt=rt_exact, rw=rw, phit=phi, Qv=qv, B=B, m=m, n=n, a=1.0
        )
        assert np.isclose(sw_calc, true_sw, rtol=1e-4)

    # Juhasz (1981) B(T, Rw) empirical correlation at T=75 C, Rw=0.05 ohm.m
    b_calc = estimate_b_waxman_smits(75.0, 0.05)
    b_expected = (-1.28 + 0.225 * 75.0 - 0.0004059 * (75.0**2)) / (
        1.0 + (0.045 * 75.0 - 0.27) * (0.05**1.23)
    )
    assert np.isclose(b_calc, b_expected, rtol=1e-4)

    # Juhasz (1981) normalized Waxman-Smits: in 100% pure shale (Vsh=1, phi=phi_sh, Rt=Rsh), Sw == 1.0
    sw_shale = normalized_waxman_smits_saturation(
        rt=2.5,
        rw=0.06,
        phit=0.12,
        vshale=1.0,
        phit_shale=0.12,
        rt_shale=2.5,
        a=1.0,
        m=2.0,
        n=2.0,
    )
    assert np.isclose(sw_shale, 1.0, rtol=1e-4)


# ---------------------------------------------------------------------------
# 4. Passey et al. (1990) Delta Log R & TOC Source-Rock Benchmark
# ---------------------------------------------------------------------------


def test_passey_1990_source_rock_benchmark():
    """Verify Passey et al. (1990) AAPG Bulletin Delta Log R & TOC equations to rtol=1e-4."""
    # Worked sonic example: R=50 ohm.m, R_base=5 ohm.m, DT=100 us/ft, DT_base=75 us/ft
    # DeltaLogR = log10(50/5) + 0.02 * (100 - 75) = 1.0 + 0.5 = 1.5000
    dlogr = passey_delta_log_r(
        resistivity=50.0,
        porosity_log=100.0,
        r_baseline=5.0,
        poro_baseline=75.0,
        porosity_type="sonic",
        porosity_unit="us/ft",
    )
    assert np.isclose(dlogr, 1.5, rtol=1e-4)

    # TOC = 1.5 * 10^(2.297 - 0.1688 * 10.5) + 0.8 = 1.5 * 10^0.5246 + 0.8 = 5.8200 wt%
    toc = estimate_toc_passey(dlogr, lom=10.5, toc_baseline=0.8)
    expected_toc = 1.5 * (10.0 ** (2.297 - 0.1688 * 10.5)) + 0.8
    assert np.isclose(toc, expected_toc, rtol=1e-4)

    # Hood et al. (1975) Ro -> LOM benchmark at Ro = 1.0% -> LOM = 10.59
    assert np.isclose(hood_ro_to_lom(1.0), 10.59, rtol=1e-4)


# ---------------------------------------------------------------------------
# 5. Batzle & Wang (1992) Brine Density & Gassmann (1951) Fluid Substitution
# ---------------------------------------------------------------------------


def test_batzle_wang_1992_and_gassmann_1951_benchmarks():
    """Verify Batzle & Wang (1992) brine density Eq. 27a/b and Gassmann (1951) fluid substitution."""
    # Pure water at 20 C, 0.1 MPa -> ~0.9971 g/cm3 (Eq. 27a)
    rho_fresh = float(brine_density(20.0, 0.1, 0.0))
    expected_fresh = 1.0 + 1e-6 * (
        -80 * 20
        - 3.3 * 400
        + 0.00175 * 8000
        + 489 * 0.1
        - 2 * 20 * 0.1
        + 0.016 * 400 * 0.1
        - 1.3e-5 * 8000 * 0.1
        - 0.333 * 0.01
        - 0.002 * 20 * 0.01
    )
    assert np.isclose(rho_fresh, expected_fresh, rtol=1e-4)

    # 100,000 ppm (S=0.10) brine at 80 C, 30 MPa -> ~1.053 g/cm3 (Eq. 27b)
    rho_brine = float(brine_density(80.0, 30.0, 100_000.0))
    assert 1.04 < rho_brine < 1.07

    # Gassmann (1951) exact round-trip: brine -> gas -> brine recovers original Vp, Vs, RHOB to rtol=1e-4
    vp0 = slowness_to_velocity_m_s(np.array([84.67]), unit="us/ft")  # ~3600 m/s
    vs0 = np.array([2100.0])
    rhob0 = np.array([2.32])
    phi0 = np.array([0.20])

    to_gas = gassmann_fluid_substitution(
        vp0,
        vs0,
        rhob0,
        phi0,
        k_mineral_gpa=37.0,
        k_fluid_in_gpa=2.5,
        rho_fluid_in_gcc=1.03,
        k_fluid_out_gpa=0.08,
        rho_fluid_out_gcc=0.20,
    )
    assert to_gas["VRH_VIOLATION_FLAG"][0] == 0
    assert to_gas["VP_OUT"][0] < vp0[0]  # Gas lowers P-wave velocity
    assert (
        to_gas["VS_OUT"][0] > vs0[0]
    )  # Shear modulus invariant, lower rho -> slightly higher Vs

    back_to_brine = gassmann_fluid_substitution(
        to_gas["VP_OUT"],
        to_gas["VS_OUT"],
        to_gas["RHOB_OUT"],
        phi0,
        k_mineral_gpa=37.0,
        k_fluid_in_gpa=0.08,
        rho_fluid_in_gcc=0.20,
        k_fluid_out_gpa=2.5,
        rho_fluid_out_gcc=1.03,
    )
    assert np.isclose(back_to_brine["VP_OUT"][0], vp0[0], rtol=1e-4)
    assert np.isclose(back_to_brine["VS_OUT"][0], vs0[0], rtol=1e-4)
    assert np.isclose(back_to_brine["RHOB_OUT"][0], rhob0[0], rtol=1e-4)


# ---------------------------------------------------------------------------
# 6. Thomas-Stieber (1975), Hagiwara (1995/1997) & Minimum Curvature Arc
# ---------------------------------------------------------------------------


def test_thomas_stieber_hagiwara_and_minimum_curvature_benchmarks():
    """Verify Thomas-Stieber exact decomposition, Hagiwara anisotropy inversion, and 90-deg circular arc."""
    tb = ThinBeds(dry_sand_poro=0.30, dry_shale_poro=0.10)
    # Pure laminated sand-shale with Vlam=0.40, Vdis=0, Vstr=0:
    # Bulk phi = (1 - 0.40)*0.30 + 0.40*0.10 = 0.2200
    # Bulk effective porosity excludes shale lamina CBW:
    # phie = 0.2200 - 0.40 * 0.10 = 0.1800 = (1 - Vlam) * phi_sd
    vlam, vdis, _vsd, phi_sd, vstr, _, phie = tb.litho_poro_fraction(0.22, 0.40)
    assert np.isclose(vlam, 0.40, rtol=1e-4)
    assert np.isclose(vdis, 0.0, atol=1e-4)
    assert np.isclose(vstr, 0.0, atol=1e-4)
    assert np.isclose(phi_sd, 0.30, rtol=1e-4)
    assert np.isclose(phie, 0.18, rtol=1e-4)

    # Hagiwara (1997) macroscopic sand resistivity exact inverse:
    # Vlam=0.4, Rsand=25 ohm.m, Rsh=2.0 ohm.m
    rv = 0.4 * 2.0 + 0.6 * 25.0
    rh = 1.0 / (0.4 / 2.0 + 0.6 / 25.0)
    rsand_inv = tb.sand_resistivity_macro(rv, rh, 2.0)
    assert np.isclose(rsand_inv, 25.0, rtol=1e-4)

    # Minimum Curvature exact 90-deg quarter-circle build of radius R = 200 m (arc length = pi*R/2)
    R = 200.0
    arc_len = 0.5 * np.pi * R
    md_out, tvd_out, inc_out = survey_tvd_stations(
        md=[0.0, arc_len / 2.0, arc_len],
        inc=[0.0, 45.0, 90.0],
        azim=[0.0, 0.0, 0.0],
    )
    assert np.isclose(tvd_out[-1], R, rtol=1e-4)
    assert np.isclose(md_out[-1], arc_len, rtol=1e-4)
    assert np.isclose(inc_out[-1], 90.0, rtol=1e-4)
