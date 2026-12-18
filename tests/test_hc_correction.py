"""Tests for the NPHI/RHOB light-hydrocarbon crossplot correction."""

import math

import numpy as np
import pytest

from quick_pp.qaqc import (
    den_correction,
    den_correction_params_from_endpoints,
    invaded_zone_hc_correction,
    neu_den_xplot_hc_correction,
    neu_den_xplot_hc_correction_angle,
)
from quick_pp.utils import nd_triangle_coords

SAND = (-0.02, 2.65)
CLAY = (0.33, 2.70)
WATER = (1.0, 1.0)
RHO_GAS, HI_GAS = 0.3, 0.66
GAS_ANGLE = math.degrees(math.atan2(1.0 - RHO_GAS, 1.0 - HI_GAS))


def forward(phi, vcl, shc, sand=SAND, clay=CLAY, rho_hc=RHO_GAS, hi_hc=HI_GAS):
    """Linear bulk-volume mixing forward model (matrix, clay, water, hydrocarbon)."""
    vsd = 1.0 - phi - vcl
    nphi = vsd * sand[0] + vcl * clay[0] + phi * ((1.0 - shc) + shc * hi_hc)
    rhob = vsd * sand[1] + vcl * clay[1] + phi * ((1.0 - shc) + shc * rho_hc)
    return np.asarray(nphi, dtype=float), np.asarray(rhob, dtype=float)


def correct(nphi, rhob, vsh, **kwargs):
    kwargs.setdefault("dry_min1_point", SAND)
    kwargs.setdefault("dry_clay_point", CLAY)
    kwargs.setdefault("water_point", WATER)
    kwargs.setdefault("corr_angle", GAS_ANGLE)
    return neu_den_xplot_hc_correction(nphi, rhob, vsh, **kwargs)


# --------------------------------------------------------------------------- angle
def test_angle_measured_from_horizontal():
    assert neu_den_xplot_hc_correction_angle(1.0, 0.3, 0.66) == pytest.approx(
        64.09, abs=0.01
    )


def test_angle_liquid_defaults_and_hi_above_one():
    # Default HI for liquids is capped at 1.0 -> pure density correction
    assert neu_den_xplot_hc_correction_angle(1.0, 0.8) == pytest.approx(90.0)
    # HI > 1 means NPHI reads high in HC: correction angle exceeds 90 degrees
    assert neu_den_xplot_hc_correction_angle(1.0, 0.8, 1.05) > 90.0


def test_invaded_zone_correction_selects_best_saturation_step():
    nphi, rhob, saturation, angle = invaded_zone_hc_correction(
        nphi=np.array([0.1]),
        rhob=np.array([2.35]),
        vsh_gr=np.array([0.0]),
        rho_hc=np.array([0.1]),
        rho_mf=1.0,
        salinity_ppm=0.0,
        dry_sand_point=SAND,
        dry_clay_point=CLAY,
        hc_flag=np.array([True]),
        lithology_coeff=0.0,
    )

    # Self-consistent phi(S_hi) closes gas crossover cleanly back onto the Vcl=0 sand line
    assert 0.25 <= saturation[0] <= 0.35
    assert nphi[0] > 0.1
    assert rhob[0] > 2.35
    _, vcl_after = nd_triangle_coords(nphi[0], rhob[0], SAND, CLAY, WATER)
    assert abs(float(vcl_after)) < 0.015
    assert np.isfinite(angle[0])


def test_invaded_zone_correction_leaves_unflagged_samples_unchanged():
    nphi0 = np.array([0.1])
    rhob0 = np.array([2.35])
    nphi, rhob, saturation, angle = invaded_zone_hc_correction(
        nphi=nphi0,
        rhob=rhob0,
        vsh_gr=np.array([0.0]),
        rho_hc=np.array([0.1]),
        rho_mf=1.0,
        salinity_ppm=0.0,
        dry_sand_point=SAND,
        dry_clay_point=CLAY,
        hc_flag=np.array([False]),
    )

    np.testing.assert_array_equal(nphi, nphi0)
    np.testing.assert_array_equal(rhob, rhob0)
    assert np.isnan(saturation[0])
    assert np.isnan(angle[0])


@pytest.mark.parametrize("salinity_ppm,rho_mf", [(0.0, 1.0), (100_000.0, 1.06)])
def test_invaded_zone_excavation_water_zone_null_check(salinity_ppm, rho_mf):
    """Water-zone point with lithology_coeff=1.0 must select S_hi=0 and stay unchanged."""
    sal = salinity_ppm / 1_000_000.0
    hw = rho_mf * (1.0 - sal)
    phi = 0.28
    # Clean water-bearing sand on the (SAND, CLAY, (hw, rho_mf)) water line (Vcl = 0)
    nphi_wet = (1.0 - phi) * SAND[0] + phi * hw
    rhob_wet = (1.0 - phi) * SAND[1] + phi * rho_mf

    nphi_c, rhob_c, sat, _ = invaded_zone_hc_correction(
        nphi=np.array([nphi_wet]),
        rhob=np.array([rhob_wet]),
        vsh_gr=np.array([0.0]),
        rho_hc=np.array([0.15]),
        rho_mf=rho_mf,
        salinity_ppm=salinity_ppm,
        dry_sand_point=SAND,
        dry_clay_point=CLAY,
        hc_flag=np.array([True]),
        lithology_coeff=1.0,
    )
    assert sat[0] == pytest.approx(0.0, abs=1e-6)
    assert nphi_c[0] == pytest.approx(nphi_wet, abs=1e-6)
    assert rhob_c[0] == pytest.approx(rhob_wet, abs=1e-6)


def test_invaded_zone_excavation_positive_in_gas_sand():
    """Segesman-Liu excavation term adds a realistic positive NPHI shift in gas sands."""
    nphi_no_ex, rhob_no_ex, sat_no_ex, _ = invaded_zone_hc_correction(
        nphi=np.array([0.10]),
        rhob=np.array([2.25]),
        vsh_gr=np.array([0.0]),
        rho_hc=np.array([0.15]),
        rho_mf=1.0,
        salinity_ppm=0.0,
        dry_sand_point=SAND,
        dry_clay_point=CLAY,
        hc_flag=np.array([True]),
        lithology_coeff=0.0,
    )
    nphi_ex, rhob_ex, sat_ex, _ = invaded_zone_hc_correction(
        nphi=np.array([0.10]),
        rhob=np.array([2.25]),
        vsh_gr=np.array([0.0]),
        rho_hc=np.array([0.15]),
        rho_mf=1.0,
        salinity_ppm=0.0,
        dry_sand_point=SAND,
        dry_clay_point=CLAY,
        hc_flag=np.array([True]),
        lithology_coeff=1.0,
    )
    # Gas crossover restored: both NPHI and RHOB increase
    assert nphi_ex[0] > 0.10
    assert rhob_ex[0] > 2.25
    # With excavation included, less S_hi is required to restore NPHI back to the water line
    assert 0.0 < sat_ex[0] < sat_no_ex[0]
    assert nphi_ex[0] < nphi_no_ex[0] + 0.05


def test_invaded_zone_obm_and_ssc_support():
    # OBM filtrate (rho_mf=0.82, default HI_mf=1.0) in gas sand restores NPHI and RHOB
    nphi_c, rhob_c, sat, _ = invaded_zone_hc_correction(
        nphi=np.array([0.08]),
        rhob=np.array([2.20]),
        vsh_gr=np.array([0.0]),
        rho_hc=np.array([0.15]),
        rho_mf=0.82,
        salinity_ppm=0.0,
        dry_sand_point=SAND,
        dry_clay_point=CLAY,
        hc_flag=np.array([True]),
        lithology_coeff=1.0,
        mud_type="OBM",
    )
    assert sat[0] > 0.0
    assert nphi_c[0] > 0.08
    assert rhob_c[0] > 2.20

    # SSC model targets Silt line intersection instead of Dry Clay when vsh_gr > 0
    silt = (0.09, 2.68)
    n_ss, r_ss, s_ss, _ = invaded_zone_hc_correction(
        nphi=np.array([0.10]),
        rhob=np.array([2.25]),
        vsh_gr=np.array([0.25]),
        rho_hc=np.array([0.15]),
        rho_mf=1.0,
        salinity_ppm=0.0,
        dry_sand_point=SAND,
        dry_clay_point=CLAY,
        hc_flag=np.array([True]),
        lithology_coeff=1.0,
        model="sand_shale",
    )
    n_ssc, r_ssc, s_ssc, _ = invaded_zone_hc_correction(
        nphi=np.array([0.10]),
        rhob=np.array([2.25]),
        vsh_gr=np.array([0.25]),
        rho_hc=np.array([0.15]),
        rho_mf=1.0,
        salinity_ppm=0.0,
        dry_sand_point=SAND,
        dry_clay_point=CLAY,
        hc_flag=np.array([True]),
        lithology_coeff=1.0,
        dry_silt_point=silt,
        model="ssc",
    )
    assert s_ssc[0] != s_ss[0]
    assert n_ssc[0] > 0.10 and r_ssc[0] > 2.25


def test_sxo_hc_correction_water_null_gas_restoration_and_shale_protection():
    from quick_pp.qaqc import sxo_hc_correction

    # Row 0: 100% water (Sxo=1.0) -> unchanged
    # Row 1: Gas sand (Sxo=0.55) -> NPHI & RHOB both increase
    # Row 2: Shale (Vsh=0.75 >= cutoff 0.50) -> protected/unchanged even if Sxo < 1
    nphi = np.array([0.25, 0.12, 0.34])
    rhob = np.array([2.24, 2.15, 2.55])
    sxo = np.array([1.0, 0.55, 0.70])
    vsh = np.array([0.05, 0.05, 0.75])

    nc, rc, flag, shc = sxo_hc_correction(
        nphi=nphi,
        rhob=rhob,
        sxo=sxo,
        rho_ma=2.65,
        rho_mf=1.0,
        hi_mf=1.0,
        rho_hc=0.18,
        hi_hc=0.40,
        lithology_coeff=1.0,
        vsh=vsh,
        shale_cutoff=0.50,
    )
    # Water zone null check
    assert flag[0] == 0.0
    assert nc[0] == pytest.approx(nphi[0], abs=1e-10)
    assert rc[0] == pytest.approx(rhob[0], abs=1e-10)
    # Gas crossover restoration
    assert flag[1] == 1.0
    assert nc[1] > nphi[1]
    assert rc[1] > rhob[1]
    assert shc[1] == pytest.approx(0.45, abs=1e-6)
    # Shale protection
    assert flag[2] == 0.0
    assert nc[2] == pytest.approx(nphi[2], abs=1e-10)
    assert rc[2] == pytest.approx(rhob[2], abs=1e-10)


def test_sxo_hc_correction_oil_apparent_density_and_positive_nphi():
    from quick_pp.qaqc import sxo_hc_correction

    # Oil sand (rho_hc=0.80, hi_hc=0.90) in freshwater WBM (rho_mf=1.0, hi_mf=1.0):
    # Schlumberger apparent oil density is 1.19*0.80 - 0.188 = 0.764 g/cc -> strong
    # positive RHOB restoration AND positive NPHI restoration (angle < 90 deg).
    nphi = np.array([0.22])
    rhob = np.array([2.24])
    nc, rc, flag, shc = sxo_hc_correction(
        nphi=nphi,
        rhob=rhob,
        sxo=np.array([0.45]),
        rho_ma=2.65,
        rho_mf=1.0,
        hi_mf=1.0,
        rho_hc=0.80,
        hi_hc=0.90,
        use_apparent_hc_density=True,
        lithology_coeff=1.0,
    )
    assert flag[0] == 1.0
    assert nc[0] > nphi[0] + 0.01
    assert rc[0] > rhob[0] + 0.025
    angle = math.degrees(math.atan2(rc[0] - rhob[0], nc[0] - nphi[0]))
    assert 0.0 < angle < 90.0


# --------------------------------------------------------------------------- core
@pytest.mark.parametrize("phi,sg", [(0.25, 0.5), (0.30, 0.8), (0.10, 0.6), (0.05, 0.9)])
def test_clean_gas_sand_exact_recovery(phi, sg):
    nphi, rhob = forward(phi, 0.0, sg)
    nphi_wet, rhob_wet = forward(phi, 0.0, 0.0)
    nc, rc, flag = correct(np.array([nphi]), np.array([rhob]), np.array([0.0]))
    assert flag[0] == 1.0
    assert nc[0] == pytest.approx(float(nphi_wet), abs=1e-10)
    assert rc[0] == pytest.approx(float(rhob_wet), abs=1e-10)
    _, vcl = nd_triangle_coords(nc, rc, SAND, CLAY, WATER)
    assert vcl[0] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("rho_clay", [2.75, 2.55])
def test_clay_density_ordering_invariance(rho_clay):
    clay = (0.33, rho_clay)
    nphi, rhob = forward(0.25, 0.0, 0.5)
    nphi_wet, rhob_wet = forward(0.25, 0.0, 0.0)
    nc, rc, flag = correct(
        np.array([nphi]), np.array([rhob]), np.array([0.0]), dry_clay_point=clay
    )
    assert flag[0] == 1.0
    assert nc[0] == pytest.approx(float(nphi_wet), abs=1e-10)
    assert rc[0] == pytest.approx(float(rhob_wet), abs=1e-10)


def test_buffer_only_widens_flagging():
    # Gas point beyond the sand line plus a water-bearing point just inside it
    gas = forward(0.25, 0.0, 0.5)
    wet_inside = forward(0.25, 0.01, 0.0)
    nphi = np.array([gas[0], wet_inside[0]])
    rhob = np.array([gas[1], wet_inside[1]])
    vsh = np.array([0.0, 0.0])

    nc0, rc0, f0 = correct(nphi, rhob, vsh, buffer=0.0)
    nc1, rc1, f1 = correct(nphi, rhob, vsh, buffer=0.03)

    np.testing.assert_allclose(nc0, nc1)
    np.testing.assert_allclose(rc0, rc1)
    assert f0.tolist() == [1.0, 0.0]
    assert f1.tolist() == [1.0, 1.0]
    # Buffer-flagged point already on the shaly side of the target is not moved
    assert nc1[1] == pytest.approx(nphi[1])
    assert rc1[1] == pytest.approx(rhob[1])


def test_shaly_gas_sand_strict_vs_vsh_gr_mode():
    nphi, rhob = forward(0.22, 0.30, 0.6)
    nphi_wet, rhob_wet = forward(0.22, 0.30, 0.0)
    args = (np.array([nphi]), np.array([rhob]), np.array([0.30]))

    nc, rc, flag = correct(*args, flag_mode="strict")
    assert flag[0] == 0.0
    assert nc[0] == pytest.approx(float(nphi))

    nc, rc, flag = correct(*args, flag_mode="vsh_gr", vsh_tol=0.05)
    assert flag[0] == 1.0
    assert nc[0] == pytest.approx(float(nphi_wet), abs=1e-10)
    assert rc[0] == pytest.approx(float(rhob_wet), abs=1e-10)

    # Verify solid mode target explicitly
    nc_s, rc_s, flag_s = correct(
        np.array([nphi]),
        np.array([rhob]),
        np.array([0.30 / 0.78]),
        flag_mode="vsh_gr",
        target_mode="solid",
        vsh_tol=0.05,
    )
    assert flag_s[0] == 1.0
    assert nc_s[0] == pytest.approx(float(nphi_wet), abs=1e-10)
    assert rc_s[0] == pytest.approx(float(rhob_wet), abs=1e-10)


def test_vsh_gr_mode_does_not_touch_water_bearing_points():
    nphi, rhob = forward(0.22, 0.30, 0.0)
    nc, rc, flag = correct(
        np.array([nphi]), np.array([rhob]), np.array([0.30]), flag_mode="vsh_gr"
    )
    assert flag[0] == 0.0
    assert rc[0] == pytest.approx(float(rhob))

    nc_s, rc_s, flag_s = correct(
        np.array([nphi]),
        np.array([rhob]),
        np.array([0.30 / 0.78]),
        flag_mode="vsh_gr",
        target_mode="solid",
    )
    assert flag_s[0] == 0.0
    assert rc_s[0] == pytest.approx(float(rhob))


def test_bulk_target_recovers_shaly_gas_and_solid_target_matches_projection():
    nphi, rhob = forward(0.22, 0.20, 0.6)
    nphi_wet, rhob_wet = forward(0.22, 0.20, 0.0)
    args = (np.array([nphi]), np.array([rhob]), np.array([0.20]))

    nc, rc, _ = correct(*args, target_mode="bulk")
    assert nc[0] == pytest.approx(float(nphi_wet), abs=1e-10)
    assert rc[0] == pytest.approx(float(rhob_wet), abs=1e-10)

    nc, rc, _ = correct(*args, target_mode="solid")
    phi, vcl = nd_triangle_coords(nc, rc, SAND, CLAY, WATER)
    assert (vcl / (1.0 - phi))[0] == pytest.approx(0.20, abs=1e-10)


def test_default_target_is_bulk_and_differs_from_solid():
    nphi, rhob = forward(0.22, 0.20, 0.6)
    args = (np.array([nphi]), np.array([rhob]), np.array([0.20]))

    default = correct(*args)
    solid = correct(*args, target_mode="solid")
    bulk = correct(*args, target_mode="bulk")
    for actual, expected in zip(default, bulk, strict=True):
        np.testing.assert_allclose(actual, expected)
    assert default[2][0] == 1.0
    phi, vcl = nd_triangle_coords(default[0], default[1], SAND, CLAY, WATER)
    assert vcl[0] == pytest.approx(0.20, abs=1e-10)
    assert default[0][0] > solid[0][0]
    assert default[1][0] > solid[1][0]


def test_invaded_zone_default_target_is_bulk():
    kwargs = {
        "nphi": np.array([0.1]),
        "rhob": np.array([2.35]),
        "vsh_gr": np.array([0.2]),
        "rho_hc": np.array([0.1]),
        "rho_mf": 1.0,
        "salinity_ppm": 0.0,
        "dry_sand_point": SAND,
        "dry_clay_point": CLAY,
        "hc_flag": np.array([True]),
        "lithology_coeff": 0.0,
    }
    default = invaded_zone_hc_correction(**kwargs)
    solid = invaded_zone_hc_correction(**kwargs, target_mode="solid")
    bulk = invaded_zone_hc_correction(**kwargs, target_mode="bulk")
    for actual, expected in zip(default, bulk, strict=True):
        np.testing.assert_allclose(actual, expected)
    assert default[2][0] != solid[2][0]


def test_nan_vsh_gr_is_skipped():
    nphi, rhob = forward(0.25, 0.0, 0.5)
    nc, rc, flag = correct(np.array([nphi]), np.array([rhob]), np.array([np.nan]))
    assert flag[0] == 0.0
    assert nc[0] == pytest.approx(float(nphi))
    assert rc[0] == pytest.approx(float(rhob))


def test_corrected_points_never_cross_zero_porosity():
    nphi = np.array([-0.06, -0.04])
    rhob = np.array([2.55, 2.60])
    vsh = np.array([0.6, 0.8])
    nc, rc, flag = correct(nphi, rhob, vsh, flag_mode="vsh_gr")
    phi, _ = nd_triangle_coords(nc, rc, SAND, CLAY, WATER)
    assert np.all(flag == 1.0)
    assert np.all(phi >= -1e-12)


def test_scalar_inputs_and_none_vsh():
    nphi, rhob = forward(0.25, 0.0, 0.5)
    nc, rc, flag = correct(float(nphi), float(rhob), None)
    assert np.ndim(nc) == 0
    assert float(flag) == 1.0


def test_per_sample_correction_angles_are_supported():
    nphi, rhob = forward(0.25, 0.0, 0.5)
    nc, rc, flag = correct(
        np.full(2, nphi),
        np.full(2, rhob),
        np.zeros(2),
        corr_angle=np.array([GAS_ANGLE - 5.0, GAS_ANGLE + 5.0]),
    )

    assert np.all(flag == 1.0)
    assert nc.shape == rc.shape == flag.shape == (2,)
    assert np.isfinite(nc).all()
    assert np.isfinite(rc).all()
    assert nc[0] != pytest.approx(nc[1])


def test_ssc_hc_correction_targets_silt_endpoint():
    from quick_pp.utils import line_intersection

    silt = (0.09, 2.68)
    b_eff = line_intersection((SAND, CLAY), (WATER, silt))
    target_vsh = 0.25

    # Gas sand point
    nphi_raw = np.array([0.10])
    rhob_raw = np.array([2.25])

    nc, rc, flag = neu_den_xplot_hc_correction(
        nphi_raw,
        rhob_raw,
        vsh_gr=np.array([target_vsh]),
        dry_min1_point=SAND,
        dry_clay_point=CLAY,
        water_point=WATER,
        corr_angle=GAS_ANGLE,
        target_mode="solid",
        model="ssc",
        dry_silt_point=silt,
    )
    assert flag[0] == 1.0

    # Verify that the projected solid fraction along Sand-Silt matches target_vsh exactly
    var_pt = line_intersection((SAND, CLAY), (WATER, (float(nc[0]), float(rc[0]))))
    res_len = np.hypot(SAND[0] - b_eff[0], SAND[1] - b_eff[1])
    proj_from_sand = np.hypot(SAND[0] - var_pt[0], SAND[1] - var_pt[1])
    vsh_dn_ssc = proj_from_sand / res_len
    assert vsh_dn_ssc == pytest.approx(target_vsh, abs=1e-7)


def test_invalid_modes_raise():
    with pytest.raises(ValueError):
        correct(np.array([0.1]), np.array([2.2]), None, flag_mode="bogus")
    with pytest.raises(ValueError):
        correct(np.array([0.1]), np.array([2.2]), None, target_mode="bogus")


# --------------------------------------------------------------------------- den_correction
def test_den_correction_params_reproduce_triangle_model():
    rho_ma, phin_sh, phid_sh = den_correction_params_from_endpoints(SAND, CLAY, 1.0)
    for phi, vcl in [(0.25, 0.2), (0.15, 0.3), (0.0, 1.0), (0.3, 0.0)]:
        nphi, rhob = forward(phi, vcl, 0.0)
        rr = den_correction(
            nphi,
            vsh_gr=vcl,
            phin_sh=phin_sh,
            phid_sh=phid_sh,
            rho_ma=rho_ma,
            rho_water=1.0,
        )
        assert float(rr) == pytest.approx(float(rhob), abs=1e-10)


def test_angle_respects_water_hydrogen_index():
    # Hot saline brine (HI_w = 0.94) vs oil (HI_hc = 0.97) gives angle > 90 deg
    ang = neu_den_xplot_hc_correction_angle(
        rho_water=0.98, rho_hc=0.61, HI_hc=0.97, HI_water=0.94
    )
    assert ang == pytest.approx(math.degrees(math.atan2(0.37, -0.03)), abs=1e-6)
    assert ang > 90.0


def test_invaded_zone_accepts_dynamic_hi_hc_and_filtrate_arrays():
    nphi = np.array([0.10, 0.10])
    rhob = np.array([2.25, 2.25])
    vsh = np.array([0.05, 0.05])
    hc_flag = np.array([True, True])
    nc_a, rc_a, sat_a, _ = invaded_zone_hc_correction(
        nphi=nphi,
        rhob=rhob,
        vsh_gr=vsh,
        rho_hc=np.array([0.20, 0.20]),
        rho_mf=np.array([0.96, 1.04]),
        salinity_ppm=35000.0,
        dry_sand_point=SAND,
        dry_clay_point=CLAY,
        hc_flag=hc_flag,
        hi_mf=np.array([0.93, 1.00]),
        hi_hc=np.array([0.35, 0.65]),
    )
    assert np.all(np.isfinite(nc_a)) and np.all(np.isfinite(rc_a))
    assert sat_a[0] != sat_a[1]


def test_den_correction_requires_gr_or_vsh():
    with pytest.raises(ValueError):
        den_correction(0.2)


def test_crossplot_oil_radioactive_sand_guardrails_prevent_blowup():
    """Heather-like 32 API oil in radioactive sand: max_shc cap and shale_cutoff prevent >100% shift."""
    from quick_pp.fluid_type import estimate_fluid_properties

    fl = estimate_fluid_properties(
        tvd=0.0,
        surf_temp=112.4,
        temp_grad=0.0,
        surf_pres=29.8,
        pres_grad=0.0,
        oil_api=32.0,
        gas_gravity=0.80,
        gor=450.0 * 0.1781076,
        salinity_ppm=20_000.0,
    )
    ang = float(
        neu_den_xplot_hc_correction_angle(
            rho_water=float(fl["RHO_W_APP"]),
            rho_hc=float(fl["RHO_O_APP"]),
            HI_hc=float(fl["HI_O"]),
            HI_water=float(fl["HI_W"]),
        )
    )
    # Consistent apparent densities + live-oil HI keep oil correction angle strictly < 90 deg
    assert 70.0 < ang < 90.0

    # Sample 0: radioactive sand (VSH_GR=0.37, raw N-D looks clean); Sample 1: shale (VSH_GR=0.70)
    nphi_in = np.array([0.19, 0.32])
    rhob_in = np.array([2.30, 2.52])
    vsh_in = np.array([0.37, 0.70])
    nc, rc, flag = neu_den_xplot_hc_correction(
        nphi_in,
        rhob_in,
        vsh_gr=vsh_in,
        dry_min1_point=SAND,
        dry_clay_point=CLAY,
        water_point=WATER,
        corr_angle=ang,
        flag_mode="vsh_gr",
        target_mode="bulk",
        shale_cutoff=0.50,
        max_shc=0.85,
        rho_fluid_ref=float(fl["RHO_W_APP"]),
        rho_hc_ref=float(fl["RHO_O_APP"]),
    )
    # Radioactive oil sand shift is capped physically (<= ~0.045 g/cc, NOT +0.200 g/cc)
    assert flag[0] == 1.0
    assert 0.0 < (rc[0] - rhob_in[0]) <= 0.05
    assert nc[0] >= nphi_in[0]
    # Shale sample is completely protected by shale_cutoff=0.50
    assert flag[1] == 0.0
    assert rc[1] == pytest.approx(rhob_in[1])
    assert nc[1] == pytest.approx(nphi_in[1])


def test_obm_identical_fluid_zero_shift_invariant():
    """Replacing OBM base-oil filtrate with identical oil density/HI must yield zero shift."""
    from quick_pp.qaqc import sxo_hc_correction

    nphi_in = np.array([0.20])
    rhob_in = np.array([2.28])
    nc_sxo, rc_sxo, _, _ = sxo_hc_correction(
        nphi_in,
        rhob_in,
        sxo=np.array([0.60]),
        rho_ma=2.65,
        rho_mf=0.82,
        hi_mf=1.0,
        rho_hc=0.82,
        hi_hc=1.0,
        use_apparent_hc_density=True,
        mud_type="OBM",
        hc_fluid_type="oil",
    )
    assert nc_sxo[0] == pytest.approx(nphi_in[0], abs=1e-12)
    assert rc_sxo[0] == pytest.approx(rhob_in[0], abs=1e-12)

    nc_inv, rc_inv, _, _ = invaded_zone_hc_correction(
        nphi_in,
        rhob_in,
        vsh_gr=np.array([0.2]),
        rho_hc=np.array([0.82]),
        rho_mf=0.82,
        salinity_ppm=0.0,
        dry_sand_point=SAND,
        dry_clay_point=CLAY,
        hc_flag=np.array([True]),
        mud_type="OBM",
        hi_mf=1.0,
        hi_hc=1.0,
        hc_fluid_type="oil",
    )
    assert nc_inv[0] == pytest.approx(nphi_in[0], abs=1e-12)
    assert rc_inv[0] == pytest.approx(rhob_in[0], abs=1e-12)


def test_saline_wbm_coeff_b_and_hpht_dense_gas_phase_respect():
    """Verify freshwater-calibrated dNPHI = phi*Shc*(HI_mf - HI_hc) and explicit gas phase."""
    from quick_pp.fluid_type import brine_apparent_density, hydrocarbon_apparent_density
    from quick_pp.qaqc import sxo_hc_correction

    # High-salinity WBM (200,000 ppm): hw = 1.14 * 0.8 = 0.912, hi_hc = 0.40
    # With lithology_coeff=0, dNPHI must equal phi * Shc * (hw - hh), NOT (1 - hh/hw)
    sal_ppm = 200_000.0
    rho_mf = 1.14
    hw = rho_mf * (1.0 - sal_ppm / 1_000_000.0)
    hh = 0.40
    rho_hc = 0.20
    sxo = 0.50
    phi_true = 0.25
    rho_mf_app = float(brine_apparent_density(rho_mf, sal_ppm))
    rho_hc_app = float(hydrocarbon_apparent_density(rho_hc, fluid_type="gas"))
    rhob_meas = (1.0 - phi_true) * 2.65 + phi_true * (
        sxo * rho_mf_app + (1.0 - sxo) * rho_hc_app
    )
    nphi_meas = (1.0 - phi_true) * (-0.02) + phi_true * (sxo * hw + (1.0 - sxo) * hh)

    nc_sxo, rc_sxo, _, _ = sxo_hc_correction(
        np.array([nphi_meas]),
        np.array([rhob_meas]),
        sxo=np.array([sxo]),
        rho_ma=2.65,
        rho_mf=rho_mf,
        hi_mf=hw,
        rho_hc=rho_hc,
        hi_hc=hh,
        lithology_coeff=0.0,
        mud_type="WBM",
        salinity_ppm=sal_ppm,
        hc_fluid_type="gas",
    )
    assert nc_sxo[0] - nphi_meas == pytest.approx(
        phi_true * (1.0 - sxo) * (hw - hh), abs=1e-6
    )
    assert rc_sxo[0] - rhob_meas == pytest.approx(
        phi_true * (1.0 - sxo) * (rho_mf_app - rho_hc_app), abs=1e-6
    )

    # HPHT dense gas (rho_g = 0.32 > 0.25): explicit hc_fluid_type='gas' produces larger apparent density contrast than 'oil'
    _, rc_gas, _, _ = sxo_hc_correction(
        np.array([0.12]),
        np.array([2.25]),
        sxo=np.array([0.50]),
        rho_hc=0.32,
        hi_hc=0.65,
        lithology_coeff=0.0,
        hc_fluid_type="gas",
    )
    _, rc_oil, _, _ = sxo_hc_correction(
        np.array([0.12]),
        np.array([2.25]),
        sxo=np.array([0.50]),
        rho_hc=0.32,
        hi_hc=0.65,
        lithology_coeff=0.0,
        hc_fluid_type="oil",
    )
    assert rc_gas[0] != pytest.approx(rc_oil[0])


def test_excavation_adjusted_angle_is_shallower_in_gas():
    base_ang = float(
        neu_den_xplot_hc_correction_angle(1.0, 0.15, HI_hc=0.33, HI_water=1.0)
    )
    exc_ang = float(
        neu_den_xplot_hc_correction_angle(
            1.0, 0.15, HI_hc=0.33, HI_water=1.0, excavation_phi=0.25, excavation_shc=0.6
        )
    )
    assert exc_ang < base_ang - 3.0


def test_neu_den_xplot_poro_signed_does_not_fold_tight_streaks():
    """Dense/tight points below the A-C zero-porosity rock line must return phi <= 0."""
    from quick_pp.porosity import neu_den_xplot_poro, neu_den_xplot_poro_pt

    silt = (0.14, 2.68)
    # Tight anhydrite/calcite streak plotting well below Sand-Clay rock line (RHOB=2.85, NPHI=-0.02)
    phi_ssc = neu_den_xplot_poro(
        np.array([-0.02, 0.20]),
        np.array([2.85, 2.30]),
        model="ssc",
        dry_min1_point=SAND,
        dry_silt_point=silt,
        dry_clay_point=CLAY,
        fluid_point=WATER,
    )
    assert phi_ssc[0] < 0.0
    assert 0.15 < phi_ssc[1] < 0.30
    assert (
        neu_den_xplot_poro_pt(
            -0.02,
            2.85,
            model="ss",
            dry_min1_point=SAND,
            dry_clay_point=CLAY,
            fluid_point=WATER,
        )
        < 0.0
    )
