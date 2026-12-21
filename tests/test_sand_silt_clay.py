import math

import numpy as np
import pytest

from quick_pp.lithology.sand_silt_clay import SandSiltClay
from quick_pp.utils import length_a_b, line_intersection


def test_missing_dry_silt_nphi_is_calculated_at_configured_rhob():
    model = SandSiltClay(
        dry_silt_point=(None, 2.68),
        dry_clay_point=(0.33, 2.70),
        wet_clay_point=(0.45, 1.80),
    )

    model.estimate_lithology(np.array([0.1, 0.2]), np.array([2.4, 2.5]))

    expected_nphi = model.fluid_point[0] + (
        (2.68 - model.fluid_point[1]) / math.tan(math.radians(model.silt_line_angle))
    )
    assert model.dry_silt_point[1] == 2.68
    assert np.isclose(model.dry_silt_point[0], expected_nphi)


def test_missing_dry_silt_nphi_respects_custom_rhob():
    model = SandSiltClay(
        dry_silt_point=(None, 2.60),
        dry_clay_point=(0.33, 2.70),
        wet_clay_point=(0.45, 1.80),
    )

    model.estimate_lithology(np.array([0.1, 0.2]), np.array([2.4, 2.5]))

    assert model.dry_silt_point[1] == 2.60


def test_complete_dry_silt_point_with_zero_nphi_is_preserved():
    model = SandSiltClay(
        dry_silt_point=(0.0, 2.68),
        dry_clay_point=(0.33, 2.70),
        wet_clay_point=(0.45, 1.80),
    )

    model.estimate_lithology(np.array([0.1, 0.2]), np.array([2.4, 2.5]))

    assert model.dry_silt_point == (0.0, 2.68)


def test_reservoir_length_uses_fluid_silt_intersection_with_rock_line(monkeypatch):
    model = SandSiltClay(
        dry_sand_point=(-0.02, 2.65),
        dry_silt_point=(0.25, 2.68),
        dry_clay_point=(0.33, 2.70),
        fluid_point=(1.0, 1.0),
    )
    captured = {}

    def capture_lithology_chart(proj_len, rock_len, res_ratio):
        captured["rock_len"] = rock_len
        captured["res_ratio"] = res_ratio
        return np.zeros(2), np.zeros(2), np.zeros(2)

    monkeypatch.setattr(model, "lithology_chart", capture_lithology_chart)
    model.lithology_fraction_kuttan_modified(np.array([0.1, 0.2]), np.array([2.4, 2.5]))

    intersection = line_intersection(
        (model.dry_sand_point, model.dry_clay_point),
        (model.fluid_point, model.dry_silt_point),
    )
    expected_res_len = length_a_b(model.dry_sand_point, intersection)
    expected_rock_len = length_a_b(model.dry_sand_point, model.dry_clay_point)
    assert np.isclose(captured["rock_len"], expected_rock_len)
    assert np.isclose(captured["res_ratio"], expected_res_len / expected_rock_len)
    assert not np.isclose(
        captured["res_ratio"],
        length_a_b(model.dry_sand_point, model.dry_silt_point) / expected_rock_len,
    )


def test_ssc_projection_when_clay_rhob_less_than_sand_rhob():
    """Verify Vshale/Vsand do not invert when dry_clay RHOB <= dry_sand RHOB."""
    model = SandSiltClay(
        dry_sand_point=(-0.03, 2.65),
        dry_silt_point=(0.25, 2.60),
        dry_clay_point=(0.45, 2.55),
        fluid_point=(1.0, 1.0),
    )
    # Clean sand at 20% porosity: interpolate between dry sand and fluid
    clean_nphi = -0.03 + 0.20 * (1.0 - (-0.03))
    clean_rhob = 2.65 + 0.20 * (1.0 - 2.65)
    # Shaly point near dry clay at 15% porosity
    shale_nphi = 0.45 + 0.15 * (1.0 - 0.45)
    shale_rhob = 2.55 + 0.15 * (1.0 - 2.55)

    vsand, vsilt, vcld, _ = model.estimate_lithology(
        np.array([clean_nphi, shale_nphi]),
        np.array([clean_rhob, shale_rhob]),
    )
    vsh = vsilt + vcld
    assert np.isclose(vsand[0], 1.0, atol=1e-2)
    assert np.isclose(vsh[0], 0.0, atol=1e-2)
    assert np.isclose(vsand[1], 0.0, atol=1e-2)
    assert np.isclose(vsh[1], 1.0, atol=1e-2)


def test_lithology_chart_ramli_and_kuttan_sieve_benchmark():
    """Verify default silt/clay split (0.75/0.25 at silt point) against Ramli et al. (2008) Slide 6
    and Kuttan et al. (1980) Fig. 6 core sieve benchmarks, including continuity and unit closure.
    """
    model = SandSiltClay()
    rock_len = 1.0
    res_ratio = 0.40  # silt point at p = (1 - r) * L = 0.60
    silt_p = (1.0 - res_ratio) * rock_len

    # Endpoints: dry clay (p=0), non-res midpoint (p=0.30), silt point from both sides,
    # Core C4 reservoir analog (Vsand=0.45 -> p = 0.60 + 0.45 * 0.40 = 0.78), dry sand (p=1.0)
    p_vals = np.array([0.0, 0.5 * silt_p, silt_p - 1e-12, silt_p, 0.78, 1.0])
    vsand, vsilt, vcld = model.lithology_chart(p_vals, rock_len, res_ratio)

    # Unit matrix closure everywhere
    assert np.allclose(vsand + vsilt + vcld, 1.0, atol=1e-12)
    # Dry clay endpoint
    assert np.allclose([vsand[0], vsilt[0], vcld[0]], [0.0, 0.0, 1.0])
    # Non-reservoir midpoint (Ramli et al., 2008, Slide 6 blue line)
    assert np.allclose([vsand[1], vsilt[1], vcld[1]], [0.0, 0.375, 0.625])
    # Silt point continuity from non-reservoir and reservoir limbs: 75% silt / 25% clay
    assert np.allclose([vsand[2], vsilt[2], vcld[2]], [0.0, 0.75, 0.25], atol=1e-9)
    assert np.allclose([vsand[3], vsilt[3], vcld[3]], [0.0, 0.75, 0.25], atol=1e-12)
    # Kuttan et al. (1980) Fig. 6 Core C4 (measured SND/SLT/CLY = 45/41/14)
    assert np.allclose(
        [vsand[4], vsilt[4], vcld[4]], [0.45, 0.4125, 0.1375], atol=1e-12
    )
    # Dry sand endpoint
    assert np.allclose([vsand[5], vsilt[5], vcld[5]], [1.0, 0.0, 0.0])


def test_original_kuttan_1980_binary_limb_limit():
    """Setting silt_at_silt_point=1.0 recovers Kuttan et al. (1980) Eqs. 11-17 matrix fractions
    where sand and clay are mutually exclusive across the two limbs.
    """
    model = SandSiltClay(
        dry_sand_point=(-0.02, 2.65),
        dry_silt_point=(0.12, 2.68),
        dry_clay_point=(0.33, 2.71),
        fluid_point=(1.0, 1.0),
        silt_at_silt_point=1.0,
    )
    rock_len = 1.0
    mr_x = 0.40
    # Matrix ratios measured from quartz (MR = 1 - p/L)
    mr = np.array([0.0, 0.20, 0.40, 0.70, 1.0])
    proj_len = (1.0 - mr) * rock_len
    vsand, vsilt, vcld = model.lithology_chart(proj_len, rock_len, mr_x)

    assert np.allclose(vsand + vsilt + vcld, 1.0)
    # Reservoir limb (MR <= MR_x): clay is zero, Vsi = MR / MR_x, Vsd = 1 - Vsi
    assert np.allclose(vcld[:3], [0.0, 0.0, 0.0])
    assert np.allclose(vsilt[:3], [0.0, 0.5, 1.0])
    assert np.allclose(vsand[:3], [1.0, 0.5, 0.0])
    # Non-reservoir limb (MR > MR_x): sand is zero, Vsi = (1 - MR) / (1 - MR_x)
    assert np.allclose(vsand[3:], [0.0, 0.0])
    assert np.allclose(vsilt[3:], [0.5, 0.0])
    assert np.allclose(vcld[3:], [0.5, 1.0])


def test_nan_and_scalar_inputs_preserve_nulls_and_shapes():
    """Verify NaN/inf inputs propagate as NaN across all three outputs (never coerced to 0)
    and scalar inputs work cleanly.
    """
    model = SandSiltClay(
        dry_sand_point=(-0.02, 2.65),
        dry_silt_point=(0.12, 2.68),
        dry_clay_point=(0.33, 2.71),
        fluid_point=(1.0, 1.0),
        wet_clay_point=(0.45, 2.45),
    )

    nphi = np.array([0.20, np.nan, 0.30, np.inf])
    rhob = np.array([2.30, 2.40, np.nan, 2.40])
    vsand, vsilt, vcld, _ = model.estimate_lithology(nphi, rhob)

    assert np.isfinite(vsand[0]) and np.isfinite(vsilt[0]) and np.isfinite(vcld[0])
    assert np.isclose(vsand[0] + vsilt[0] + vcld[0], 1.0)
    for idx in (1, 2, 3):
        assert np.isnan(vsand[idx]), f"vsand[{idx}] coerced NaN/inf to {vsand[idx]}"
        assert np.isnan(vsilt[idx])
        assert np.isnan(vcld[idx])

    # Scalar NaN in lithology_chart
    s_vsand, s_vsilt, s_vcld = model.lithology_chart(np.nan, 1.0, 0.4)
    assert np.isnan(s_vsand) and np.isnan(s_vsilt) and np.isnan(s_vcld)

    # Scalar finite input end-to-end
    f_vsand, f_vsilt, f_vcld, _ = model.estimate_lithology(0.20, 2.30)
    assert np.isclose(f_vsand + f_vsilt + f_vcld, 1.0)


def test_zero_dry_clay_nphi_is_preserved_and_invalid_geometry_raises():
    """Verify explicit 0.0 endpoint coordinates are not treated as missing and
    out-of-range silt intersections / parameters raise ValueError.
    """
    model = SandSiltClay(
        dry_sand_point=(-0.10, 2.65),
        dry_silt_point=(-0.05, 2.68),
        dry_clay_point=(0.0, 2.71),
        fluid_point=(1.0, 1.0),
        wet_clay_point=(0.45, 2.45),
    )
    model.estimate_lithology(np.array([0.10, 0.20]), np.array([2.40, 2.50]))
    assert model.dry_clay_point == (0.0, 2.71)

    # Silt point outside dry_sand..dry_clay wedge must raise ValueError
    bad_silt_model = SandSiltClay(
        dry_sand_point=(-0.02, 2.65),
        dry_silt_point=(0.50, 2.68),
        dry_clay_point=(0.33, 2.71),
        fluid_point=(1.0, 1.0),
        wet_clay_point=(0.45, 2.45),
    )
    with pytest.raises(ValueError, match="strictly between dry sand and dry clay"):
        bad_silt_model.lithology_fraction_kuttan_modified(
            np.array([0.15]), np.array([2.40])
        )

    with pytest.raises(ValueError, match="silt_at_silt_point"):
        SandSiltClay(silt_at_silt_point=1.5)

    with pytest.raises(ValueError, match="res_ratio"):
        model.lithology_chart(0.5, 1.0, 1.0)
