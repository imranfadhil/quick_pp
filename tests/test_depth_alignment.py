"""Tests for raw inter-log depth alignment QC and bulk/dynamic shift conditioning."""

import numpy as np
import pandas as pd
import pytest

from quick_pp.borehole_corrections import (
    ENV_QC_REASON_BITS,
    apply_environmental_corrections,
)
from quick_pp.depth_alignment import (
    DepthInversionError,
    apply_depth_alignment,
    evaluate_depth_alignment,
    seed_tie_points_from_alignment,
)


def _synthetic_multibed_well(
    z_start: float = 2000.0, z_stop: float = 2080.0, dz: float = 0.15
) -> pd.DataFrame:
    z = np.arange(z_start, z_stop, dz)
    beds = (
        (np.sin(2.0 * np.pi * (z - z_start) / 9.0) > 0.0).astype(float)
        + 0.6 * (np.sin(2.0 * np.pi * (z - z_start) / 3.7) > 0.25).astype(float)
        + 0.4 * (np.cos(2.0 * np.pi * (z - z_start) / 5.3) < -0.3).astype(float)
    )
    gr = 25.0 + 55.0 * beds
    rhob = 2.22 + 0.18 * beds
    nphi = 0.28 - 0.08 * beds
    rt = 40.0 * (10.0 ** (-0.55 * beds))
    dtc = 95.0 - 18.0 * beds
    return pd.DataFrame(
        {
            "DEPTH": z,
            "GR": gr,
            "RHOB": rhob,
            "NPHI": nphi,
            "RT": rt,
            "RXO": rt * 0.45,
            "DTC": dtc,
            "CALI": np.full_like(z, 8.5),
            "BS": np.full_like(z, 8.5),
            "DRHO": np.full_like(z, 0.01),
        }
    )


def test_aligned_well_reports_zero_shift():
    df = _synthetic_multibed_well()
    rep = evaluate_depth_alignment(df, ref_curve="GR", depth_unit="m")
    assert rep["summary"]["off_depth_count"] == 0
    for r in rep["curves"]:
        assert r["status"] in ("ALIGNED", "LOW_SIGNAL")
        assert abs(r["suggested_shift_m"]) < 0.10


def test_bulk_shift_detection_and_correction_with_nan_gaps():
    df = _synthetic_multibed_well()
    z = df["DEPTH"].to_numpy()
    # Record DTC 0.60 m too shallow -> requires +0.60 m downward shift
    dtc_true = df["DTC"].to_numpy().copy()
    df["DTC"] = np.interp(z + 0.60, z, dtc_true)
    # Introduce NaN gap in the middle to verify gap-guard masking doesn't corrupt lag
    df.loc[120:135, "DTC"] = np.nan

    rep = evaluate_depth_alignment(df, ref_curve="GR", depth_unit="m")
    dtc_diag = next(r for r in rep["curves"] if r["curve"] == "DTC")
    assert dtc_diag["status"] == "OFF_DEPTH"
    assert dtc_diag["confidence"] >= 0.5
    assert np.isclose(dtc_diag["suggested_shift_m"], 0.60, atol=0.10)

    shifted_df, applied = apply_depth_alignment(
        df, rep, curves_to_shift=["DTC"], mode="bulk"
    )
    assert "DTC" in applied
    post = evaluate_depth_alignment(shifted_df, ref_curve="GR", depth_unit="m")
    dtc_post = next(r for r in post["curves"] if r["curve"] == "DTC")
    assert dtc_post["status"] == "ALIGNED"
    assert abs(dtc_post["suggested_shift_m"]) < 0.10


def test_dynamic_cable_stretch_alignment_preserves_monotonicity():
    df = _synthetic_multibed_well(z_start=2000.0, z_stop=2150.0, dz=0.15)
    z = df["DEPTH"].to_numpy()
    rhob_true = df["RHOB"].to_numpy().copy()
    # Linearly increasing cable stretch from 0.0 m at top to +0.90 m at bottom
    stretch = 0.90 * (z - z[0]) / (z[-1] - z[0])
    df["RHOB"] = np.interp(z + stretch, z, rhob_true)

    rep = evaluate_depth_alignment(
        df, ref_curve="GR", window_size=35.0, window_step=10.0, depth_unit="m"
    )
    rhob_diag = next(r for r in rep["curves"] if r["curve"] == "RHOB")
    assert rhob_diag["status"] in ("OFF_DEPTH", "MINOR")
    assert rhob_diag["variable_drift"] is True

    dyn_df, applied = apply_depth_alignment(
        df, rep, curves_to_shift=["RHOB"], mode="dynamic"
    )
    assert applied["RHOB"]["mode"] == "dynamic"
    post = evaluate_depth_alignment(
        dyn_df, ref_curve="GR", window_size=35.0, window_step=10.0, depth_unit="m"
    )
    rhob_post = next(r for r in post["curves"] if r["curve"] == "RHOB")
    assert rhob_post["p95_abs_drift_m"] < rhob_diag["p95_abs_drift_m"] * 0.5


def test_env_corrections_flags_off_depth_curve_and_widens_boundary_sigma():
    df = _synthetic_multibed_well()
    z = df["DEPTH"].to_numpy()
    aligned_out = apply_environmental_corrections(df, depth_unit="m")

    df_off = df.copy()
    df_off["NPHI"] = np.interp(z - 0.75, z, df["NPHI"].to_numpy())
    off_out = apply_environmental_corrections(df_off, depth_unit="m")

    assert any(
        "Off-depth log detected: NPHI" in a for a in off_out.attrs["env_assumptions"]
    )
    assert (off_out["ENV_QC_REASON"] & ENV_QC_REASON_BITS["DEPTH_MISMATCH"]).any()
    assert off_out["NPHI_SIGMA"].max() > aligned_out["NPHI_SIGMA"].max()


def test_two_stage_bulk_plus_residual_dynamic_handles_large_bulk_and_stretch():
    df = _synthetic_multibed_well(z_start=2000.0, z_stop=2160.0, dz=0.15)
    z = df["DEPTH"].to_numpy()
    rhob_true = df["RHOB"].to_numpy().copy()
    # Combine a +1.80 m bulk run offset with +0.75 m progressive cable stretch
    total_shift = 1.80 + 0.75 * (z - z[0]) / (z[-1] - z[0])
    df["RHOB"] = np.interp(z + total_shift, z, rhob_true)

    rep = evaluate_depth_alignment(
        df,
        ref_curve="GR",
        max_shift=3.5,
        window_size=35.0,
        window_step=10.0,
        depth_unit="m",
    )
    rhob_diag = next(r for r in rep["curves"] if r["curve"] == "RHOB")
    assert rhob_diag["status"] == "OFF_DEPTH"
    assert rhob_diag["variable_drift"] is True
    assert rhob_diag["recommended_mode"] == "dynamic"
    assert all("residual_shift_m" in w for w in rhob_diag["windows"])

    aligned_df, applied = apply_depth_alignment(
        df, rep, curves_to_shift=["RHOB"], mode="auto"
    )
    assert applied["RHOB"]["mode"] == "hybrid_dynamic"
    assert applied["RHOB"]["max_strain_pct"] <= 8.05

    post = evaluate_depth_alignment(
        aligned_df,
        ref_curve="GR",
        max_shift=3.5,
        window_size=35.0,
        window_step=10.0,
        depth_unit="m",
    )
    rhob_post = next(r for r in post["curves"] if r["curve"] == "RHOB")
    assert rhob_post["p95_abs_drift_m"] < 0.30


def test_hybrid_auto_selects_bulk_for_constant_and_dynamic_for_stretched():
    df = _synthetic_multibed_well(z_start=2000.0, z_stop=2150.0, dz=0.15)
    z = df["DEPTH"].to_numpy()
    # Constant bulk shift on DTC; progressive stretch on RHOB
    df["DTC"] = np.interp(z + 0.75, z, df["DTC"].to_numpy())
    stretch = 0.90 * (z - z[0]) / (z[-1] - z[0])
    df["RHOB"] = np.interp(z + stretch, z, df["RHOB"].to_numpy())

    rep = evaluate_depth_alignment(
        df, ref_curve="GR", window_size=35.0, window_step=10.0, depth_unit="m"
    )
    _, applied = apply_depth_alignment(
        df, rep, curves_to_shift=["DTC", "RHOB"], mode="auto"
    )
    assert applied["DTC"]["mode"] == "hybrid_bulk"
    assert applied["RHOB"]["mode"] == "hybrid_dynamic"


def test_manual_tie_points_alignment_and_inversion_guardrail():
    df = _synthetic_multibed_well(z_start=2000.0, z_stop=2140.0, dz=0.15)
    z = df["DEPTH"].to_numpy()
    stretch = 0.40 + 0.80 * (z - z[0]) / (z[-1] - z[0])
    df["RHOB"] = np.interp(z + stretch, z, df["RHOB"].to_numpy())

    rep = evaluate_depth_alignment(
        df, ref_curve="GR", window_size=35.0, window_step=10.0, depth_unit="m"
    )
    rhob_diag = next(r for r in rep["curves"] if r["curve"] == "RHOB")
    seeded = seed_tie_points_from_alignment(rhob_diag, max_knots=5)
    assert len(seeded) >= 2

    # Exact known piecewise-linear tie-points (source_depth, ref_depth)
    knots = [(2000.0, 2000.40), (2140.0, 2141.20)]
    aligned_df, applied = apply_depth_alignment(
        df,
        rep,
        curves_to_shift=["RHOB"],
        mode="tie_points",
        manual_tie_points={"RHOB": knots},
    )
    assert applied["RHOB"]["mode"] == "tie_points"
    assert applied["RHOB"]["tie_point_count"] == 2
    post = evaluate_depth_alignment(
        aligned_df, ref_curve="GR", window_size=35.0, window_step=10.0, depth_unit="m"
    )
    rhob_post = next(r for r in post["curves"] if r["curve"] == "RHOB")
    assert rhob_post["status"] == "ALIGNED"

    # Inverted tie-points must raise DepthInversionError
    with pytest.raises(DepthInversionError):
        apply_depth_alignment(
            df,
            rep,
            curves_to_shift=["RHOB"],
            mode="tie_points",
            manual_tie_points={"RHOB": [(2010.0, 2020.0), (2020.0, 2015.0)]},
        )


def test_linked_toolstring_groups_apply_identical_shift_vector():
    df = _synthetic_multibed_well(z_start=2000.0, z_stop=2120.0, dz=0.15)
    z = df["DEPTH"].to_numpy()
    df["RHOB"] = np.interp(z + 0.60, z, df["RHOB"].to_numpy())
    df["NPHI"] = np.interp(z + 0.60, z, df["NPHI"].to_numpy())

    rep = evaluate_depth_alignment(df, ref_curve="GR", depth_unit="m")
    _, applied = apply_depth_alignment(
        df,
        rep,
        curves_to_shift=["RHOB", "NPHI"],
        mode="bulk",
        linked_groups={"NPHI": "RHOB"},
    )
    assert applied["NPHI"]["linked_to"] == "RHOB"
    assert applied["NPHI"]["mean_shift"] == applied["RHOB"]["mean_shift"]


def test_resampling_preserves_internal_unlogged_gaps_and_ori_idempotence():
    df = _synthetic_multibed_well(z_start=2000.0, z_stop=2080.0, dz=0.15)
    z = df["DEPTH"].to_numpy()
    df["DTC"] = np.interp(z + 0.60, z, df["DTC"].to_numpy())
    # Create a 3.0 m unlogged gap (20 samples)
    df.loc[200:220, "DTC"] = np.nan
    df["DTC_ORI"] = df["DTC"].copy()

    rep = evaluate_depth_alignment(df, ref_curve="GR", depth_unit="m")
    shifted1, _ = apply_depth_alignment(
        df, rep, curves_to_shift=["DTC"], mode="bulk", manual_shifts={"DTC": 0.60}
    )
    # Gap must stay NaN (shifted downward by ~4 samples = +0.60 m), not linearly bridged
    assert shifted1.loc[206:222, "DTC"].isna().all()

    # Re-applying with a different manual shift resamples from DTC_ORI idempotently
    shifted2, _ = apply_depth_alignment(
        shifted1,
        rep,
        curves_to_shift=["DTC"],
        mode="bulk",
        manual_shifts={"DTC": 0.60},
        use_ori_source=True,
    )
    np.testing.assert_allclose(
        shifted1["DTC"].to_numpy(), shifted2["DTC"].to_numpy(), equal_nan=True
    )
