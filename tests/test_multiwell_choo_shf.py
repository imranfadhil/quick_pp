"""Domain tests for Multi-Well Choo (2010) Analytical SHF, 3-phase buoyancy, and FWL optimization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quick_pp.core.errors import PhysicalBoundsError
from quick_pp.core_analysis import choo_iso_swb_curves, sw_shf_choo
from quick_pp.saturation import (
    analyze_transition_zone,
    effective_3phase_ghc_and_ift,
    optimize_fwl,
    predict_sw_shm,
)


def test_sw_shf_choo_vectorized_3phase_buoyancy_matches_scalar():
    """Coupled gas-cap + oil-rim array ghc/ift matches elementwise scalar Choo (2010) evaluation."""
    depths = np.array([2400.0, 2430.0, 2460.0, 2490.0, 2510.0])
    fwl = 2500.0
    goc = 2450.0
    gw, goil, ggas = 1.02, 0.78, 0.18
    ift_oil, ift_gas = 30.0, 70.0
    perm = np.full_like(depths, 120.0)
    phit = np.full_like(depths, 0.22)
    phie = np.full_like(depths, 0.19)

    eff_ghc, eff_ift = effective_3phase_ghc_and_ift(
        depths,
        fwl=fwl,
        goc=goc,
        gw=gw,
        goil=goil,
        ggas=ggas,
        ift_oil=ift_oil,
        ift_gas=ift_gas,
    )
    vec = sw_shf_choo(
        perm=perm,
        phit=phit,
        phie=phie,
        depth=depths,
        fwl=fwl,
        ift=eff_ift,
        theta=0.0,
        gw=gw,
        ghc=eff_ghc,
        b0=0.4,
        unit="metric",
    )
    for i in range(len(depths)):
        scalar = sw_shf_choo(
            perm=float(perm[i]),
            phit=float(phit[i]),
            phie=float(phie[i]),
            depth=float(depths[i]),
            fwl=fwl,
            ift=float(eff_ift[i]),
            theta=0.0,
            gw=gw,
            ghc=float(eff_ghc[i]),
            b0=0.4,
            unit="metric",
        )
        assert np.isclose(vec[i], scalar, rtol=1e-12, atol=1e-12)

    # Below FWL must be 1.0; strictly monotonic decrease moving upward in the oil leg
    assert vec[-1] == 1.0
    assert vec[2] < vec[3] < vec[4]


def test_choo_iso_swb_curves_invert_sw_shf_choo():
    """Every point (Sw, J) on choo_iso_swb_curves satisfies Je / J^b == Sw."""
    curves = choo_iso_swb_curves(
        b0=0.4, swb_values=(0.05, 0.15, 0.30, 0.50), n_points=30
    )
    assert len(curves) == 4
    for c in curves:
        je = c["je"]
        b = c["b"]
        sw_arr = np.asarray(c["sw"], dtype=float)
        j_arr = np.asarray(c["j"], dtype=float)
        assert np.all(sw_arr >= c["swb"] - 1e-6)
        assert np.all(sw_arr <= 1.0 + 1e-6)
        sw_reconstructed = je / (j_arr**b)
        assert np.allclose(sw_reconstructed, sw_arr, rtol=1e-3, atol=1e-4)

    with pytest.raises(PhysicalBoundsError):
        choo_iso_swb_curves(b0=0.0)


def test_predict_sw_shm_choo_does_not_double_apply_cbw_and_propagates_nan():
    """predict_sw_shm(model='choo') matches sw_shf_choo directly without double-applying Swb."""
    depths = np.array([2420.0, 2460.0, 2505.0, np.nan])
    phit = np.array([0.22, 0.20, 0.18, 0.20])
    phie = np.array([0.16, 0.14, 0.14, 0.15])
    perm = np.array([150.0, 40.0, 80.0, 50.0])

    direct = sw_shf_choo(
        perm=perm,
        phit=phit,
        phie=phie,
        depth=depths,
        fwl=2500.0,
        ift=30.0,
        theta=0.0,
        gw=1.02,
        ghc=0.78,
        b0=0.42,
        unit="metric",
    )
    via_shm = predict_sw_shm(
        fwl=2500.0,
        model="choo",
        shm_params={"b0": 0.42},
        depth=depths,
        phit=phit,
        phie=phie,
        perm=perm,
        ift=30.0,
        theta=0.0,
        gw=1.02,
        ghc=0.78,
        unit="metric",
    )
    assert np.allclose(via_shm[:3], direct[:3], rtol=1e-12, atol=1e-12)
    assert np.isnan(via_shm[3])


def test_analyze_transition_zone_choo_bounds():
    """analyze_transition_zone(model='choo') returns physical FWL >= OWC >= TTZ ordering."""
    tz = analyze_transition_zone(
        fwl=2500.0,
        model="choo",
        shm_params={"b0": 0.4, "swb_rep": 0.10},
        phit=0.20,
        perm=100.0,
        ift=30.0,
        theta=0.0,
        gw=1.02,
        ghc=0.78,
        unit="metric",
    )
    assert tz["fwl"] == 2500.0
    assert tz["owc"] <= tz["fwl"]
    assert tz["ttz"] <= tz["owc"]
    assert tz["capillary_entry_height"] >= 0.0
    assert tz["transition_zone_thickness"] >= 0.0


def test_optimize_fwl_multiwell_choo_recovers_true_fwl():
    """Multi-well optimize_fwl(model='choo') accurately recovers shared FWL across wells."""
    true_fwl = 2500.0
    b0_true = 0.40
    gw, ghc, ift, theta = 1.02, 0.78, 30.0, 0.0

    rows = []
    for well_name, d_start, d_end, phit_v, phie_v, perm_v in [
        ("WELL-A", 2410.0, 2515.0, 0.24, 0.21, 180.0),
        ("WELL-B", 2430.0, 2520.0, 0.19, 0.15, 35.0),
    ]:
        depths = np.arange(d_start, d_end, 1.0)
        swt = sw_shf_choo(
            perm=np.full_like(depths, perm_v),
            phit=np.full_like(depths, phit_v),
            phie=np.full_like(depths, phie_v),
            depth=depths,
            fwl=true_fwl,
            ift=ift,
            theta=theta,
            gw=gw,
            ghc=ghc,
            b0=b0_true,
            unit="metric",
        )
        for d, sw in zip(depths, swt, strict=False):
            rows.append(
                {
                    "WELL_NAME": well_name,
                    "DEPTH": float(d),
                    "TVD": float(d),
                    "ZONES": "SAND_1",
                    "PHIT": phit_v,
                    "PHIE": phie_v,
                    "PERM": perm_v,
                    "SWT": float(sw),
                    "VSHALE": 0.10,
                }
            )

    df = pd.DataFrame(rows)
    res = optimize_fwl(
        df=df,
        model="choo",
        shm_params={"b0": b0_true},
        depth_col="TVD",
        sw_col="SWT",
        phit_col="PHIT",
        phie_col="PHIE",
        perm_col="PERM",
        ift=ift,
        theta=theta,
        gw=gw,
        ghc=ghc,
        solve_per_well=True,
        solve_per_zone=False,
        unit="metric",
    )
    assert abs(res["fwl"] - true_fwl) < 0.5
    assert res["rmse"] < 1e-3
    assert len(res["well_metrics"]) == 2
