"""Unit tests for model-consistent flushed-zone saturation (SXOT/SXOE) and bulk volumes."""

import numpy as np
import pytest

from quick_pp.saturation import (
    SXO_TIER_OBM,
    SXO_TIER_POUPON,
    SXO_TIER_RXO,
    compute_bulk_volumes,
    estimate_flushed_zone_saturation,
    swe_from_swt,
)


def test_wbm_tier1_measured_rxo_all_models_and_mass_balance():
    """All 5 saturation models compute bounded SXOT/SXOE and exact bulk-volume closure."""
    phit = np.array([0.24, 0.20, 0.18, 0.12])
    phie = np.array([0.21, 0.15, 0.12, 0.04])
    swt = np.array([0.25, 0.45, 0.70, 1.00])
    rxo = np.array([8.0, 6.0, 5.0, 4.0])
    rmf = np.array([0.25, 0.25, 0.25, 0.25])
    vsh = np.array([0.10, 0.25, 0.35, 0.65])
    qv = np.array([0.05, 0.18, 0.28, 0.55])

    for method in ("archie", "waxman_smits", "simandoux", "indonesian", "dual_water"):
        res = estimate_flushed_zone_saturation(
            swt=swt,
            phit=phit,
            phie=phie,
            method=method,
            rxo=rxo,
            rmf=rmf,
            a=1.0,
            m=2.0,
            n=2.0,
            vshale=vsh,
            vclay=vsh,
            phit_shale=np.full_like(phit, 0.15),
            rsh=2.0,
            qv=qv,
            qv_method="cec",
            temp_c=np.full_like(phit, 80.0),
            swb=0.20,
            rwb=0.10,
        )
        sxot = res["SXOT"]
        sxoe = res["SXOE"]
        tier = res["SXO_TIER"]

        assert np.all(tier == SXO_TIER_RXO), f"{method} should use Tier 1 Rxo"
        assert np.all(sxot >= swt - 1e-12)
        assert np.all(sxot <= 1.0 + 1e-12)
        swe = swe_from_swt(swt, phit, phie)
        assert np.all(sxoe >= swe - 1e-12)
        assert np.all(sxoe <= 1.0 + 1e-12)
        # Water leg (SWT=1.0) must give SXOT=1.0
        assert sxot[-1] == pytest.approx(1.0, abs=1e-9)

        bv = compute_bulk_volumes(phit=phit, phie=phie, swt=swt, sxot=sxot)
        # Exact mass-balance closure: CBW + BVWE + BVH_RES + BVH_MOV == PHIT
        total = bv["CBW"] + bv["BVWE"] + bv["BVH_RES"] + bv["BVH_MOV"]
        np.testing.assert_allclose(total, phit, atol=1e-12)
        np.testing.assert_allclose(
            bv["BVH_RES"] + bv["BVH_MOV"], bv["BVHC"], atol=1e-12
        )
        np.testing.assert_allclose(bv["CBW"] + bv["BVWE"], bv["BVW"], atol=1e-12)
        assert np.all(bv["BVH_RES"] >= 0.0)
        assert np.all(bv["BVH_MOV"] >= 0.0)


def test_normalized_waxman_smits_qvn_flushed_zone():
    """Normalized Waxman-Smits (Juhasz Qvn) runs cleanly on Rxo/Rmf without NaN."""
    phit = np.array([0.25, 0.18])
    phie = np.array([0.22, 0.12])
    swt = np.array([0.22, 0.55])
    rxo = np.array([10.0, 5.0])
    rmf = np.array([0.20, 0.20])
    vclay = np.array([0.10, 0.30])
    qvn = np.array([0.06, 0.25])

    res = estimate_flushed_zone_saturation(
        swt=swt,
        phit=phit,
        phie=phie,
        method="waxman_smits",
        rxo=rxo,
        rmf=rmf,
        vclay=vclay,
        phit_shale=np.array([0.15, 0.15]),
        rsh=2.0,
        qv=qvn,
        qv_method="qvn",
    )
    assert np.all(res["SXO_TIER"] == SXO_TIER_RXO)
    assert np.all(np.isfinite(res["SXOT"]))
    assert np.all(res["SXOT"] >= swt)


def test_badhole_degrades_to_poupon_tier2_and_obm_collapses_to_total_hc():
    """Badhole falls back to Tier 2 Poupon; OBM collapses Residual/Movable to NaN (Total HC)."""
    phit = np.array([0.25, 0.25, 0.25, 0.25])
    phie = np.array([0.20, 0.20, 0.20, 0.20])
    swt = np.array([0.30, 0.30, 0.30, 0.30])
    rxo = np.array([9.0, 9.0, np.nan, 9.0])
    rmf = np.array([0.20, 0.20, 0.20, np.nan])
    badhole = np.array([False, True, False, False])
    is_obm = np.array([False, False, False, True])

    res = estimate_flushed_zone_saturation(
        swt=swt,
        phit=phit,
        phie=phie,
        method="archie",
        rxo=rxo,
        rmf=rmf,
        badhole_flag=badhole,
        is_obm=is_obm,
        flush_exponent=0.20,
    )
    assert res["SXO_TIER"].tolist() == [
        SXO_TIER_RXO,
        SXO_TIER_POUPON,
        SXO_TIER_POUPON,
        SXO_TIER_OBM,
    ]
    assert np.isfinite(res["SXOT"][0])
    assert np.isfinite(res["SXOT"][1])
    assert np.isfinite(res["SXOT"][2])
    assert np.isnan(res["SXOT"][3])
    assert np.isnan(res["SXOE"][3])

    # Poupon applied on SWE: SWE = (0.30 - 0.20) / 0.80 = 0.125 -> SXOE = 0.125^0.2
    expected_sxoe_t2 = 0.125**0.20
    assert res["SXOE"][1] == pytest.approx(expected_sxoe_t2, rel=1e-6)
    assert res["SXOE"][2] == pytest.approx(expected_sxoe_t2, rel=1e-6)

    bv = compute_bulk_volumes(
        phit=phit, phie=phie, swt=swt, sxot=res["SXOT"], is_obm=is_obm
    )
    # WBM samples: exact 4-way closure
    np.testing.assert_allclose(
        bv["CBW"][:3] + bv["BVWE"][:3] + bv["BVH_RES"][:3] + bv["BVH_MOV"][:3],
        phit[:3],
        atol=1e-12,
    )
    # OBM sample: Residual & Movable collapsed to NaN, while CBW + BVWE + BVHC == PHIT
    assert np.isnan(bv["BVH_RES"][3])
    assert np.isnan(bv["BVH_MOV"][3])
    assert bv["CBW"][3] + bv["BVWE"][3] + bv["BVHC"][3] == pytest.approx(
        phit[3], abs=1e-12
    )
    assert bv["BVHC"][3] == pytest.approx(0.25 * 0.70, abs=1e-12)


def test_bulk_volumes_handles_noisy_swt_below_swb_and_zero_porosity():
    """Even if SWT < SWB on a noisy sample or PHIT == 0, mass balance never overflows PHIT."""
    phit = np.array([0.20, 0.0, 0.15])
    phie = np.array([0.10, 0.0, 0.0])  # SWB = 0.50 on sample 0, 1.0 on sample 2
    swt = np.array([0.30, 1.0, 1.0])  # Sample 0 has SWT < SWB!
    sxot = np.array([0.75, 1.0, 1.0])

    bv = compute_bulk_volumes(phit=phit, phie=phie, swt=swt, sxot=sxot)
    np.testing.assert_allclose(
        bv["CBW"] + bv["BVWE"] + bv["BVH_RES"] + bv["BVH_MOV"], phit, atol=1e-12
    )
    assert bv["BVWE"][0] == pytest.approx(0.0, abs=1e-12)
    assert bv["CBW"][0] == pytest.approx(0.20 * 0.30, abs=1e-12)
    assert bv["CBW"][1] == 0.0
    assert bv["BVHC"][2] == 0.0


def test_dual_water_flushed_zone_sxot_is_nontrivial_and_accepts_arrays():
    """Dual Water flushed-zone SXOT is < 1.0 in resistive pay and supports depth-varying swb/rwb arrays."""
    phit = np.array([0.24, 0.20, 0.15])
    phie = np.array([0.22, 0.14, 0.00])
    swt = np.array([0.20, 0.40, 1.00])
    rxo = np.array([25.0, 12.0, 2.0])
    rmf = np.array([0.20, 0.20, 0.20])
    swb = np.clip(1.0 - phie / phit, 0.0, 1.0)
    rwb = np.array([0.05, 0.05, 0.045])

    res = estimate_flushed_zone_saturation(
        swt=swt,
        phit=phit,
        phie=phie,
        method="dual_water",
        rxo=rxo,
        rmf=rmf,
        a=1.0,
        m=2.0,
        n=2.0,
        swb=swb,
        rwb=rwb,
    )
    sxot = res["SXOT"]
    assert np.all(res["SXO_TIER"] == SXO_TIER_RXO)
    # In resistive hydrocarbon pay, SXOT must be strictly < 1.0 (previously pinned at 1.0!)
    assert swt[0] <= sxot[0] < 0.70
    assert swt[1] <= sxot[1] < 0.85
    assert sxot[2] == pytest.approx(1.0, abs=1e-9)
