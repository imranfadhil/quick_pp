import numpy as np
import pandas as pd

from quick_pp.app.backend.services.workspace import (
    _compute_coal_mask,
    _compute_coal_mask_with_diagnostics,
)
from quick_pp.borehole_corrections import build_qc_weighting_exclude_mask
from quick_pp.machine_learning.feature_engineering import (
    coal_flagging_from_df,
    evaluate_coal_flagging,
    refine_coal_mask,
)
from quick_pp.qaqc import badhole_flagging


def test_refine_coal_mask_gap_bridging():
    """Verify Option 2: narrow non-coal gaps bounded by coal are bridged."""
    # Two coal intervals separated by 2 non-coal samples (gap=2) and 4 non-coal samples (gap=4)
    # Refinement with bridge_gap=2 should bridge the 2-sample gap, but not the 4-sample gap.
    raw_mask = np.array(
        [
            False,
            False,
            True,
            True,  # Coal seam 1 (indices 2, 3)
            False,
            False,  # 2-sample gap (indices 4, 5)
            True,
            True,  # Coal seam 2 (indices 6, 7)
            False,
            False,
            False,
            False,  # 4-sample gap (indices 8, 9, 10, 11)
            True,
            True,  # Coal seam 3 (indices 12, 13)
            False,
            False,  # Trailing non-coal (indices 14, 15)
        ],
        dtype=bool,
    )

    refined = refine_coal_mask(
        raw_mask,
        buffer_pts=0,
        bridge_gap=2,
        adaptive_shoulder=False,
    )

    # Indices 4, 5 should now be True (bridged)
    assert np.all(refined[2:8])  # indices 2..7 all True
    # Indices 8..11 should remain False (gap=4 > 2)
    assert not np.any(refined[8:12])
    # Leading and trailing False remain False
    assert not refined[0] and not refined[1]
    assert not refined[14] and not refined[15]


def test_refine_coal_mask_boundary_buffer():
    """Verify Option 1: boundary buffer dilates top and bottom symmetrically."""
    raw_mask = np.array(
        [False, False, False, True, True, False, False, False], dtype=bool
    )

    # 1-point buffer
    buf1 = refine_coal_mask(
        raw_mask,
        buffer_pts=1,
        bridge_gap=0,
        adaptive_shoulder=False,
    )
    # Originally 3, 4 -> now 2, 3, 4, 5
    assert not buf1[1]
    assert np.all(buf1[2:6])
    assert not buf1[6]

    # 2-point buffer
    buf2 = refine_coal_mask(
        raw_mask,
        buffer_pts=2,
        bridge_gap=0,
        adaptive_shoulder=False,
    )
    # Originally 3, 4 -> now 1, 2, 3, 4, 5, 6
    assert not buf2[0]
    assert np.all(buf2[1:7])
    assert not buf2[7]


def test_refine_coal_mask_adaptive_shoulder():
    """Verify Option 3: adaptive gradient shoulder recovery captures transition ramp."""
    # Synthetic RHOB profile across coal:
    # Index: 0     1     2     3     4     5     6     7     8
    # Depth: top -> -> -> -> -> -> -> -> bottom
    # RHOB:  2.55, 2.30, 2.10, 1.40, 1.45, 2.05, 2.25, 2.32, 2.58
    # Baseline shale is ~2.55 - 2.58 g/cc.
    # Indices 3, 4 are pure coal.
    # Indices 1, 2 (top shoulder) and 5, 6, 7 (bottom shoulder) are in transition.
    rhob = np.array([2.55, 2.30, 2.10, 1.40, 1.45, 2.05, 2.25, 2.32, 2.58])
    nphi = np.array([0.28, 0.32, 0.38, 0.55, 0.52, 0.40, 0.33, 0.30, 0.27])
    raw_mask = np.zeros(len(rhob), dtype=bool)
    raw_mask[3:5] = True  # initial raw detection

    # Test adaptive shoulder tracing without fixed buffer
    refined = refine_coal_mask(
        raw_mask,
        rhob=rhob,
        nphi=nphi,
        buffer_pts=0,
        bridge_gap=0,
        adaptive_shoulder=True,
        max_adaptive_pts=3,
        rhob_shoulder_max=2.35,
    )

    # Indices 2 and 1 are <= 2.35 and ramping towards coal -> should be absorbed
    assert refined[2]
    assert refined[1]
    # Index 0 is 2.55 > 2.35 -> should NOT be absorbed
    assert not refined[0]

    # Indices 5, 6, 7 are <= 2.35 and ramping away from coal -> should be absorbed
    assert refined[5]
    assert refined[6]
    assert refined[7]
    # Index 8 is 2.58 > 2.35 -> should NOT be absorbed
    assert not refined[8]


def test_refine_coal_mask_guards_against_gas_sand():
    """Verify adaptive shoulder does not encroach into gas sand with low NPHI."""
    # Coal adjacent to a clean gas sand (RHOB=2.20, NPHI=0.08)
    rhob = np.array([2.20, 1.45, 1.45, 2.55])
    nphi = np.array([0.08, 0.55, 0.55, 0.30])  # gas crossover at index 0
    raw_mask = np.array([False, True, True, False])

    refined = refine_coal_mask(
        raw_mask,
        rhob=rhob,
        nphi=nphi,
        buffer_pts=0,
        bridge_gap=0,
        adaptive_shoulder=True,
        max_adaptive_pts=2,
    )
    # Gas sand at index 0 should be protected and NOT flagged
    assert not refined[0]
    assert refined[1] and refined[2]


def test_compute_coal_mask_integration():
    """Verify _compute_coal_mask in workspace service applies all three refinements."""
    n = 20
    dept = np.linspace(1000, 1010, n)
    rhob = np.full(n, 2.55)
    nphi = np.full(n, 0.25)

    # Embed two thin coals at indices 6..7 and 10..11 (gap of 2 between them)
    # with shoulder ramping at indices 5 and 12
    rhob[6:8] = 1.40
    nphi[6:8] = 0.50
    rhob[10:12] = 1.45
    nphi[10:12] = 0.48

    # Shoulders
    rhob[5] = 2.20
    nphi[5] = 0.35
    rhob[12] = 2.25
    nphi[12] = 0.33

    df = pd.DataFrame({"DEPTH": dept, "RHOB": rhob, "NPHI": nphi})

    # When enable_coal_flagging is True with buffer_pts=1, bridge_gap=2, adaptive=True
    mask = _compute_coal_mask(
        df,
        enable_coal_flagging=True,
        coal_rhob_max=2.0,
        coal_nphi_min=0.30,
        coal_window_size=15,
        coal_trend_factor=0.05,
        coal_buffer_pts=1,
        coal_bridge_gap=2,
        coal_adaptive_shoulder=True,
    )

    # Gap between 7 and 10 (indices 8, 9) should be bridged
    assert mask.iloc[8] and mask.iloc[9]
    # Shoulders at 5 and 12 should be covered
    assert mask.iloc[5] and mask.iloc[12]
    # Background shale at indices 0..4 and 14..19 should not be flagged
    assert not mask.iloc[0] and not mask.iloc[4]
    assert not mask.iloc[14] and not mask.iloc[19]


def test_washed_out_shale_high_gr_low_rt_rejected_as_badhole_not_coal():
    """Heather 2-5-1 @ ~3110m scenario: moderate washout + DRHO kick + shaly GR + low RT
    must be rejected from coal flagging AND properly caught by badhole_flagging.
    """
    n = 40
    dept = 3100.0 + 0.5 * np.arange(n)
    df = pd.DataFrame(
        {
            "DEPTH": dept,
            "RHOB": np.full(n, 2.48),
            "NPHI": np.full(n, 0.24),
            "GR": np.full(n, 65.0),
            "RT": np.full(n, 3.0),
            "DTC": np.full(n, 82.0),
            "DRHO": np.full(n, 0.02),
            "CALI": np.full(n, 8.5),
            "BS": np.full(n, 8.5),
        }
    )
    # Washed-out shale at 15..19: moderate WO (1.8 in), DRHO spike, high GR, low RT, normal shale DTC
    df.loc[15:19, "RHOB"] = 1.72
    df.loc[15:19, "NPHI"] = 0.46
    df.loc[15:19, "GR"] = 95.0
    df.loc[15:19, "RT"] = 2.0
    df.loc[15:19, "DTC"] = 90.0
    df.loc[15:19, "DRHO"] = 0.22
    df.loc[15:19, "CALI"] = 10.3  # DCALI = 1.8 in

    # Genuine in-gauge coal at 28..30: low RHOB, high NPHI, low GR, high RT
    df.loc[28:30, "RHOB"] = 1.48
    df.loc[28:30, "NPHI"] = 0.52
    df.loc[28:30, "GR"] = 28.0
    df.loc[28:30, "RT"] = 40.0
    df.loc[28:30, "DTC"] = 122.0

    coal_mask, diag = _compute_coal_mask_with_diagnostics(df, enable_coal_flagging=True)
    # Washed-out shale is NOT flagged as coal
    assert not coal_mask.iloc[15:20].any()
    assert diag["rejected_washout"] >= 5
    # Genuine coal IS flagged
    assert coal_mask.iloc[28:31].all()

    # Step-2 badhole_flagging(use_rhob_nphi=True, exclude_coal=True) must flag the washed-out shale
    # via bounds_flag (NOT falsely protect it as coal) while still protecting the true coal at 28..30.
    bh_df = badhole_flagging(
        df, thold=4.0, use_drho=False, use_rhob_nphi=True, exclude_coal=True
    )
    assert (bh_df["BADHOLE"].iloc[15:20] == 1).all()
    assert (bh_df["BADHOLE"].iloc[28:31] == 0).all()


def test_washed_out_wet_sand_low_gr_low_rt_rejected():
    """Washed-out wet clean sand (low GR but low RT and washout) must not be flagged as coal."""
    n = 30
    df = pd.DataFrame(
        {
            "DEPTH": 2500.0 + 0.5 * np.arange(n),
            "RHOB": np.full(n, 2.35),
            "NPHI": np.full(n, 0.22),
            "GR": np.full(n, 30.0),
            "RT": np.full(n, 1.5),
            "DTC": np.full(n, 84.0),
            "DRHO": np.full(n, 0.02),
            "DCALI": np.zeros(n),
        }
    )
    df.loc[10:14, "RHOB"] = 1.78
    df.loc[10:14, "NPHI"] = 0.38
    df.loc[10:14, "DRHO"] = 0.20
    df.loc[10:14, "DCALI"] = 2.0

    mask, diag = coal_flagging_from_df(df)
    assert not mask.any()
    assert diag["rejected_washout"] == 5

    # Even in-gauge (no washout), low-RT marginal-density wet sand is rejected by RT guard
    df["DRHO"] = 0.01
    df["DCALI"] = 0.0
    mask2, diag2 = coal_flagging_from_df(df)
    assert not mask2.any()
    assert diag2["rejected_rt"] == 5


def test_thin_coal_in_conductive_shale_preserved_via_rt_contrast():
    """Thin coal whose deep RT is shoulder-suppressed below rt_min=5 (e.g. 3.6 vs 1.8 shale baseline)
    is still flagged via local RT contrast (2.0x >= 1.5x).
    """
    n = 30
    df = pd.DataFrame(
        {
            "DEPTH": 2800.0 + 0.5 * np.arange(n),
            "RHOB": np.full(n, 2.52),
            "NPHI": np.full(n, 0.26),
            "GR": np.full(n, 95.0),
            "RT": np.full(n, 1.8),
            "DCALI": np.zeros(n),
            "DRHO": np.full(n, 0.01),
        }
    )
    # Thin 2-sample coal bed with suppressed RT = 3.6 ohm-m (2.0x shale baseline)
    df.loc[14:15, "RHOB"] = 1.75
    df.loc[14:15, "NPHI"] = 0.42
    df.loc[14:15, "GR"] = 45.0
    df.loc[14:15, "RT"] = 3.6

    mask, diag = coal_flagging_from_df(
        df, buffer_pts=0, bridge_gap=0, adaptive_shoulder=False
    )
    assert mask.iloc[14] and mask.iloc[15]
    assert diag["rejected_rt"] == 0


def test_washed_out_genuine_coal_rescued_with_multilog_confirmation():
    """Brittle coal seam that washes out (DCALI=2.8, DRHO=0.20) is rescued when deep
    non-pad logs jointly prove coal (low GR + high RT + slow coal DTC + ultra-low RHOB).
    """
    n = 30
    df = pd.DataFrame(
        {
            "DEPTH": 2900.0 + 0.5 * np.arange(n),
            "RHOB": np.full(n, 2.50),
            "NPHI": np.full(n, 0.25),
            "GR": np.full(n, 90.0),
            "RT": np.full(n, 2.5),
            "DTC": np.full(n, 82.0),
            "DCALI": np.zeros(n),
            "DRHO": np.full(n, 0.02),
        }
    )
    df.loc[12:14, "RHOB"] = 1.45
    df.loc[12:14, "NPHI"] = 0.52
    df.loc[12:14, "GR"] = 28.0
    df.loc[12:14, "RT"] = 35.0
    df.loc[12:14, "DTC"] = 122.0
    df.loc[12:14, "DCALI"] = 2.8
    df.loc[12:14, "DRHO"] = 0.20

    mask, diag = coal_flagging_from_df(
        df, buffer_pts=0, bridge_gap=0, adaptive_shoulder=False
    )
    assert mask.iloc[12:15].all()
    assert diag["rescued_washout_coal"] == 3


def test_uranium_rich_coal_uses_cgr_or_strong_rt():
    """Uranium-enriched in-gauge coal is preserved via CGR preference or strong RT."""
    n = 25
    df = pd.DataFrame(
        {
            "DEPTH": 3000.0 + 0.5 * np.arange(n),
            "RHOB": np.full(n, 2.52),
            "NPHI": np.full(n, 0.24),
            "GR": np.full(n, 80.0),
            "CGR": np.full(n, 75.0),
            "RT": np.full(n, 2.5),
            "DCALI": np.zeros(n),
        }
    )
    df.loc[10:12, "RHOB"] = 1.50
    df.loc[10:12, "NPHI"] = 0.50
    df.loc[10:12, "GR"] = 120.0  # Uranium spike
    df.loc[10:12, "CGR"] = 32.0  # Clean thorium+potassium GR
    df.loc[10:12, "RT"] = 45.0

    # With CGR present
    mask_cgr, _ = coal_flagging_from_df(
        df, buffer_pts=0, bridge_gap=0, adaptive_shoulder=False
    )
    assert mask_cgr.iloc[10:13].all()

    # Even without CGR, ultra-low RHOB + strong RT in-gauge preserves U-rich coal
    mask_no_cgr, _ = coal_flagging_from_df(
        df.drop(columns=["CGR"]), buffer_pts=0, bridge_gap=0, adaptive_shoulder=False
    )
    assert mask_no_cgr.iloc[10:13].all()


def test_refinement_never_bleeds_into_adjacent_washout_or_high_gr_shale():
    """Boundary buffers and adaptive shoulders must stop at washout/high-GR boundaries."""
    n = 20
    df = pd.DataFrame(
        {
            "DEPTH": 2600.0 + 0.5 * np.arange(n),
            "RHOB": np.full(n, 2.55),
            "NPHI": np.full(n, 0.26),
            "GR": np.full(n, 105.0),
            "RT": np.full(n, 2.0),
            "DCALI": np.zeros(n),
            "DRHO": np.full(n, 0.01),
        }
    )
    # Coal seam at 8..9 immediately above a washed-out shale at 10..12
    df.loc[8:9, "RHOB"] = 1.45
    df.loc[8:9, "NPHI"] = 0.52
    df.loc[8:9, "GR"] = 30.0
    df.loc[8:9, "RT"] = 40.0

    # Adjacent washed-out shale (RHOB in shoulder range 2.15, high GR, low RT, washout)
    df.loc[10:12, "RHOB"] = 2.15
    df.loc[10:12, "NPHI"] = 0.40
    df.loc[10:12, "GR"] = 110.0
    df.loc[10:12, "RT"] = 1.8
    df.loc[10:12, "DCALI"] = 2.5

    mask, _ = coal_flagging_from_df(
        df, buffer_pts=1, bridge_gap=2, adaptive_shoulder=True
    )
    assert mask.iloc[8] and mask.iloc[9]
    # Must NOT bleed downward into the washed-out high-GR shale at 10..12
    assert not mask.iloc[10:13].any()


def test_build_qc_weighting_exclude_mask_trusts_explicit_coal_flag_and_metric_cali():
    """Saved COAL_FLAG=0 must not be overridden by a raw NPHI/RHOB box on washed-out shale,
    and metric caliper/bitsize (mm) is normalized cleanly to inches.
    """
    n = 20
    df = pd.DataFrame(
        {
            "DEPTH": 3100.0 + 0.5 * np.arange(n),
            "RHOB": np.full(n, 2.48),
            "NPHI": np.full(n, 0.25),
            "GR": np.full(n, 95.0),
            "RT": np.full(n, 2.0),
            "BS": np.full(n, 215.9),  # 8.5 in in mm
            "CALI": np.full(n, 215.9),
            "COAL_FLAG": np.zeros(n),
        }
    )
    # Washed-out shale with raw RHOB/NPHI in coal box, explicitly cleared in COAL_FLAG=0
    df.loc[8:11, "RHOB"] = 1.72
    df.loc[8:11, "NPHI"] = 0.46
    df.loc[8:11, "CALI"] = 260.0  # +44.1 mm = +1.74 in washout

    excl_with_flag = build_qc_weighting_exclude_mask(df)
    assert not excl_with_flag[8:12].any()

    # Even without COAL_FLAG, metric caliper + high GR + low RT rejects the washout
    excl_no_flag = build_qc_weighting_exclude_mask(df.drop(columns=["COAL_FLAG"]))
    assert not excl_no_flag[8:12].any()

    # Direct evaluate_coal_flagging also respects rolling median on thick seams
    rhob_thick = np.full(30, 2.50)
    nphi_thick = np.full(30, 0.24)
    gr_thick = np.full(30, 95.0)
    rt_thick = np.full(30, 2.0)
    rhob_thick[10:18] = 1.50
    nphi_thick[10:18] = 0.50
    gr_thick[10:18] = 30.0
    rt_thick[10:18] = 35.0
    m_thick, d_thick = evaluate_coal_flagging(
        nphi_thick, rhob_thick, gr=gr_thick, rt=rt_thick, window_size=21
    )
    assert m_thick[10:18].all()
    assert d_thick["final_count"] == 8


def test_disabling_coal_flagging_clears_persisted_coal_flag_and_vcoal():
    """Toggling enable_coal_flagging=False must clear persisted COAL_FLAG_BASE,
    COAL_FLAG, and VCOAL rather than retaining stale baseline coal rows.
    """
    from quick_pp.app.backend.services.workspace import (
        WorkspaceLithologyRequest,
        _isolated_evaluation,
        _IsolatedEvaluation,
        _resolve_baseline_coal_mask_with_diagnostics,
        workspace_lithology,
    )

    depths = np.arange(10950.0, 10960.0, 0.5)
    n = len(depths)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "DEPT": depths,
            "NPHI": np.full(n, 0.22),
            "RHOB": np.full(n, 2.40),
            "GR": np.full(n, 55.0),
            "COAL_FLAG": np.zeros(n),
            "COAL_FLAG_BASE": np.zeros(n),
            "VCOAL": np.zeros(n),
        }
    )
    # Simulate previously persisted coal seam at rows 6..9
    df.loc[6:9, "COAL_FLAG"] = 1.0
    df.loc[6:9, "COAL_FLAG_BASE"] = 1.0
    df.loc[6:9, "VCOAL"] = 1.0

    mask, diag = _resolve_baseline_coal_mask_with_diagnostics(
        df, enable_coal_flagging=False
    )
    assert not mask.any()
    assert diag is None

    iso = _IsolatedEvaluation(project_id=9998, well_name="TEST_COAL_CLEAR", data=df)
    token = _isolated_evaluation.set(iso)
    try:
        res = workspace_lithology(
            9998,
            "TEST_COAL_CLEAR",
            WorkspaceLithologyRequest(
                model="vsh_gr",
                gr_clean=20.0,
                gr_clay=120.0,
                enable_coal_flagging=False,
                save=False,
            ),
        )
    finally:
        _isolated_evaluation.reset(token)

    data = res["data"]
    assert all(v == 0.0 for v in data["COAL_FLAG"])
    assert all(v == 0.0 for v in data["COAL_FLAG_BASE"])
    assert all(v == 0.0 for v in data["VCOAL"])
