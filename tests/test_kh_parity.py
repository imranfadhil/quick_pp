"""Unit tests for multi-well Static-Dynamic kh parity and comparison-quality grading."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quick_pp.dst_calibration import (
    compare_test_group,
    evaluate_multi_well_kh_parity,
    resolve_phase_kr_curve,
)


def _make_well_df(
    *,
    top: float = 2000.0,
    bottom: float = 2020.0,
    step: float = 0.5,
    perm_md: float = 100.0,
    sw: float = 0.25,
    inclination_deg: float = 0.0,
    zone: str = "SAND_A",
    cperm_md: float | None = None,
    kro: float | None = None,
    nan_slice: slice | None = None,
) -> pd.DataFrame:
    depth = np.arange(top, bottom + step / 2.0, step, dtype=float)
    n = len(depth)
    cos_inc = float(np.cos(np.deg2rad(inclination_deg)))
    tvd = top + (depth - top) * cos_inc
    perm = np.full(n, perm_md, dtype=float)
    if nan_slice is not None:
        perm[nan_slice] = np.nan
    df = pd.DataFrame(
        {
            "DEPTH": depth,
            "TVD": tvd,
            "PERM": perm,
            "PHIE": np.full(n, 0.20, dtype=float),
            "VSHALE": np.full(n, 0.10, dtype=float),
            "SWT": np.full(n, sw, dtype=float),
            "ZONES": np.full(n, zone, dtype=object),
        }
    )
    if cperm_md is not None:
        df["CPERM"] = np.full(n, cperm_md, dtype=float)
    if kro is not None:
        df["KRO"] = np.full(n, kro, dtype=float)
    return df


def test_effective_kr_coupling_reconciles_abs_vs_eff_bias() -> None:
    """When kr=0.5, effective kh_Log is half of absolute kh_Log_abs and removes <1x bias."""
    df = _make_well_df(top=2000.0, bottom=2010.0, step=0.5, perm_md=100.0, kro=0.5)
    # 21 samples * 0.5 m * 100 mD = 1050 mD.m absolute; 525 mD.m effective
    perfs = [
        {
            "name": "DST-1",
            "top": 2000.0,
            "bottom": 2010.0,
            "fluid_type": "OIL",
            "kh_reported": 525.0,
            "test_quality": "VALID",
        }
    ]

    res_abs = evaluate_multi_well_kh_parity(
        [{"well_name": "W-1", "df": df, "perfs": perfs}],
        use_net=True,
        use_tvd=True,
        apply_kr=False,
    )
    t_abs = res_abs["tests"][0]
    assert t_abs["kh_basis"] == "absolute"
    assert t_abs["ratio"] == pytest.approx(0.5, rel=1e-3)
    assert any(n["code"] == "ABS_VS_EFF_PERM" for n in t_abs["quality_notes"])

    res_eff = evaluate_multi_well_kh_parity(
        [{"well_name": "W-1", "df": df, "perfs": perfs}],
        use_net=True,
        use_tvd=True,
        apply_kr=True,
    )
    t_eff = res_eff["tests"][0]
    assert t_eff["kh_basis"] == "effective_kr"
    assert t_eff["kr_source"] == "LOG_CURVE"
    assert t_eff["mean_kr_applied"] == pytest.approx(0.5, rel=1e-6)
    assert t_eff["kh_log_abs"] == pytest.approx(1050.0, rel=1e-3)
    assert t_eff["kh_log"] == pytest.approx(525.0, rel=1e-3)
    assert t_eff["ratio"] == pytest.approx(1.0, rel=1e-3)
    assert t_eff["confidence"] == "HIGH"
    assert t_eff["diagnosis"] == "CONSISTENT"


def test_corey_fallback_kr_curve_bounds_and_nan_propagation() -> None:
    """Corey kr(Sw) fallback respects [0, 1] physical bounds and preserves NaNs."""
    df = _make_well_df(sw=0.35)
    df.loc[0, "SWT"] = np.nan
    kr, src = resolve_phase_kr_curve(df, "OIL")
    assert src == "COREY_SCREENING"
    assert kr is not None
    assert np.isnan(kr[0])
    finite = kr[np.isfinite(kr)]
    assert np.all((finite >= 0.0) & (finite <= 1.0))
    # At Sw=0.35 with swirr=0.15, sor=0.20, kro_max=0.90, no=2.5:
    # So_eff = (1 - 0.35 - 0.20) / (1 - 0.15 - 0.20) = 0.45 / 0.65
    expected = 0.90 * ((0.45 / 0.65) ** 2.5)
    assert finite[0] == pytest.approx(expected, rel=1e-6)


def test_multiphase_and_incomplete_perm_coverage_notes() -> None:
    """Missing PERM samples are never interpolated and trigger LOW_PERM_COVERAGE + MULTIPHASE_FLOW."""
    # Drop half the PERM samples inside the 2000-2010 test span
    df = _make_well_df(
        top=2000.0, bottom=2010.0, step=0.5, perm_md=100.0, nan_slice=slice(0, 10)
    )
    perf = {
        "name": "DST-MP",
        "top": 2000.0,
        "bottom": 2010.0,
        "fluid_type": "OIL",
        "q_oil": 800.0,
        "q_water": 200.0,
        "kh_reported": 550.0,
        "test_quality": "VALID",
    }
    res = compare_test_group(
        [perf],
        df["DEPTH"].to_numpy(),
        df["PERM"].to_numpy(),
        net_mask=None,
        tvd=df["TVD"].to_numpy(),
        sw_curve=df["SWT"].to_numpy(),
    )
    assert res["is_multiphase"] is True
    assert res["water_cut_frac"] == pytest.approx(0.20, rel=1e-6)
    assert res["perm_coverage_pct"] is not None and res["perm_coverage_pct"] < 60.0
    codes = {n["code"] for n in res["quality_notes"]}
    assert "LOW_PERM_COVERAGE" in codes
    assert "MULTIPHASE_FLOW" in codes
    assert res["confidence"] == "LOW"


def test_scale_ladder_distinguishes_fractures_from_model_underprediction() -> None:
    """Scale ladder separates macro enhancement (Core~Log, DST>>Log) from model bias (Core>>Log, DST>>Log)."""
    df_frac = _make_well_df(
        top=2000.0, bottom=2010.0, perm_md=100.0, cperm_md=105.0, zone="CARB_1"
    )
    df_bias = _make_well_df(
        top=2000.0, bottom=2010.0, perm_md=100.0, cperm_md=350.0, zone="SAND_2"
    )

    perf_high = [
        {
            "name": "DST-1",
            "top": 2000.0,
            "bottom": 2010.0,
            "kh_reported": 3500.0,
            "test_quality": "VALID",
        }
    ]

    res = evaluate_multi_well_kh_parity(
        [
            {"well_name": "W-FRAC", "df": df_frac, "perfs": perf_high},
            {"well_name": "W-BIAS", "df": df_bias, "perfs": perf_high},
        ],
        use_net=False,
        use_tvd=True,
    )
    by_well = {t["well_name"]: t for t in res["tests"]}
    assert by_well["W-FRAC"]["core_to_log_ratio"] == pytest.approx(1.05, rel=0.05)
    assert by_well["W-FRAC"]["diagnosis"] == "FRACTURE_OR_SUPERK"

    assert by_well["W-BIAS"]["core_to_log_ratio"] == pytest.approx(3.5, rel=0.05)
    assert by_well["W-BIAS"]["diagnosis"] == "MODEL_UNDERPREDICT"


def test_multi_well_summary_excludes_low_confidence_when_pta_exists() -> None:
    """Zone geometric mean multiplier excludes LOW-confidence PSS estimates when PTA tests exist."""
    df_pta = _make_well_df(
        top=2000.0, bottom=2010.0, step=0.5, perm_md=100.0, kro=1.0, zone="ZONE_X"
    )
    df_est = _make_well_df(
        top=2000.0, bottom=2010.0, step=0.5, perm_md=100.0, kro=1.0, zone="ZONE_X"
    )

    # W-PTA: kh_Log = 1050, kh_DST = 1050 -> ratio = 1.0 (HIGH)
    perf_pta = [
        {
            "name": "PTA-1",
            "top": 2000.0,
            "bottom": 2010.0,
            "kh_reported": 1050.0,
            "test_quality": "VALID",
        }
    ]
    # W-EST: PSS screening estimate -> LOW confidence, huge outlier ratio
    perf_est = [
        {
            "name": "SCR-1",
            "top": 2000.0,
            "bottom": 2010.0,
            "fluid_type": "OIL",
            "q_oil": 10000.0,
            "pwf": 2000.0,
            "p_avg": 2500.0,
            "viscosity": 1.0,
            "fvf": 1.2,
            "rw": 0.35,
            "re": 1000.0,
            "skin": 0.0,
            "test_quality": "VALID",
        }
    ]

    res = evaluate_multi_well_kh_parity(
        [
            {"well_name": "W-PTA", "df": df_pta, "perfs": perf_pta},
            {"well_name": "W-EST", "df": df_est, "perfs": perf_est},
        ],
        use_net=False,
        use_tvd=True,
        apply_kr=True,
        exclude_low_confidence_from_summary=True,
    )
    fs = res["field_summary"]
    assert fs["n_tests_total"] == 2
    assert fs["n_tests_high_med"] == 1
    assert fs["n_tests_in_stats"] == 1
    assert fs["geom_mean_ratio"] == pytest.approx(1.0, rel=1e-2)
    assert len(res["zone_summaries"]) == 1
    assert res["zone_summaries"][0]["recommended_multiplier"] == pytest.approx(
        1.0, rel=1e-2
    )


def test_perm_trans_priority_and_before_after_comparison() -> None:
    """AUTO prefers PERM_TRANS over PERM and reports the alternate curve ratio side-by-side."""
    df = _make_well_df(
        top=2000.0, bottom=2010.0, step=0.5, perm_md=50.0, zone="SAND_PT"
    )
    # Core-calibrated PERM_TRANS is 100 mD (kh_Log = 1050), whereas empirical PERM is 50 mD (kh_Log = 525)
    df["PERM_TRANS"] = 100.0
    perfs = [
        {
            "name": "DST-PT",
            "top": 2000.0,
            "bottom": 2010.0,
            "kh_reported": 1050.0,
            "test_quality": "VALID",
        }
    ]

    res_auto = evaluate_multi_well_kh_parity(
        [{"well_name": "W-PT", "df": df, "perfs": perfs}],
        use_net=False,
        use_tvd=True,
        perm_curve="AUTO",
    )
    t_auto = res_auto["tests"][0]
    assert t_auto["perm_curve"] == "PERM_TRANS"
    assert t_auto["ratio"] == pytest.approx(1.0, rel=1e-2)
    assert t_auto["alt_perm_curve"] == "PERM"
    assert t_auto["alt_ratio"] == pytest.approx(2.0, rel=1e-2)
    assert "PERM_TRANS" in res_auto["available_perm_curves"]
    assert "PERM" in res_auto["available_perm_curves"]

    res_emp = evaluate_multi_well_kh_parity(
        [{"well_name": "W-PT", "df": df, "perfs": perfs}],
        use_net=False,
        use_tvd=True,
        perm_curve="PERM",
    )
    t_emp = res_emp["tests"][0]
    assert t_emp["perm_curve"] == "PERM"
    assert t_emp["ratio"] == pytest.approx(2.0, rel=1e-2)
    assert t_emp["alt_perm_curve"] == "PERM_TRANS"
    assert t_emp["alt_ratio"] == pytest.approx(1.0, rel=1e-2)


def test_false_consistency_core_dst_conflict_flag() -> None:
    """DST/Log inside 0.5-2.0x with Core/Log << 0.25x triggers CORE_DST_CONFLICT."""
    df = _make_well_df(
        top=2000.0, bottom=2010.0, step=0.5, perm_md=100.0, cperm_md=6.0, zone="TARBERT"
    )
    # kh_Log = 1050, kh_DST = 1600 -> DST/Log = 1.52x, Core/Log = 0.06x -> DST/Core ~ 25x
    perfs = [
        {
            "name": "DST_5",
            "top": 2000.0,
            "bottom": 2010.0,
            "kh_reported": 1600.0,
            "test_quality": "VALID",
        }
    ]
    res = evaluate_multi_well_kh_parity(
        [{"well_name": "2-5-2", "df": df, "perfs": perfs}],
        use_net=False,
        use_tvd=True,
    )
    t = res["tests"][0]
    assert t["ratio"] == pytest.approx(1600.0 / 1050.0, rel=1e-2)
    assert t["core_to_log_ratio"] == pytest.approx(0.06, rel=0.1)
    assert t["dst_to_core_ratio"] is not None and t["dst_to_core_ratio"] > 20.0
    assert t["diagnosis"] == "CORE_DST_CONFLICT"
    assert any(n["code"] == "CORE_DST_CONFLICT" for n in t["quality_notes"])


def test_error_cancellation_multi_zone_label_and_well_attrition() -> None:
    """Opposite-signed outliers trigger FIELD_ERROR_CANCELLATION; multi-zone & attrition are tracked."""
    df_hi = _make_well_df(top=2000.0, bottom=2020.0, step=0.5, perm_md=100.0, kro=1.0)
    # Assign top half to Etive, bottom half to Broom
    df_hi.loc[df_hi["DEPTH"] < 2010.0, "ZONES"] = "Etive"
    df_hi.loc[df_hi["DEPTH"] >= 2010.0, "ZONES"] = "Broom"

    df_lo = _make_well_df(
        top=2000.0, bottom=2010.0, step=0.5, perm_md=100.0, kro=1.0, zone="Broom"
    )
    df_no_kh = _make_well_df(
        top=2000.0, bottom=2010.0, step=0.5, perm_md=100.0, zone="Broom"
    )
    df_untested = _make_well_df(
        top=2000.0, bottom=2010.0, step=0.5, perm_md=100.0, zone="Broom"
    )

    # W-HI: kh_Log = 2050, kh_DST = 20500 -> 10x
    # W-LO: kh_Log = 1050, kh_DST = 105   -> 0.1x
    # GM = 1.0x, Factor Error = 10.0x (> 3x) -> FIELD_ERROR_CANCELLATION
    res = evaluate_multi_well_kh_parity(
        [
            {
                "well_name": "W-HI",
                "df": df_hi,
                "perfs": [
                    {
                        "name": "DST_6",
                        "top": 2000.0,
                        "bottom": 2020.0,
                        "kh_reported": 20500.0,
                        "test_quality": "VALID",
                    }
                ],
            },
            {
                "well_name": "W-LO",
                "df": df_lo,
                "perfs": [
                    {
                        "name": "DST_1",
                        "top": 2000.0,
                        "bottom": 2010.0,
                        "kh_reported": 105.0,
                        "test_quality": "VALID",
                    }
                ],
            },
            {
                "well_name": "W-NOKH",
                "df": df_no_kh,
                "perfs": [{"name": "PERF-1", "top": 2000.0, "bottom": 2010.0}],
            },
            {"well_name": "W-UNTESTED", "df": df_untested, "perfs": []},
        ],
        use_net=False,
        use_tvd=True,
        apply_kr=True,
    )
    assert res["field_summary"]["geom_mean_ratio"] == pytest.approx(1.0, rel=1e-2)
    assert res["field_summary"]["factor_error"] == pytest.approx(10.0, rel=0.05)
    assert any(
        n["code"] == "FIELD_ERROR_CANCELLATION" for n in res["field_quality_notes"]
    )

    t_hi = next(t for t in res["tests"] if t["well_name"] == "W-HI")
    assert t_hi["zone_display"] == "Etive–Broom (Multi-Zone)"
    assert t_hi["zones_spanned"] == ["Etive", "Broom"]

    att = res["well_attrition"]
    assert att["n_evaluated"] == 4
    assert att["n_with_tests"] == 2
    assert att["n_perfs_no_kh"] == 1
    assert att["n_untested"] == 1
