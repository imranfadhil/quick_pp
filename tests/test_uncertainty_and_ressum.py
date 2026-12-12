"""Unit tests for PRMS/SEC reservoir summary metrics, volumetric uncertainty,
and Latin Hypercube log-level petrophysical uncertainty propagation (`quick_pp.ressum` and `quick_pp.uncertainty`).
"""

import numpy as np
import pandas as pd

from quick_pp.plotter.well_log import plotly_log
from quick_pp.ressum import (
    calc_reservoir_summary,
    mc_volumetric_method,
)
from quick_pp.ressum import (
    mc_volumetric_uncertainty as ressum_mc_unc,
)
from quick_pp.uncertainty import (
    calc_stochastic_reservoir_summary,
    mc_volumetric_uncertainty,
    run_log_uncertainty,
)


def _make_synthetic_well_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    depth = np.linspace(2000.0, 2000.0 + 0.5 * (n - 1), n)
    phit = rng.uniform(0.05, 0.30, size=n)
    vclay = rng.uniform(0.05, 0.40, size=n) * (1.0 - phit)
    vsilt = rng.uniform(0.05, 0.30, size=n) * (1.0 - phit)
    vsand = np.maximum(0.0, 1.0 - phit - vclay - vsilt)

    rhob = (1.0 - phit) * 2.65 + phit * 1.0
    nphi = phit + 0.15 * vclay
    gr = 20.0 + 110.0 * vclay
    rt = np.exp(rng.uniform(0.5, 4.0, size=n))
    dtc = (1.0 - phit) * 55.0 + phit * 189.0
    swt = np.clip(rng.uniform(0.2, 1.0, size=n), 0.0, 1.0)
    log_perm = -1.0 + 12.0 * phit - 3.0 * vclay

    return pd.DataFrame(
        {
            "WELL_NAME": ["WELL-A"] * n,
            "DEPTH": depth,
            "GR": gr,
            "RT": rt,
            "NPHI": nphi,
            "RHOB": rhob,
            "DTC": dtc,
            "PHIT": phit,
            "SWT": swt,
            "LOG_PERM": log_perm,
            "VSAND": vsand,
            "VSILT": vsilt,
            "VCLAY": vclay,
        }
    )


def test_calc_reservoir_summary_pore_volume_weighting_and_perm_upscaling():
    """Verify PRMS/SEC pore-volume weighted Sw and kh/kv permeability upscaling proxies in calc_reservoir_summary."""
    # Two pay layers in Zone A with equal thickness (h = 1.0 m):
    # Layer 1 (high quality sand): phit = 0.30, swt = 0.20, perm = 1000.0 mD
    # Layer 2 (poor quality sand): phit = 0.10, swt = 0.80, perm = 10.0 mD
    # Arithmetic Sw = (0.20 + 0.80) / 2 = 0.50 (WRONG for reserves!)
    # Pore-Volume Weighted Sw = (0.30*0.20*1 + 0.10*0.80*1) / (0.30*1 + 0.10*1) = 0.14 / 0.40 = 0.35
    # Thickness-weighted phit = (0.30 + 0.10) / 2 = 0.20
    # BVHC = phit_avg * (1 - sw_pv) = 0.20 * (1 - 0.35) = 0.13
    # Perm Arith (k_h) = (1000 + 10) / 2 = 505.0 mD
    # Perm Geom (k_eff) = sqrt(1000 * 10) = 100.0 mD
    # Perm Harm (k_v) = 2 / (1/1000 + 1/10) = 19.802 mD
    depth = np.array([1000.0, 1001.0])
    vshale = np.array([0.10, 0.20])
    phit = np.array([0.30, 0.10])
    swt = np.array([0.20, 0.80])
    perm = np.array([1000.0, 10.0])
    zones = np.array(["ZONE_A", "ZONE_A"])

    cutoffs = {"VSHALE": 0.40, "PHIT": 0.05, "SWT": 0.90}
    summary = calc_reservoir_summary(
        depth, vshale, phit, swt, perm, zones, cutoffs=cutoffs
    )

    pay_row = summary[(summary["zones"] == "ZONE_A") & (summary["flag"] == "pay")].iloc[
        0
    ]

    # Verify pore-volume weighted Sw (0.35), NOT arithmetic mean (0.50)
    np.testing.assert_allclose(pay_row["av_swt"], 0.35, atol=1e-3)
    np.testing.assert_allclose(pay_row["av_sw_pay"], 0.35, atol=1e-3)
    np.testing.assert_allclose(pay_row["av_phit"], 0.20, atol=1e-3)
    np.testing.assert_allclose(pay_row["av_phit_pay"], 0.20, atol=1e-3)

    # Volumetric identity: av_bvhc == av_phit * (1 - av_swt)
    np.testing.assert_allclose(
        pay_row["av_bvhc"],
        pay_row["av_phit"] * (1.0 - pay_row["av_swt"]),
        atol=1e-3,
    )

    # Verify permeability upscaling proxies (k_harm <= k_geom <= k_arith)
    np.testing.assert_allclose(pay_row["av_perm_arith_pay"], 505.0, atol=1e-3)
    np.testing.assert_allclose(pay_row["av_perm_geom_pay"], 100.0, atol=1e-3)
    np.testing.assert_allclose(pay_row["av_perm_harm_pay"], 19.802, atol=1e-3)
    assert (
        pay_row["av_perm_harm_pay"]
        <= pay_row["av_perm_geom_pay"]
        <= pay_row["av_perm_arith_pay"]
    )


def test_lhs_volumetric_and_log_uncertainty_module():
    """Verify Latin Hypercube volumetric uncertainty and 100-realization log-level uncertainty
    for both SandSiltClay and Carbonate + waxman_smits_saturation, CPI curve output
    (SW_P10, SW_P50, SW_P90), well_log.py integration, and stochastic reservoir summary.
    """
    # 1. Volumetric LHS uncertainty check (and re-export / delegation in ressum.py)
    assert ressum_mc_unc is mc_volumetric_uncertainty
    vol_res = mc_volumetric_uncertainty(
        area_bound=(500, 2500, 1560, 400),
        thickness_bound=(10, 216, 89, 74),
        porosity_bound=(0.066, 0.261, 0.177, 0.05),
        water_saturation_bound=(0.228, 0.90, 0.55, 0.15),
        volume_factor_bound=(1.2, 1.4),
        n_try=1000,
        seed=42,
        plot=False,
    )
    assert len(vol_res["volumes"]) == 1000
    assert (
        0.0
        < vol_res["percentiles"]["P10"]
        < vol_res["percentiles"]["P50"]
        < vol_res["percentiles"]["P90"]
    )

    volumes_tuple = mc_volumetric_method(
        area_bound=(500, 2500, 1560, 400),
        thickness_bound=(10, 216, 89, 74),
        porosity_bound=(0.066, 0.261, 0.177, 0.05),
        water_saturation_bound=(0.228, 0.90, 0.55, 0.15),
        volume_factor_bound=(1.2, 1.4),
        n_try=1000,
        seed=42,
        plot=False,
    )
    np.testing.assert_allclose(volumes_tuple[0], vol_res["volumes"])

    # 2. 100 realizations of SandSiltClay + waxman_smits_saturation
    well_df = _make_synthetic_well_df(40)
    well_df["ZONES"] = ["ZONE_A"] * 20 + ["ZONE_B"] * 20

    cpi_ssc, reals_ssc = run_log_uncertainty(
        well_df,
        model="ssc",
        saturation_method="waxman_smits",
        n_samples=100,
        seed=42,
        return_realizations=True,
    )
    assert reals_ssc["SW"].shape == (100, 40)
    for col in (
        "SW_P10",
        "SW_P50",
        "SW_P90",
        "SWT_P10",
        "SWT_P50",
        "SWT_P90",
        "PHIT_P10",
        "PHIT_P50",
        "PHIT_P90",
    ):
        assert col in cpi_ssc.columns, f"Missing CPI uncertainty curve: {col}"
        assert cpi_ssc[col].notna().all()

    assert np.all(cpi_ssc["SW_P10"] <= cpi_ssc["SW_P50"] + 1e-9)
    assert np.all(cpi_ssc["SW_P50"] <= cpi_ssc["SW_P90"] + 1e-9)
    assert np.mean(cpi_ssc["SW_P90"] - cpi_ssc["SW_P10"]) > 0.01

    # 3. 100 realizations of Carbonate + waxman_smits_saturation
    cpi_carb = run_log_uncertainty(
        well_df,
        model="carbonate",
        saturation_method="waxman_smits",
        n_samples=100,
        seed=42,
    )
    assert np.all(cpi_carb["SW_P10"] <= cpi_carb["SW_P50"] + 1e-9)
    assert np.all(cpi_carb["SW_P50"] <= cpi_carb["SW_P90"] + 1e-9)
    assert np.all(cpi_carb["PHIT_P10"] <= cpi_carb["PHIT_P50"] + 1e-9)
    assert np.all(cpi_carb["PHIT_P50"] <= cpi_carb["PHIT_P90"] + 1e-9)

    # 4. Verify well_log.py plots SW_P10, SW_P50, SW_P90 and SWT_P10, SWT_P50, SWT_P90
    fig = plotly_log(cpi_carb.drop(columns=["SWT"]), well_name="CARB-UNC")
    trace_names = {t.name for t in fig.data if t.name}
    for expected_trace in (
        "SW_P10",
        "SW_P50",
        "SW_P90",
        "SWT_P10",
        "SWT_P50",
        "SWT_P90",
        "PHIT_P10",
        "PHIT_P50",
        "PHIT_P90",
    ):
        assert expected_trace in trace_names, f"Missing {expected_trace} in plotly_log"

    # 5. Stochastic reservoir summary & FastAPI schema/service integration
    stoch_res = calc_stochastic_reservoir_summary(
        well_df,
        model="carbonate",
        saturation_method="waxman_smits",
        n_samples=50,
        seed=42,
    )
    summary_df = stoch_res["summary_df"]
    assert "av_swt_p10" in summary_df.columns
    assert "av_swt_p50" in summary_df.columns
    assert "av_swt_p90" in summary_df.columns
    assert "hcpv_p10" in summary_df.columns
    assert "hcpv_p50" in summary_df.columns
    assert "hcpv_p90" in summary_df.columns
    assert "ntg_p50" in summary_df.columns
    assert "stoiip_p50_mmbbl" in summary_df.columns
    assert "ZONE_A" in stoch_res["volumetrics"]
    assert "ZONE_A" in stoch_res["hcpv_by_zone"]
    wt = stoch_res["well_totals"]
    assert wt["hcpv_low"] <= wt["hcpv_p50"] <= wt["hcpv_high"]
    assert wt["net_low"] <= wt["net_p50"] <= wt["net_high"]
    assert len(stoch_res["sensitivity"]) >= 1
    assert abs(sum(s["variance_pct"] for s in stoch_res["sensitivity"]) - 100.0) <= 1.0

    # 6. Effective basis (PHIE / SWE) + salinity-derived Rw with rw_scale
    stoch_eff = calc_stochastic_reservoir_summary(
        well_df,
        model="ssc",
        saturation_method="waxman_smits",
        sat_basis="effective",
        water_salinity=35000.0,
        param_bounds={
            "a": 1.0,
            "m": (1.85, 2.15, 2.0, 0.075),
            "n": (1.85, 2.15, 2.0, 0.075),
            "rw_scale": (0.8, 1.2, 1.0, 0.1),
            "rho_ma": (2.62, 2.68, 2.65, 0.015),
            "rho_sh": (2.62, 2.74, 2.68, 0.03),
        },
        n_samples=40,
        seed=42,
    )
    cpi_eff = stoch_eff["cpi_df"]
    assert "SWE_P10" in cpi_eff.columns and "SWE_P90" in cpi_eff.columns
    assert np.all(cpi_eff["SWE_P10"] <= cpi_eff["SWE_P50"] + 1e-9)
    assert np.all(cpi_eff["SWE_P50"] <= cpi_eff["SWE_P90"] + 1e-9)
    assert (
        stoch_eff["well_totals"]["hcpv_low"]
        <= stoch_eff["well_totals"]["hcpv_p50"]
        <= stoch_eff["well_totals"]["hcpv_high"]
    )


def test_log_blocking_and_upscaling_static_geomodeling_handover():
    """Verify Log Blocking & Upscaling utility (`quick_pp.upscaling` & `quick_pp.ressum`):
    - Arithmetic averaging for porosity ($\\phi$) and shale volume ($V_{sh}$)
    - Saturation-weighted (pore-volume weighted) arithmetic averaging for $S_w$
    - Harmonic / Geometric / Power-Law (Cardwell-Parsons) / Arithmetic averaging for permeability $k$
    - Zone-bounded blocking (`by_zone=True`), `net_only` filtering, step-log expansion, and FastAPI endpoint.
    """
    import asyncio

    import matplotlib.pyplot as plt

    from quick_pp.app.backend.schemas.ressum import UpscaleData, UpscaleInputData
    from quick_pp.app.backend.services.reservoir_summary import upscale_cpi_logs_
    from quick_pp.ressum import (
        arith_upscale,
        block_logs,
        cardwell_parsons_bounds,
        expand_blocked_logs,
        geom_upscale,
        harm_upscale,
        plot_upscaled_logs,
        power_law_upscale,
        upscale_logs,
        upscale_permeability,
    )

    # 1. Construct a 2-cell synthetic fine-scale CPI log (4 samples, 0.5 m spacing -> 2 cells of 1.0 m)
    # Cell 1 (1000.0, 1000.5):
    #   Sample 0: vsh=0.10, phit=0.30, swt=0.20, perm=1000.0 mD, rock_type=1
    #   Sample 1: vsh=0.20, phit=0.10, swt=0.80, perm=10.0 mD,   rock_type=1
    #   Expected Cell 1:
    #     VSHALE = (0.10 + 0.20)/2 = 0.15
    #     PHIT   = (0.30 + 0.10)/2 = 0.20
    #     SWT    = (0.30*0.20 + 0.10*0.80) / (0.30 + 0.10) = 0.14 / 0.40 = 0.35 (NOT arithmetic 0.50!)
    #     BVHC   = 0.20 * (1 - 0.35) = 0.13
    #     PERM_ARITH = 505.0, PERM_GEOM = 100.0, PERM_HARM = 19.80198
    #     PERM_POWER (omega=0.5) = ((sqrt(1000) + sqrt(10)) / 2)^2 = ((31.6227766 + 3.16227766)/2)^2 = 302.5
    fine_df = pd.DataFrame(
        {
            "DEPTH": [1000.0, 1000.5, 1001.0, 1001.5],
            "ZONES": ["ZONE_A", "ZONE_A", "ZONE_B", "ZONE_B"],
            "VSHALE": [0.10, 0.20, 0.60, 0.10],
            "PHIT": [0.30, 0.10, 0.05, 0.25],
            "SWT": [0.20, 0.80, 0.95, 0.30],
            "PERM": [1000.0, 10.0, 0.1, 400.0],
            "ROCK_TYPE": ["PRT1", "PRT1", "NON_RES", "PRT2"],
        }
    )

    blocked = upscale_logs(
        fine_df,
        cell_size=1.0,
        perm_method="power_law",
        omega=0.5,
        cutoffs={"VSHALE": 0.4, "PHIT": 0.08, "SWT": 0.85},
    )
    assert len(blocked) == 2

    c1 = blocked.iloc[0]
    np.testing.assert_allclose(c1["VSHALE"], 0.15, atol=1e-4)
    np.testing.assert_allclose(c1["PHIT"], 0.20, atol=1e-4)
    np.testing.assert_allclose(c1["SWT"], 0.35, atol=1e-4)
    np.testing.assert_allclose(c1["BVHC"], 0.13, atol=1e-4)
    np.testing.assert_allclose(c1["PERM_ARITH"], 505.0, atol=1e-3)
    np.testing.assert_allclose(c1["PERM_GEOM"], 100.0, atol=1e-3)
    np.testing.assert_allclose(c1["PERM_HARM"], 19.80198, atol=1e-3)
    np.testing.assert_allclose(c1["PERM_POWER"], 302.5, atol=1e-3)
    np.testing.assert_allclose(c1["PERM"], 302.5, atol=1e-3)
    np.testing.assert_allclose(c1["KV_KH_RATIO"], 19.80198 / 505.0, atol=1e-4)
    assert c1["ROCK_TYPE"] == "PRT1"

    # Verify Cardwell-Parsons monotonic inequality: k_harm <= k_geom <= k_power(0.5) <= k_arith
    assert c1["PERM_HARM"] <= c1["PERM_GEOM"] <= c1["PERM_POWER"] <= c1["PERM_ARITH"]

    # 2. Verify Cardwell-Parsons special limits (omega = -1, 0, +1)
    k_arr = np.array([1000.0, 10.0])
    np.testing.assert_allclose(
        power_law_upscale(k_arr, omega=1.0), arith_upscale(k_arr), rtol=1e-6
    )
    np.testing.assert_allclose(
        power_law_upscale(k_arr, omega=0.0), geom_upscale(k_arr), rtol=1e-6
    )
    np.testing.assert_allclose(
        power_law_upscale(k_arr, omega=-1.0), harm_upscale(k_arr), rtol=1e-6
    )
    cp_bounds = cardwell_parsons_bounds(k_arr, omega=0.33)
    assert (
        cp_bounds["k_harm"]
        < cp_bounds["k_geom"]
        < cp_bounds["k_power"]
        < cp_bounds["k_arith"]
    )
    assert upscale_permeability(k_arr, method="harmonic") == harm_upscale(k_arr)

    # 3. Verify net_only=True filtering (Cell 2 has 1 non-reservoir shale sample at 1001.0 and 1 pay sand at 1001.5)
    blocked_net = block_logs(
        fine_df,
        cell_size=1.0,
        net_only=True,
        net_flag_type="pay",
        cutoffs={"VSHALE": 0.4, "PHIT": 0.08, "SWT": 0.85},
    )
    c2_net = blocked_net.iloc[1]
    assert c2_net["NTG"] == 0.5
    np.testing.assert_allclose(c2_net["PHIT"], 0.25, atol=1e-4)
    np.testing.assert_allclose(c2_net["SWT"], 0.30, atol=1e-4)
    np.testing.assert_allclose(c2_net["PERM_GEOM"], 400.0, atol=1e-4)

    # 4. Verify step-log expansion (`expand_blocked_logs` & `return_step_log=True`) and plotting
    step_df = expand_blocked_logs(fine_df, blocked, depth_col="DEPTH")
    assert "PHIT_BLK" in step_df.columns
    assert "SWT_BLK" in step_df.columns
    assert "PERM_POWER_BLK" in step_df.columns
    np.testing.assert_allclose(step_df["SWT_BLK"].iloc[:2], [0.35, 0.35], atol=1e-4)

    fig = plot_upscaled_logs(fine_df, blocked, depth_col="DEPTH")
    assert fig is not None
    plt.close(fig)

    # 5. Verify calc_reservoir_summary also includes Cardwell-Parsons power-law permeability (`av_perm_pw`, `av_perm_power_pay`)
    summary = calc_reservoir_summary(
        fine_df["DEPTH"].to_numpy(),
        fine_df["VSHALE"].to_numpy(),
        fine_df["PHIT"].to_numpy(),
        fine_df["SWT"].to_numpy(),
        fine_df["PERM"].to_numpy(),
        fine_df["ZONES"].to_numpy(),
        cutoffs={"VSHALE": 0.4, "PHIT": 0.08, "SWT": 0.85},
        omega=0.5,
    )
    pay_za = summary[(summary["zones"] == "ZONE_A") & (summary["flag"] == "pay")].iloc[
        0
    ]
    np.testing.assert_allclose(pay_za["av_perm_pw"], 302.5, atol=1e-3)
    np.testing.assert_allclose(pay_za["av_perm_power_pay"], 302.5, atol=1e-3)
    assert "kv_kh_ratio" in summary.columns

    # 6. Verify FastAPI `/ressum/upscale` endpoint handler
    payload = UpscaleInputData(
        cell_size=1.0,
        perm_method="power_law",
        omega=0.5,
        return_step_log=True,
        data=[
            UpscaleData(
                depth=1000.0,
                vshale=0.10,
                phit=0.30,
                swt=0.20,
                perm=1000.0,
                zones="ZONE_A",
            ),
            UpscaleData(
                depth=1000.5,
                vshale=0.20,
                phit=0.10,
                swt=0.80,
                perm=10.0,
                zones="ZONE_A",
            ),
        ],
    )
    api_res = asyncio.run(upscale_cpi_logs_(payload))
    assert api_res["n_cells"] == 1
    assert len(api_res["step_log"]) == 2
    np.testing.assert_allclose(api_res["cells"][0]["swt"], 0.35, atol=1e-3)
    np.testing.assert_allclose(api_res["cells"][0]["perm"], 302.5, atol=1e-3)


def test_calc_reservoir_summary_fluid_type_filtering():
    """Verify that intervals marked as WATER are excluded from pay_flag even if Swt < cutoff."""
    depth = np.array([1000.0, 1001.0, 1002.0, 1003.0])
    vshale = np.array([0.10, 0.10, 0.10, 0.10])
    phit = np.array([0.25, 0.25, 0.25, 0.25])
    swt = np.array([0.30, 0.35, 0.40, 0.40])  # all below Swt cutoff 0.80
    perm = np.array([100.0, 100.0, 100.0, 100.0])
    zones = np.array(["ZONE_A", "ZONE_A", "ZONE_A", "ZONE_A"])
    fluid_type = np.array(["OIL", "GAS", "WATER", "WATER"])

    cutoffs = {"VSHALE": 0.40, "PHIT": 0.05, "SWT": 0.80}

    # With fluid_type: only row 0 (OIL) and row 1 (GAS) should be pay; rows 2 & 3 (WATER) must not be pay
    summary = calc_reservoir_summary(
        depth, vshale, phit, swt, perm, zones, cutoffs=cutoffs, fluid_type=fluid_type
    )
    pay_row = summary[(summary["zones"] == "ZONE_A") & (summary["flag"] == "pay")].iloc[
        0
    ]
    res_row = summary[
        (summary["zones"] == "ZONE_A") & (summary["flag"] == "reservoir")
    ].iloc[0]

    # Reservoir net thickness includes all 4 points (3.0 m)
    assert res_row["net"] == 3.0
    # Pay net thickness must exclude the WATER intervals (2.0 m)
    assert pay_row["net"] == 2.0
    # Average Sw on pay reflects only the oil & gas intervals
    assert pay_row["av_swt"] < 0.35


def test_cutoffs_analysis_uses_vclay_marginal_sweeps_tvt_and_fluid_contacts():
    """Verify cutoffs_analysis respects vsh_col='VCLAY' (not VCLAY+VSILT), avoids sequential
    HCPV budget exhaustion, integrates in TVT when TVD is available, and excludes WATER legs.
    """
    from quick_pp.ressum import cutoffs_analysis

    n = 60
    depth = np.linspace(3000.0, 3059.0, n)
    # 60 deg deviated well: TVD grows at half the MD rate
    tvd = 2500.0 + 0.5 * (depth - depth[0])

    # Top 40 samples: silty oil sand (low VCLAY, high VSILT -> high VSHALE = VCLAY + VSILT)
    # Bottom 20 samples: clean water leg (should be excluded via FLUID_TYPE='WATER')
    vclay = np.concatenate([np.linspace(0.05, 0.30, 40), np.full(20, 0.10)])
    vsilt = np.concatenate([np.full(40, 0.55), np.full(20, 0.10)])
    vshale = np.clip(vclay + vsilt, 0.0, 1.0)
    phit = np.concatenate([np.linspace(0.24, 0.10, 40), np.full(20, 0.25)])
    swt = np.concatenate([np.linspace(0.20, 0.65, 40), np.full(20, 0.45)])
    fluid_type = np.array(["OIL"] * 40 + ["WATER"] * 20)

    df = pd.DataFrame(
        {
            "DEPTH": depth,
            "TVD": tvd,
            "VCLAY": vclay,
            "VSHALE": vshale,
            "PHIT": phit,
            "SWT": swt,
            "FLUID_TYPE": fluid_type,
        }
    )

    res = cutoffs_analysis(
        df,
        percentile=95.0,
        return_dict=True,
        porosity_col="PHIT",
        saturation_col="SWT",
        vsh_col="VCLAY",
    )
    assert res["vsh_curve"] == "VCLAY"
    assert res["thickness_basis"] == "TVT"
    # Gross thickness must reflect TVT (~30 m), NOT MD (~60 m)
    assert 28.0 <= res["total_gross"] <= 32.0
    # Marginal sweeps must yield realistic cutoffs, NOT degenerate 0.95 / 0.01 / 0.95
    opt = res["optimal_cutoffs"]
    assert 0.15 <= opt["vshale"] <= 0.35
    assert 0.08 <= opt["phit"] <= 0.20
    assert 0.45 <= opt["swt"] <= 0.70
    assert 80.0 <= res["joint_hcpv_pct"] <= 100.0


def test_stochastic_reservoir_summary_tvt_fluid_contacts_pay_prob_and_well_totals():
    """Verify calc_stochastic_reservoir_summary integrates in TVT, respects FLUID_TYPE contacts,
    outputs PAY_PROB, and computes probabilistic realization-level well averages for all metrics.
    """
    well_df = _make_synthetic_well_df(40)
    # Construct a deviated TVD trajectory (0.5x MD step) and two zones: OIL on top, WATER below
    depth = well_df["DEPTH"].to_numpy()
    well_df["TVD"] = 1800.0 + 0.5 * (depth - depth[0])
    well_df["ZONES"] = ["ZONE_OIL"] * 20 + ["ZONE_WATER"] * 20
    well_df["FLUID_TYPE"] = ["OIL"] * 20 + ["WATER"] * 20
    # Ensure top zone has strong hydrocarbon resistivity and low Sw so pay is guaranteed
    well_df.loc[:19, "RT"] = 50.0
    well_df.loc[20:, "RT"] = 50.0  # Even with high Rt, WATER fluid_type must block pay

    stoch = calc_stochastic_reservoir_summary(
        well_df,
        cutoffs={"VSHALE": 0.45, "PHIT": 0.05, "SWT": 0.85},
        model="ssc",
        saturation_method="dual_water",
        n_samples=40,
        seed=42,
    )

    cpi = stoch["cpi_df"]
    wt = stoch["well_totals"]

    assert wt["thickness_basis"] == "TVT"
    # 40 samples * 0.5 m MD = 20 m MD -> ~10 m TVT
    assert 9.0 <= wt["gross"] <= 11.0
    assert "PAY_PROB" in cpi.columns
    # Water-leg rows must have 0.0 pay probability across all realizations
    assert np.all(cpi["PAY_PROB"].iloc[20:] == 0.0)
    assert float(cpi["PAY_PROB"].iloc[:20].max()) > 0.5

    # Well-level probabilistic averages must satisfy PRMS ordering
    assert wt["av_phit_low"] <= wt["av_phit_p50"] <= wt["av_phit_high"]
    assert wt["av_bvhc_low"] <= wt["av_bvhc_p50"] <= wt["av_bvhc_high"]
    # For Sw, PRMS P90 (Low HC) has HIGHER water saturation than P10 (High HC)
    assert wt["av_swt_low"] >= wt["av_swt_p50"] >= wt["av_swt_high"]


def test_coal_and_badhole_excluded_from_ressum_and_lhs_uncertainty():
    """Verify coal seams (VCOAL/COAL_FLAG >= 0.5) never produce spurious porosity/pay in
    LHS uncertainty or Net Rock flags in deterministic ressum, and that badhole intervals
    use RHOB_DEN_CORR / NPHI_NEU_CORR when available.
    """
    well_df = _make_synthetic_well_df(40)
    well_df["ZONES"] = ["NESS"] * 40
    well_df["COAL_FLAG"] = 0.0
    well_df["VCOAL"] = 0.0
    well_df["BADHOLE"] = 0.0
    well_df["RHOB_DEN_CORR"] = well_df["RHOB"].copy()
    well_df["NPHI_NEU_CORR"] = well_df["NPHI"].copy()

    # Rows 10..19: Coal seam with low RHOB (1.45 g/cc), high NPHI (0.55), high RT (60 ohm.m), VCLAY=0
    well_df.loc[10:19, "RHOB"] = 1.45
    well_df.loc[10:19, "NPHI"] = 0.55
    well_df.loc[10:19, "RT"] = 60.0
    well_df.loc[10:19, "VCLAY"] = 0.0
    well_df.loc[10:19, "VCOAL"] = 1.0
    well_df.loc[10:19, "COAL_FLAG"] = 1.0
    well_df.loc[10:19, "PHIT"] = 0.0
    well_df.loc[10:19, "SWT"] = 1.0

    # Rows 25..29: Non-coal badhole washout with raw RHOB=1.55 but reconstructed RHOB_DEN_CORR=2.45
    well_df.loc[25:29, "BADHOLE"] = 1.0
    well_df.loc[25:29, "RHOB"] = 1.55
    well_df.loc[25:29, "RHOB_DEN_CORR"] = 2.45
    well_df.loc[25:29, "NPHI"] = 0.45
    well_df.loc[25:29, "NPHI_NEU_CORR"] = 0.16

    stoch = calc_stochastic_reservoir_summary(
        well_df,
        cutoffs={"VSHALE": 0.40, "PHIT": 0.08, "SWT": 0.75},
        model="ssc",
        saturation_method="dual_water",
        n_samples=40,
        seed=42,
    )
    cpi = stoch["cpi_df"]

    # 1. Coal rows must have zero porosity, Sw=1.0, BVHC=0.0, PAY_PROB=0.0 across all percentiles
    for col in (
        "PHIT_P10",
        "PHIT_P50",
        "PHIT_P90",
        "PHIE_P10",
        "PHIE_P50",
        "PHIE_P90",
        "BVHC_P90",
        "PAY_PROB",
    ):
        assert np.allclose(cpi[col].iloc[10:20].to_numpy(), 0.0), (
            f"{col} leaked into coal!"
        )
    for col in ("SW_P10", "SW_P50", "SW_P90", "SWE_P10", "SWE_P50", "SWE_P90"):
        assert np.allclose(cpi[col].iloc[10:20].to_numpy(), 1.0), (
            f"{col} dropped below 1.0 in coal!"
        )

    # 2. Badhole rows must use RHOB_DEN_CORR (~2.45 g/cc -> phi ~0.12), NOT raw RHOB (1.55 -> phi ~0.60)
    assert float(cpi["PHIT_P50"].iloc[25:30].max()) < 0.25

    # 3. Deterministic calc_reservoir_summary with coal_mask must exclude coal from Net Rock (rock_flag=0)
    coal_mask = well_df["VCOAL"] >= 0.5
    det_sum = calc_reservoir_summary(
        depth=well_df["DEPTH"],
        vshale=well_df["VCLAY"],
        phit=well_df["PHIT"],
        swt=well_df["SWT"],
        perm=np.full(len(well_df), 50.0),
        zones=well_df["ZONES"],
        cutoffs={"VSHALE": 0.40, "PHIT": 0.08, "SWT": 0.75},
        coal_mask=coal_mask,
    )
    all_row = det_sum[det_sum["flag"] == "all"].iloc[0]
    rock_row = det_sum[det_sum["flag"] == "rock"].iloc[0]
    # Coal occupies 10 of 40 samples (5.0 m), so rock net must be strictly less than gross - 4.0 m
    assert rock_row["net"] <= all_row["gross"] - 4.0


def test_base_anchored_uncertainty_straddles_interpreted_phit_and_swt():
    """Verify P90-P10 confidence bands straddle computed Step 3 PHIT and Step 4 SWT
    (even with calibrated RHOM, light hydrocarbon RHO_FL, and negative subsea TVDSS),
    and collapse identically to the interpreted base case at zero perturbation.
    """
    n = 30
    depth = np.linspace(3250.0, 3264.5, n)
    # Negative subsea TVDSS (common convention) — must NOT reset temp to 25C/1500m
    tvdss = -3100.0 - 0.8 * (depth - depth[0])

    # Micaceous Brent-style oil sand: raw RHOB=2.47 would give naive density phi=0.11
    # at rho_ma=2.65/rho_fl=1.0, whereas core-calibrated RHOM=2.74 + RHO_FL=0.80 gives PHIT=0.19
    df = pd.DataFrame(
        {
            "DEPTH": depth,
            "TVDSS": tvdss,
            "ZONES": ["Etive"] * n,
            "GR": np.full(n, 45.0),
            "RHOB": np.full(n, 2.47),
            "NPHI": np.full(n, 0.21),
            "RT": np.full(n, 25.0),
            "VCLAY": np.full(n, 0.15),
            "RHOM": np.full(n, 2.74),
            "RHO_FL": np.full(n, 0.80),
            "PHIT": np.full(n, 0.19),
            "PHIE": np.full(n, 0.165),
            "SWT": np.full(n, 0.25),
            "FLUID_TYPE": ["OIL"] * n,
        }
    )

    param_bounds = {
        "a": 1.0,
        "m": (1.76, 2.06, 1.91, 0.075),
        "n": (1.85, 2.15, 2.00, 0.075),
        "rw_scale": (0.80, 1.20, 1.0, 0.10),
        "rho_ma": (2.62, 2.68, 2.65, 0.015),
        "rho_sh": (2.64, 2.76, 2.70, 0.030),
    }

    stoch = calc_stochastic_reservoir_summary(
        df,
        cutoffs={"VSHALE": 0.40, "PHIT": 0.08, "SWT": 0.75},
        model="ssc",
        saturation_method="dual_water",
        n_samples=100,
        param_bounds=param_bounds,
        water_salinity=35000.0,
        seed=42,
    )
    cpi = stoch["cpi_df"]

    # 1. PHIT band must tightly straddle interpreted PHIT=0.19 (NOT drift to ~0.11!)
    assert np.all(cpi["PHIT_P10"] < 0.19)
    assert np.all(cpi["PHIT_P90"] > 0.19)
    assert np.allclose(cpi["PHIT_P50"], 0.19, atol=0.01)

    # 2. SWT band must tightly straddle interpreted SWT=0.25 (NOT drift to ~0.70!)
    assert np.all(cpi["SW_P10"] < 0.25)
    assert np.all(cpi["SW_P90"] > 0.25)
    assert np.allclose(cpi["SW_P50"], 0.25, atol=0.025)

    # 3. Net Pay P50 must reflect full oil zone (NOT collapse to 0.00!)
    assert stoch["well_totals"]["net_p50"] > 10.0
    assert stoch["well_totals"]["hcpv_p50"] > 1.2

    # 4. Zero perturbation reproduces PHIT and SWT identically
    zero_bounds = {
        "a": 1.0,
        "m": 1.91,
        "n": 2.00,
        "rw_scale": 1.0,
        "rho_ma": 2.65,
        "rho_sh": 2.70,
    }
    cpi_zero = run_log_uncertainty(
        df,
        model="ssc",
        saturation_method="dual_water",
        n_samples=10,
        param_bounds=zero_bounds,
        water_salinity=35000.0,
        seed=42,
    )
    np.testing.assert_allclose(cpi_zero["PHIT_P50"], df["PHIT"], atol=1e-4)
    np.testing.assert_allclose(cpi_zero["SW_P50"], df["SWT"], atol=1e-4)
