"""Comprehensive tests for Phases 1-3 Multi-Fluid SCAL Relative Permeability enhancements.

Verifies physics-informed (PHY-01..PHY-07) and industry-standard (IND-01..IND-06) guardrails
across Water-Oil, Gas-Oil, Gas-Water, 3-Phase, Uncertainty, Hysteresis, DB migration, API,
and Dynamic Model Deliverables.
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quick_pp.app.backend.main import app
from quick_pp.database.db_connector import DBConnector
from quick_pp.database.objects import Project as DBProject
from quick_pp.database.objects import Well as DBWell
from quick_pp.deliverables import (
    DeliverablesOptions,
    build_dynamic_model_deliverables,
    build_static_model_deliverables,
    resolve_deliverables_context,
    run_preflight_validation,
)
from quick_pp.scal import (
    brooks_corey_gas_oil_relperm,
    carlson_scanning_curve,
    compute_welge_diagnostics,
    corey_gas_oil_relperm,
    corey_relperm,
    craig_wettability_summary,
    evaluate_three_phase_grid,
    fit_endpoint_rock_quality_correlation,
    fit_land_trapping,
    fit_relperm,
    fit_relperm_by_rock_type,
    gas_water_relperm,
    generate_scal_uncertainty_cases,
    generate_sgof_table,
    generate_swgf_tables,
    generate_swof_table,
    killough_scanning_curve,
    land_trapped_saturation,
    let_gas_oil_relperm,
    predict_endpoint_from_correlation,
    rebase_relperm_curves,
    skjaeveland_imbibition_pc,
    three_phase_kro,
)


def test_gas_oil_models_and_sgof_phy03_normalization():
    """Verify Corey, Brooks-Corey, LET gas-oil models and PHY-03 endpoint normalization."""
    swirr, sgc, sorg = 0.15, 0.05, 0.15
    krg_max, krog_max = 0.82, 0.88
    sg_mob = 1.0 - swirr - sorg  # 0.70

    for model in ("corey", "brooks_corey", "let"):
        res = generate_sgof_table(
            n_points=21,
            model=model,
            swirr=swirr,
            sgc=sgc,
            sorg=sorg,
            krg_max=krg_max,
            krog_max=krog_max,
        )
        df = res["table"]
        sg = df["SG"].to_numpy(dtype=float)
        krg = df["KRG"].to_numpy(dtype=float)
        krog = df["KROG"].to_numpy(dtype=float)
        pcog = df["PCOG"].to_numpy(dtype=float)

        assert np.all(np.diff(sg) > 0), f"{model}: SG not strictly increasing"
        assert sg[0] == pytest.approx(0.0)
        assert sg[-1] == pytest.approx(1.0 - swirr, abs=1e-4)
        assert krg[0] == pytest.approx(0.0)
        assert krog[0] == pytest.approx(krog_max, abs=1e-4)
        assert pcog[0] == pytest.approx(0.0)
        assert np.all(np.diff(krg) >= -1e-6)
        assert np.all(np.diff(krog) <= 1e-6)
        assert np.all(np.diff(pcog) >= -1e-4)

        # PHY-03: krg hits krg_max at Sg = 1 - Swc - Sorg where krog reaches 0
        idx_mob = int(np.argmin(np.abs(sg - sg_mob)))
        assert sg[idx_mob] == pytest.approx(sg_mob, abs=1e-3)
        assert krg[idx_mob] == pytest.approx(krg_max, abs=1e-3)
        assert krog[idx_mob] == pytest.approx(0.0, abs=1e-5)

    # Direct model evaluators return valid gas fractional flow fg in [0, 1]
    sg_arr = np.linspace(0.0, 0.85, 25)
    for fn in (
        corey_gas_oil_relperm,
        brooks_corey_gas_oil_relperm,
        let_gas_oil_relperm,
    ):
        ev = fn(
            sg_arr, swirr=swirr, sgc=sgc, sorg=sorg, krg_max=krg_max, krog_max=krog_max
        )
        assert np.all((ev["fg"] >= 0.0) & (ev["fg"] <= 1.0))
        assert np.allclose(ev["sl"], 1.0 - sg_arr)


def test_gas_water_and_swcr_separation():
    """Verify Gas-Water tables and Swl vs Swcr separation in SWOF."""
    sw = np.linspace(0.15, 0.80, 30)
    rp = corey_relperm(sw, swirr=0.15, swcr=0.25, sor=0.20, krw_max=0.35, kro_max=0.90)
    # Water remains immobile up to Swcr = 0.25 while oil flows
    assert np.all(rp["krw"][sw <= 0.25 + 1e-9] == 0.0)
    assert rp["kro"][0] == pytest.approx(0.90)

    swof = generate_swof_table(swirr=0.15, swcr=0.25, sor=0.20)["table"]
    assert np.any(np.isclose(swof["SW"], 0.25, atol=1e-3))
    row_swcr = swof.iloc[int(np.argmin(np.abs(swof["SW"] - 0.25)))]
    assert row_swcr["KRW"] == pytest.approx(0.0)

    gw = gas_water_relperm(
        sw, model="let", swirr=0.15, sgr=0.20, krw_max=0.35, krg_max=0.85
    )
    assert np.allclose(gw["fw"] + gw["fg"], 1.0)
    swgf = generate_swgf_tables(swirr=0.15, sgr=0.20, krw_max=0.35, krg_max=0.85)
    assert "SWFN" in swgf["swgf_keyword"] and "SGFN" in swgf["swgf_keyword"]
    assert np.all(np.diff(swgf["swfn"]["SW"]) > 0)
    assert np.all(np.diff(swgf["sgfn"]["SG"]) > 0)


def test_multifluid_fitting_log_hybrid_and_rebasing():
    """Verify Linear/Log/Hybrid fitting for Gas-Oil & Water-Oil and PHY-04 base-perm rebasing."""
    sg = np.linspace(0.0, 0.70, 15)
    syn = corey_gas_oil_relperm(
        sg,
        swirr=0.15,
        sgc=0.05,
        sorg=0.15,
        krg_max=0.80,
        krog_max=0.90,
        ng=2.6,
        nog=2.2,
    )
    for obj in ("linear", "log", "hybrid"):
        fit = fit_relperm(
            sw=sg,
            sg=sg,
            krg=syn["krg"],
            krog=syn["krog"],
            model="corey",
            fluid_system="gas_oil",
            objective=obj,
            swirr=0.15,
            sgc=0.05,
            sorg=0.15,
        )
        assert fit["fluid_system"] == "gas_oil"
        assert fit["ng"] == pytest.approx(2.6, abs=0.15)
        assert fit["nog"] == pytest.approx(2.2, abs=0.15)
        assert fit["krg_max"] == pytest.approx(0.80, abs=0.03)
        assert fit["krog_max"] == pytest.approx(0.90, abs=0.03)
        assert fit["log_rmse_krg"] is not None

    # Base-permeability rebasing (PHY-04)
    rebased = rebase_relperm_curves(
        [0.0, 0.25, 1.0], base_perm_md=80.0, k_abs_md=100.0, base_perm_type="ko_swc"
    )
    assert rebased["applied"] is True
    assert rebased["factor"] == pytest.approx(0.8)
    assert rebased["kr"] == pytest.approx([0.0, 0.2, 0.8])

    # Pooled RT fit with mixed base perms emits warning when rebase_to_kabs=False
    sw_p = np.linspace(0.15, 0.80, 10)
    syn_ow = corey_relperm(
        sw_p, swirr=0.15, sor=0.20, krw_max=0.35, kro_max=0.90, nw=2.8, no=2.3
    )
    pooled = fit_relperm_by_rock_type(
        samples=[
            {
                "rt": "1",
                "label": "P1",
                "sw": sw_p.tolist(),
                "krw": syn_ow["krw"].tolist(),
                "kro": syn_ow["kro"].tolist(),
                "base_perm_type": "ko_swc",
                "base_perm_md": 80.0,
                "k_abs_md": 100.0,
                "method": "steady_state",
            },
            {
                "rt": "1",
                "label": "P2",
                "sw": sw_p.tolist(),
                "krw": (syn_ow["krw"] * 0.9).tolist(),
                "kro": (syn_ow["kro"] * 0.9).tolist(),
                "base_perm_type": "k_abs",
                "base_perm_md": 100.0,
                "k_abs_md": 100.0,
                "method": "unsteady_state",
            },
        ],
        model="corey",
        objective="hybrid",
        rebase_to_kabs=False,
    )
    assert len(pooled["fits"]["1"]["warnings"]) >= 2  # mixed base perm + mixed method


def test_welge_craig_three_phase_uncertainty_hysteresis_and_skjaeveland():
    """Verify Phase 2 & Phase 3 diagnostics, 3-phase models, P10/P90, Skjaeveland Pc, Land & ENDSCALE."""
    sw = np.linspace(0.15, 0.80, 41)
    rp = corey_relperm(
        sw,
        swirr=0.15,
        sor=0.20,
        krw_max=0.25,
        kro_max=0.90,
        nw=3.0,
        no=2.0,
        mu_w=0.5,
        mu_o=2.0,
    )
    w = compute_welge_diagnostics(
        sw, rp["krw"], rp["kro"], mu_disp=0.5, mu_displaced=2.0, sat_init=0.15
    )
    assert 0.15 < w["sw_f"] <= w["sw_avg_bt"] <= 0.80
    assert 0.0 < w["ed_bt"] <= 1.0
    assert w["mobility_ratio"] == pytest.approx((0.25 / 0.5) / (0.90 / 2.0), abs=0.02)

    cr = craig_wettability_summary(
        w["sat_crossover"], krw_at_sor=0.25, swirr=0.22, amott_index=-0.6
    )
    assert cr["craig_class"] == "Water-Wet"
    assert cr["lab_class"] == "Oil-Wet"
    assert cr["wettability_mismatch"] is True

    # 3-Phase boundary reduction check (Stone I, Stone II, Baker)
    swof = generate_swof_table(
        swirr=0.15, sor=0.20, krw_max=0.35, kro_max=0.90, drainage_to_sw1=True
    )["table"]
    sgof = generate_sgof_table(
        swirr=0.15, sgc=0.05, sorg=0.15, krg_max=0.85, krog_max=0.90
    )["table"]
    for m in ("stone1", "stone2", "baker"):
        # At Sg = 0, kro must equal KROW
        r_ow = three_phase_kro(swof["SW"], np.zeros(len(swof)), swof, sgof, model=m)
        assert np.allclose(r_ow["kro"], swof["KROW"], atol=1e-4)
        # At Sw = Swc, kro must equal KROG
        r_og = three_phase_kro(
            np.full(len(sgof), 0.15), sgof["SG"], swof, sgof, model=m
        )
        assert np.allclose(r_og["kro"], sgof["KROG"], atol=1e-4)
        grid = evaluate_three_phase_grid(swof, sgof, model=m, n_grid=12)
        assert grid["consistent"] is True

    # P10 / P50 / P90 ordering
    unc = generate_scal_uncertainty_cases(
        {
            "model": "corey",
            "swirr": 0.15,
            "sgc": 0.05,
            "sorg": 0.15,
            "krg_max": 0.85,
            "krog_max": 0.90,
            "ng": 2.5,
            "nog": 2.5,
        },
        fluid_system="gas_oil",
    )
    assert (
        unc["optimistic"]["sorg"] <= unc["base"]["sorg"] <= unc["pessimistic"]["sorg"]
    )
    assert (
        unc["optimistic"]["krg_max"]
        <= unc["base"]["krg_max"]
        <= unc["pessimistic"]["krg_max"]
    )

    # Skjaeveland negative imbibition Pc crossover
    sk = skjaeveland_imbibition_pc(
        np.linspace(0.15, 0.80, 41),
        swirr=0.15,
        sor=0.20,
        cw=2.0,
        aw=0.5,
        co=-2.0,
        ao=0.5,
    )
    assert sk["pc"][0] > 0.0 and sk["pc"][-1] < 0.0
    assert np.all(np.diff(sk["pc"]) <= 1e-9)
    assert sk["sw_crossover"] is not None and 0.15 < sk["sw_crossover"] < 0.80

    # Land trapping + Killough / Carlson scanning curves
    si = np.array([0.2, 0.4, 0.6, 0.8])
    st = land_trapped_saturation(si, land_c=1.8)
    lfit = fit_land_trapping(si, st)
    assert lfit["land_c"] == pytest.approx(1.8, abs=0.05)

    def drain_fn(s):
        return 0.85 * np.power(np.clip(s / 0.85, 0.0, 1.0), 2.5)

    def imb_fn(s):
        return 0.70 * np.power(np.clip((s - 0.30) / 0.55, 0.0, 1.0), 3.0)

    s_scan = np.linspace(0.0, 0.60, 20)
    k_kill = killough_scanning_curve(
        s_scan, 0.60, 0.25, drain_fn, imb_fn, s_max=0.85, s_trapped_max=0.30
    )
    k_carl = carlson_scanning_curve(s_scan, 0.60, 0.25, drain_fn)
    assert np.all(k_kill <= drain_fn(s_scan) + 1e-9)
    assert np.all(k_carl <= drain_fn(s_scan) + 1e-9)
    assert k_kill[0] == 0.0 and k_carl[0] == 0.0

    # ENDSCALE rock-quality correlation
    phi_s = np.array([0.12, 0.16, 0.20, 0.24, 0.28])
    k_s = np.array([2.0, 15.0, 80.0, 300.0, 1000.0])
    sor_s = 0.35 * np.power(np.sqrt(k_s / phi_s), -0.15)
    cfit = fit_endpoint_rock_quality_correlation(
        phi_s, k_s, sor_s, equation="rqi_power"
    )
    assert cfit["r2"] > 0.99
    pred_sor = predict_endpoint_from_correlation(phi_s, k_s, cfit)
    assert np.allclose(pred_sor, sor_s, atol=1e-3)


def test_db_multifluid_same_plug_and_legacy_sqlite_migration(tmp_path):
    """Verify legacy SQLite migration and storing both Water-Oil & Gas-Oil tests on the SAME plug."""
    db_path = tmp_path / "legacy_relperm.db"
    # Pre-create ONLY legacy relative_permeability and relperm_conditions tables lacking
    # fluid_system / mu_g_cp / swc_test; setup_db() creates the other tables and runs migrations.
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE relative_permeability (
            relperm_id INTEGER PRIMARY KEY AUTOINCREMENT,
            sample_id INTEGER NOT NULL,
            saturation REAL NOT NULL,
            kr REAL NOT NULL,
            phase TEXT NOT NULL,
            process TEXT NOT NULL DEFAULT 'drainage',
            method TEXT,
            UNIQUE(sample_id, phase, saturation, process)
        );
        CREATE TABLE relperm_conditions (
            condition_id INTEGER PRIMARY KEY AUTOINCREMENT,
            sample_id INTEGER NOT NULL UNIQUE,
            base_perm_md REAL,
            base_perm_type TEXT,
            mu_w_cp REAL,
            mu_o_cp REAL,
            temperature_c REAL,
            net_stress_psi REAL,
            amott_index REAL,
            usbm_index REAL,
            wettability TEXT,
            remarks TEXT
        );
        """
    )
    conn.commit()
    conn.close()

    prev_engine = DBConnector._engine
    prev_session = DBConnector._Session
    prev_pid = DBConnector._engine_pid
    prev_url = DBConnector._engine_url
    try:
        DBConnector._engine = None
        DBConnector._Session = None
        DBConnector._engine_pid = None
        DBConnector._engine_url = None
        connector = DBConnector(db_url=f"sqlite:///{db_path}")
        connector.setup_db()
        with connector.get_session() as session:
            proj = DBProject(session, name="SCAL_MF_TEST")
            session.flush()
            well = DBWell(session, project_id=proj.project_id, name="W-1", uwi="UWI-W1")
            session.flush()
            # Save BOTH water-oil and gas-oil curves on the exact same plug P-1 @ 2000.5m
            well.replace_scal_relperm_data(
                [
                    {
                        "sample_name": "P-1",
                        "depth": 2000.5,
                        "porosity": 0.21,
                        "permeability": 120.0,
                        "fluid_system": "water_oil",
                        "sw": 0.20,
                        "krw": 0.0,
                        "kro": 0.90,
                        "process": "imbibition",
                    },
                    {
                        "sample_name": "P-1",
                        "depth": 2000.5,
                        "fluid_system": "water_oil",
                        "sw": 0.50,
                        "krw": 0.12,
                        "kro": 0.30,
                        "process": "imbibition",
                    },
                    {
                        "sample_name": "P-1",
                        "depth": 2000.5,
                        "fluid_system": "water_oil",
                        "sw": 0.78,
                        "krw": 0.38,
                        "kro": 0.0,
                        "process": "imbibition",
                    },
                    {
                        "sample_name": "P-1",
                        "depth": 2000.5,
                        "fluid_system": "gas_oil",
                        "sg": 0.00,
                        "krg": 0.0,
                        "krog": 0.90,
                        "process": "drainage",
                    },
                    {
                        "sample_name": "P-1",
                        "depth": 2000.5,
                        "fluid_system": "gas_oil",
                        "sl": 0.65,
                        "krg": 0.28,
                        "krog": 0.22,
                        "process": "drainage",
                    },
                    {
                        "sample_name": "P-1",
                        "depth": 2000.5,
                        "fluid_system": "gas_oil",
                        "sg": 0.65,
                        "krg": 0.82,
                        "krog": 0.0,
                        "process": "drainage",
                    },
                ],
                append=False,
            )
            well.replace_relperm_conditions(
                [
                    {
                        "sample_name": "P-1",
                        "depth": 2000.5,
                        "fluid_system": "water_oil",
                        "base_perm_type": "ko_swc",
                        "base_perm_md": 108.0,
                        "mu_w_cp": 0.5,
                        "mu_o_cp": 1.8,
                    },
                    {
                        "sample_name": "P-1",
                        "depth": 2000.5,
                        "fluid_system": "gas_oil",
                        "mu_g_cp": 0.02,
                        "mu_o_cp": 1.8,
                        "swc_test": 0.20,
                    },
                ]
            )
            session.commit()

            rows = well.get_scal_relperm_data()
            wo_rows = [r for r in rows if r["fluid_system"] == "water_oil"]
            go_rows = [r for r in rows if r["fluid_system"] == "gas_oil"]
            assert len(wo_rows) == 3
            assert len(go_rows) == 3
            # Check Sl=0.65 was canonicalized to Sg=0.35
            assert any(abs(r["sg"] - 0.35) < 1e-4 for r in go_rows)
            conds = well.get_relperm_conditions()
            assert len(conds) == 2
            go_cond = next(c for c in conds if c["fluid_system"] == "gas_oil")
            assert go_cond["swc_test"] == pytest.approx(0.20)
            assert go_cond["mu_g_cp"] == pytest.approx(0.02)
    finally:
        if DBConnector._engine is not None and DBConnector._engine is not prev_engine:
            DBConnector._engine.dispose()
        DBConnector._engine = prev_engine
        DBConnector._Session = prev_session
        DBConnector._engine_pid = prev_pid
        DBConnector._engine_url = prev_url


def test_dynamic_deliverables_calibrated_sgof_and_gate03_phy02():
    """Verify saved Gas-Oil RT sets propagate to SGOF, PCOG couples to SHF, and P10/P90 decks build."""
    n = 30
    md = np.linspace(2500.0, 2514.5, n)
    df = pd.DataFrame(
        {
            "DEPTH": md,
            "TVD": md.copy(),
            "TVDSS": md - 30.0,
            "VSHALE": np.full(n, 0.10),
            "PHIE": np.full(n, 0.22),
            "PHIT": np.full(n, 0.24),
            "SWE": np.full(n, 0.20),
            "SWT": np.full(n, 0.25),
            "PERM": np.full(n, 180.0),
            "PERM_TRANS": np.full(n, 180.0),
            "ROCK_FLAG": np.ones(n, dtype=int),
            "SWIRR": np.full(n, 0.14),
            "ZONES": np.array(["Reservoir"] * n),
        }
    )
    well_bundle = {
        "name": "W1",
        "uwi": "UWI-W1",
        "depth_uom": "m",
        "header": {"df_elev": 30.0, "field": "GasOilField"},
        "config": {},
        "data": df,
        "formation_tops": pd.DataFrame([{"name": "Reservoir", "depth": 2500.0}]),
        "fluid_contacts": pd.DataFrame(),
        "perforations": pd.DataFrame(),
        "hole_sections": pd.DataFrame(),
        "mud_gas_peaks": pd.DataFrame(),
        "well_surveys": pd.DataFrame(),
        "pressure_tests": pd.DataFrame(),
        "core_data": {},
        "scal_pc": [],
    }
    proj_cfg = {
        "module_params": {
            "shf": {
                "all": {
                    "params": {
                        "shfParams": {
                            "modelType": "leverett_j",
                            "calibrationSource": "scal",
                            "fluidSystem": "oil",
                            "ift": 30.0,
                            "theta": 30.0,
                            "gw": 0.433,
                            "ghc": 0.320,
                            "fwl": 2500.0,
                            "fits": {
                                "1": {
                                    "a": 0.25,
                                    "b": -0.55,
                                    "sw_min": 0.14,
                                    "rmse": 0.03,
                                }
                            },
                        }
                    }
                }
            },
            "relperm": {
                "all": {
                    "params": {
                        "relperm_rt_sets": {
                            "1": {
                                "model": "corey",
                                "swirr": 0.14,
                                "sor": 0.22,
                                "krw_max": 0.36,
                                "kro_max": 0.88,
                                "nw": 2.7,
                                "no": 2.3,
                                "n_samples": 3,
                            }
                        },
                        "relperm_gas_oil_rt_sets": {
                            "1": {
                                "model": "let",
                                "swirr": 0.14,
                                "sgc": 0.04,
                                "sorg": 0.12,
                                "krg_max": 0.78,
                                "krog_max": 0.85,
                                "lg": 2.1,
                                "eg": 1.3,
                                "tg": 1.9,
                                "log": 2.2,
                                "eog": 1.4,
                                "tog": 1.8,
                                "n_samples": 2,
                            }
                        },
                        "relperm_sync_kro_endpoint": True,
                        "ift_og": 18.0,
                        "theta_og": 0.0,
                        "hysteresis_land_c": 2.1,
                    }
                }
            },
        }
    }
    ctx = resolve_deliverables_context(
        "GAS_OIL_TEST",
        "",
        [well_bundle],
        project_config=proj_cfg,
        options=DeliverablesOptions(
            unit_system="METRIC", include_uncertainty_scenarios=True
        ),
    )
    st = build_static_model_deliverables(ctx)
    bundle = build_dynamic_model_deliverables(ctx, st.shf_table_df)

    ep = bundle.endpoints_df.iloc[0]
    assert ep["RELPERM_SOURCE"] == "SCAL_RELPERM_MODULE"
    assert ep["SGOF_SOURCE"] == "SCAL_RELPERM_MODULE"
    assert ep["PCOG_SOURCE"] == "SHF_COUPLED_LEVERETT_J"
    # PHY-02 lock enforced: KROG(0) == KROW(Swl) == 0.88
    assert bundle.sgof_by_satnum[1]["KROG"].iloc[0] == pytest.approx(0.88, abs=1e-4)
    assert bundle.eclipse_swof_low_inc and bundle.eclipse_swof_high_inc
    assert bundle.eclipse_sgof_low_inc and bundle.eclipse_sgof_high_inc

    # GATE-03 must PASS
    report = run_preflight_validation(ctx, st, bundle)
    gate03 = next(c for c in report.checks if c.code == "GATE-03")
    assert gate03.status == "PASS"


def test_scal_fastapi_multifluid_endpoints():
    """Verify all new and extended /quick_pp/scal/* FastAPI endpoints."""
    client = TestClient(app)

    r_go = client.post(
        "/quick_pp/scal/relperm",
        json={
            "fluid_system": "gas_oil",
            "model": "let",
            "swirr": 0.15,
            "sgc": 0.05,
            "sorg": 0.15,
            "krg_max": 0.85,
            "krog_max": 0.90,
        },
    )
    assert r_go.status_code == 200
    body_go = r_go.json()
    assert body_go["fluid_system"] == "gas_oil"
    assert body_go["welge"]["sw_f"] is not None

    r_sgof = client.post(
        "/quick_pp/scal/sgof",
        json={
            "model": "brooks_corey",
            "swirr": 0.15,
            "sgc": 0.05,
            "sorg": 0.15,
            "krg_max": 0.80,
            "krog_max": 0.90,
            "lam": 2.2,
        },
    )
    assert r_sgof.status_code == 200
    assert "SGOF" in r_sgof.json()["sgof_keyword"]

    r_swgf = client.post(
        "/quick_pp/scal/swgf", json={"model": "corey", "swirr": 0.15, "sgr": 0.22}
    )
    assert r_swgf.status_code == 200
    assert "SWFN" in r_swgf.json()["swgf_keyword"]

    r_3p = client.post(
        "/quick_pp/scal/three_phase", json={"model": "baker", "n_grid": 10}
    )
    assert r_3p.status_code == 200
    assert r_3p.json()["consistent"] is True

    r_unc = client.post(
        "/quick_pp/scal/uncertainty",
        json={
            "fluid_system": "gas_oil",
            "rt_fit": {
                "model": "corey",
                "swirr": 0.15,
                "sgc": 0.05,
                "sorg": 0.15,
                "krg_max": 0.85,
                "krog_max": 0.90,
            },
        },
    )
    assert r_unc.status_code == 200
    assert "pessimistic" in r_unc.json()["envelopes"]

    r_hyst = client.post(
        "/quick_pp/scal/hysteresis",
        json={"land_c": 1.6, "model": "killough", "s_rev": 0.55},
    )
    assert r_hyst.status_code == 200
    assert r_hyst.json()["s_trapped"] > 0.0

    r_ep = client.post(
        "/quick_pp/scal/endpoint_correlation",
        json={
            "poro": [0.12, 0.18, 0.24],
            "perm": [5.0, 50.0, 400.0],
            "endpoint_vals": [0.30, 0.24, 0.18],
        },
    )
    assert r_ep.status_code == 200
    assert r_ep.json()["r2"] > 0.9
