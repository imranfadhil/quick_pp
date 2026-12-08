"""Unit tests for Phase 2 Dynamic Model Deliverables, Simulator Formatters, and Pre-Flight Gate Validators."""

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from quick_pp.deliverables import (
    DeliverablesOptions,
    build_dynamic_model_deliverables,
    build_static_model_deliverables,
    resolve_deliverables_context,
    run_preflight_validation,
)
from quick_pp.deliverables.units import BAR_TO_PSI, M_TO_FT, PSI_TO_BAR
from quick_pp.handover import build_handover_archive_bytes


def _make_rich_well_bundle(name: str = "SIM-1") -> dict:
    """Create a rich synthetic well with 3 RTs, core plugs (ambient + NOBP), MDT oil+water points, and SCAL Pc."""
    n = 61
    md = np.linspace(2400.0, 2460.0, n)  # 60 m
    tvd = md.copy()
    datum_elev = 40.0
    tvdss = (
        tvd - datum_elev
    )  # 2360 -> 2420 m TVDSS (FWL at 2400 m TVDSS -> 40 m oil column + 20 m water leg)

    zones = np.array(["Upper_Sand"] * 40 + ["Water_Leg"] * 21)
    # 3 Rock Types in reservoir: RT 1 (best), RT 2 (medium), RT 3 (tight)
    rt = np.array([1] * 20 + [2] * 20 + [3] * 21)
    phie = np.where(rt == 1, 0.24, np.where(rt == 2, 0.18, 0.14))
    phit = phie + 0.02
    # Core-calibrated k = a * phi^b (varies cleanly by RT)
    perm_trans = np.where(rt == 1, 250.0, np.where(rt == 2, 45.0, 4.0))
    swe = np.where(tvdss < 2400.0, np.where(rt == 1, 0.16, 0.28), 0.96)
    swt = np.clip(swe * (phie / phit) + (phit - phie) / phit, 0.0, 1.0)
    vsh = np.where(rt == 1, 0.08, np.where(rt == 2, 0.15, 0.22))

    # Sparse core plugs with NOBP stress ratio = 0.80 (CPERM = 0.80 * CPERM_AIR)
    cpore = np.full(n, np.nan)
    cperm = np.full(n, np.nan)
    cperm_air = np.full(n, np.nan)
    plug_idx = np.arange(2, n, 3)
    rng = np.random.default_rng(123)
    cpore[plug_idx] = np.clip(
        phie[plug_idx] + rng.normal(0, 0.015, size=len(plug_idx)), 0.05, 0.35
    )
    cperm[plug_idx] = 1e4 * (cpore[plug_idx] ** 3.2)
    cperm_air[plug_idx] = cperm[plug_idx] / 0.80

    df = pd.DataFrame(
        {
            "DEPTH": md,
            "TVD": tvd,
            "TVDSS": tvdss,
            "VSHALE": vsh,
            "PHIE": phie,
            "PHIT": phit,
            "SWE": swe,
            "SWT": swt,
            "PERM": perm_trans * 0.8,
            "PERM_TRANS": perm_trans,
            "ROCK_FLAG": rt,
            "CPORE": cpore,
            "CPERM": cperm,
            "CPERM_AIR": cperm_air,
            "ZONES": zones,
        }
    )

    # Synthetic MDT points in oil (0.32 psi/ft = 1.0499 psi/m) and water (0.433 psi/ft = 1.4206 psi/m)
    # Intersecting cleanly at TVDSS = 2400.0 m (P = 3500.0 psi)
    g_oil_m = 0.32 * M_TO_FT
    g_wat_m = 0.433 * M_TO_FT
    z_fwl_m = 2400.0
    p_fwl_psi = 3500.0
    mdt_rows = []
    for z_m in (2365.0, 2375.0, 2385.0, 2392.0):
        mdt_rows.append(
            {
                "depth": z_m + datum_elev,
                "tvdss": z_m,
                "pressure": p_fwl_psi + g_oil_m * (z_m - z_fwl_m),
                "pressure_uom": "psi",
                "fluid_type": "OIL",
                "test_quality": "VALID",
                "mobility": 50.0,
                "permeability": 120.0,
                "zone": "Upper_Sand",
            }
        )
    for z_m in (2405.0, 2410.0, 2415.0, 2418.0):
        mdt_rows.append(
            {
                "depth": z_m + datum_elev,
                "tvdss": z_m,
                "pressure": p_fwl_psi + g_wat_m * (z_m - z_fwl_m),
                "pressure_uom": "psi",
                "fluid_type": "WATER",
                "test_quality": "VALID",
                "mobility": 20.0,
                "permeability": 10.0,
                "zone": "Upper_Sand",
            }
        )

    scal_pc = [
        {
            "sample_name": "P1",
            "depth": 2410.0,
            "pc": 200.0,
            "sw": 0.15,
            "experiment_type": "micp",
            "cycle": "drainage",
        },
        {
            "sample_name": "P1",
            "depth": 2410.0,
            "pc": 80.0,
            "sw": 0.30,
            "experiment_type": "micp",
            "cycle": "drainage",
        },
        {
            "sample_name": "P1",
            "depth": 2410.0,
            "pc": 15.0,
            "sw": 0.65,
            "experiment_type": "micp",
            "cycle": "drainage",
        },
        {
            "sample_name": "P1",
            "depth": 2410.0,
            "pc": 4.0,
            "sw": 0.95,
            "experiment_type": "micp",
            "cycle": "drainage",
        },
        {
            "sample_name": "P1",
            "depth": 2410.0,
            "pc": 12.0,
            "sw": 0.50,
            "experiment_type": "micp",
            "cycle": "imbibition",
        },
    ]

    return {
        "name": name,
        "uwi": f"UWI-{name}",
        "depth_uom": "m",
        "header": {"df_elev": datum_elev, "field": "SimField"},
        "config": {
            "ressum_cutoffs": {
                "VSHALE": 0.40,
                "PHIE": 0.08,
                "PHIT": 0.08,
                "SWE": 0.65,
                "SWT": 0.65,
                "PERM": 0.1,
            }
        },
        "data": df,
        "formation_tops": pd.DataFrame(
            [
                {"name": "Upper_Sand", "depth": 2400.0},
                {"name": "Water_Leg", "depth": 2440.0},
            ]
        ),
        "fluid_contacts": pd.DataFrame(),
        "perforations": pd.DataFrame(),
        "hole_sections": pd.DataFrame(),
        "mud_gas_peaks": pd.DataFrame(),
        "well_surveys": pd.DataFrame(),
        "pressure_tests": pd.DataFrame(mdt_rows),
        "core_data": {},
        "scal_pc": scal_pc,
    }


def _make_shf_project_config(extra_deliverables: dict | None = None) -> dict:
    cfg = {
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
                            "fwl": 2400.0,
                            "fits": {
                                "1": {
                                    "a": 0.28,
                                    "b": -0.55,
                                    "sw_min": 0.12,
                                    "rmse": 0.03,
                                },
                                "2": {
                                    "a": 0.35,
                                    "b": -0.50,
                                    "sw_min": 0.16,
                                    "rmse": 0.04,
                                },
                                "3": {
                                    "a": 0.45,
                                    "b": -0.45,
                                    "sw_min": 0.22,
                                    "rmse": 0.05,
                                },
                            },
                        }
                    }
                }
            }
        },
        "deliverables": {
            "dst_well_tests": [
                {
                    "well_name": "SIM-1",
                    "interval": "Upper_Sand",
                    "kh_dst": 55000.0,
                    "kh_uom": "mD.ft",
                }
            ],
            "rock_compressibility": [
                {
                    "rocknum": 1,
                    "label": "Main_Sand",
                    "p_ref": 3500.0,
                    "p_ref_uom": "psi",
                    "cr": 5.2e-6,
                    "cr_uom": "1/psi",
                    "source": "USER_LAB_CORE",
                }
            ],
        },
    }
    if extra_deliverables:
        cfg["deliverables"].update(extra_deliverables)
    return cfg


def test_dynamic_satnum_lumping_shf_coupled_decks_and_unit_conversion():
    w = _make_rich_well_bundle()
    # Lump RT 2 and RT 3 into SATNUM 2 (total 2 SATNUMs)
    proj_cfg = _make_shf_project_config({"satnum_mapping": {1: 1, 2: 2, 3: 2}})

    # FIELD unit system (default)
    ctx_f = resolve_deliverables_context(
        "SimProj",
        "",
        [w],
        project_config=proj_cfg,
        options=DeliverablesOptions(unit_system="FIELD"),
    )
    st_f = build_static_model_deliverables(ctx_f, satnum_map={1: 1, 2: 2, 3: 2})
    dyn_f = build_dynamic_model_deliverables(ctx_f, shf_df=st_f.shf_table_df)

    assert dyn_f.satnum_map == {1: 1, 2: 2, 3: 2}
    assert sorted(dyn_f.swof_by_satnum.keys()) == [1, 2]
    assert "SATNUM" in ctx_f.wells[0].df.columns
    assert set(ctx_f.wells[0].df["SATNUM"].unique()) == {1, 2}
    assert dyn_f.has_imbibition is True
    assert "EHYSTR" in dyn_f.eclipse_ehystr_inc
    assert "TABDIMS NTSFUN = 2" in dyn_f.eclipse_swof_inc
    assert "UNIT SYSTEM: FIELD" in dyn_f.eclipse_swof_inc
    assert "*RPT 2" in dyn_f.cmg_rockfluid_inc
    assert "*SWT" in dyn_f.cmg_rockfluid_inc and "*SLT" in dyn_f.cmg_rockfluid_inc
    assert dyn_f.endpoints_df["PC_SOURCE"].iloc[0] == "SHF_COUPLED_LEVERETT_J"

    # EQUIL regression should recover FWL ~ 2400 m = 7874.02 ft TVDSS and separate OWC shallower by entry height
    eq_f = dyn_f.equil_df.iloc[0]
    assert eq_f["SOURCE"] == "FPT_REGRESSION"
    assert eq_f["FWL_TVDSS"] == pytest.approx(2400.0 * M_TO_FT, abs=1.0)
    assert eq_f["OWC_TVDSS"] <= eq_f["FWL_TVDSS"]
    assert eq_f["WATER_GRADIENT"] == pytest.approx(0.433, abs=0.005)
    assert eq_f["OIL_GRADIENT"] == pytest.approx(0.320, abs=0.005)
    assert "EQUIL" in dyn_f.eclipse_equil_inc

    # k-phi transforms: verify R^2 and NOBP stress factor ~ 0.80
    assert not dyn_f.k_phi_df.empty
    assert dyn_f.k_phi_df["STRESS_CORRECTION_FACTOR"].iloc[0] == pytest.approx(
        0.80, abs=0.01
    )
    assert dyn_f.k_phi_df["R2"].dropna().iloc[0] > 0.90

    # kh reconciliation: verify DST multiplier & fracture/high-perm diagnostic
    upper_kh = dyn_f.kh_reconciliation_df[
        dyn_f.kh_reconciliation_df["INTERVAL"] == "Upper_Sand"
    ].iloc[0]
    assert upper_kh["KH_LOG"] > 0
    assert upper_kh["KH_CORE"] > 0
    assert upper_kh["KH_MDT"] > 0
    assert upper_kh["KH_DST"] == pytest.approx(55000.0)
    assert upper_kh["DST_TO_LOG_MULTIPLIER"] > 2.0
    assert "fractures" in upper_kh["DIAGNOSTIC_NOTE"].lower()

    # METRIC unit system + negative_down TVDSS: Pc scales by PSI_TO_BAR, cr scales by BAR_TO_PSI, TVDSS negates
    ctx_m = resolve_deliverables_context(
        "SimProj",
        "",
        [w],
        project_config=proj_cfg,
        options=DeliverablesOptions(unit_system="METRIC", tvdss_sign="negative_down"),
    )
    st_m = build_static_model_deliverables(ctx_m, satnum_map={1: 1, 2: 2, 3: 2})
    dyn_m = build_dynamic_model_deliverables(ctx_m, shf_df=st_m.shf_table_df)

    pc_f_max = float(dyn_f.swof_by_satnum[1]["PCOW"].max())
    pc_m_max = float(dyn_m.swof_by_satnum[1]["PCOW"].max())
    assert pc_m_max == pytest.approx(pc_f_max * PSI_TO_BAR, rel=1e-2)
    assert dyn_m.equil_df["FWL_TVDSS"].iloc[0] == pytest.approx(-2400.0, abs=0.5)
    assert dyn_m.rock_comp_df["CR"].iloc[0] == pytest.approx(
        5.2e-6 * BAR_TO_PSI, rel=1e-3
    )
    assert "UNIT SYSTEM: METRIC" in dyn_m.eclipse_swof_inc


def test_preflight_validators_gates_and_4stage_reconciliation():
    w = _make_rich_well_bundle()
    proj_cfg = _make_shf_project_config()
    ctx = resolve_deliverables_context(
        "ValProj",
        "",
        [w],
        project_config=proj_cfg,
        options=DeliverablesOptions(unit_system="FIELD", poro_sat_basis="effective"),
    )
    st = build_static_model_deliverables(ctx)
    dyn = build_dynamic_model_deliverables(ctx, shf_df=st.shf_table_df)

    report = run_preflight_validation(ctx, st, dyn)
    by_code = {c.code: c for c in report.checks}

    assert by_code["GATE-01"].status == "PASS"  # EFFECTIVE basis matches micp SCAL
    assert by_code["GATE-02"].status == "PASS"  # Water leg retains NTG_RES > 0
    assert (
        by_code["GATE-03"].status == "PASS"
    )  # All SWOF/SGOF monotonic & valid endpoints
    assert by_code["GATE-05"].status == "PASS"  # 3 SATNUMs <= 6
    assert by_code["GATE-06"].status == "PASS"  # Valid EQUIL & TVD/TVDSS
    assert not report.reconciliation_df.empty
    for col in (
        "HCPV_LOG",
        "HCPV_SHF_FINE",
        "HCPV_SHF_BLOCKED",
        "HCPV_DYNAMIC_SWOF",
        "HCPV_DYNAMIC_JFUNC",
        "DELTA_CELL_THICKNESS_PCT",
        "DELTA_SATNUM_LUMPING_PD_PCT",
    ):
        assert col in report.reconciliation_df.columns

    # Test GATE-01 catches TOTAL basis vs MICP lab SCAL
    ctx_tot = resolve_deliverables_context(
        "ValProj",
        "",
        [w],
        project_config=proj_cfg,
        options=DeliverablesOptions(poro_sat_basis="total"),
    )
    st_tot = build_static_model_deliverables(ctx_tot)
    dyn_tot = build_dynamic_model_deliverables(ctx_tot, shf_df=st_tot.shf_table_df)
    rep_tot = run_preflight_validation(ctx_tot, st_tot, dyn_tot)
    assert {c.code: c for c in rep_tot.checks}["GATE-01"].status == "WARN"

    # Test GATE-02 catches Sw cutoff accidentally zeroing water-leg NTG_RES
    st.blocked_by_well[w["name"]]["NTG_RES"] = 0.0
    rep_wl = run_preflight_validation(ctx, st, dyn)
    assert {c.code: c for c in rep_wl.checks}["GATE-02"].status == "FAIL"

    # Test GATE-03 catches non-monotonic SWOF table
    dyn.swof_by_satnum[1].loc[2, "PCOW"] = dyn.swof_by_satnum[1].loc[0, "PCOW"] + 50.0
    rep_mono = run_preflight_validation(ctx, st, dyn)
    assert {c.code: c for c in rep_mono.checks}["GATE-03"].status == "FAIL"


def test_handover_zip_includes_dynamic_model_and_preflight():
    w = _make_rich_well_bundle()
    proj_cfg = _make_shf_project_config()

    zip_bytes = build_handover_archive_bytes(
        project_name="SimProj",
        project_description="Phase 2 integration",
        wells_bundle=[w],
        project_config=proj_cfg,
        options=DeliverablesOptions(profile="full_handover", unit_system="FIELD"),
    )
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = zf.namelist()
        for expected in (
            "05_scal_and_sim/eclipse_swof.inc",
            "06_summaries_and_audit/PreFlight_Gate_Checks.csv",
            "06_summaries_and_audit/Static_Dynamic_Reconciliation.csv",
            "08_dynamic_model/RT_to_SATNUM_Mapping.csv",
            "08_dynamic_model/SATNUM_Endpoints_ENDSCALE.csv",
            "08_dynamic_model/Fluid_Contacts_EQUIL.csv",
            "08_dynamic_model/k_phi_Transforms_by_RT.csv",
            "08_dynamic_model/Rock_Compressibility.csv",
            "08_dynamic_model/kh_Reconciliation.csv",
            "08_dynamic_model/eclipse/SWOF.inc",
            "08_dynamic_model/eclipse/SGOF.inc",
            "08_dynamic_model/eclipse/SWFN_SGFN_SOF3.inc",
            "08_dynamic_model/eclipse/JFUNC.inc",
            "08_dynamic_model/eclipse/ENDSCALE.inc",
            "08_dynamic_model/eclipse/EQUIL.inc",
            "08_dynamic_model/eclipse/ROCK.inc",
            "08_dynamic_model/eclipse/EHYSTR.inc",
            "08_dynamic_model/cmg/rockfluid_swt_slt.inc",
            "08_dynamic_model/cmg/rock_cpor.inc",
        ):
            assert any(n.endswith(expected) for n in names), (
                f"Missing {expected} in zip"
            )

        # 05_scal_and_sim/eclipse_swof.inc must now contain the calibrated 3-SATNUM deck
        legacy_swof = zf.read(
            next(n for n in names if n.endswith("05_scal_and_sim/eclipse_swof.inc"))
        ).decode("utf-8")
        assert "TABDIMS NTSFUN = 3" in legacy_swof
        assert "SHF_COUPLED_LEVERETT_J" in legacy_swof

        # Manifest embeds preflight_validation summary and satnum_map
        man = json.loads(
            zf.read(
                next(n for n in names if n.endswith("CPI_Parameters_Manifest.json"))
            ).decode("utf-8")
        )
        assert man["satnum_map"] == {"1": 1, "2": 2, "3": 3}
        assert man["preflight_validation"]["overall_status"] in ("PASS", "WARN", "FAIL")
        assert len(man["preflight_validation"]["checks"]) == 10


def test_quick_pp_positive_b_leverett_j_and_gate02_tight_water_leg():
    """Regression: quick_pp positive-b SHF (J = a * Swn^-b), g/cc densities, nested fits_swn,
    partial-RT fallback consistency, and tight water-leg cells not false-failing GATE-02.
    """
    w = _make_rich_well_bundle()
    # Make a few clean water-leg samples tight (PERM < 0.1 mD) so RES_FLAG=0 is legitimate
    df = w["data"]
    wl_mask = df["ZONES"] == "Water_Leg"
    wl_idx = df.index[wl_mask][:10]
    df.loc[wl_idx, "PERM_TRANS"] = 0.02
    df.loc[wl_idx, "PERM"] = 0.02
    w["config"]["ressum_cutoffs"] = {
        "VSHALE": 0.40,
        "PHIE": 0.08,
        "SWE": 0.65,
        "PERM": 0.1,
    }

    # Nested MultiWellShf schema: gw/ghc in g/cc, positive b (J = a * Swn^-b), RT 3 uncalibrated
    proj_cfg = {
        "module_params": {
            "shf": {
                "shfParams": {
                    "modelType": "leverett_j",
                    "calibrationSource": "scal",
                    "fluidSystem": "oil",
                    "ift": 30.0,
                    "theta": 30.0,
                    "gw": 1.03,
                    "ghc": 0.78,
                    "fwl": 2400.0,
                },
                "fits": {
                    "model": "leverett_j",
                    "j_sat_mode": "swn",
                    "fits_swn": {
                        "1": {"a": 0.25, "b": 1.2, "sw_min": 0.10, "rmse": 0.03},
                        "2": {"a": 0.35, "b": 1.3, "sw_min": 0.15, "rmse": 0.04},
                        # RT 3 intentionally uncalibrated (fallback Pc)
                    },
                },
            }
        }
    }

    ctx = resolve_deliverables_context(
        "BayanRepro",
        "",
        [w],
        project_config=proj_cfg,
        options=DeliverablesOptions(unit_system="FIELD"),
    )
    st = build_static_model_deliverables(ctx)
    dyn = build_dynamic_model_deliverables(ctx, shf_df=st.shf_table_df)

    # 1. Verify gw=1.03 g/cc was converted via *0.4335 (~0.4465 psi/ft), not *0.3048 (~0.314)
    assert st.shf_table_df["WATER_GRADIENT"].iloc[0] == pytest.approx(
        1.03 * 0.4335, abs=0.005
    )
    # Verify Petrel formula uses (a / J)^(1 / b) when b > 0
    assert "(0.25 / J)^(1 / 1.2)" in str(
        st.shf_table_df.loc[
            st.shf_table_df["ROCK_TYPE"] == 1, "FORMULA_EXPRESSION"
        ].iloc[0]
    )

    # 2. Verify positive-b generate_jfunc_table produces high Pc at Swl (not crushed to ~0)
    pc_sn1 = dyn.swof_by_satnum[1]["PCOW"].to_numpy()
    assert pc_sn1[0] > 5.0
    assert pc_sn1[-1] == 0.0
    assert np.all(np.diff(pc_sn1) <= 1e-6)

    # 3. Verify GATE-02 passes (tight water-leg cells do NOT falsely trigger Sw leakage)
    # and GATE-08 Static vs Dynamic JFUNC agrees closely (not exploding to 31,000%!)
    rep = run_preflight_validation(ctx, st, dyn)
    by_code = {c.code: c for c in rep.checks}
    assert by_code["GATE-02"].status == "PASS"
    assert by_code["GATE-03"].status == "PASS"
    rec_row = rep.reconciliation_df.iloc[0]
    assert rec_row["HCPV_SHF_FINE"] > 1.0
    assert rec_row["HCPV_DYNAMIC_SWOF"] > 1.0
    assert abs(rec_row["DELTA_STATIC_VS_JFUNC_PCT"]) < 10.0
    assert abs(rec_row["DELTA_STATIC_VS_SWOF_PCT"]) < 25.0
