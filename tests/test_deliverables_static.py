"""Unit tests for Phase 1 Static Model Deliverables, UnitSpec, TVT Ressum, and Upscaling Bias QC."""

import io
import json
import zipfile

import lasio
import numpy as np
import pandas as pd
import pytest

from quick_pp.deliverables import (
    DeliverablesOptions,
    build_static_model_deliverables,
    get_unit_spec,
    resolve_deliverables_context,
    select_clean_cpi_columns,
)
from quick_pp.deliverables.units import BAR_TO_PSI, FT_TO_M, M_TO_FT, PSI_TO_BAR
from quick_pp.handover import build_handover_archive_bytes, inspect_handover_archive
from quick_pp.ressum import calc_reservoir_summary, calc_reservoir_summary_wide
from quick_pp.upscaling import compute_upscaling_bias_qc, upscale_logs


def _make_deviated_well_bundle(
    name: str = "DEV-1",
    n: int = 41,
    inclination_deg: float = 60.0,
) -> dict:
    """Create a 60-degree deviated well with pay zone (Zone_A) and water-leg sand (Zone_B)."""
    md = np.linspace(3000.0, 3020.0, n)  # 20 m MD
    cos_inc = np.cos(np.radians(inclination_deg))  # 0.5 -> 10 m TVT
    tvd = 2500.0 + (md - md[0]) * cos_inc
    datum_elev = 50.0
    tvdss = tvd - datum_elev

    # First half: oil pay (Sw=0.25, RT=1); second half: clean water leg (Sw=0.95, RT=2)
    half = n // 2
    zones = np.array(["Zone_A"] * half + ["Zone_B"] * (n - half))
    vsh = np.full(n, 0.12)
    phie = np.concatenate([np.full(half, 0.22), np.full(n - half, 0.20)])
    phit = phie + 0.03
    swe = np.concatenate([np.full(half, 0.25), np.full(n - half, 0.95)])
    swt = np.clip(swe * (phie / phit) + (phit - phie) / phit, 0.0, 1.0)
    perm_raw = np.full(n, 20.0)
    perm_trans = np.concatenate([np.full(half, 200.0), np.full(n - half, 120.0)])
    rock_flag = np.concatenate([np.full(half, 1), np.full(n - half, 2)])

    df = pd.DataFrame(
        {
            "DEPTH": md,
            "TVD": tvd,
            "TVDSS": tvdss,
            "GR": np.full(n, 40.0),
            "RHOB": np.full(n, 2.30),
            "NPHI": np.full(n, 0.24),
            "RT": np.concatenate([np.full(half, 35.0), np.full(n - half, 1.2)]),
            "VSHALE": vsh,
            "PHIE": phie,
            "PHIT": phit,
            "SWE": swe,
            "SWT": swt,
            "PERM": perm_raw,
            "PERM_TRANS": perm_trans,
            "ROCK_FLAG": rock_flag,
            "ZONES": zones,
        }
    )

    tops = pd.DataFrame(
        [
            {"name": "Zone_A", "depth": float(md[0])},
            {"name": "Zone_B", "depth": float(md[half])},
        ]
    )
    contacts = pd.DataFrame(
        [
            {
                "name": "FWL",
                "depth": float(md[half]),
                "tvdss": float(tvdss[half]),
                "contact_type": "FWL",
                "zone": "Zone_A",
            }
        ]
    )
    hole_sections = pd.DataFrame(
        [
            {
                "name": "8.5in",
                "top": 2900.0,
                "bottom": 3100.0,
                "bit_size": 8.5,
                "mud_type": "WBM",
                "mud_weight": 10.5,
                "bht": 95.0,
                "bht_depth": 3100.0,
                "rm": 0.15,
                "rm_temp": 25.0,
                "kcl_pct": 3.0,
                "barite": True,
            }
        ]
    )
    mud_gas = pd.DataFrame(
        [
            {
                "name": "Show-1",
                "depth": 3005.0,
                "tgas": 1200.0,
                "c1": 850.0,
                "c2": 150.0,
                "c3": 80.0,
            }
        ]
    )

    return {
        "name": name,
        "uwi": f"UWI-{name}",
        "depth_uom": "m",
        "header": {"df_elev": datum_elev, "field": "TestField"},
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
        "formation_tops": tops,
        "fluid_contacts": contacts,
        "perforations": pd.DataFrame(),
        "hole_sections": hole_sections,
        "mud_gas_peaks": mud_gas,
        "well_surveys": pd.DataFrame(),
        "pressure_tests": pd.DataFrame(),
        "core_data": {},
        "scal_pc": [],
    }


def test_unit_spec_field_default_and_metric_conversions():
    u_field = get_unit_spec()
    assert u_field.unit_system == "FIELD"
    assert u_field.tvdss_sign == "positive_down"
    assert u_field.depth_unit == "ft"
    assert u_field.pressure_unit == "psi"
    assert u_field.kh_unit == "mD.ft"
    assert u_field.convert_depth(100.0, source_uom="m") == pytest.approx(
        100.0 * M_TO_FT
    )
    assert u_field.format_tvdss(2500.0, source_uom="m") == pytest.approx(
        2500.0 * M_TO_FT
    )

    u_metric_petrel = get_unit_spec(unit_system="METRIC", tvdss_sign="negative_down")
    assert u_metric_petrel.depth_unit == "m"
    assert u_metric_petrel.pressure_unit == "bar"
    assert u_metric_petrel.kh_unit == "mD.m"
    assert u_metric_petrel.convert_depth(100.0, source_uom="ft") == pytest.approx(
        100.0 * FT_TO_M
    )
    assert u_metric_petrel.format_tvdss(2500.0, source_uom="m") == pytest.approx(
        -2500.0
    )
    assert u_metric_petrel.pressure_from_psi(1000.0) == pytest.approx(
        1000.0 * PSI_TO_BAR
    )
    assert u_metric_petrel.compressibility_from_inv_psi(5e-6) == pytest.approx(
        5e-6 * BAR_TO_PSI
    )


def test_tvt_ressum_deviated_well_and_water_leg_protection():
    w = _make_deviated_well_bundle()
    df = w["data"]
    cutoffs = w["config"]["ressum_cutoffs"]

    # Stacked summary with TVD -> gross should reflect ~5 m TVT per zone (not ~10 m MD)
    stacked = calc_reservoir_summary(
        depth=df["DEPTH"],
        vshale=df["VSHALE"],
        phit=df["PHIE"],
        swt=df["SWE"],
        perm=df["PERM_TRANS"],
        zones=df["ZONES"],
        cutoffs=cutoffs,
        tvd=df["TVD"],
    )
    za_pay = stacked[(stacked["zones"] == "Zone_A") & (stacked["flag"] == "pay")].iloc[
        0
    ]
    assert za_pay["gross"] < 6.0  # ~4.75 m TVT vs ~9.5 m MD
    assert za_pay["kh_sum"] > 0.0
    assert za_pay["hcpv_thickness"] > 0.0

    # Wide summary: Zone_A has Pay & Res; Zone_B (water leg) has NTG_RES == 1.0 and NTG_PAY == 0.0!
    wide = calc_reservoir_summary_wide(
        depth=df["DEPTH"],
        vshale=df["VSHALE"],
        phi=df["PHIE"],
        sw=df["SWE"],
        perm=df["PERM_TRANS"],
        zones=df["ZONES"],
        cutoffs=cutoffs,
        tvd=df["TVD"],
        tvdss=df["TVDSS"],
        well_name=w["name"],
        poro_sat_basis="EFFECTIVE",
    )
    row_a = wide[wide["ZONE"] == "Zone_A"].iloc[0]
    row_b = wide[wide["ZONE"] == "Zone_B"].iloc[0]

    assert row_a["THICKNESS_BASIS"] == "TVT"
    assert row_a["PORO_SAT_BASIS"] == "EFFECTIVE"
    assert row_a["GROSS_TVT"] < 6.0
    assert row_a["NTG_RES"] == pytest.approx(1.0)
    assert row_a["NTG_PAY"] == pytest.approx(1.0)
    assert row_a["PHIE_AVG"] == pytest.approx(0.22, abs=1e-3)
    assert row_a["SW_AVG"] == pytest.approx(0.25, abs=1e-3)
    assert row_a["KH_SUM"] > 0.0
    assert row_a["HCPV_THICKNESS"] > 0.0

    # Water leg protection: Net Reservoir stays active (NTG_RES=1.0, KH_SUM_RES>0), Net Pay is 0
    assert row_b["NTG_RES"] == pytest.approx(1.0)
    assert row_b["NTG_PAY"] == pytest.approx(0.0)
    assert row_b["KH_SUM_RES"] > 0.0
    assert row_b["KH_SUM"] == pytest.approx(0.0)


def test_upscaling_preserves_rock_flag_prefers_perm_trans_and_detects_bias():
    w = _make_deviated_well_bundle()
    df = w["data"]
    blk = upscale_logs(
        df,
        cell_size=2.0,
        by_zone=True,
        cutoffs=w["config"]["ressum_cutoffs"],
        poro_sat_basis="effective",
    )
    assert not blk.empty
    # Must preserve discrete ROCK_FLAG values (1 and 2), not overwrite with 0/1!
    assert {int(v) for v in blk["ROCK_FLAG"].dropna().unique()} == {1, 2}
    assert "NET_ROCK_FLAG" in blk.columns
    assert "NTG_RES" in blk.columns
    # Must prefer PERM_TRANS over PERM
    assert "PERM_TRANS" in blk.columns
    assert blk.loc[blk["ZONES"] == "Zone_A", "PERM_TRANS"].iloc[0] == pytest.approx(
        200.0
    )

    # Normal upscaling of uniform zones should PASS bias QC
    qc_ok = compute_upscaling_bias_qc(
        df,
        blk,
        phi_col="PHIE",
        sw_col="SWE",
        perm_col="PERM_TRANS",
        well_name=w["name"],
    )
    assert not qc_ok.empty
    assert (qc_ok["QC_STATUS"] == "PASS").all()

    # Artificially inflate blocked Sw by +0.06 s.u. -> must trigger FAIL!
    blk_biased = blk.copy()
    blk_biased["SWE"] = np.clip(blk_biased["SWE"] + 0.06, 0.0, 1.0)
    qc_fail = compute_upscaling_bias_qc(
        df,
        blk_biased,
        phi_col="PHIE",
        sw_col="SWE",
        perm_col="PERM_TRANS",
        well_name=w["name"],
    )
    assert (qc_fail["QC_STATUS"] == "FAIL").all()
    assert qc_fail["DELTA_SW_SU"].iloc[0] >= 0.05


def test_static_deliverables_and_handover_archive_profiles():
    w = _make_deviated_well_bundle()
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
                            "fwl": 2455.0,
                            "fits": {
                                "1": {
                                    "a": 0.25,
                                    "b": -0.55,
                                    "sw_min": 0.12,
                                    "rmse": 0.04,
                                },
                                "2": {
                                    "a": 0.40,
                                    "b": -0.45,
                                    "sw_min": 0.18,
                                    "rmse": 0.05,
                                },
                            },
                        }
                    }
                }
            }
        }
    }

    opts = DeliverablesOptions(
        profile="static_model",
        unit_system="FIELD",
        tvdss_sign="positive_down",
        curve_set="cpi_clean",
        include_qc_plots=True,
    )
    ctx = resolve_deliverables_context(
        project_name="Phase1_Field",
        project_description="Static handover test",
        wells_bundle=[w],
        project_config=proj_cfg,
        options=opts,
    )
    assert ctx.poro_sat_basis == "TOTAL"
    assert ctx.units.unit_system == "FIELD"

    clean_cols = select_clean_cpi_columns(w["data"], poro_sat_basis=ctx.poro_sat_basis)
    assert (
        "PHIT" in clean_cols and "PERM_TRANS" in clean_cols and "GR" not in clean_cols
    )

    static_bundle = build_static_model_deliverables(ctx)
    assert len(static_bundle.ressum_well_zone_df) == 2
    assert len(static_bundle.ressum_well_zone_rt_df) == 2
    assert len(static_bundle.shf_table_df) == 2
    assert static_bundle.shf_table_df["DEPTH_UOM"].iloc[0] == "ft"
    assert static_bundle.shf_table_df["FWL_TVDSS"].iloc[0] == pytest.approx(
        2455.0 * M_TO_FT, abs=0.05
    )
    assert "Standardized Basis: Total Porosity" in static_bundle.upscaling_qc_spec_md
    assert "NO `Sw` cutoff" in static_bundle.upscaling_qc_spec_md
    assert w["name"] in static_bundle.qc_plot_pngs
    assert static_bundle.qc_plot_pngs[w["name"]].startswith(b"\x89PNG")

    # Full archive export must remain backward compatible and include 07_static_model + mud gas + extended hole sections
    zip_bytes = build_handover_archive_bytes(
        project_name="Phase1_Field",
        project_description="Full test",
        wells_bundle=[w],
        project_config=proj_cfg,
        options=DeliverablesOptions(
            profile="full_handover",
            unit_system="FIELD",
            curve_set="cpi_clean",
            include_qc_plots=True,
        ),
    )
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = zf.namelist()
        assert any(
            n.endswith("07_static_model/reservoir_summary_well_zone.csv") for n in names
        )
        assert any(
            n.endswith("07_static_model/reservoir_summary_well_zone_rt.csv")
            for n in names
        )
        assert any(n.endswith("07_static_model/shf_parameters.csv") for n in names)
        assert any(
            n.endswith("07_static_model/Upscaling_and_QC_Spec.md") for n in names
        )
        assert any(n.endswith("07_static_model/blocked_well_logs.csv") for n in names)
        assert any(n.endswith("07_static_model/upscaling_bias_qc.csv") for n in names)
        assert any(
            n.endswith("07_static_model/blocked_las/DEV-1_blocked.las") for n in names
        )
        assert any(
            n.endswith("07_static_model/qc_plots/upscaling_qc_DEV-1.png") for n in names
        )
        assert any(n.endswith("04_core_and_pressure/mud_gas_peaks.csv") for n in names)

        # Verify clean CPI LAS excluded raw GR and embedded contract parameters
        las_entry = next(n for n in names if n.endswith("01_well_logs_las/DEV-1.las"))
        parsed_las = lasio.read(io.StringIO(zf.read(las_entry).decode("utf-8")))
        mnems = {c.mnemonic for c in parsed_las.curves}
        assert "PHIT" in mnems and "PERM_TRANS" in mnems and "GR" not in mnems
        assert parsed_las.params["PORO_SAT_BASIS"].value == "TOTAL"
        assert parsed_las.params["UNIT_SYSTEM"].value == "FIELD"

        # Verify Hole Sections include extended fields (BHT, KCL_PCT, BARITE)
        hs_entry = next(
            n for n in names if n.endswith("02_tops_and_contacts/hole_sections.csv")
        )
        hs_df = pd.read_csv(io.BytesIO(zf.read(hs_entry)))
        assert "BHT" in hs_df.columns and float(hs_df["BHT"].iloc[0]) == pytest.approx(
            95.0
        )
        assert "BARITE" in hs_df.columns

        # Verify manifest metadata
        man_entry = next(n for n in names if n.endswith("CPI_Parameters_Manifest.json"))
        man = json.loads(zf.read(man_entry).decode("utf-8"))
        assert man["unit_system"] == "FIELD"
        assert man["poro_sat_basis"] == "TOTAL"
        assert man["inventory_counts"]["mud_gas_peaks"] == 1

    # Inspecting the archive must NOT mistake *_blocked.las for an extra well
    preview = inspect_handover_archive(zip_bytes)
    assert preview["wells_count"] == 1
    assert preview["well_names"] == ["DEV-1"]
