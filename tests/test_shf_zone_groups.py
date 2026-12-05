"""Unit tests for hydraulic zone grouping in multi-well SHF & FWL optimization."""

import numpy as np
import pandas as pd
import pytest

from quick_pp.app.backend.services.database import dataframe_to_records
from quick_pp.app.backend.services.workspace import (
    ShfZoneGroupSpec,
    _expand_shf_zone_group_maps,
)
from quick_pp.saturation import (
    effective_3phase_ghc_and_ift,
    extract_fluid_contacts_and_limits,
    optimize_fwl,
    predict_sw_shm,
)


def _make_synthetic_two_system_df() -> pd.DataFrame:
    """Create a 2-well, 3-zone synthetic dataset:
    - Upper System ("Upper Sand"): zones Z1 (1000-1035m, oil pay) + Z2 (1035-1070m, transition & water leg)
      True shared FWL = 1050.0 m TVDSS (Oil-Water).
    - Independent deeper zone Z3 (1200-1260m, Gas-Water):
      True independent FWL = 1235.0 m TVDSS.
    """
    rows = []
    shm_params = {"a": 0.25, "b": 0.55}
    for well_idx, wn in enumerate(["WELL-A", "WELL-B"]):
        offset = 0.0 if well_idx == 0 else 2.0
        # Z1 + Z2 share FWL = 1050 m (oil)
        depths_upper = np.arange(1000.0 + offset, 1070.0 + offset, 1.0)
        phit_u = np.full(len(depths_upper), 0.22)
        perm_u = np.full(len(depths_upper), 150.0)
        sw_u = predict_sw_shm(
            df=None,
            fwl=1050.0,
            model="leverett_j",
            shm_params=shm_params,
            depth=depths_upper,
            phit=phit_u,
            perm=perm_u,
            ift=30.0,
            theta=30.0,
            gw=1.05,
            ghc=0.78,
            unit="metric",
            clip=True,
        )
        for d, phi, k, sw in zip(depths_upper, phit_u, perm_u, sw_u, strict=True):
            rows.append(
                {
                    "WELL_NAME": wn,
                    "DEPTH": float(d),
                    "TVD": float(d),
                    "TVDSS": float(d),
                    "ZONES": "Z1" if d < 1035.0 else "Z2",
                    "PHIT": float(phi),
                    "PERM": float(k),
                    "VSH": 0.10,
                    "VSHALE": 0.10,
                    "SWT": float(sw),
                    "SW": float(sw),
                    "ROCK_FLAG": 1,
                }
            )

        # Z3 has its own deeper FWL = 1235 m (gas)
        depths_lower = np.arange(1200.0 + offset, 1260.0 + offset, 1.0)
        phit_l = np.full(len(depths_lower), 0.20)
        perm_l = np.full(len(depths_lower), 120.0)
        sw_l = predict_sw_shm(
            df=None,
            fwl=1235.0,
            model="leverett_j",
            shm_params=shm_params,
            depth=depths_lower,
            phit=phit_l,
            perm=perm_l,
            ift=70.0,
            theta=30.0,
            gw=1.05,
            ghc=0.15,
            unit="metric",
            clip=True,
        )
        for d, phi, k, sw in zip(depths_lower, phit_l, perm_l, sw_l, strict=True):
            rows.append(
                {
                    "WELL_NAME": wn,
                    "DEPTH": float(d),
                    "TVD": float(d),
                    "TVDSS": float(d),
                    "ZONES": "Z3",
                    "PHIT": float(phi),
                    "PERM": float(k),
                    "VSH": 0.10,
                    "VSHALE": 0.10,
                    "SWT": float(sw),
                    "SW": float(sw),
                    "ROCK_FLAG": 1,
                }
            )
    return pd.DataFrame(rows)


def test_optimize_fwl_with_zone_groups():
    df = _make_synthetic_two_system_df()
    zone_groups = [{"name": "Upper Sand", "zones": ["Z1", "Z2"], "fluid_system": "oil"}]
    res = optimize_fwl(
        df=df,
        depth_col="TVD",
        sw_col="SWT",
        model="leverett_j",
        shm_params={"a": 0.25, "b": 0.55},
        ift=30.0,
        theta=30.0,
        gw=1.05,
        ghc=0.78,
        ggas=0.15,
        ift_gas=70.0,
        fluid_system="auto",
        fluid_system_by_zone={"Z3": "gas"},
        zone_groups=zone_groups,
        solve_per_zone=True,
        solve_per_well=True,
        unit="metric",
    )

    fwl_by_group = res["fwl_by_group"]
    fwl_by_zone = res["fwl_by_zone"]
    zm = res["zone_metrics"]

    assert set(fwl_by_group.keys()) == {"Upper Sand", "Z3"}
    assert fwl_by_group["Upper Sand"] == pytest.approx(1050.0, abs=2.0)
    assert fwl_by_group["Z3"] == pytest.approx(1235.0, abs=2.0)
    # Member zones must inherit the group FWL identically
    assert fwl_by_zone["Z1"] == fwl_by_group["Upper Sand"]
    assert fwl_by_zone["Z2"] == fwl_by_group["Upper Sand"]
    assert fwl_by_zone["Z3"] == fwl_by_group["Z3"]

    assert len(zm) == 2
    upper_row = zm[zm["zone"] == "Upper Sand"].iloc[0]
    lower_row = zm[zm["zone"] == "Z3"].iloc[0]
    assert bool(upper_row["is_group"]) is True
    assert upper_row["member_zones"] == ["Z1", "Z2"]
    assert int(upper_row["wells_count"]) == 2
    assert upper_row["contact_type"] == "OWC"
    assert lower_row["contact_type"] == "GWC"

    # Phase 2 per-system diagnostic payloads
    sys_profiles = res["system_grid_profiles"]
    sys_well_metrics = res["system_well_metrics"]
    assert "Upper Sand" in sys_profiles and len(sys_profiles["Upper Sand"]) >= 20
    assert "Z3" in sys_profiles and len(sys_profiles["Z3"]) >= 20
    assert "Upper Sand" in sys_well_metrics and len(sys_well_metrics["Upper Sand"]) == 2
    assert all(
        "fwl_offset_from_system" in item for item in sys_well_metrics["Upper Sand"]
    )
    # Regression: dataframe_to_records must serialize list-valued member_zones & bool is_group cleanly
    zm_records = dataframe_to_records(zm.round(4))
    assert len(zm_records) == 2
    upper_rec = next(r for r in zm_records if r["zone"] == "Upper Sand")
    assert upper_rec["member_zones"] == ["Z1", "Z2"]
    assert upper_rec["is_group"] is True


def test_extract_fluid_contacts_brackets_across_grouped_zones():
    """Upper zone Z1 is oil-filled and lower zone Z2 is 100% water; grouping them
    should bracket ODT (in Z1) and WUT (in Z2) into a single system OWC + FWL."""
    rows = []
    for d in np.arange(1000.0, 1025.0, 1.0):
        rows.append(
            {
                "WELL_NAME": "WELL-A",
                "TVDSS": float(d),
                "ZONES": "Z1",
                "PHIT": 0.22,
                "VSH": 0.10,
                "SWT": 0.25,
            }
        )
    for d in np.arange(1025.0, 1050.0, 1.0):
        rows.append(
            {
                "WELL_NAME": "WELL-A",
                "TVDSS": float(d),
                "ZONES": "Z2",
                "PHIT": 0.22,
                "VSH": 0.10,
                "SWT": 0.98,
            }
        )
    df = pd.DataFrame(rows)

    contacts = extract_fluid_contacts_and_limits(
        df=df,
        fluid_system="oil",
        fwl_dict={"Upper Sand": 1026.0},
        zone_groups=[
            {"name": "Upper Sand", "zones": ["Z1", "Z2"], "fluid_system": "oil"}
        ],
    )

    assert not contacts.empty
    assert set(contacts["zone"].unique()) == {"Upper Sand"}
    types = set(contacts["contact_type"].unique())
    assert {"OUT", "ODT", "WUT", "OWC", "FWL"}.issubset(types)
    owc_depth = float(contacts[contacts["contact_type"] == "OWC"]["depth"].iloc[0])
    assert owc_depth == pytest.approx(1024.5, abs=0.5)
    fwl_remarks = str(contacts[contacts["contact_type"] == "FWL"]["remarks"].iloc[0])
    assert "Z1, Z2" in fwl_remarks


def test_expand_shf_zone_group_maps():
    groups = [
        ShfZoneGroupSpec(
            name="Main Stack",
            zones=["S1", "S2"],
            fluid_system="gas_oil_water",
            goc=1210.0,
        )
    ]
    fwl_map, fl_map, goc_map = _expand_shf_zone_group_maps(
        fwl_by_zone={"Main Stack": 1250.5, "S3": 1400.0},
        fluid_system_by_zone={"S3": "oil"},
        zone_groups=groups,
    )
    assert fwl_map["S1"] == 1250.5
    assert fwl_map["S2"] == 1250.5
    assert fwl_map["S3"] == 1400.0
    assert fl_map["Main Stack"] == "gas_oil_water"
    assert fl_map["S1"] == "gas_oil_water"
    assert fl_map["S2"] == "gas_oil_water"
    assert fl_map["S3"] == "oil"
    assert goc_map["Main Stack"] == 1210.0
    assert goc_map["S1"] == 1210.0
    assert goc_map["S2"] == 1210.0


def test_effective_3phase_ghc_continuity_and_stacking():
    fwl, goc = 1100.0, 1050.0
    gw, goil, ggas = 1.05, 0.78, 0.15
    depths = np.array([1000.0, 1050.0, 1075.0])
    ghc_eff, ift_eff = effective_3phase_ghc_and_ift(
        depths,
        fwl=fwl,
        goc=goc,
        gw=gw,
        goil=goil,
        ggas=ggas,
        ift_oil=30.0,
        ift_gas=70.0,
    )
    # Oil leg (z >= goc): exact oil properties
    assert ghc_eff[1] == pytest.approx(goil, abs=1e-6)
    assert ghc_eff[2] == pytest.approx(goil, abs=1e-6)
    assert ift_eff[1] == 30.0 and ift_eff[2] == 30.0
    # Gas cap (z = 1000 < goc = 1050): exact stacked buoyancy
    # (1100-1000)*(gw - ghc_eff) == (1100-1050)*(gw-goil) + (1050-1000)*(gw-ggas)
    lhs = (fwl - 1000.0) * (gw - ghc_eff[0])
    rhs = (fwl - goc) * (gw - goil) + (goc - 1000.0) * (gw - ggas)
    assert lhs == pytest.approx(rhs, abs=1e-6)
    assert ift_eff[0] == 70.0


def test_3phase_goc_contacts_and_per_system_mdt_tolerance():
    rows = []
    shm_params = {"a": 0.25, "b": 0.55}
    depths = np.arange(1000.0, 1080.0, 1.0)
    fwl_true, goc_true = 1060.0, 1025.0
    ghc_eff, ift_eff = effective_3phase_ghc_and_ift(
        depths,
        fwl=fwl_true,
        goc=goc_true,
        gw=1.05,
        goil=0.78,
        ggas=0.15,
        ift_oil=30.0,
        ift_gas=70.0,
    )
    sw = predict_sw_shm(
        df=None,
        fwl=fwl_true,
        model="leverett_j",
        shm_params=shm_params,
        depth=depths,
        phit=np.full(len(depths), 0.22),
        perm=np.full(len(depths), 150.0),
        ift=ift_eff,
        theta=30.0,
        gw=1.05,
        ghc=ghc_eff,
        unit="metric",
        clip=True,
    )
    for d, s in zip(depths, sw, strict=True):
        rows.append(
            {
                "WELL_NAME": "WELL-3P",
                "DEPTH": float(d),
                "TVD": float(d),
                "TVDSS": float(d),
                "ZONES": "Z_3P",
                "PHIT": 0.22,
                "PERM": 150.0,
                "VSH": 0.08,
                "VSHALE": 0.08,
                "SWT": float(s),
                "SW": float(s),
                "ROCK_FLAG": 1,
            }
        )
    df = pd.DataFrame(rows)

    res = optimize_fwl(
        df=df,
        depth_col="TVD",
        sw_col="SWT",
        model="leverett_j",
        shm_params=shm_params,
        ift=30.0,
        theta=30.0,
        gw=1.05,
        ghc=0.78,
        ggas=0.15,
        ift_gas=70.0,
        fluid_system="gas_oil_water",
        goc=goc_true,
        mdt_priors_by_zone={"Z_3P": {"fwl": 1061.0, "tolerance": 4.0}},
        mdt_penalty_weight=0.5,
        solve_per_zone=True,
        unit="metric",
    )
    zm_row = res["zone_metrics"].iloc[0]
    assert zm_row["fwl"] == pytest.approx(fwl_true, abs=2.0)
    assert zm_row["goc"] == pytest.approx(goc_true, abs=0.1)
    assert zm_row["mdt_fwl"] == pytest.approx(1061.0, abs=0.1)
    assert zm_row["mdt_tolerance"] == pytest.approx(4.0, abs=0.1)
    assert zm_row["fwl_reconciliation_diff"] is not None

    contacts = res["fluid_contacts"]
    ctypes = set(contacts["contact_type"].unique())
    assert {"GUT", "GDT", "GOC", "OUT", "ODT", "OWC", "WUT", "FWL"}.issubset(ctypes)
    goc_ext = float(contacts[contacts["contact_type"] == "GOC"]["depth"].iloc[0])
    assert goc_ext == pytest.approx(goc_true, abs=1.0)


def test_optimize_fwl_separates_same_zone_across_fault_blocks():
    """Verify same stratigraphic zone name ('Sand-A') in two different fault blocks solves
    two independent FWLs and preserves composite block::zone keys without collision."""
    from quick_pp.app.backend.services.workspace import (
        ShfZoneGroupSpec,
        _expand_shf_zone_group_maps,
        _lookup_shf_compartment_value,
    )

    shm_params = {"a": 0.25, "b": 0.55}
    rows = []
    for wn, fb, fwl_true, d0, d1 in (
        ("WELL-N", "Block-North", 1045.0, 1000.0, 1070.0),
        ("WELL-S", "Block-South", 1125.0, 1070.0, 1150.0),
    ):
        depths = np.arange(d0, d1, 1.0)
        sw = predict_sw_shm(
            df=None,
            fwl=fwl_true,
            model="leverett_j",
            shm_params=shm_params,
            depth=depths,
            phit=np.full(len(depths), 0.22),
            perm=np.full(len(depths), 120.0),
            ift=30.0,
            theta=30.0,
            gw=1.05,
            ghc=0.78,
            unit="metric",
            clip=True,
        )
        for d, s in zip(depths, sw, strict=True):
            rows.append(
                {
                    "WELL_NAME": wn,
                    "DEPTH": float(d),
                    "TVD": float(d),
                    "TVDSS": float(d),
                    "ZONES": "Sand-A",
                    "FAULT_BLOCK": fb,
                    "PRESSURE_SYSTEM": "Upper-Sys",
                    "PHIT": 0.22,
                    "PERM": 120.0,
                    "VSH": 0.08,
                    "VSHALE": 0.08,
                    "SWT": float(s),
                    "SW": float(s),
                    "ROCK_FLAG": 1,
                }
            )
    df = pd.DataFrame(rows)

    res = optimize_fwl(
        df=df,
        depth_col="TVD",
        sw_col="SWT",
        model="leverett_j",
        shm_params=shm_params,
        ift=30.0,
        theta=30.0,
        gw=1.05,
        ghc=0.78,
        solve_per_zone=True,
        zone_groups=[
            {
                "name": "Block-North · Upper-Sys",
                "zones": ["Sand-A"],
                "fault_block": "Block-North",
                "pressure_system": "Upper-Sys",
            },
            {
                "name": "Block-South · Upper-Sys",
                "zones": ["Sand-A"],
                "fault_block": "Block-South",
                "pressure_system": "Upper-Sys",
            },
        ],
        unit="metric",
    )

    zm = res["zone_metrics"]
    assert len(zm) == 2
    north_row = zm[zm["fault_block"] == "Block-North"].iloc[0]
    south_row = zm[zm["fault_block"] == "Block-South"].iloc[0]
    assert north_row["fwl"] == pytest.approx(1045.0, abs=2.5)
    assert south_row["fwl"] == pytest.approx(1125.0, abs=2.5)
    assert res["fwl_by_zone"]["Block-North::Sand-A"] == pytest.approx(1045.0, abs=2.5)
    assert res["fwl_by_zone"]["Block-South::Sand-A"] == pytest.approx(1125.0, abs=2.5)

    # Also verify _expand_shf_zone_group_maps + _lookup_shf_compartment_value keep them distinct
    fwl_map, _, _ = _expand_shf_zone_group_maps(
        fwl_by_zone={
            "Block-North · Upper-Sys": 1045.0,
            "Block-South · Upper-Sys": 1125.0,
        },
        fluid_system_by_zone=None,
        zone_groups=[
            ShfZoneGroupSpec(
                name="Block-North · Upper-Sys",
                zones=["Sand-A"],
                fault_block="Block-North",
                pressure_system="Upper-Sys",
            ),
            ShfZoneGroupSpec(
                name="Block-South · Upper-Sys",
                zones=["Sand-A"],
                fault_block="Block-South",
                pressure_system="Upper-Sys",
            ),
        ],
    )
    assert (
        _lookup_shf_compartment_value(fwl_map, "Sand-A", "Block-North", "Upper-Sys")
        == 1045.0
    )
    assert (
        _lookup_shf_compartment_value(fwl_map, "Sand-A", "Block-South", "Upper-Sys")
        == 1125.0
    )
