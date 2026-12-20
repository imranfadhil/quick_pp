from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.app.backend.services.workspace import WorkspaceMultiWellVolumetricsRequest
from quick_pp.app.backend.utils import db as util_db
from quick_pp.database.models import Base
from quick_pp.database.objects import Project


@pytest.fixture
def test_setup(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    proj = Project(db_session=session, name="volumetrics_test_proj")
    proj.save()

    depths = np.linspace(2400.0, 2450.0, 50)
    # Well with interpreted curves (VCLAY, PHIT, SWT, SHF, PERM_TRANS)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "TVDSS": depths,
            "WELL_NAME": ["Well-1"] * len(depths),
            "VCLAY": [0.15] * len(depths),
            "PHIT": [0.22] * len(depths),
            "SWT": [0.35] * len(depths),
            "SHF": [0.25] * len(depths),
            "PERM_TRANS": [150.0] * len(depths),
            "ZONES": ["West Phalcon B"] * len(depths),
        }
    )
    proj.update_data(df, group_by="WELL_NAME")
    proj.save()

    @contextmanager
    def mock_get_db():
        yield session

    monkeypatch.setattr(db_service, "get_db", mock_get_db)
    monkeypatch.setattr(ws_service, "get_db", mock_get_db)
    monkeypatch.setattr(util_db, "get_db", mock_get_db)
    monkeypatch.setattr(
        ws_service, "_load_multi_well_dfs", lambda *a, **kw: [df.copy()]
    )

    return proj.project_id


def test_volumetrics_inherit_shf_contact_and_exported_format(test_setup):
    """Verify contact pickup, 4 rows (ALL, ROCK, RES, PAY), PHIT, PERM, and SW_SHF."""
    project_id = test_setup

    payload = {
        "sat_basis": "total",
        "cut_offs": {"VSHALE": 0.40, "PHIT": 0.05, "SWT": 0.80},
        "mode": "area",
        "compute_oil": False,
        "compute_gas": True,
        "contact_source": "inherit",
        "reservoir_type": "gas_only",
        "owc": None,
        "goc": None,
        "gwc": None,
        "contacts_by_zone": {},
        "saturation_method": "shf",
        "fwl_uncertainty": 5.0,
        "shf_params": {
            "fwl": 2430.0,
            "fwl_by_zone": {"West Phalcon B": 2425.0},
            "fluid_system": "gas_water",
            "a": 0.35,
            "b": -0.45,
            "swirr": 0.12,
        },
        "zones": ["West Phalcon B"],
        "n_samples": 500,
        "seed": 42,
    }

    req = WorkspaceMultiWellVolumetricsRequest(**payload)
    data = ws_service.workspace_multi_well_volumetrics(project_id, req)

    # 1. Verify contact inheritance
    contacts = data.get("contacts", {})
    assert contacts.get("source") == "Inherited from Step 5 SHF"
    assert contacts.get("gwc") in (2425.0, 2430.0) or contacts.get("fwl") == 2430.0

    # 2. Verify well summary contains 4 rows per zone (ALL, ROCK, RES, PAY)
    well_sum = data.get("well_summary", [])
    assert len(well_sum) == 4, f"Expected 4 cutoff rows, got {len(well_sum)}"

    flags = [r["flag"] for r in well_sum]
    assert flags == ["ALL", "ROCK", "RES", "PAY"]

    # 3. Verify single net and ntg columns exist and are consistent
    for r in well_sum:
        assert "net" in r
        assert "ntg" in r
        assert r["net"] > 0
        assert 0.0 <= r["ntg"] <= 1.0

    # 4. Verify PHIT is used
    for r in well_sum:
        assert "phit" in r
        assert r["phit"] > 0

    # 5. Verify PERM averaging is not zero
    for r in well_sum:
        assert "perm_geom" in r
        assert r["perm_geom"] > 0, (
            f"Expected non-zero perm_geom for {r['flag']}, got {r['perm_geom']}"
        )

    # 6. Verify sw_shf is populated when SHF is available
    for r in well_sum:
        assert "sw_shf" in r
        assert r["sw_shf"] is not None
        assert 0.0 < r["sw_shf"] <= 1.0

    # Verify curves used
    pay_row = [r for r in well_sum if r["flag"] == "PAY"][0]
    assert pay_row["curves_used"]["vsh"] == "VCLAY"
    assert pay_row["curves_used"]["phi"] == "PHIT"
    assert pay_row["curves_used"]["sw"] == "SHF"
    assert pay_row["curves_used"]["perm"] == "PERM_TRANS"


def test_volumetrics_log_average_curve_pickup(test_setup):
    """Verify that log_average saturation method picks up SWT and standard curves."""
    project_id = test_setup

    payload = {
        "sat_basis": "total",
        "cut_offs": {"VSHALE": 0.40, "PHIT": 0.05, "SWT": 0.80},
        "mode": "area",
        "compute_oil": True,
        "compute_gas": True,
        "contact_source": "inherit",
        "reservoir_type": "auto",
        "contacts_by_zone": {},
        "saturation_method": "log_average",
        "shf_params": {
            "fwl": 2440.0,
            "fluid_system": "oil_water",
        },
        "zones": ["West Phalcon B"],
        "n_samples": 500,
        "seed": 42,
    }

    req = WorkspaceMultiWellVolumetricsRequest(**payload)
    data = ws_service.workspace_multi_well_volumetrics(project_id, req)

    well_sum = data.get("well_summary", [])
    assert len(well_sum) == 4
    pay_row = [r for r in well_sum if r["flag"] == "PAY"][0]
    assert pay_row["curves_used"]["sw"] == "SWT"
    assert pay_row["net"] > 0
    assert pay_row["perm_geom"] > 0


def test_cutoffs_sensitivity_endpoint_and_return(test_setup):
    """Verify cutoffs_analysis returns sensitivity data and optimal cutoffs."""
    project_id = test_setup
    req = ws_service.WorkspaceMultiWellCutoffsSensitivityRequest(
        percentile=95.0, sat_basis="total"
    )
    sens = ws_service.workspace_multi_well_cutoffs_sensitivity(project_id, req)
    assert "optimal_cutoffs" in sens
    assert "vsh_sensitivity" in sens
    assert "phi_sensitivity" in sens
    assert "sw_sensitivity" in sens
    assert sens["optimal_cutoffs"]["vshale"] > 0
    assert sens["optimal_cutoffs"]["phit"] > 0
    assert sens["optimal_cutoffs"]["swt"] > 0
    assert len(sens["vsh_sensitivity"]) > 0
    assert len(sens["phi_sensitivity"]) > 0
    assert len(sens["sw_sensitivity"]) > 0


def test_single_well_cutoffs_sensitivity_endpoint(test_setup, monkeypatch):
    """Verify single-well cutoffs sensitivity endpoint returns PRMS optimal cutoffs and sweep curves."""
    project_id = test_setup
    depths = np.linspace(2400.0, 2450.0, 50)
    well_df = pd.DataFrame(
        {
            "DEPTH": depths,
            "WELL_NAME": ["Well-1"] * len(depths),
            "VCLAY": [0.15] * len(depths),
            "PHIT": [0.22] * len(depths),
            "SWT": [0.35] * len(depths),
            "ZONES": ["Zone A"] * len(depths),
        }
    )
    monkeypatch.setattr(
        ws_service, "_get_filtered_well_df", lambda *a, **kw: well_df.copy()
    )
    req = ws_service.WorkspaceWellCutoffsSensitivityRequest(
        percentile=95.0, sat_basis="total"
    )
    sens = ws_service.workspace_well_cutoffs_sensitivity(project_id, "Well-1", req)

    assert "optimal_cutoffs" in sens
    assert "vsh_sensitivity" in sens
    assert "phi_sensitivity" in sens
    assert "sw_sensitivity" in sens
    assert sens["percentile"] == 95.0
    assert sens["optimal_cutoffs"]["vshale"] > 0
    assert sens["optimal_cutoffs"]["phit"] > 0
    assert sens["optimal_cutoffs"]["swt"] > 0
    assert len(sens["vsh_sensitivity"]) > 0
    assert len(sens["phi_sensitivity"]) > 0
    assert len(sens["sw_sensitivity"]) > 0

    # Also verify workspace_reservoir_summary automatically attaches cutoffs_sensitivity
    res_req = ws_service.WorkspaceReservoirSummaryRequest(
        sat_basis="total",
        cut_offs={"VSHALE": 0.4, "PHIT": 0.05, "SWT": 0.8},
    )
    res_summary = ws_service.workspace_reservoir_summary(project_id, "Well-1", res_req)
    assert "cutoffs_sensitivity" in res_summary
    assert "optimal_cutoffs" in res_summary["cutoffs_sensitivity"]
    assert len(res_summary["cutoffs_sensitivity"]["vsh_sensitivity"]) > 0


def test_multi_well_ressum_sparse_tvd_and_unlogged_nan_preservation(
    test_setup, monkeypatch
):
    """Sparse TVD must not shadow complete TVDSS or blank out reservoir zones (e.g. 2-5-1).

    Also verifies that unlogged NaN intervals are not coerced to VCLAY=0/PHIT=0
    (preventing phantom ROCK net) and that ROCK cutoffs_applied matches flag_interval.
    """
    project_id = test_setup

    # 3 zones mimicking well 2-5-1:
    # - Shetland (3000..3099 m): partial TVD only in top 20 samples, unlogged NaN petrophysics
    # - Tarbert (3100..3109 m): TVD is NaN, TVDSS is complete, hydrocarbon pay
    # - Ness (3110..3129 m): TVD is NaN, TVDSS is complete, hydrocarbon pay
    n_shet = 100
    n_tarb = 20
    n_ness = 40
    md = np.concatenate(
        [
            np.linspace(3000.0, 3099.0, n_shet),
            np.linspace(3100.0, 3109.5, n_tarb),
            np.linspace(3110.0, 3129.5, n_ness),
        ]
    )
    tvdss = md * 0.98 - 25.0  # Complete directional-survey TVDSS
    tvd_sparse = np.full_like(md, np.nan)
    tvd_sparse[:20] = md[:20] * 0.98  # Sparse TVD only in part of Shetland

    vclay = np.concatenate(
        [
            np.full(n_shet, np.nan),  # Unlogged overburden
            np.full(n_tarb, 0.12),
            np.full(n_ness, 0.18),
        ]
    )
    phit = np.concatenate(
        [
            np.full(n_shet, np.nan),
            np.full(n_tarb, 0.22),
            np.full(n_ness, 0.20),
        ]
    )
    swt = np.concatenate(
        [
            np.full(n_shet, np.nan),
            np.full(n_tarb, 0.25),
            np.full(n_ness, 0.30),
        ]
    )
    perm = np.concatenate(
        [
            np.full(n_shet, np.nan),
            np.full(n_tarb, 180.0),
            np.full(n_ness, 120.0),
        ]
    )
    zones = np.array(
        ["Shetland"] * n_shet + ["Tarbert"] * n_tarb + ["Ness"] * n_ness, dtype=object
    )

    well_df = pd.DataFrame(
        {
            "DEPTH": md,
            "TVD": tvd_sparse,
            "TVDSS": tvdss,
            "WELL_NAME": ["2-5-1"] * len(md),
            "VCLAY": vclay,
            "PHIT": phit,
            "SWT": swt,
            "PERM_TRANS": perm,
            "ZONES": zones,
        }
    )
    monkeypatch.setattr(
        ws_service, "_load_multi_well_dfs", lambda *a, **kw: [well_df.copy()]
    )

    req = WorkspaceMultiWellVolumetricsRequest(
        sat_basis="total",
        cut_offs={"VSHALE": 0.564, "PHIT": 0.107, "SWT": 0.613},
        mode="area",
        compute_oil=True,
        compute_gas=False,
        contact_source="custom",
        reservoir_type="oil_only",
        owc=3200.0,
        saturation_method="log_average",
        n_samples=200,
        seed=42,
    )
    data = ws_service.workspace_multi_well_volumetrics(project_id, req)
    well_sum = data["well_summary"]

    by_zf = {(r["zone"], r["flag"]): r for r in well_sum}

    # Tarbert and Ness must have non-zero gross, net, phi, sw, perm across ALL/ROCK/RES/PAY
    for z in ("Tarbert", "Ness"):
        for flg in ("ALL", "ROCK", "RES", "PAY"):
            row = by_zf[(z, flg)]
            assert row["thickness_basis"] == "TVT"
            assert row["md_fallback"] is False
            assert row["gross"] > 0, f"{z} {flg} gross should be > 0"
            assert row["net"] > 0, f"{z} {flg} net should be > 0"
            assert row["ntg"] == pytest.approx(1.0, abs=1e-3)
            assert row["phit"] is not None and row["phit"] > 0.15
            assert row["sw"] is not None and row["sw"] < 0.4
            assert row["perm_geom"] is not None and row["perm_geom"] > 50.0
        assert by_zf[(z, "PAY")]["net_oil_pay"] > 0

    # ROCK cutoffs metadata must reflect VSH cutoff (matching flag_interval), not PHIT
    tarb_rock = by_zf[("Tarbert", "ROCK")]
    assert tarb_rock["vsh_cut"] == pytest.approx(0.564, abs=1e-4)
    assert tarb_rock["phi_cut"] is None
    assert "VSH <=" in tarb_rock["cutoffs_applied"]
    assert "PHIT" not in tarb_rock["cutoffs_applied"]

    # Unlogged Shetland must NOT fabricate ROCK/RES/PAY net from NaN->0 coercion
    assert by_zf[("Shetland", "ALL")]["gross"] > 90.0
    assert by_zf[("Shetland", "ROCK")]["net"] == 0.0
    assert by_zf[("Shetland", "RES")]["net"] == 0.0
    assert by_zf[("Shetland", "PAY")]["net"] == 0.0


def test_calc_reservoir_summary_per_zone_md_fallback_on_partial_tvd():
    """Zones missing TVD coverage fall back explicitly to MD instead of returning NaN."""
    from quick_pp.ressum import calc_reservoir_summary

    md_a = np.linspace(1000.0, 1009.0, 10)
    md_b = np.linspace(1010.0, 1029.0, 20)
    md = np.concatenate([md_a, md_b])
    tvd = np.concatenate([md_a * 0.8, np.full_like(md_b, np.nan)])
    n = len(md)

    res = calc_reservoir_summary(
        depth=md,
        vshale=np.full(n, 0.15),
        phit=np.full(n, 0.20),
        swt=np.full(n, 0.30),
        perm=np.full(n, 100.0),
        zones=np.array(["Zone_A"] * len(md_a) + ["Zone_B"] * len(md_b)),
        cutoffs={"VSHALE": 0.4, "PHIT": 0.08, "SWT": 0.7},
        tvd=tvd,
    )
    za_all = res[(res["zones"] == "Zone_A") & (res["flag"] == "all")].iloc[0]
    zb_all = res[(res["zones"] == "Zone_B") & (res["flag"] == "all")].iloc[0]
    zb_pay = res[(res["zones"] == "Zone_B") & (res["flag"] == "pay")].iloc[0]

    assert za_all["thickness_basis"] == "TVT"
    assert float(za_all["gross"]) == pytest.approx(7.2, abs=0.05)

    assert zb_all["thickness_basis"] == "MD"
    assert float(zb_all["gross"]) == pytest.approx(19.0, abs=0.05)
    assert float(zb_all["net"]) == pytest.approx(19.0, abs=0.05)
    assert float(zb_all["av_phit"]) == pytest.approx(0.20, abs=1e-3)

    assert zb_pay["thickness_basis"] == "MD"
    assert float(zb_pay["net"]) == pytest.approx(19.0, abs=0.05)
    assert float(zb_pay["av_swt"]) == pytest.approx(0.30, abs=1e-3)


def test_merged_df_fills_sparse_tvd_gaps_from_directional_survey(monkeypatch):
    """Sparse LAS TVD curve must not block directional-survey TVD/TVDSS gap-filling."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    from quick_pp.database.objects import Well

    proj = Project(db_session=session, name="sparse_tvd_survey_proj")
    proj.save()
    well_obj = Well(db_session=session, project_id=proj.project_id, name="2-5-1")
    well_obj.save()

    md = np.linspace(3000.0, 3150.0, 31)
    # Sparse TVD curve only populated at shallow depths; NaN across reservoir (3100..3150 m)
    tvd_sparse = np.where(md <= 3030.0, md * 0.96, np.nan)
    df = pd.DataFrame(
        {
            "DEPTH": md,
            "TVD": tvd_sparse,
            "WELL_NAME": ["2-5-1"] * len(md),
            "VCLAY": np.full(len(md), 0.15),
            "PHIT": np.full(len(md), 0.22),
            "SWT": np.full(len(md), 0.30),
            "PERM_TRANS": np.full(len(md), 120.0),
            "ZONES": np.where(md < 3100.0, "Shetland", "Tarbert"),
        }
    )
    proj.update_data(df, group_by="WELL_NAME")
    proj.save()

    # Attach directional survey covering full wellbore
    surveys_df = pd.DataFrame(
        {
            "md": [0.0, 1500.0, 3000.0, 3200.0],
            "inc": [0.0, 15.0, 20.0, 20.0],
            "azim": [0.0, 90.0, 90.0, 90.0],
        }
    )
    well = proj.get_well("2-5-1")
    well.add_well_surveys(surveys_df.to_dict(orient="records"))
    proj.save()

    @contextmanager
    def mock_get_db():
        yield session

    monkeypatch.setattr(db_service, "get_db", mock_get_db)
    db_service._merged_data_cache.clear()

    merged = db_service._get_merged_dataframe_sync(proj.project_id, "2-5-1")
    assert "TVD" in merged.columns
    assert "TVDSS" in merged.columns
    tarbert = merged[merged["DEPTH"] >= 3100.0]
    assert tarbert["TVD"].notna().all(), (
        "Survey must fill NaN TVD gaps in reservoir zone"
    )
    assert tarbert["TVDSS"].notna().all(), (
        "TVDSS must be populated from filled TVD across reservoir zone"
    )
    # Deviated well (inc=20 deg): TVT span must be strictly less than MD span
    tvt_span = float(tarbert["TVD"].max() - tarbert["TVD"].min())
    md_span = float(tarbert["DEPTH"].max() - tarbert["DEPTH"].min())
    assert 0.0 < tvt_span < md_span
