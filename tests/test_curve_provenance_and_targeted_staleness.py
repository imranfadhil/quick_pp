"""Tests for canonical curve provenance (SSOT), unit compatibility checks,
and targeted physical downstream staleness in the lineage DAG.
"""

from __future__ import annotations

from contextlib import contextmanager

import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.main import app
from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services import provenance as prov_service
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.app.backend.utils import db as db_utils
from quick_pp.core.curve_provenance import (
    check_curve_unit_compatibility,
    public_provenance_view,
    record_curve_deletion,
    record_curve_provenance,
    record_curve_restore,
    seed_provenance_from_lineage,
)
from quick_pp.core.lineage_dag import get_downstream_curves
from quick_pp.database.models import Base, Curve
from quick_pp.database.objects import Project, Well


def _build_in_memory_session(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    session = session_factory()

    @contextmanager
    def _get_db():
        s = session_factory()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    monkeypatch.setattr(prov_service, "get_db", _get_db)
    monkeypatch.setattr(db_service, "get_db", _get_db)
    monkeypatch.setattr(ws_service, "get_db", _get_db)
    monkeypatch.setattr(db_utils, "get_db", _get_db)
    monkeypatch.setattr(ws_service, "is_demo_mode", lambda: False)
    db_service.invalidate_well_cache()
    ws_service._ephemeral_well_headers.clear()
    ws_service._ephemeral_well_configs.clear()
    return session


# ---------------------------------------------------------------------------
# 1. Targeted Physical Downstream Staleness (lineage_dag.py)
# ---------------------------------------------------------------------------


def test_targeted_staleness_resistivity_edit_only_flags_relevant_curves():
    available = [
        "DEPTH",
        "GR",
        "RHOB",
        "NPHI",
        "RT",
        "RT_ORI",
        "ILD",
        "LLD",
        "GR_ENV_CORR",
        "RT_ENV_CORR",
        "RHOB_ENV_CORR",
        "BADHOLE",
        "RHOB_RECON",
        "RHOB_HC",
        "NPHI_HC",
        "VSHALE",
        "VCLAY",
        "PHIT",
        "PHIE",
        "TOC",
        "SWT",
        "SWE",
        "BVW",
        "PERM",
        "ROCK_FLAG",
        "PAY_FLAG",
        "SW_UPSCALED",
        "SWOF",
    ]
    flagged = get_downstream_curves(["RT"], available)
    expected_stale = {
        "RT_ENV_CORR",
        "RHOB_HC",
        "NPHI_HC",
        "TOC",
        "SWT",
        "SWE",
        "BVW",
        "PERM",
        "ROCK_FLAG",
        "PAY_FLAG",
        "SW_UPSCALED",
        "SWOF",
    }
    assert set(flagged.keys()) == expected_stale
    # Lithology, porosity, GR/nuclear env corr, badhole, and raw/ORI backups stay fresh
    for unaffected in (
        "VSHALE",
        "VCLAY",
        "PHIT",
        "PHIE",
        "GR_ENV_CORR",
        "RHOB_ENV_CORR",
        "BADHOLE",
        "RHOB_RECON",
        "RT_ORI",
        "ILD",
        "LLD",
    ):
        assert unaffected not in flagged


def test_targeted_staleness_sonic_and_unmapped_raw_curves():
    available = [
        "GR",
        "DTC",
        "LLD",
        "GR_COPY",
        "GR_ENV_CORR",
        "DTC_RECON",
        "VSHALE",
        "VCLAY",
        "PHIT",
        "SWT",
        "TOC",
        "PAY_FLAG",
    ]
    # Sonic edit flags sonic recon, porosity, saturation, TOC, ressum — NOT Vshale/Vclay/GR env corr
    sonic_stale = get_downstream_curves(["DTC"], available)
    assert {"DTC_RECON", "PHIT", "SWT", "TOC", "PAY_FLAG"} == set(sonic_stale.keys())
    assert "VSHALE" not in sonic_stale
    assert "VCLAY" not in sonic_stale
    assert "GR_ENV_CORR" not in sonic_stale

    # Editing an unmapped vendor or scratch curve must NOT falsely stale anything
    assert get_downstream_curves(["LLD"], available) == {}
    assert get_downstream_curves(["GR_COPY"], available) == {}


# ---------------------------------------------------------------------------
# 2. Pure Curve Provenance SSOT & Unit Compatibility Helpers
# ---------------------------------------------------------------------------


def test_curve_provenance_lifecycle_preserves_lineage_and_handles_tombstones():
    lineage = [
        {
            "filename": "well_a.las",
            "source_mnemonic": "ILD",
            "source_unit": "OHMM",
            "stored_curve": "RT",
            "stored_unit": "ohm.m",
            "raw_curve": "ILD",
        }
    ]
    prov = seed_provenance_from_lineage(lineage)
    assert prov["RT"]["origin"] == "las_import"
    assert prov["RT"]["sources"] == ["ILD"]

    # Duplicate LLD -> RT with RT_ORI backup records LLD and remembers RT_ORI holds ILD
    prov = record_curve_provenance(
        prov,
        target_curve="RT",
        origin="duplicate",
        sources=["LLD"],
        operation="Duplicated from LLD",
        backup_curve="RT_ORI",
        curve_lineage=lineage,
    )
    assert prov["RT"]["origin"] == "duplicate"
    assert prov["RT"]["sources"] == ["LLD"]
    assert prov["RT"]["root_source"] == "LLD"
    assert prov["RT"]["backup_curve"] == "RT_ORI"
    assert prov["RT"]["backup_source"] == "ILD"
    assert len(prov["RT"]["history"]) == 2

    # Restoring RT from RT_ORI cleanly reverts provenance back to las_import(ILD)
    prov = record_curve_restore(prov, "RT", drop_ori=True, curve_lineage=lineage)
    assert prov["RT"]["origin"] == "las_import"
    assert prov["RT"]["sources"] == ["ILD"]
    assert prov["RT"]["backup_curve"] is None

    # Deleting RT tombstones LAS lineage so RT does NOT resurrect as ILD on public view
    prov = record_curve_deletion(prov, "RT", curve_lineage=lineage)
    pub = public_provenance_view(
        prov, curve_lineage=lineage, present_curves=["RT", "LLD"]
    )
    assert "RT" not in pub


def test_unit_compatibility_warns_without_blocking():
    ok = check_curve_unit_compatibility("LLD", "RT", "ohm.m")
    assert ok["compatible"] is True
    assert ok["warning"] is None

    cond = check_curve_unit_compatibility("CILD", "RT", "mS/m")
    assert cond["compatible"] is False
    assert "ohm.m" in cond["warning"]

    pct = check_curve_unit_compatibility("NPHI_PCT", "NPHI", "%")
    assert pct["compatible"] is False
    assert pct["suggested_scale"] == 0.01

    weird = check_curve_unit_compatibility("CUSTOM_R", "RT", "WEIRD_VENDOR_U")
    assert weird["compatible"] is False
    assert "WEIRD_VENDOR_U" in weird["warning"]


# ---------------------------------------------------------------------------
# 3. End-to-End FastAPI Integration: Duplicate / Rename / Restore / Save / Reload
# ---------------------------------------------------------------------------


def _seed_test_well(session):
    proj = Project(
        db_session=session, name="ProvProj", description="Curve provenance tests"
    )
    proj.save()
    df = pd.DataFrame(
        {
            "DEPTH": [1000.0, 1000.5, 1001.0, 1001.5],
            "GR": [40.0, 45.0, 50.0, 55.0],
            "ILD": [10.0, 12.0, 15.0, 18.0],
            "LLD": [20.0, 24.0, 30.0, 36.0],
            "RT": [10.0, 12.0, 15.0, 18.0],
            "VSHALE": [0.1, 0.15, 0.2, 0.25],
            "PHIT": [0.22, 0.21, 0.20, 0.19],
            "SWT": [0.30, 0.32, 0.35, 0.38],
            "PAY_FLAG": [1.0, 1.0, 1.0, 1.0],
        }
    )
    initial_lineage = [
        {
            "filename": "well_1.las",
            "source_mnemonic": "ILD",
            "source_unit": "OHMM",
            "stored_curve": "RT",
            "stored_unit": "ohm.m",
            "raw_curve": "ILD",
        }
    ]
    well = Well(
        db_session=session,
        project_id=proj.project_id,
        name="W-PROV-1",
        header_data={
            "curve_lineage": initial_lineage,
            "curve_units": {
                "ILD": "ohm.m",
                "LLD": "ohm.m",
                "RT": "ohm.m",
                "GR": "gAPI",
            },
        },
    )
    well.save()
    well.update_data(df)
    well._orm_well.header_data = {
        "curve_lineage": initial_lineage,
        "curve_units": {"ILD": "ohm.m", "LLD": "ohm.m", "RT": "ohm.m", "GR": "gAPI"},
    }
    # Stamp Curve.unit on DB rows to exercise unit propagation
    for c in well._orm_well.curves:
        if c.mnemonic in ("ILD", "LLD", "RT"):
            c.unit = "ohm.m"
        elif c.mnemonic == "GR":
            c.unit = "gAPI"
        c.is_stale = False
    session.commit()
    return proj, well, initial_lineage


def test_curve_edit_duplicate_rename_delete_restore_and_reload(monkeypatch):
    session = _build_in_memory_session(monkeypatch)
    proj, well, initial_lineage = _seed_test_well(session)
    client = TestClient(app)
    pid = proj.project_id
    wname = well.name

    # 1. Initial load reflects LAS import mapping (ILD -> RT)
    r0 = client.get(f"/quick_pp/workspace/projects/{pid}/wells/{wname}/bundle")
    assert r0.status_code == 200
    prov0 = r0.json()["header"]["curve_provenance"]
    assert prov0["RT"]["origin"] == "las_import"
    assert prov0["RT"]["sources"] == ["ILD"]

    # 2. Duplicate LLD -> RT with preserve_ori=True
    r_dup = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/{wname}/curve_edit",
        json={
            "action": "duplicate",
            "curve": "LLD",
            "target_curve": "RT",
            "preserve_ori": True,
            "save": True,
        },
    )
    assert r_dup.status_code == 200
    body_dup = r_dup.json()
    assert body_dup["ori_curve"] == "RT_ORI"
    assert body_dup["curve_provenance"]["RT"]["origin"] == "duplicate"
    assert body_dup["curve_provenance"]["RT"]["sources"] == ["LLD"]
    assert body_dup["curve_provenance"]["RT"]["backup_curve"] == "RT_ORI"
    assert body_dup["curve_provenance"]["RT"]["backup_source"] == "ILD"
    assert set(body_dup["stale_curves"]) == {"SWT", "PAY_FLAG"}

    # Verify DB stale flags: SWT & PAY_FLAG stale; VSHALE & PHIT NOT stale!
    db_curves = {
        c.mnemonic: c
        for c in session.scalars(
            select(Curve).filter_by(well_id=well._orm_well.well_id)
        ).all()
    }
    assert db_curves["SWT"].is_stale is True
    assert db_curves["PAY_FLAG"].is_stale is True
    assert db_curves["VSHALE"].is_stale is False
    assert db_curves["PHIT"].is_stale is False

    # Verify immutable curve_lineage was NOT mutated
    assert well._orm_well.header_data["curve_lineage"] == initial_lineage

    # 3. Reloading well (clearing ephemeral caches to simulate fresh server/browser reload)
    ws_service._ephemeral_well_headers.clear()
    ws_service._ephemeral_well_configs.clear()
    db_service.invalidate_well_cache()
    r_reload = client.get(f"/quick_pp/workspace/projects/{pid}/wells/{wname}/bundle")
    assert r_reload.status_code == 200
    prov_reload = r_reload.json()["header"]["curve_provenance"]
    assert prov_reload["RT"]["origin"] == "duplicate"
    assert prov_reload["RT"]["sources"] == ["LLD"]
    assert prov_reload["RT"]["backup_source"] == "ILD"

    # 4. Restore RT from RT_ORI (drop_ori=True) -> reverts provenance back to las_import(ILD)
    r_rest = client.post(
        f"/quick_pp/workspace/projects/{pid}/qaqc/reset",
        json={
            "action": "restore_ori",
            "well_names": [wname],
            "curves": ["RT"],
            "drop_ori": True,
            "save": True,
        },
    )
    assert r_rest.status_code == 200
    rest_prov = r_rest.json()["well_summaries"][0]["curve_provenance"]
    assert rest_prov["RT"]["origin"] == "las_import"
    assert rest_prov["RT"]["sources"] == ["ILD"]

    # 5. Delete RT, then rename LLD -> RT -> must show rename(LLD), never stale ILD
    r_del = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/{wname}/curve_edit",
        json={"action": "delete", "curve": "RT", "save": True},
    )
    assert r_del.status_code == 200
    assert "RT" not in r_del.json()["curve_provenance"]

    r_ren = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/{wname}/curve_edit",
        json={"action": "rename", "curve": "LLD", "target_curve": "RT", "save": True},
    )
    assert r_ren.status_code == 200
    ren_prov = r_ren.json()["curve_provenance"]
    assert ren_prov["RT"]["origin"] == "rename"
    assert ren_prov["RT"]["sources"] == ["LLD"]
    assert "LLD" not in ren_prov
    # Immutable curve_lineage still untouched!
    assert well._orm_well.header_data["curve_lineage"] == initial_lineage


def test_save_computed_and_multi_well_alias_overwrite_persist_provenance(monkeypatch):
    session = _build_in_memory_session(monkeypatch)
    proj, well, _ = _seed_test_well(session)
    client = TestClient(app)
    pid = proj.project_id
    wname = well.name

    # Preview-then-Save path via /save_computed persists pending splice provenance
    r_save = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/{wname}/save_computed",
        json={
            "module": "qaqc-edit",
            "depths": [1000.0, 1000.5, 1001.0, 1001.5],
            "curves": {"RT": [20.0, 24.0, 30.0, 36.0]},
            "curve_provenance": {
                "RT": {
                    "origin": "splice",
                    "sources": ["ILD", "LLD"],
                    "operation": "Splice (blend)",
                }
            },
        },
    )
    assert r_save.status_code == 200
    save_body = r_save.json()
    assert save_body["curve_provenance"]["RT"]["origin"] == "splice"
    assert save_body["curve_provenance"]["RT"]["sources"] == ["ILD", "LLD"]
    assert set(save_body["stale_curves"]) == {"SWT", "PAY_FLAG"}

    # Multi-well harmonize_aliases with overwrite_existing=True overwrites RT and preserves RT_ORI
    r_mw = client.post(
        f"/quick_pp/workspace/projects/{pid}/multi_well_qaqc/conditioning",
        json={
            "action": "harmonize_aliases",
            "well_names": [wname],
            "source_curve": "LLD",
            "target_curve": "RT",
            "overwrite_existing": True,
            "save": True,
        },
    )
    assert r_mw.status_code == 200
    assert r_mw.json()["updated_wells"] == 1
    assert r_mw.json()["changes"][0]["ACTION"] == "ALIAS_OVERWRITE"

    r_after = client.get(f"/quick_pp/workspace/projects/{pid}/wells/{wname}/bundle")
    assert r_after.status_code == 200
    after_prov = r_after.json()["header"]["curve_provenance"]
    assert after_prov["RT"]["origin"] == "alias_map"
    assert after_prov["RT"]["sources"] == ["LLD"]
    assert after_prov["RT"]["backup_curve"] == "RT_ORI"
