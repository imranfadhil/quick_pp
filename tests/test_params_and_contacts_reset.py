from contextlib import contextmanager

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.app.backend.services.ancillary import delete_fluid_contacts_project
from quick_pp.app.backend.services.workspace import (
    WorkspaceModuleParamsEntry,
    WorkspaceModuleParamsRequest,
    WorkspaceWellConfigRequest,
    _ephemeral_well_configs,
    workspace_delete_project_module_params,
    workspace_delete_well_module_params,
    workspace_save_module_params,
    workspace_save_project_module_params,
    workspace_update_well_config,
)
from quick_pp.database.models import Base
from quick_pp.database.objects import Project, Well


@pytest.fixture
def test_db(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)

    @contextmanager
    def _get_test_db():
        session = Session()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    monkeypatch.setattr("quick_pp.app.backend.services.ancillary.get_db", _get_test_db)
    monkeypatch.setattr("quick_pp.app.backend.services.workspace.get_db", _get_test_db)
    monkeypatch.setattr(
        "quick_pp.app.backend.services.workspace.is_demo_mode", lambda: False
    )

    session = Session()
    proj = Project(db_session=session, name="test_reset_proj")
    proj.save()

    w1 = Well(db_session=session, project_id=proj.project_id, name="W-1", uwi="U-1")
    w1.save()

    # Add 1 manual contact and 2 auto contacts
    w1.add_fluid_contacts(
        [
            {
                "name": "OWC",
                "depth": 2400.0,
                "source": "Log Evaluation (Midpoint)",
                "contact_type": "OWC",
            },
            {
                "name": "ODT",
                "depth": 2390.0,
                "source": "Log Evaluation (Lowest proved oil)",
                "contact_type": "ODT",
            },
            {
                "name": "Manual_FWL",
                "depth": 2410.0,
                "source": "Handover Import",
                "contact_type": "FWL",
            },
        ]
    )

    yield {"session": session, "project_id": proj.project_id, "well_name": w1.name}


def test_delete_auto_fluid_contacts(test_db):
    pid = test_db["project_id"]

    # Delete auto-only contacts
    res = delete_fluid_contacts_project(project_id=pid, auto_only=True)
    assert res["deleted_count"] == 2
    assert "W-1" in res["wells_affected"]

    # Check remaining contacts in well
    session = test_db["session"]
    proj = Project.load(session, project_id=pid)
    w = proj.get_well("W-1")
    remaining = w.get_fluid_contacts().to_dict(orient="records")
    assert len(remaining) == 1
    assert remaining[0]["name"] == "Manual_FWL"


def test_project_module_params_delete(test_db):
    pid = test_db["project_id"]

    # Save 2 entries
    req = WorkspaceModuleParamsRequest(
        entries=[
            WorkspaceModuleParamsEntry(
                module="rock-typing",
                key="all",
                selection={"zones": None},
                label="All zones",
                params={"num_clusters": 3},
            ),
            WorkspaceModuleParamsEntry(
                module="swirr-corr",
                key="zone:A",
                selection={"zones": ["A"]},
                label="Zone A",
                params={"referencePcPsi": 100.0},
            ),
        ]
    )
    saved = workspace_save_project_module_params(pid, req)
    assert "rock-typing" in saved["module_params"]
    assert "swirr-corr" in saved["module_params"]

    # Delete specific module
    del_res = workspace_delete_project_module_params(pid, module="rock-typing")
    assert "rock-typing" not in del_res["module_params"]
    assert "swirr-corr" in del_res["module_params"]

    # Delete all remaining
    del_all = workspace_delete_project_module_params(pid)
    assert del_all["module_params"] == {}


def test_well_module_params_delete(test_db):
    pid = test_db["project_id"]
    wn = test_db["well_name"]

    req = WorkspaceModuleParamsRequest(
        entries=[
            WorkspaceModuleParamsEntry(
                module="litho-poro",
                key="well",
                selection={"zones": None},
                label="Whole well",
                params={"model": "ssc"},
            ),
            WorkspaceModuleParamsEntry(
                module="saturation",
                key="zone:A",
                selection={"zones": ["A"]},
                label="Zone A",
                params={"m": 2.0, "n": 2.0},
            ),
        ]
    )
    saved = workspace_save_module_params(pid, wn, req)
    assert "litho-poro" in saved["module_params"]
    assert "saturation" in saved["module_params"]

    # Delete saturation
    del_res = workspace_delete_well_module_params(pid, wn, module="saturation")
    assert "saturation" not in del_res["module_params"]
    assert "litho-poro" in del_res["module_params"]


def test_manual_overrides_persist_at_well_level_and_canonical_well_name(test_db):
    pid = test_db["project_id"]
    wn = test_db["well_name"]  # e.g. "W1" or "Well_1"
    # Build a delimiter/case variant that Project._find_orm_well matches
    canonical_variant = f"{wn.lower().replace('_', '-')}"
    if canonical_variant == wn:
        canonical_variant = f"{wn}_"

    litho_ov = [
        {
            "id": "ov-coal-1",
            "top": 2100.0,
            "bottom": 2108.0,
            "coalMode": "flag",
            "badholeMode": "keep",
            "enabled": True,
            "comment": "core verified seam",
        }
    ]
    sat_ov = [
        {
            "id": "ov-sat-1",
            "top": 2300.0,
            "bottom": 2350.0,
            "fluidType": "WATER",
            "swtMode": "force_water_leg",
            "enabled": True,
        }
    ]

    # 1. Direct well config persistence with canonical well name variant
    cfg_res = workspace_update_well_config(
        pid,
        canonical_variant,
        WorkspaceWellConfigRequest(
            extra={
                "litho_manual_overrides": litho_ov,
                "litho_bypass_manual_overrides": False,
            }
        ),
    )
    assert cfg_res["saved"] is True
    assert cfg_res["persisted"] is True

    # 2. Module params save under a zone key also syncs canonical well-level overrides
    mp_res = workspace_save_module_params(
        pid,
        canonical_variant,
        WorkspaceModuleParamsRequest(
            entries=[
                WorkspaceModuleParamsEntry(
                    module="saturation",
                    key="zone:ZoneA",
                    selection={
                        "zones": ["ZoneA"],
                        "min_depth": None,
                        "max_depth": None,
                    },
                    label="Zone ZoneA",
                    params={
                        "method": "archie",
                        "manualOverrides": sat_ov,
                        "bypassManualOverrides": False,
                    },
                )
            ]
        ),
    )
    assert mp_res["saved"] is True
    assert mp_res["persisted"] is True

    # 3. Simulate backend hard restart: clear ephemeral RAM cache and reload from DB
    _ephemeral_well_configs.clear()

    with ws_service.get_db() as session:
        proj = Project.load(session, project_id=pid)
        well = proj.get_well(wn)
        cfg = well._orm_well.config_data or {}
        assert cfg["litho_manual_overrides"] == litho_ov
        assert cfg["litho_bypass_manual_overrides"] is False
        assert cfg["saturation_manual_overrides"] == sat_ov
        assert cfg["saturation_bypass_manual_overrides"] is False
        assert "zone:ZoneA" in cfg["module_params"]["saturation"]

    # 4. Deleting module_params for saturation leaves well-level overrides intact
    del_res = workspace_delete_well_module_params(
        pid, canonical_variant, module="saturation"
    )
    assert del_res["persisted"] is True
    with ws_service.get_db() as session:
        proj = Project.load(session, project_id=pid)
        well = proj.get_well(wn)
        cfg = well._orm_well.config_data or {}
        assert cfg["saturation_manual_overrides"] == sat_ov
