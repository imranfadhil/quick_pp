"""Shared in-memory workspace API test fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.main import app
from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.app.backend.utils import auth as auth_mod
from quick_pp.app.backend.utils.db import use_db_session_override
from quick_pp.database.models import Base
from quick_pp.database.objects import Project, Well


def build_workspace_client_and_project(monkeypatch):
    """Yield ``(TestClient, project_id)`` backed by an isolated in-memory SQLite session."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    proj = Project(db_session=session, name="workspace_test_proj")
    proj.save()

    depths = np.linspace(1000.0, 1009.0, 10)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "WELL_NAME": ["Well-A"] * 10,
            "GR": np.linspace(30.0, 110.0, 10),
            "NPHI": np.linspace(0.12, 0.28, 10),
            "RHOB": np.linspace(2.25, 2.55, 10),
            "RT": np.linspace(25.0, 4.0, 10),
            "DTC": np.linspace(62.0, 52.0, 10),
            "ZONES": ["Zone-1"] * 5 + ["Zone-2"] * 5,
            "CPORE": [
                0.22,
                np.nan,
                0.19,
                np.nan,
                0.17,
                np.nan,
                0.15,
                np.nan,
                0.13,
                np.nan,
            ],
            "CPERM": [
                150.0,
                np.nan,
                80.0,
                np.nan,
                40.0,
                np.nan,
                15.0,
                np.nan,
                5.0,
                np.nan,
            ],
        }
    )
    well_a = Well(
        db_session=session, project_id=proj.project_id, name="Well-A", uwi="WELL-A-1"
    )
    well_a.save()
    proj.update_data(df)
    proj.save()

    well_a.add_formation_tops(
        [{"name": "Zone-1", "depth": 1000.0}, {"name": "Zone-2", "depth": 1005.0}]
    )
    session.commit()

    # Also add an empty well to verify multi-well endpoints skip empty wells gracefully
    well_empty = Well(
        db_session=session, project_id=proj.project_id, name="Well-Empty", uwi="EMPTY-1"
    )
    well_empty.save()
    session.commit()

    class DummyCtx:
        def __init__(self, s):
            self._s = s

        def __enter__(self):
            return self._s

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(auth_mod, "bootstrap_default_admin", lambda: None)
    db_service.invalidate_well_cache()
    ws_service._batch_previews.clear()

    with use_db_session_override(lambda: DummyCtx(session)):
        client = TestClient(app)
        yield client, proj.project_id
    session.close()
    engine.dispose()
