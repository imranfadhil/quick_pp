"""API tests for /export/preflight and /export/deliverables endpoints & project config persistence."""

import io
import zipfile
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.services import database as db_service
from quick_pp.database.models import Base
from quick_pp.database.objects import Project


@pytest.fixture
def deliverables_db(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)

    @contextmanager
    def _fake_get_db():
        s = SessionLocal()
        try:
            yield s
            s.commit()
        finally:
            s.close()

    monkeypatch.setattr(db_service, "get_db", _fake_get_db)
    monkeypatch.setattr(db_service, "is_demo_mode", lambda: False)

    with _fake_get_db() as s:
        proj = Project(db_session=s, name="API_Deliv_Proj", description="API test")
        proj.save()
        depths = np.linspace(2500.0, 2530.0, 31)
        df = pd.DataFrame(
            {
                "WELL_NAME": "API-W1",
                "DEPTH": depths,
                "TVD": depths,
                "TVDSS": depths - 30.0,
                "VSHALE": np.full(31, 0.12),
                "PHIE": np.full(31, 0.21),
                "PHIT": np.full(31, 0.23),
                "SWE": np.concatenate([np.full(20, 0.22), np.full(11, 0.95)]),
                "SWT": np.concatenate([np.full(20, 0.28), np.full(11, 0.96)]),
                "PERM": np.full(31, 80.0),
                "PERM_TRANS": np.full(31, 120.0),
                "ROCK_FLAG": np.concatenate([np.full(15, 1), np.full(16, 2)]),
                "ZONES": ["Zone_A"] * 20 + ["Zone_B"] * 11,
            }
        )
        proj.read_dataframe(df)
        w = proj.get_well("API-W1")
        w.add_formation_tops(
            [{"name": "Zone_A", "depth": 2500.0}, {"name": "Zone_B", "depth": 2520.0}]
        )
        w.add_fluid_contacts(
            [
                {
                    "name": "FWL",
                    "depth": 2520.0,
                    "tvdss": 2490.0,
                    "contact_type": "FWL",
                    "zone": "Zone_A",
                }
            ]
        )
        proj.save()
        pid = int(proj.project_id)

    return pid, _fake_get_db


def test_preflight_and_deliverables_export_endpoints_with_persistence(deliverables_db):
    pid, get_db_fn = deliverables_db

    # 1. Run pre-flight with defaults (FIELD, positive_down)
    pre = db_service.preflight_project_deliverables(pid, payload={})
    assert pre["project_name"] == "API_Deliv_Proj"
    assert pre["unit_system"] == "FIELD"
    assert pre["tvdss_sign"] == "positive_down"
    assert pre["poro_sat_basis"] == "TOTAL"
    assert len(pre["validation"]["checks"]) == 10
    assert pre["scope"] == "project"
    assert pre["satnum_map"] == {"1": 1, "2": 2}
    assert len(pre["rt_satnum_rows"]) == 2

    # 2. Export Dynamic Model with RT lumping + ROCK cr + DST kh + persistence enabled
    resp = db_service.export_project_deliverables(
        pid,
        payload={
            "profile": "dynamic_model",
            "unit_system": "FIELD",
            "tvdss_sign": "positive_down",
            "satnum_mapping": {"1": 1, "2": 1},
            "rock_compressibility": [
                {
                    "rocknum": 1,
                    "label": "Core_Sand",
                    "p_ref": 3400.0,
                    "p_ref_uom": "psi",
                    "cr": 6.1e-6,
                    "cr_uom": "1/psi",
                    "source": "USER_LAB_CORE",
                }
            ],
            "dst_well_tests": [
                {
                    "well_name": "API-W1",
                    "interval": "Zone_A",
                    "kh_dst": 18000.0,
                    "kh_uom": "mD.ft",
                }
            ],
            "persist_settings": True,
        },
    )
    assert resp.status_code == 200
    assert "API_Deliv_Proj_Dynamic_Model_" in resp.headers.get(
        "Content-Disposition", ""
    )
    with zipfile.ZipFile(io.BytesIO(resp.body), "r") as zf:
        names = zf.namelist()
        assert any(n.endswith("08_dynamic_model/eclipse/SWOF.inc") for n in names)
        assert any(n.endswith("08_dynamic_model/eclipse/ROCK.inc") for n in names)
        assert any(
            n.endswith("08_dynamic_model/cmg/rockfluid_swt_slt.inc") for n in names
        )
        assert any(
            n.endswith("08_dynamic_model/API_Deliv_Proj_Dynamic_Model_Handover.xlsx")
            for n in names
        )
        swof_txt = zf.read(
            next(n for n in names if n.endswith("08_dynamic_model/eclipse/SWOF.inc"))
        ).decode("utf-8")
        assert "TABDIMS NTSFUN = 1" in swof_txt

    # 3. Verify settings were persisted in projects.config_data["deliverables"] and reloaded on next preflight
    pre2 = db_service.preflight_project_deliverables(pid, payload={})
    saved = pre2["saved_deliverables_config"]
    assert saved["satnum_mapping"] == {"1": 1, "2": 1}
    assert len(saved["dst_well_tests"]) == 1
    assert saved["rock_compressibility"][0]["cr"] == pytest.approx(6.1e-6)
    assert pre2["satnum_map"] == {"1": 1, "2": 1}

    # 4. Verify resource_assessment profile & prms_readiness on preflight
    assert "prms_readiness" in pre2
    assert pre2["prms_readiness"]["status"] in ("READY", "HCPT_ONLY")
    prms_resp = db_service.export_project_deliverables(
        pid,
        payload={
            "profile": "resource_assessment",
            "prms_classification": "RESERVES",
            "prms_subclass": "Justified for Development",
            "persist_settings": True,
        },
    )
    assert prms_resp.status_code == 200
    assert "API_Deliv_Proj_PRMS_Resource_Assessment_" in prms_resp.headers.get(
        "Content-Disposition", ""
    )
    with zipfile.ZipFile(io.BytesIO(prms_resp.body), "r") as zf:
        p_names = zf.namelist()
        assert any(
            n.endswith(
                "10_resource_assessment_prms/PRMS_Resource_Assessment_Summary.md"
            )
            for n in p_names
        )
        assert any(
            n.endswith(
                "10_resource_assessment_prms/API_Deliv_Proj_PRMS_Resource_Assessment.xlsx"
            )
            for n in p_names
        )

    # 5. Verify legacy GET /export remains 100% backward compatible
    legacy_resp = db_service.export_project_handover(
        project_id=pid, well_name=None, wells=None, include_las=True, include_excel=True
    )
    assert legacy_resp.status_code == 200
    assert "API_Deliv_Proj_Handover.zip" in legacy_resp.headers.get(
        "Content-Disposition", ""
    )
