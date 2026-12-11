"""End-to-end tests for the global Porosity–Saturation Basis Contract SSOT."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.main import app
from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.basis import (
    DEFAULT_PORO_SAT_BASIS,
    EFFECTIVE_BASIS,
    TOTAL_BASIS,
    basis_curve_names,
    extract_project_basis,
    get_basis_contract,
    native_saturation_basis,
    normalize_basis,
    parse_explicit_basis,
    resolve_basis_cutoffs,
)
from quick_pp.database import models as db_models
from quick_pp.database import objects as db_objects
from quick_pp.deliverables import DeliverablesOptions, resolve_deliverables_context


def test_basis_contract_core_defaults_and_strict_validation():
    assert DEFAULT_PORO_SAT_BASIS == "total"
    assert get_basis_contract() == TOTAL_BASIS
    assert get_basis_contract("total").phi_col == "PHIT"
    assert get_basis_contract("total").sw_col == "SWT"
    assert get_basis_contract("total").pseudo_j_pair == "phit_swt"
    assert get_basis_contract("effective") == EFFECTIVE_BASIS
    assert basis_curve_names(None) == ("PHIT", "SWT")
    assert basis_curve_names("effective") == ("PHIE", "SWE")

    assert native_saturation_basis("archie") == "total"
    assert native_saturation_basis("waxman_smits") == "total"
    assert native_saturation_basis("dual_water") == "total"
    assert native_saturation_basis("simandoux") == "effective"
    assert native_saturation_basis("indonesian") == "effective"

    assert parse_explicit_basis(None) is None
    assert parse_explicit_basis("auto") is None
    assert parse_explicit_basis("PHIT/SWT") == "total"
    assert parse_explicit_basis("phie_swe") == "effective"

    # Cross-basis mixing must always be rejected
    for bad_pair in ("phie_swt", "phie-swt", "PHIE/SWT", "phit_swe", "phit-swe"):
        with pytest.raises(ValueError, match="cross-basis"):
            normalize_basis(bad_pair)
        with pytest.raises(ValueError, match="cross-basis"):
            parse_explicit_basis(bad_pair)

    with pytest.raises(ValueError):
        normalize_basis("bogus", strict=True)


def test_basis_cutoffs_and_project_config_precedence():
    lib, phi, sw = resolve_basis_cutoffs(
        {"VSHALE": 0.4, "PHIT": 0.08, "SWT": 0.7}, "total"
    )
    assert (phi, sw) == ("PHIT", "SWT")
    assert lib == {"VSHALE": 0.4, "PHIT": 0.08, "SWT": 0.7}

    with pytest.raises(ValueError, match="do not match"):
        resolve_basis_cutoffs({"VSHALE": 0.4, "PHIE": 0.08, "SWE": 0.7}, "total")

    with pytest.raises(ValueError, match="do not match"):
        resolve_basis_cutoffs({"VSHALE": 0.4, "PHIT": 0.08, "SWT": 0.7}, "effective")

    assert extract_project_basis({}) == "total"
    assert (
        extract_project_basis({"deliverables": {"poro_sat_basis": "effective"}})
        == "effective"
    )
    assert (
        extract_project_basis(
            {
                "poro_sat_basis": "total",
                "deliverables": {"poro_sat_basis": "effective"},
            }
        )
        == "total"
    )


@pytest.fixture
def isolated_ssot_db(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    db_models.Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)

    @contextmanager
    def _test_get_db():
        session = SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    monkeypatch.setattr(db_service, "get_db", _test_get_db)
    monkeypatch.setattr(ws_service, "get_db", _test_get_db)
    monkeypatch.setattr(db_service, "is_demo_mode", lambda: False)
    monkeypatch.setattr(ws_service, "is_demo_mode", lambda: False)
    db_service._merged_data_cache.clear()
    ws_service._ephemeral_well_configs.clear()

    yield _test_get_db

    db_service._merged_data_cache.clear()
    ws_service._ephemeral_well_configs.clear()
    engine.dispose()


def test_project_basis_ssot_api_and_module_propagation(isolated_ssot_db):
    client = TestClient(app)

    # 1. Brand-new project defaults to TOTAL (PHIT/SWT)
    resp = client.post(
        "/quick_pp/database/projects",
        json={"name": "SSOT_Field", "description": "Global contract test"},
    )
    assert resp.status_code == 200, resp.text
    created = resp.json()
    pid = created["project_id"]
    assert created["poro_sat_basis"] == "total"

    # Seed one well with distinct PHIT/SWT and PHIE/SWE curves (HCPV-conserved)
    n = 40
    depths = np.linspace(2000.0, 2019.5, n)
    vclay = np.full(n, 0.20)
    phit = np.full(n, 0.25)
    phie = np.full(n, 0.18)
    swt = np.full(n, 0.44)
    # HCPV conserved: phit*(1-swt) = 0.14 -> swe = 1 - 0.14/0.18 = 0.2222
    swe = 1.0 - (phit * (1.0 - swt)) / phie
    well_df = pd.DataFrame(
        {
            "WELL_NAME": ["W-1"] * n,
            "DEPTH": depths,
            "TVD": depths,
            "TVDSS": depths - 25.0,
            "VCLAY": vclay,
            "VSHALE": vclay,
            "VSILT": np.full(n, 0.10),
            "PHIT": phit,
            "PHIE": phie,
            "SWT": swt,
            "SWE": swe,
            "PERM": np.full(n, 80.0),
            "PERM_TRANS": np.full(n, 95.0),
            "ZONES": ["RES_A"] * n,
        }
    )
    with isolated_ssot_db() as session:
        w_obj = db_objects.Well(session, project_id=pid, name="W-1", uwi="W-1")
        w_obj.save()
        proj = db_objects.Project.load(session, project_id=pid)
        proj.update_data(well_df)
        proj.save()

    # 2. Summary & basis endpoints report TOTAL (PHIT/SWT)
    sum_resp = client.get(f"/quick_pp/database/projects/{pid}/summary")
    assert sum_resp.status_code == 200
    assert sum_resp.json()["poro_sat_basis"] == "total"
    assert sum_resp.json()["basis_contract"]["phi_col"] == "PHIT"
    assert sum_resp.json()["basis_contract"]["sw_col"] == "SWT"

    basis_get = client.get(f"/quick_pp/database/projects/{pid}/basis")
    assert basis_get.status_code == 200
    assert basis_get.json()["poro_sat_basis"] == "total"

    # 3. Downstream endpoints inherit TOTAL automatically without passing sat_basis
    rs_tot = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/W-1/reservoir_summary",
        json={},
    )
    assert rs_tot.status_code == 200, rs_tot.text
    assert rs_tot.json()["sat_basis"] == "total"
    assert rs_tot.json()["porosity_curve"] == "PHIT"
    assert rs_tot.json()["saturation_curve"] == "SWT"

    perm_tot = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/W-1/permeability",
        json={"method": "timur", "swirr": 0.2},
    )
    assert perm_tot.status_code == 200, perm_tot.text
    assert perm_tot.json()["sat_basis"] == "total"
    assert perm_tot.json()["porosity_curve"] == "PHIT"
    perm_val_tot = float(np.nanmedian(perm_tot.json()["data"]["PERM"]))

    # 4. Forbidden cross-basis pair is rejected by PATCH /basis
    bad_patch = client.patch(
        f"/quick_pp/database/projects/{pid}/basis",
        json={"poro_sat_basis": "phie_swt"},
    )
    assert bad_patch.status_code == 400

    # 5. Flip global SSOT to EFFECTIVE (PHIE/SWE) -> all modules follow immediately
    ok_patch = client.patch(
        f"/quick_pp/database/projects/{pid}/basis",
        json={"poro_sat_basis": "effective"},
    )
    assert ok_patch.status_code == 200, ok_patch.text
    assert ok_patch.json()["poro_sat_basis"] == "effective"
    assert ok_patch.json()["phi_col"] == "PHIE"
    assert ok_patch.json()["sw_col"] == "SWE"

    rs_eff = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/W-1/reservoir_summary",
        json={},
    )
    assert rs_eff.status_code == 200, rs_eff.text
    assert rs_eff.json()["sat_basis"] == "effective"
    assert rs_eff.json()["porosity_curve"] == "PHIE"
    assert rs_eff.json()["saturation_curve"] == "SWE"

    perm_eff = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/W-1/permeability",
        json={"method": "timur", "swirr": 0.2},
    )
    assert perm_eff.status_code == 200, perm_eff.text
    assert perm_eff.json()["sat_basis"] == "effective"
    assert perm_eff.json()["porosity_curve"] == "PHIE"
    perm_val_eff = float(np.nanmedian(perm_eff.json()["data"]["PERM"]))
    # PHIE (0.18) < PHIT (0.25) so Timur permeability on effective basis is strictly lower
    assert perm_val_eff < perm_val_tot

    # Deliverables context honors project_config['poro_sat_basis'] == 'effective' even when opts='auto'
    ctx_eff = resolve_deliverables_context(
        project_name="SSOT_Field",
        project_description="",
        wells_bundle=[{"name": "W-1", "data": well_df}],
        project_config={"poro_sat_basis": "effective"},
        options=DeliverablesOptions(poro_sat_basis="auto"),
    )
    assert ctx_eff.poro_sat_basis == "EFFECTIVE"
    assert ctx_eff.primary_poro_name == "PHIE"
    assert ctx_eff.primary_sw_name == "SWE"

    # Deliverables preflight endpoint also resolves to EFFECTIVE from persisted project SSOT
    pf = client.post(
        f"/quick_pp/database/projects/{pid}/export/preflight",
        json={},
    )
    assert pf.status_code == 200, pf.text
    assert pf.json()["poro_sat_basis"] == "EFFECTIVE"
