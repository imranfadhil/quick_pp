"""Coverage for previously unexercised v1 API routes and core deliverables/subsurface modules.

Exercises:
- Modular v1 API routes (RBAC enforcement, happy paths, RFC 7807 / validation responses):
  - ``POST /api/v1/admin/cohorts/{cohort_id}/unfreeze``
  - ``POST /api/v1/admin/cohorts/{cohort_id}/batch-export``
  - ``POST /api/v1/admin/users/{user_id}/revoke-invite``
  - ``POST /api/v1/qaqc/projects/{project_id}/conditioning-audit``
  - ``POST /api/v1/qaqc/projects/{project_id}/kh-parity``
  - ``POST /api/v1/reports/projects/{project_id}/core-parity-figure``
  - ``POST /api/v1/projects/{project_id}/jobs/import-handover``
  - ``GET  /api/v1/projects/{project_id}/wells/{well_name}/workflow-basis``
- Core & deliverables modules:
  - Eclipse / CMG / Petrel ASCII formatters (with GATE-11 validation)
  - Transactional ``project_clone`` (clone + reset from template)
  - ``rock_physics.geophysics`` acoustic impedance & reflectivity
  - ``imputation`` physical bounds, gap classification, edge grading, and prediction
  - ``core_description`` rule-based parsing & ditto inheritance
"""

from __future__ import annotations

import io
import zipfile
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from quick_pp.core_description import (
    classify_core_descriptions,
    parse_core_description,
)
from quick_pp.database import models as db_models
from quick_pp.database.project_clone import clone_project, reset_project_from_template
from quick_pp.deliverables.formats.cmg import format_cmg_rock, format_cmg_swt_slt
from quick_pp.deliverables.formats.eclipse import format_sgof_inc, format_swof_inc
from quick_pp.deliverables.formats.petrel import (
    format_petrel_well_heads_ascii,
    format_petrel_well_tops_ascii,
    generate_petrel_import_guide_md,
)
from quick_pp.deliverables.units import UnitSpec
from quick_pp.deliverables.validators import validate_simulator_deck_ascii
from quick_pp.imputation import (
    classify_curve_gaps,
    get_physical_bounds,
    grade_edge_step,
    run_petrophysical_imputation,
)
from quick_pp.rock_physics.geophysics import (
    auto_identify_layers_from_seismic_trace,
    calculate_acoustic_impedance,
    calculate_reflectivity_from_layers,
)


def _seed_project_and_users(session):
    """Create admin, viewer, outsider, cohort, and a populated well in an isolated session."""
    from quick_pp.app.backend.utils.auth import create_jwt_token, hash_password

    now_iso = datetime.now(timezone.utc).isoformat()
    admin = db_models.User(
        username="v1_admin",
        email="v1_admin@quickpp.local",
        full_name="V1 Admin",
        hashed_password=hash_password("AdminPass@2026!"),
        role="admin",
        status="CONFIRMED",
        is_active=1,
        created_at=now_iso,
    )
    viewer = db_models.User(
        username="v1_viewer",
        email="v1_viewer@quickpp.local",
        full_name="V1 Viewer",
        hashed_password=hash_password("ViewerPass@2026!"),
        role="user",
        status="CONFIRMED",
        is_active=1,
        invite_token="pending-invite-token-xyz",
        invite_expires_at=(datetime.now(timezone.utc) + timedelta(days=3)).isoformat(),
        created_at=now_iso,
    )
    outsider = db_models.User(
        username="v1_outsider",
        email="v1_outsider@quickpp.local",
        full_name="V1 Outsider",
        hashed_password=hash_password("OutsiderPass@2026!"),
        role="user",
        status="CONFIRMED",
        is_active=1,
        created_at=now_iso,
    )
    session.add_all([admin, viewer, outsider])
    session.flush()

    cohort = db_models.Cohort(
        code="PETRO-301",
        name="Petrophysics Lab",
        is_archived=0,
        created_by=admin.user_id,
        created_at=now_iso,
    )
    session.add(cohort)
    session.flush()

    proj = db_models.Project(
        name="V1CoverageProj",
        description="Coverage verification project",
        cohort_id=cohort.cohort_id,
        is_locked=1,
        created_by=admin.user_id,
    )
    session.add(proj)
    session.flush()

    well = db_models.Well(
        project_id=proj.project_id,
        name="WELL-V1",
        uwi="UWI-V1-001",
        depth_uom="m",
        header_data={"df_elev": 25.0, "datum_unit": "m"},
    )
    session.add(well)
    session.flush()

    depths = [2000.0, 2001.0, 2002.0, 2003.0]
    curves_data = {
        "GR": ("gAPI", [45.0, 50.0, 65.0, 90.0]),
        "RHOB": ("g/cm3", [2.28, 2.30, 2.38, 2.48]),
        "NPHI": ("v/v", [0.24, 0.22, 0.19, 0.15]),
        "PHIE": ("v/v", [0.20, 0.18, 0.14, 0.08]),
        "PERM": ("mD", [120.0, 90.0, 40.0, 5.0]),
    }
    for mnem, (unit, vals) in curves_data.items():
        c = db_models.Curve(
            well_id=well.well_id, mnemonic=mnem, unit=unit, data_type="numeric"
        )
        session.add(c)
        session.flush()
        for d, v in zip(depths, vals, strict=True):
            session.add(
                db_models.CurveData(curve_id=c.curve_id, depth=d, value_numeric=v)
            )

    session.add(
        db_models.ProjectMember(
            project_id=proj.project_id, user_id=viewer.user_id, role="viewer"
        )
    )
    session.commit()

    return {
        "admin": admin,
        "viewer": viewer,
        "outsider": outsider,
        "cohort": cohort,
        "project": proj,
        "well": well,
        "admin_token": create_jwt_token(admin.user_id),
        "viewer_token": create_jwt_token(viewer.user_id),
        "outsider_token": create_jwt_token(outsider.user_id),
    }


def test_v1_admin_cohort_unfreeze_batch_export_and_revoke_invite(
    isolated_db_session, tmp_path, monkeypatch
):
    """Exercise /unfreeze, /batch-export, and /revoke-invite with RBAC checks."""
    from quick_pp.app.backend.main import app
    from quick_pp.app.backend.services import job_manager as jm_mod

    monkeypatch.setenv("QPP_JOBS_DIR", str(tmp_path / "jobs"))

    seeded = _seed_project_and_users(isolated_db_session)
    cid = seeded["cohort"].cohort_id
    viewer_id = seeded["viewer"].user_id
    client = TestClient(app)

    # 1. Outsider is rejected (403) on unfreeze & revoke-invite
    r_unfreeze_forbid = client.post(
        f"/api/v1/admin/cohorts/{cid}/unfreeze",
        headers={"Authorization": f"Bearer {seeded['outsider_token']}"},
    )
    assert r_unfreeze_forbid.status_code == 403

    r_revoke_forbid = client.post(
        f"/api/v1/admin/users/{viewer_id}/revoke-invite",
        headers={"Authorization": f"Bearer {seeded['viewer_token']}"},
    )
    assert r_revoke_forbid.status_code == 403

    # 2. Admin unfreezes cohort projects
    r_unfreeze = client.post(
        f"/api/v1/admin/cohorts/{cid}/unfreeze",
        headers={"Authorization": f"Bearer {seeded['admin_token']}"},
    )
    assert r_unfreeze.status_code == 200, r_unfreeze.text
    assert r_unfreeze.json()["is_locked"] is False
    assert r_unfreeze.json()["affected_projects"] == 1

    # 3. Admin revokes pending user invite token
    r_revoke = client.post(
        f"/api/v1/admin/users/{viewer_id}/revoke-invite",
        headers={"Authorization": f"Bearer {seeded['admin_token']}"},
    )
    assert r_revoke.status_code == 200, r_revoke.text
    isolated_db_session.refresh(seeded["viewer"])
    assert seeded["viewer"].invite_token is None
    assert seeded["viewer"].invite_expires_at is None

    # 4. Admin enqueues cohort batch export job (mocking enqueue to avoid background thread DB contention)
    monkeypatch.setattr(
        jm_mod.AsyncJobManager,
        "submit_task",
        lambda self, *, project_id, job_type, task_name, task_payload, **kw: {
            "job_id": "job_cohort_export_1",
            "job_type": job_type,
            "project_id": project_id,
            "status": "queued",
            "progress": 0,
            "stage": kw.get("initial_stage", ""),
        },
    )
    r_batch = client.post(
        f"/api/v1/admin/cohorts/{cid}/batch-export",
        headers={"Authorization": f"Bearer {seeded['admin_token']}"},
    )
    assert r_batch.status_code == 200, r_batch.text
    assert r_batch.json()["job_id"] == "job_cohort_export_1"
    assert r_batch.json()["job_type"] == "cohort_batch_export"


def test_v1_qaqc_workflow_basis_jobs_and_core_parity_figure(
    isolated_db_session, tmp_path, monkeypatch
):
    """Exercise conditioning-audit, kh-parity, workflow-basis, import-handover, and core-parity-figure."""
    from quick_pp.app.backend.api.v1.routers import reports as reports_router
    from quick_pp.app.backend.main import app
    from quick_pp.app.backend.services import job_manager as jm_mod

    monkeypatch.setenv("QPP_JOBS_DIR", str(tmp_path / "jobs"))

    seeded = _seed_project_and_users(isolated_db_session)
    pid = seeded["project"].project_id
    well_name = seeded["well"].name
    client = TestClient(app)

    # 1. Conditioning audit (viewer allowed, outsider blocked)
    r_audit_forbid = client.post(
        f"/api/v1/qaqc/projects/{pid}/conditioning-audit",
        json={},
        headers={"Authorization": f"Bearer {seeded['outsider_token']}"},
    )
    assert r_audit_forbid.status_code == 403

    r_audit = client.post(
        f"/api/v1/qaqc/projects/{pid}/conditioning-audit",
        json={"curves": ["GR", "RHOB"]},
        headers={"Authorization": f"Bearer {seeded['viewer_token']}"},
    )
    assert r_audit.status_code == 200, r_audit.text
    assert "wells" in r_audit.json()

    # 2. Multi-well kh parity
    r_kh = client.post(
        f"/api/v1/qaqc/projects/{pid}/kh-parity",
        json={"wells": [well_name], "perm_curve": "PERM"},
        headers={"Authorization": f"Bearer {seeded['viewer_token']}"},
    )
    assert r_kh.status_code == 200, r_kh.text
    assert "field_summary" in r_kh.json() and "tests" in r_kh.json()

    # 3. Single-well workflow-basis provenance summary
    r_basis = client.get(
        f"/api/v1/projects/{pid}/wells/{well_name}/workflow-basis",
        headers={"Authorization": f"Bearer {seeded['viewer_token']}"},
    )
    assert r_basis.status_code == 200, r_basis.text
    basis_body = r_basis.json()
    assert basis_body["well_name"] == well_name
    assert "stages" in basis_body

    # 4. Core-parity publication SVG endpoint (stub process pool worker for fast unit check)
    async def _fake_svg_worker(*_args, **_kwargs):
        return b'<svg xmlns="http://www.w3.org/2000/svg"><g id="core-parity"/></svg>'

    monkeypatch.setattr(reports_router, "async_run_in_report_pool", _fake_svg_worker)
    r_svg = client.post(
        f"/api/v1/reports/projects/{pid}/core-parity-figure",
        json={"parity_result": {"wells": [], "summary": {}}},
        headers={"Authorization": f"Bearer {seeded['viewer_token']}"},
    )
    assert r_svg.status_code == 200, r_svg.text
    assert r_svg.headers["content-type"].startswith("image/svg+xml")
    assert b"<svg" in r_svg.content

    # 5. Async import-handover requires editor role (viewer -> 403; admin -> queued)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("manifest.json", '{"version": 1}')
    zip_bytes = buf.getvalue()

    r_imp_forbid = client.post(
        f"/api/v1/projects/{pid}/jobs/import-handover",
        files={"file": ("handover.zip", zip_bytes, "application/zip")},
        headers={"Authorization": f"Bearer {seeded['viewer_token']}"},
    )
    assert r_imp_forbid.status_code == 403

    monkeypatch.setattr(
        jm_mod.AsyncJobManager,
        "submit_task",
        lambda self, *, project_id, job_type, task_name, task_payload, **kw: {
            "job_id": "job_import_handover_1",
            "job_type": job_type,
            "project_id": project_id,
            "status": "queued",
            "progress": 0,
            "stage": kw.get("initial_stage", ""),
            "created_at": datetime.now(timezone.utc).timestamp(),
            "updated_at": datetime.now(timezone.utc).timestamp(),
        },
    )
    r_imp = client.post(
        f"/api/v1/projects/{pid}/jobs/import-handover",
        files={"file": ("handover.zip", zip_bytes, "application/zip")},
        headers={"Authorization": f"Bearer {seeded['admin_token']}"},
    )
    assert r_imp.status_code == 200, r_imp.text
    assert r_imp.json()["job_id"] == "job_import_handover_1"
    assert r_imp.json()["job_type"] == "import_handover"


def test_eclipse_cmg_and_petrel_deliverable_formatters_pass_gate11():
    """Verify Eclipse SWOF/SGOF pass GATE-11 validation and CMG/Petrel formatters convert units."""
    units = UnitSpec(unit_system="FIELD", depth_unit="ft", pressure_unit="psi")
    swof_df = pd.DataFrame(
        {
            "SW": [0.20, 0.40, 0.60, 0.80, 1.00],
            "KRW": [0.00, 0.05, 0.18, 0.42, 1.00],
            "KROW": [1.00, 0.60, 0.25, 0.04, 0.00],
            "PCOW": [35.0, 12.0, 4.5, 1.2, 0.0],
        }
    )
    sgof_df = pd.DataFrame(
        {
            "SG": [0.00, 0.20, 0.40, 0.60, 0.80],
            "KRG": [0.00, 0.08, 0.28, 0.60, 1.00],
            "KROG": [1.00, 0.55, 0.20, 0.03, 0.00],
            "PCOG": [0.0, 2.0, 6.5, 14.0, 28.0],
        }
    )

    swof_inc = format_swof_inc({1: swof_df}, units, "Total Porosity Basis")
    sgof_inc = format_sgof_inc({1: sgof_df}, units, "Total Porosity Basis")
    assert validate_simulator_deck_ascii(swof_inc).status == "PASS"
    assert validate_simulator_deck_ascii(sgof_inc).status == "PASS"

    cmg_rf = format_cmg_swt_slt({1: swof_df}, {1: sgof_df}, units, "Total Basis")
    assert "*ROCKFLUID" in cmg_rf and "*SWT" in cmg_rf and "*SLT" in cmg_rf

    rock_df = pd.DataFrame(
        [{"ROCKNUM": 1, "P_REF": 3200.0, "CR": 4.2e-6, "SOURCE": "Hall"}]
    )
    cmg_rock = format_cmg_rock(rock_df, units, "Total Basis")
    assert "*PRPOR 3200.00" in cmg_rock and "*CPOR" in cmg_rock

    fake_ctx = SimpleNamespace(
        project_name="DemoField",
        basis_contract_banner="Total Basis",
        primary_sw_name="SWT",
        units=UnitSpec(
            unit_system="METRIC",
            depth_unit="m",
            tvdss_sign="negative_down",
        ),
    )
    heads = pd.DataFrame(
        [
            {
                "WELL_NAME": "W-1",
                "UWI": "U-1",
                "X_COORD": 500000.0,
                "Y_COORD": 6500000.0,
                "DATUM_ELEVATION": 25.0,
                "TOTAL_DEPTH": 3100.0,
                "DEPTH_UOM": "m",
            }
        ]
    )
    tops = pd.DataFrame(
        [
            {
                "WELL_NAME": "W-1",
                "TOP_NAME": "Tarbert",
                "MD": 2400.0,
                "TVD": 2380.0,
                "TVDSS": 2355.0,
                "DEPTH_UOM": "m",
            }
        ]
    )
    heads_txt = format_petrel_well_heads_ascii(heads, fake_ctx)
    tops_txt = format_petrel_well_tops_ascii(tops, fake_ctx)
    guide_md = generate_petrel_import_guide_md(fake_ctx)
    assert "W-1\tU-1" in heads_txt
    assert "-2355.000" in tops_txt  # negative_down sign convention verified
    assert "DemoField" in guide_md


def test_project_clone_and_reset_preserve_well_curves_independently(
    isolated_db_session, tmp_path, monkeypatch
):
    """Cloning a template project isolates student edits and reset restores template state."""
    monkeypatch.setenv("QPP_PARQUET_STORE_DIR", str(tmp_path / "parquet"))
    from quick_pp.database.parquet_store import reset_parquet_curve_store

    reset_parquet_curve_store()
    seeded = _seed_project_and_users(isolated_db_session)
    src_pid = seeded["project"].project_id

    cloned = clone_project(
        isolated_db_session,
        source_project_id=src_pid,
        target_name="Student_Sandbox_1",
        owner_user_id=seeded["viewer"].user_id,
        member_roles=[(seeded["viewer"].user_id, "editor")],
    )
    isolated_db_session.commit()
    clone_pid = int(cloned["project_id"])
    assert clone_pid != src_pid
    assert cloned["well_count"] == 1

    # Mutate cloned project by deleting its well, then reset from template
    cloned_wells = (
        isolated_db_session.query(db_models.Well)
        .filter(db_models.Well.project_id == clone_pid)
        .all()
    )
    assert len(cloned_wells) == 1
    isolated_db_session.delete(cloned_wells[0])
    isolated_db_session.commit()
    assert (
        isolated_db_session.query(db_models.Well)
        .filter(db_models.Well.project_id == clone_pid)
        .count()
        == 0
    )

    reset_res = reset_project_from_template(
        isolated_db_session,
        project_id=clone_pid,
        template_project_id=src_pid,
    )
    isolated_db_session.commit()
    assert reset_res["well_count"] == 1
    assert (
        isolated_db_session.query(db_models.Well)
        .filter(db_models.Well.project_id == clone_pid)
        .count()
        == 1
    )


def test_geophysics_imputation_and_core_description_core_invariants():
    """Verify acoustic impedance analytical identity, imputation bounds, and core description parsing."""
    # 1. Geophysics: AI = rho * Vp where Vp = (1 / dtc) * (1e6 / 3.281)
    rhob = np.array([2.30, 2.55])
    dtc = np.array([80.0, 60.0])
    ai = calculate_acoustic_impedance(rhob, dtc)
    expected_ai = rhob * (1.0 / dtc) * (1e6 / 3.281)
    assert np.allclose(ai, expected_ai, rtol=1e-9)

    # Layer auto-identification and reflectivity bounds |R| <= 1
    n = 120
    depth = np.linspace(1000.0, 1119.0, n)
    trace = np.sin(np.linspace(0.0, 4.0 * np.pi, n))
    seis_df = pd.DataFrame(
        {
            "DEPTH": depth,
            "TRACE": trace,
            "RHOB": np.where(depth < 1060.0, 2.25, 2.55),
            "DT": np.where(depth < 1060.0, 85.0, 62.0),
        }
    )
    layered = auto_identify_layers_from_seismic_trace(
        seis_df.copy(), method="peaks_troughs", min_distance=15
    )
    assert "LAYERS" in layered.columns
    refl_df = calculate_reflectivity_from_layers(layered)
    finite_r = refl_df["REFLECTIVITY"].dropna().to_numpy()
    assert finite_r.size > 0
    assert np.all(np.abs(finite_r) <= 1.0)

    # 2. Imputation physical bounds, edge grading, gap classification & internal prediction
    lo, hi = get_physical_bounds("RHOB")
    assert lo < 2.0 and hi > 2.8
    assert grade_edge_step("RHOB", 0.01) == "ok"
    assert grade_edge_step("RHOB", 0.25) == "fail"

    vals = np.linspace(2.20, 2.50, 80)
    vals[30:35] = np.nan
    gaps = classify_curve_gaps(vals, np.linspace(2000.0, 2039.5, 80))
    assert int(np.sum(gaps["fillable_mask"])) == 5

    rng = np.random.default_rng(7)
    d_imp = np.linspace(2000.0, 2049.5, 100)
    gr = rng.uniform(25.0, 115.0, 100)
    nphi = 0.08 + 0.002 * gr + rng.normal(0.0, 0.005, 100)
    rhob_true = 2.65 - 0.0025 * gr + rng.normal(0.0, 0.01, 100)
    rhob_gapped = rhob_true.copy()
    rhob_gapped[40:46] = np.nan
    imp_df = pd.DataFrame(
        {
            "DEPTH": d_imp,
            "WELL_NAME": ["W-IMP"] * 100,
            "ZONES": ["Z1"] * 100,
            "GR": gr,
            "NPHI": nphi,
            "RHOB": rhob_gapped,
        }
    )
    imp_res = run_petrophysical_imputation(
        [imp_df],
        target_curves=["RHOB"],
        predictor_curves=["GR", "NPHI"],
        method="ridge",
        fit_scope="whole_well",
    )
    out_curves = imp_res["per_well_outputs"]["W-IMP"]
    assert "RHOB_IMP" in out_curves
    assert "RHOB_IMP_FLAG" in out_curves
    filled = np.asarray(out_curves["RHOB_IMP"], dtype=float)[40:46]
    assert np.all(np.isfinite(filled))
    assert np.all((filled >= lo) & (filled <= hi))
    assert imp_res["summaries"][0]["filled"] == 6

    # 3. Core description rule-based parsing & ditto inheritance
    parsed = parse_core_description(
        "ss, lt gy, m/f gn, mod std, sub ang, w cmtd, occ mica"
    )
    assert parsed["lithology"] == "sandstone"
    assert parsed["sorting"] is not None

    classified = classify_core_descriptions(
        ["ss, f gn, w std, clean", "as above", "sh, dk gy, fissile"],
        well_names=["W1", "W1", "W1"],
        depths=[2000.0, 2001.0, 2005.0],
    )
    assert len(classified) == 3
    assert classified[0]["facies"] == classified[1]["facies"]
    assert classified[2]["attributes"]["lithology"] == "shale"
