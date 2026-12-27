"""Tests for CalcRun provenance, append-only ParameterSet versioning, petrophysical
curve dependency DAG staleness detection, 7-level zone parameter cascade resolution,
audited manual interval overrides, and MCP tool schema/RBAC/preview-first gates.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.main import app
from quick_pp.app.backend.mcp_server import petro_mcp_server
from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services import provenance as prov_service
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.app.backend.utils import db as db_utils
from quick_pp.core.lineage_dag import (
    STAGE_EDGES,
    STAGE_ORDER,
    compute_staleness_from_runs,
    get_downstream_curves,
    get_downstream_stages,
    get_stage_for_curve,
    get_stage_for_module,
)
from quick_pp.core.zone_resolver import PRECEDENCE_ORDER, resolve_parameter_cascade
from quick_pp.database.models import (
    Base,
    CalcRun,
    Curve,
    ParameterSet,
    ProjectMember,
    User,
)
from quick_pp.database.objects import Project, Well


def _build_in_memory_session(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()

    @contextmanager
    def _get_db():
        yield session

    monkeypatch.setattr(prov_service, "get_db", _get_db)
    monkeypatch.setattr(db_service, "get_db", _get_db)
    monkeypatch.setattr(ws_service, "get_db", _get_db)
    monkeypatch.setattr(db_utils, "get_db", _get_db)
    db_service.invalidate_well_cache()
    return session


# ---------------------------------------------------------------------------
# 1. Curve Dependency Lineage DAG
# ---------------------------------------------------------------------------


def test_lineage_dag_transitive_invalidation():
    assert get_stage_for_curve("gr") == "RAW"
    assert get_stage_for_curve("PHIT") == "POROSITY"
    assert get_stage_for_curve("SWT") == "SATURATION"
    assert get_stage_for_module("saturation") == "SATURATION"

    # Modifying GR invalidates all transitive downstream evaluation stages
    ds_stages = get_downstream_stages(["RAW"])
    for expected in (
        "ENV_CORR",
        "RECON",
        "VSH",
        "LITHO",
        "POROSITY",
        "SATURATION",
        "PERMEABILITY",
        "RESSUM",
        "UPSCALING",
        "DECK",
    ):
        assert expected in ds_stages

    # Modifying SATURATION invalidates PERMEABILITY/RESSUM/UPSCALING/DECK, NOT POROSITY/VSH/RAW
    sw_downstream = get_downstream_stages(["SATURATION"])
    assert {"PERMEABILITY", "RESSUM", "UPSCALING", "DECK"}.issubset(sw_downstream)
    assert "POROSITY" not in sw_downstream
    assert "VSH" not in sw_downstream
    assert "RAW" not in sw_downstream

    available = ["DEPTH", "GR", "VSHALE", "PHIT", "SWT", "PERM", "PAY_FLAG"]
    flagged = get_downstream_curves(["PHIT"], available)
    assert set(flagged.keys()) == {"SWT", "PERM", "PAY_FLAG"}
    assert "GR" not in flagged
    assert "VSHALE" not in flagged


def test_lineage_dag_compute_staleness_from_runs_chronology():
    runs = [
        {
            "run_id": "run-1",
            "ts_utc": "2026-01-01T10:00:00+00:00",
            "module": "porosity",
            "output_curve_names": ["PHIT", "PHIE"],
        },
        {
            "run_id": "run-2",
            "ts_utc": "2026-01-01T10:05:00+00:00",
            "module": "saturation",
            "output_curve_names": ["SWT", "SWE"],
        },
        # Upstream porosity recomputed AFTER saturation -> SWT & SWE become stale!
        {
            "run_id": "run-3",
            "ts_utc": "2026-01-01T10:10:00+00:00",
            "module": "porosity",
            "output_curve_names": ["PHIT"],
        },
    ]
    report = compute_staleness_from_runs(
        runs, ["DEPTH", "GR", "PHIT", "PHIE", "SWT", "SWE"]
    )
    assert report["dag_stages"] == list(STAGE_ORDER)
    assert set(report["stale_curve_names"]) == {"SWT", "SWE"}
    assert report["stale_count"] == 2
    assert report["stale_curves"]["SWT"]["stale_reasons"][0]["run_id"] == "run-3"


def test_lineage_dag_is_strictly_acyclic_and_perm_does_not_invalidate_saturation():
    order_idx = {stage: i for i, stage in enumerate(STAGE_ORDER)}
    for src, targets in STAGE_EDGES.items():
        assert src in order_idx
        for dst in targets:
            assert dst in order_idx
            assert order_idx[src] < order_idx[dst], (
                f"Cycle or topological inversion in STAGE_EDGES: {src} -> {dst}"
            )

    perm_ds = get_downstream_stages(["PERMEABILITY"])
    assert set(perm_ds) == {"ROCK_TYPING", "RESSUM", "UPSCALING", "DECK"}
    assert "SATURATION" not in perm_ds
    assert "POROSITY" not in perm_ds
    assert "LITHO" not in perm_ds

    rt_ds = get_downstream_stages(["ROCK_TYPING"])
    assert set(rt_ds) == {"RESSUM", "UPSCALING", "DECK"}
    assert "PERMEABILITY" not in rt_ds
    assert "SATURATION" not in rt_ds


def test_lineage_dag_filters_passthrough_curves_and_deduplicates_reasons():
    # Normal forward evaluation order including legacy pass-through curves and
    # unmapped/helper outputs must produce ZERO false stale warnings.
    runs = [
        {
            "run_id": "run-litho",
            "ts_utc": "2026-01-01T10:00:00+00:00",
            "module": "lithology",
            "output_curve_names": ["VSHALE", "VCLAY", "VSAND", "VSILT"],
        },
        {
            "run_id": "run-poro",
            "ts_utc": "2026-01-01T10:01:00+00:00",
            "module": "porosity",
            "output_curve_names": ["PHIT", "PHIE", "PHID", "RHOM", "RHOB_RECON"],
        },
        {
            "run_id": "run-sat",
            "ts_utc": "2026-01-01T10:02:00+00:00",
            "module": "saturation",
            "output_curve_names": [
                "SWT",
                "SWE",
                "BVHC",
                "BVW",
                "BVWE",
                "SXOT",
                "SXOE",
                "HC_FLAG",
                "RHO_HC",
                "PHIT",
                "PHIE",
                "VCLAY",
            ],
        },
        {
            "run_id": "run-perm",
            "ts_utc": "2026-01-01T10:03:00+00:00",
            "module": "permeability",
            "output_curve_names": ["PERM", "SWIRR_BUCKLES", "PHIT", "VCLAY", "VSILT"],
        },
        {
            "run_id": "run-ressum",
            "ts_utc": "2026-01-01T10:04:00+00:00",
            "module": "ressum",
            "output_curve_names": ["RES_FLAG", "PAY_FLAG"],
        },
    ]
    available = [
        "DEPTH",
        "GR",
        "VSHALE",
        "VCLAY",
        "PHIT",
        "PHIE",
        "PHID",
        "RHOM",
        "SWT",
        "SWE",
        "BVHC",
        "BVW",
        "BVWE",
        "SXOT",
        "SXOE",
        "PERM",
        "RES_FLAG",
        "PAY_FLAG",
    ]
    clean_report = compute_staleness_from_runs(runs, available)
    assert clean_report["stale_count"] == 0, clean_report["stale_curves"]

    # Re-running lithology (which touches both VSH and LITHO) after downstream
    # runs must invalidate downstream curves with ONE deduplicated reason entry.
    runs.append(
        {
            "run_id": "run-litho-2",
            "ts_utc": "2026-01-01T10:05:00+00:00",
            "module": "lithology",
            "output_curve_names": ["VSHALE", "VCLAY", "VSAND"],
        }
    )
    stale_report = compute_staleness_from_runs(runs, available)
    assert "SWT" in stale_report["stale_curves"]
    assert "PHIT" in stale_report["stale_curves"]
    assert "VSHALE" not in stale_report["stale_curves"]
    assert len(stale_report["stale_curves"]["SWT"]["stale_reasons"]) == 1
    assert (
        stale_report["stale_curves"]["SWT"]["stale_reasons"][0]["module"] == "lithology"
    )


# ---------------------------------------------------------------------------
# 2. 7-Level Zone Parameter Cascade Resolver
# ---------------------------------------------------------------------------


def test_zone_parameter_cascade_all_seven_precedence_levels():
    assert PRECEDENCE_ORDER == (
        "depth_override",
        "electrical_zone",
        "fluid_system",
        "stratigraphic_zone",
        "well_config",
        "project_default",
        "global_constant",
    )
    depths = [1000.0, 1050.0, 1100.0, 1150.0, 1200.0, 1250.0]
    tops = [
        {"name": "ZONE_A", "depth": 1000.0, "pressure_system": "SYS_1"},
        {"name": "ZONE_B", "depth": 1100.0, "pressure_system": "SYS_2"},
        {"name": "ZONE_C", "depth": 1200.0},
    ]

    # Exercise top 4 levels simultaneously
    res = resolve_parameter_cascade(
        depths,
        "m",
        tops=tops,
        depth_overrides=[
            {"top": 995.0, "bottom": 1020.0, "enabled": True, "m": 2.40},
            {
                "top": 995.0,
                "bottom": 1010.0,
                "enabled": True,
                "m": 2.45,
            },  # last-wins on overlap
        ],
        electrical_zones=[{"zone_name": "ZONE_A", "m": 2.15}],
        fluid_systems=[{"name": "SYS_2", "m": 1.95}],
        stratigraphic_zones={"ZONE_C": {"m": 1.85}},
        well_config={"m": 1.80},
        project_defaults={"m": 1.90},
        global_default=2.0,
    )
    assert np.isclose(res.values[0], 2.45)
    assert res.origins[0] == "depth_override"
    assert np.isclose(res.values[1], 2.15)
    assert res.origins[1] == "electrical_zone"
    assert np.isclose(res.values[2], 1.95)
    assert res.origins[2] == "fluid_system"
    assert np.isclose(res.values[4], 1.85)
    assert res.origins[4] == "stratigraphic_zone"

    summary = res.to_summary_dict()
    assert summary["origin_counts"]["depth_override"] == 1
    assert "ZONE_A" in summary["zone_provenance"]

    # Exercise lower 3 fallback levels independently
    res_well = resolve_parameter_cascade(
        [1000.0],
        "m",
        well_config={"m": 1.77},
        project_defaults={"m": 1.9},
        global_default=2.0,
    )
    assert np.isclose(res_well.values[0], 1.77) and res_well.origins[0] == "well_config"

    res_proj = resolve_parameter_cascade(
        [1000.0], "m", project_defaults={"m": 1.91}, global_default=2.0
    )
    assert (
        np.isclose(res_proj.values[0], 1.91)
        and res_proj.origins[0] == "project_default"
    )

    res_glob = resolve_parameter_cascade([1000.0], "m", global_default=2.0)
    assert (
        np.isclose(res_glob.values[0], 2.0) and res_glob.origins[0] == "global_constant"
    )


# ---------------------------------------------------------------------------
# 3. CalcRun, Append-Only ParameterSet, Envelope, Curve Hash & REST Endpoints
# ---------------------------------------------------------------------------


def test_hash_curve_array_canonical_reference_vector():
    sample = [1.25, None, float("nan"), 0.0, 2.5, "SAND"]
    expected = hashlib.sha256(
        b"1.25000000,null,null,0.00000000,2.50000000,SAND,"
    ).hexdigest()
    assert prov_service.hash_curve_array(sample) == expected


def test_build_calculation_envelope_strict_json_and_qc():
    env = prov_service.build_calculation_envelope(
        values={"SWT": [0.2, 0.5, float("nan"), 1.0]},
        method="waxman_smits",
        ssot_anchor="water-saturation",
        params_used={"m": {"value": 2.0, "origin": "zone"}},
        triggered_by="ui",
        stale_downstream=["PERM", "PAY_FLAG"],
    )
    assert env["method"] == "waxman_smits"
    assert env["ssot_anchor"] == "water-saturation"
    assert env["triggered_by"] == "ui"
    assert env["values"]["SWT"] == [0.2, 0.5, None, 1.0]
    assert env["qc"] == {"n_total": 4, "n_valid": 3, "n_nan": 1, "n_clipped": 0}
    assert env["stale_downstream"] == ["PERM", "PAY_FLAG"]


def test_calc_run_append_only_parameter_set_and_provenance_endpoints(monkeypatch):
    session = _build_in_memory_session(monkeypatch)

    proj = Project(db_session=session, name="prov_proj")
    proj.save()
    df = pd.DataFrame(
        {
            "DEPTH": [1000.0, 1000.5, 1001.0],
            "GR": [45.0, 50.0, 55.0],
            "PHIT": [0.22, 0.20, 0.18],
            "SWT": [0.30, 0.35, 0.40],
            "PERM": [120.0, 95.0, 70.0],
        }
    )
    well = Well(db_session=session, project_id=proj.project_id, name="WELL-PROV")
    well.save()
    well.update_data(df)

    # 1. Record saturation run -> version increments on SWT, PERM marked stale
    r1 = prov_service.record_calc_run(
        session,
        project_id=proj.project_id,
        well_id=well.well_id,
        module="saturation",
        method="waxman_smits",
        params_resolved={"m": 2.0, "n": 2.0, "rw": 0.05},
        output_curve_names=["SWT"],
        output_curve_hashes={"SWT": prov_service.hash_curve_array(df["SWT"])},
        triggered_by="ui",
    )
    assert r1["parameter_set_version"] == 1
    assert "PERM" in r1["stale_downstream"]

    # 2. Second saturation run -> append-only ParameterSet version 2
    r2 = prov_service.record_calc_run(
        session,
        project_id=proj.project_id,
        well_id=well.well_id,
        module="saturation",
        method="archie",
        params_resolved={"m": 1.9, "n": 2.0, "rw": 0.04},
        output_curve_names=["SWT"],
        triggered_by="api",
    )
    assert r2["parameter_set_version"] == 2
    assert (
        session.query(ParameterSet).filter(ParameterSet.well_id == well.well_id).count()
        == 2
    )

    # 3. Record manual override via REST API on PHIT -> SWT and PERM become stale
    client = TestClient(app)
    prior_hash = prov_service.hash_curve_array(df["PHIT"])
    post_hash = prov_service.hash_curve_array([0.22, 0.15, 0.18])
    resp = client.post(
        f"/api/v1/provenance/projects/{proj.project_id}/wells/WELL-PROV/manual_override",
        json={
            "curve_name": "PHIT",
            "md_top": 1001.0,
            "md_bottom": 1000.0,
            "operation": "constant",
            "value": 0.15,
            "reason_comment": "Calcite streak verified against core plug #4",
            "prior_curve_hash": prior_hash,
            "post_curve_hash": post_hash,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "SWT" in body["stale_downstream"]
    assert "PERM" in body["stale_downstream"]

    # Verify DB Curve version & content hash
    phit_curve = (
        session.query(Curve)
        .filter(Curve.well_id == well.well_id, Curve.mnemonic == "PHIT")
        .first()
    )
    assert phit_curve.content_sha256 == post_hash
    assert phit_curve.is_stale is False

    # Verify GET /stale, GET /runs, GET /parameter_sets
    stale_resp = client.get(
        f"/api/v1/provenance/projects/{proj.project_id}/wells/WELL-PROV/stale"
    )
    assert stale_resp.status_code == 200
    stale_data = stale_resp.json()
    assert "SWT" in stale_data["stale_curve_names"]
    assert "PERM" in stale_data["stale_curve_names"]

    runs_resp = client.get(
        f"/api/v1/provenance/projects/{proj.project_id}/wells/WELL-PROV/runs"
    )
    assert runs_resp.status_code == 200
    assert len(runs_resp.json()["runs"]) == 3
    manual_runs = [
        r for r in runs_resp.json()["runs"] if r["module"] == "manual_override"
    ]
    assert manual_runs[0]["override_metadata"]["md_top"] == 1000.0
    assert manual_runs[0]["override_metadata"]["md_bottom"] == 1001.0
    assert manual_runs[0]["override_metadata"]["reason_comment"].startswith(
        "Calcite streak"
    )

    # Reject short/missing analyst rationale with HTTP 422
    bad_resp = client.post(
        f"/api/v1/provenance/projects/{proj.project_id}/wells/WELL-PROV/manual_override",
        json={
            "curve_name": "PHIT",
            "md_top": 1000.0,
            "md_bottom": 1001.0,
            "operation": "constant",
            "value": 0.15,
            "reason_comment": "ok",
            "prior_curve_hash": prior_hash,
        },
    )
    assert bad_resp.status_code == 422


# ---------------------------------------------------------------------------
# 4. MCP Tool Pydantic Validation, RBAC, Preview-First Gate & CalcRun Audit
# ---------------------------------------------------------------------------


def test_mcp_tool_validation_rbac_preview_gate_and_calc_run_audit(monkeypatch):
    session = _build_in_memory_session(monkeypatch)

    proj = Project(db_session=session, name="mcp_audit_proj")
    proj.save()
    viewer = User(
        username="viewer_user",
        email="viewer@test.local",
        hashed_password="x",
        full_name="Viewer",
        role="user",
    )
    editor = User(
        username="editor_user",
        email="editor@test.local",
        hashed_password="x",
        full_name="Editor",
        role="user",
    )
    session.add_all([viewer, editor])
    session.flush()
    session.add(
        ProjectMember(project_id=proj.project_id, user_id=viewer.user_id, role="viewer")
    )
    session.add(
        ProjectMember(project_id=proj.project_id, user_id=editor.user_id, role="editor")
    )
    session.commit()

    df = pd.DataFrame(
        {
            "DEPTH": np.linspace(2000.0, 2009.5, 20),
            "GR": np.full(20, 40.0),
            "RHOB": np.full(20, 2.35),
            "NPHI": np.full(20, 0.20),
            "RT": np.full(20, 25.0),
            "CALI": np.full(20, 8.5),
            "BS": np.full(20, 8.5),
            "SWT": np.full(20, 0.25),
        }
    )
    well = Well(db_session=session, project_id=proj.project_id, name="WELL-MCP")
    well.save()
    well.update_data(df)

    # 1. Invalid Pydantic argument type rejected cleanly
    with pytest.raises(ValidationError):
        petro_mcp_server.call_tool(
            "run_well_qaqc", {"project_id": "not-an-int", "well_name": "WELL-MCP"}
        )

    # 2. Viewer blocked by project RBAC on mutating MCP tool
    with pytest.raises(PermissionError):
        petro_mcp_server.call_tool(
            "run_well_qaqc",
            {"project_id": proj.project_id, "well_name": "WELL-MCP", "save": True},
            user_id=viewer.user_id,
            check_rbac=True,
        )

    # 3. Preview-first human confirmation gate converts save=True -> preview + pending_apply_action
    preview = petro_mcp_server.call_tool(
        "run_well_qaqc",
        {
            "project_id": proj.project_id,
            "well_name": "WELL-MCP",
            "apply_hc_correction": True,
            "hi_hc_override": 0.65,
            "save": True,
        },
        user_id=editor.user_id,
        triggered_by="mcp_agent",
        agent_tool_call_id="call-preview-001",
        require_confirmation_for_writes=True,
        check_rbac=True,
    )
    assert preview["requires_human_confirmation"] is True
    assert preview["pending_apply_action"]["tool_name"] == "run_well_qaqc"
    assert preview["pending_apply_action"]["agent_tool_call_id"] == "call-preview-001"
    assert preview["saved_rows"] == 0
    assert session.query(CalcRun).filter(CalcRun.well_id == well.well_id).count() == 0

    # 4. Human-confirmed apply-preview persists curves & logs CalcRun(triggered_by="mcp_agent")
    client = TestClient(app)
    apply_resp = client.post(
        "/quick_pp/assistant/apply-preview",
        json={
            "tool_name": preview["pending_apply_action"]["tool_name"],
            "arguments": preview["pending_apply_action"]["arguments"],
            "agent_tool_call_id": preview["pending_apply_action"]["agent_tool_call_id"],
            "user_id": editor.user_id,
        },
    )
    assert apply_resp.status_code == 200
    applied = apply_resp.json()
    assert applied.get("calc_run_id")
    assert applied["triggered_by"] == "mcp_agent"
    assert applied["agent_tool_call_id"] == "call-preview-001"

    logged = (
        session.query(CalcRun).filter(CalcRun.run_id == applied["calc_run_id"]).first()
    )
    assert logged is not None
    assert logged.triggered_by == "mcp_agent"
    assert logged.agent_tool_call_id == "call-preview-001"
    assert logged.user_id == editor.user_id


def test_workspace_calc_provenance_preview_vs_persist_and_clipping_qc(monkeypatch):
    session = _build_in_memory_session(monkeypatch)

    proj = Project(db_session=session, name="ws_prov_proj")
    proj.save()
    df = pd.DataFrame(
        {
            "DEPTH": [2000.0, 2000.5, 2001.0, 2001.5, 2002.0],
            "GR": [40.0, 45.0, 50.0, 55.0, 60.0],
            "PHIT": [0.22, 0.20, 0.18, 0.16, 0.15],
            "RT": [30.0, 20.0, 15.0, 10.0, 5.0],
            "SWT": [0.0, 0.25, 0.50, 1.0, float("nan")],
            "PERM": [150.0, 100.0, 60.0, 20.0, 10.0],
        }
    )
    well = Well(db_session=session, project_id=proj.project_id, name="WELL-WS-PROV")
    well.save()
    well.update_data(df)

    qc = prov_service.compute_qc_counts(df["SWT"], clip_min=0.0, clip_max=1.0)
    assert qc["n_valid"] == 4
    assert qc["n_nan"] == 1
    assert qc["n_clipped"] == 2
    assert qc["n_clipped_low"] == 1
    assert qc["n_clipped_high"] == 1
    assert qc["clipped_pct"] == 50.0

    # 1. Preview call must NOT write CalcRun to DB
    preview_env = prov_service.record_workspace_calc_provenance(
        project_id=proj.project_id,
        well_name="WELL-WS-PROV",
        module="saturation",
        method="dual_water",
        persist=False,
        ssot_anchor="sw-step-4-saturation",
        ssot_anchors=["sw-step-4-saturation", "method-dual-water-waxman-smits"],
        params_used={"m": {"value": 2.0, "origin": "user"}},
        input_series={
            "resistivity": ("RT", df["RT"]),
            "porosity": ("PHIT", df["PHIT"]),
        },
        output_series={"SWT": df["SWT"]},
        units={"rw_p50": "ohm·m"},
        qc=qc,
        basis="total",
        scope=prov_service.build_scope_metadata(zones=["SAND_A"], n_rows=5),
        closure_checks=[
            {"label": "HCPV conservation", "status": "pass", "detail": "ok"}
        ],
    )
    assert preview_env["saved"] is False
    assert preview_env["run_id"] is None
    assert preview_env["basis"] == "total"
    assert len(preview_env["inputs_used"]) == 2
    assert session.query(CalcRun).filter(CalcRun.well_id == well.well_id).count() == 0

    # 2. Persisted call creates CalcRun + ParameterSet and hydrates cleanly on GET /runs
    saved_env = prov_service.record_workspace_calc_provenance(
        project_id=proj.project_id,
        well_name="WELL-WS-PROV",
        module="saturation",
        method="dual_water",
        persist=True,
        ssot_anchor="sw-step-4-saturation",
        ssot_anchors=["sw-step-4-saturation", "method-dual-water-waxman-smits"],
        params_used={"m": {"value": 2.0, "origin": "user"}},
        input_series={
            "resistivity": ("RT", df["RT"]),
            "porosity": ("PHIT", df["PHIT"]),
        },
        output_series={"SWT": df["SWT"]},
        units={"rw_p50": "ohm·m"},
        qc=qc,
        basis="total",
        scope=prov_service.build_scope_metadata(zones=["SAND_A"], n_rows=5),
        closure_checks=[
            {"label": "HCPV conservation", "status": "pass", "detail": "ok"}
        ],
    )
    assert saved_env["saved"] is True
    assert saved_env["run_id"]
    assert "PERM" in saved_env["stale_downstream"]

    client = TestClient(app)
    runs_resp = client.get(
        f"/api/v1/provenance/projects/{proj.project_id}/wells/WELL-WS-PROV/runs?module=saturation"
    )
    assert runs_resp.status_code == 200
    runs = runs_resp.json()["runs"]
    assert len(runs) == 1
    assert runs[0]["basis"] == "total"
    assert runs[0]["ssot_anchors"] == [
        "sw-step-4-saturation",
        "method-dual-water-waxman-smits",
    ]
    assert runs[0]["units"] == {"rw_p50": "ohm·m"}
    assert runs[0]["closure_checks"][0]["status"] == "pass"

    # 3. Direct POST /runs endpoint persists previewed calculation provenance
    post_resp = client.post(
        f"/api/v1/provenance/projects/{proj.project_id}/wells/WELL-WS-PROV/runs",
        json={
            "module": "permeability",
            "method": "choo",
            "ssot_anchor": "sw-step-5-perm",
            "ssot_anchors": ["sw-step-5-perm", "method-perm-empirical-models"],
            "params_used": {"method": {"value": "choo", "origin": "user"}},
            "output_curves": ["PERM"],
            "units": {"PERM": "mD"},
            "basis": "total",
            "qc": {"n_total": 5, "n_valid": 5, "n_nan": 0, "n_clipped": 0},
        },
    )
    assert post_resp.status_code == 200
    body = post_resp.json()
    assert body["saved"] is True
    assert body["run_id"]
    assert body["module"] == "permeability"

    # 4. Project-level (multi-well) provenance preview, persist, and GET/POST /projects/{id}/runs
    mw_preview = prov_service.record_project_calc_provenance(
        project_id=proj.project_id,
        module="shf",
        method="leverett_j_scal",
        persist=False,
        ssot_anchor="mw-step-5-shf",
        ssot_anchors=["mw-step-5-shf", "method-shf-scal-models"],
        params_used={"fwl_tvdss": {"value": 2450.0, "origin": "calibrated"}},
        units={"fwl_tvdss": "m TVDSS"},
        basis="total",
    )
    assert mw_preview["saved"] is False
    assert mw_preview["run_id"] is None

    mw_saved = prov_service.record_project_calc_provenance(
        project_id=proj.project_id,
        module="shf",
        method="leverett_j_scal",
        persist=True,
        ssot_anchor="mw-step-5-shf",
        ssot_anchors=["mw-step-5-shf", "method-shf-scal-models"],
        params_used={"fwl_tvdss": {"value": 2450.0, "origin": "calibrated"}},
        units={"fwl_tvdss": "m TVDSS"},
        basis="total",
    )
    assert mw_saved["saved"] is True
    assert mw_saved["run_id"]

    proj_runs_resp = client.get(f"/api/v1/provenance/projects/{proj.project_id}/runs")
    assert proj_runs_resp.status_code == 200
    proj_runs = proj_runs_resp.json()["runs"]
    assert len(proj_runs) == 1
    assert proj_runs[0]["module"] == "shf"
    assert proj_runs[0]["well_id"] is None

    proj_post_resp = client.post(
        f"/api/v1/provenance/projects/{proj.project_id}/runs",
        json={
            "module": "volumetrics",
            "method": "lhs_volumetrics_monte_carlo",
            "ssot_anchor": "mw-step-6-volumetrics",
            "params_used": {"n_samples": {"value": 1000, "origin": "user"}},
            "units": {"STOIIP": "MMbbl", "GIIP": "Bscf"},
            "basis": "total",
        },
    )
    assert proj_post_resp.status_code == 200
    assert proj_post_resp.json()["saved"] is True
    assert proj_post_resp.json()["module"] == "volumetrics"


def test_save_computed_perm_does_not_stale_litho_poro_or_saturation(monkeypatch):
    session = _build_in_memory_session(monkeypatch)

    proj = Project(db_session=session, name="save_computed_perm_proj")
    proj.save()
    df = pd.DataFrame(
        {
            "DEPTH": [3100.0, 3100.5, 3101.0],
            "GR": [45.0, 50.0, 55.0],
            "VSHALE": [0.15, 0.20, 0.25],
            "VCLAY": [0.12, 0.16, 0.20],
            "VSILT": [0.10, 0.12, 0.14],
            "PHIT": [0.22, 0.20, 0.18],
            "PHIE": [0.19, 0.17, 0.15],
            "PHID": [0.21, 0.19, 0.17],
            "RHOM": [2.65, 2.66, 2.67],
            "SWT": [0.30, 0.35, 0.40],
            "SWE": [0.25, 0.30, 0.35],
            "PERM": [120.0, 95.0, 70.0],
            "PAY_FLAG": [1.0, 1.0, 0.0],
            "RES_FLAG": [1.0, 1.0, 1.0],
        }
    )
    well = Well(db_session=session, project_id=proj.project_id, name="WELL-PERM-SAVE")
    well.save()
    well.update_data(df)

    client = TestClient(app)
    resp = client.post(
        f"/quick_pp/workspace/projects/{proj.project_id}/wells/WELL-PERM-SAVE/save_computed",
        json={
            "module": "perm",
            "depths": [3100.0, 3100.5, 3101.0],
            "curves": {
                "PERM": [130.0, 100.0, 75.0],
                "PHIT": [0.22, 0.20, 0.18],
                "VCLAY": [0.12, 0.16, 0.20],
                "VSILT": [0.10, 0.12, 0.14],
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body["stale_curves"]) == {"PAY_FLAG", "RES_FLAG"}

    stale_resp = client.get(
        f"/api/v1/provenance/projects/{proj.project_id}/wells/WELL-PERM-SAVE/stale"
    )
    assert stale_resp.status_code == 200
    stale_names = set(stale_resp.json()["stale_curve_names"])
    assert stale_names == {"PAY_FLAG", "RES_FLAG"}
    for upstream_curve in (
        "VSHALE",
        "VCLAY",
        "PHIT",
        "PHIE",
        "PHID",
        "RHOM",
        "SWT",
        "SWE",
    ):
        assert upstream_curve not in stale_names


def test_ressum_upscaling_blk_and_uncertainty_curves_map_to_upscaling_and_ressum():
    for blk_curve in (
        "PHIT_BLK",
        "PHIE_BLK",
        "SWT_BLK",
        "BVW_BLK",
        "BVHC_BLK",
        "PERM_BLK",
        "PERM_ARITH_BLK",
        "KV_KH_RATIO_BLK",
        "VCLAY_BLK",
    ):
        assert get_stage_for_curve(blk_curve) == "UPSCALING"

    for unc_curve in (
        "PHIT_P10",
        "PHIE_P50",
        "SW_P90",
        "VCLAY_P10",
        "BVHC_P50",
        "PAY_PROB",
    ):
        assert get_stage_for_curve(unc_curve) == "RESSUM"

    runs = [
        {
            "run_id": "run-poro",
            "ts_utc": "2026-01-01T10:00:00+00:00",
            "module": "porosity",
            "output_curve_names": ["PHIT", "PHIE"],
        },
        {
            "run_id": "run-sat",
            "ts_utc": "2026-01-01T10:01:00+00:00",
            "module": "saturation",
            "output_curve_names": ["SWT", "SWE"],
        },
        {
            "run_id": "run-perm",
            "ts_utc": "2026-01-01T10:02:00+00:00",
            "module": "permeability",
            "output_curve_names": ["PERM"],
        },
        {
            "run_id": "run-ressum",
            "ts_utc": "2026-01-01T10:03:00+00:00",
            "module": "ressum",
            "output_curve_names": [
                "RES_FLAG",
                "PAY_FLAG",
                "PHIT_BLK",
                "SWT_BLK",
                "PERM_BLK",
                "PHIT_P50",
                "PAY_PROB",
            ],
        },
    ]
    report = compute_staleness_from_runs(
        runs,
        [
            "PHIT",
            "PHIE",
            "SWT",
            "SWE",
            "PERM",
            "RES_FLAG",
            "PAY_FLAG",
            "PHIT_BLK",
            "SWT_BLK",
            "PERM_BLK",
            "PHIT_P50",
            "PAY_PROB",
        ],
    )
    assert report["stale_count"] == 0, report["stale_curves"]
