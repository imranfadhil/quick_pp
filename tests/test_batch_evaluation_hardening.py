"""Domain tests for hardened multi-well batch evaluation storage and routing."""

from __future__ import annotations

import pandas as pd
import pytest

from quick_pp.app.backend.api.v1.routers.batch_evaluation import (
    router as batch_evaluation_router,
)
from quick_pp.app.backend.services.batch_preview_store import (
    DurableBatchPreviewStore,
)
from quick_pp.app.backend.services.workspace import (
    _auto_pick_ts_endpoints,
    _compute_batch_physics_qc,
)


def test_durable_preview_store_roundtrip_and_cancel(tmp_path):
    store = DurableBatchPreviewStore(root_dir=tmp_path, ttl_seconds=60)
    preview_id = "AbCdEfGhIjKlMnOpQrStUvWx"
    store.create(
        preview_id=preview_id,
        project_id=7,
        request_payload={"well_names": ["W1"], "zones": ["Etive"]},
        total=1,
    )

    computed = pd.DataFrame(
        {"DEPTH": [1000.0, 1000.5], "PHIT": [0.21, 0.22], "SWT": [0.35, 0.40]}
    )
    baseline = pd.DataFrame({"DEPTH": [1000.0, 1000.5], "PHIT": [0.20, 0.20]})

    store.save_pair(
        project_id=7,
        preview_id=preview_id,
        well_name="W1",
        zone="Etive",
        fingerprint="fp-123",
        computed=computed,
        baseline=baseline,
        result_entry={"well_name": "W1", "zone": "Etive", "status": "ready"},
        pair_idx=0,
        warnings=["Core parity unavailable: test warning"],
    )

    manifest = store.read_manifest(project_id=7, preview_id=preview_id)
    assert manifest is not None
    assert manifest["completed"] == 1
    assert manifest["warnings"] == ["Core parity unavailable: test warning"]
    assert store.read_manifest(project_id=99, preview_id=preview_id) is None

    loaded = store.load_pair(7, preview_id, "W1", "Etive")
    assert loaded is not None
    meta, loaded_comp, loaded_base = loaded
    assert meta["fingerprint"] == "fp-123"
    assert meta["saved"] is False
    assert list(loaded_comp["PHIT"]) == [0.21, 0.22]
    assert list(loaded_base["DEPTH"]) == [1000.0, 1000.5]

    store.mark_pair_saved(7, preview_id, "W1", "Etive")
    loaded_after = store.load_pair(7, preview_id, "W1", "Etive")
    assert loaded_after is not None and loaded_after[0]["saved"] is True

    assert store.request_cancel(7, preview_id) is True
    assert store.is_cancelled(7, preview_id) is True
    assert store.delete(7, preview_id) is True
    assert store.read_manifest(7, preview_id) is None


def test_durable_preview_store_rejects_traversal_id(tmp_path):
    store = DurableBatchPreviewStore(root_dir=tmp_path)
    with pytest.raises(ValueError):
        store.create("../evil_preview_id_12345", 1, {}, total=1)


def test_v1_batch_evaluation_routes_registered():
    paths = {route.path for route in batch_evaluation_router.routes}
    expected = {
        "/projects/{project_id}/batch-evaluation/availability",
        "/projects/{project_id}/batch-evaluation/templates",
        "/projects/{project_id}/batch-evaluation/preview",
        "/projects/{project_id}/batch-evaluation/jobs/{preview_id}",
        "/projects/{project_id}/batch-evaluation/jobs/{preview_id}/cancel",
        "/projects/{project_id}/batch-evaluation/jobs/{preview_id}/profile",
        "/projects/{project_id}/batch-evaluation/apply",
    }
    assert expected.issubset(paths)


def test_auto_pick_ts_endpoints_couples_anisotropy_and_falls_back():
    zone_df = pd.DataFrame(
        {
            "PHIT": [0.28, 0.29, 0.30, 0.31, 0.32, 0.11, 0.10, 0.09, 0.10, 0.12],
            "VCLAY": [0.05, 0.06, 0.08, 0.09, 0.10, 0.88, 0.90, 0.92, 0.87, 0.91],
            "RT": [15.0, 14.0, 12.0, 10.0, 11.0, 1.4, 1.5, 1.6, 1.5, 1.7],
            "INC": [12.0, 12.5, 13.0, 13.0, 12.5, 12.0, 12.5, 13.0, 13.0, 12.5],
        }
    )
    picked = _auto_pick_ts_endpoints(zone_df, current_rv_shale=1.0)
    assert picked["dry_sand_poro"] is not None
    assert 0.30 <= picked["dry_sand_poro"] <= 0.33
    assert picked["dry_shale_poro"] is not None
    assert 0.09 <= picked["dry_shale_poro"] <= 0.12
    assert picked["rh_shale"] == 1.5
    # Coupled anisotropy: rv_shale >= 2 * rh_shale when current_rv_shale < 1.05 * rh_shale
    assert picked["rv_shale"] == 3.0
    assert picked["theta"] == 12.5
    assert picked["sand_inherited"] is False
    assert picked["shale_inherited"] is False
    assert picked["rh_inherited"] is False

    sparse_df = pd.DataFrame({"PHIT": [0.22], "VCLAY": [0.40], "RT": [5.0]})
    inherited = _auto_pick_ts_endpoints(
        sparse_df,
        fallback={
            "dry_sand_poro": 0.31,
            "dry_shale_poro": 0.10,
            "rh_shale": 1.8,
            "theta": 15.0,
        },
    )
    assert inherited["dry_sand_poro"] == 0.31
    assert inherited["sand_inherited"] is True
    assert inherited["shale_inherited"] is True
    assert inherited["rh_inherited"] is True
    assert inherited["theta"] == 15.0


def test_compute_batch_physics_qc_flags_oob_ordering_and_clamping():
    clean_comp = pd.DataFrame(
        {
            "DEPTH": [1000.0, 1001.0, 1002.0, 1003.0],
            "VCLAY": [0.1, 0.2, 0.3, 0.4],
            "PHIT": [0.22, 0.20, 0.18, 0.16],
            "PHIE": [0.20, 0.17, 0.14, 0.11],
            "SWT": [0.30, 0.35, 0.50, 0.60],
            "SWE": [0.35, 0.42, 0.60, 0.72],
            "PERM": [12.0, 8.0, 4.0, 1.5],
        }
    )
    baseline = pd.DataFrame(
        {
            "DEPTH": [1000.0, 1001.0, 1002.0, 1003.0],
            "COAL_FLAG": [0, 0, 1, 0],
            "BADHOLE": [0, 1, 0, 0],
        }
    )
    pass_qc = _compute_batch_physics_qc(
        clean_comp,
        baseline,
        ["VCLAY", "PHIT", "PERM", "SWT"],
        perm_min=0.001,
        perm_max=10000.0,
    )
    assert pass_qc["status"] == "pass"
    assert pass_qc["flags"]["coal_rows"] == 1
    assert pass_qc["flags"]["badhole_rows"] == 1

    bad_comp = clean_comp.copy()
    bad_comp.loc[0, "PHIE"] = 0.25  # PHIE > PHIT violation
    bad_comp.loc[1, "PHIT"] = 0.55  # OOB > 0.45
    fail_qc = _compute_batch_physics_qc(
        bad_comp,
        baseline,
        ["VCLAY", "PHIT", "PERM", "SWT"],
        perm_min=0.001,
        perm_max=10000.0,
    )
    assert fail_qc["status"] == "fail"
    assert fail_qc["phie_gt_phit"] == 1
    assert any("PHIE > PHIT" in msg for msg in fail_qc["issues"])
    assert any("PHIT out of physical bounds" in msg for msg in fail_qc["issues"])
