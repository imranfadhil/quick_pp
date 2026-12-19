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
