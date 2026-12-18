"""Domain tests for depth-interval trimming/nullification, gap-safe depth shift,
stray depth-island detection, Parquet snapshot restore, and v1 RBAC/UoM guards.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

from quick_pp.constants import M_PER_FT
from quick_pp.core.depth_interval import (
    build_depth_interval_mask,
    detect_stray_depth_islands,
    gap_safe_depth_shift,
    resolve_depth_interval_bounds_m,
)
from quick_pp.core.errors import PhysicalBoundsError, UnitConversionError


def test_resolve_depth_interval_bounds_validates_uom_and_conditions():
    top_m, bot_m = resolve_depth_interval_bounds_m(
        "below", top_depth=12000.0, depth_unit="ft"
    )
    assert bot_m is None
    assert top_m == pytest.approx(12000.0 * M_PER_FT, rel=1e-9)

    top_m2, bot_m2 = resolve_depth_interval_bounds_m(
        "outside", top_depth=3400.0, bottom_depth=3650.0, depth_unit="m"
    )
    assert top_m2 == pytest.approx(3400.0)
    assert bot_m2 == pytest.approx(3650.0)

    with pytest.raises(UnitConversionError):
        resolve_depth_interval_bounds_m(
            "below", top_depth=12000.0, depth_unit="furlongs"
        )

    with pytest.raises(PhysicalBoundsError):
        resolve_depth_interval_bounds_m(
            "between", top_depth=3700.0, bottom_depth=3600.0, depth_unit="m"
        )

    with pytest.raises(PhysicalBoundsError):
        resolve_depth_interval_bounds_m("below", top_depth=None, depth_unit="m")


def test_build_depth_interval_mask_handles_all_conditions_and_nans():
    depths = np.array([100.0, 200.0, np.nan, 300.0, 400.0])

    below_strict = build_depth_interval_mask(
        depths, "below", 200.0, None, inclusive=False
    )
    assert below_strict.tolist() == [False, False, False, True, True]

    below_inc = build_depth_interval_mask(depths, "below", 200.0, None, inclusive=True)
    assert below_inc.tolist() == [False, True, False, True, True]

    above_strict = build_depth_interval_mask(
        depths, "above", None, 300.0, inclusive=False
    )
    assert above_strict.tolist() == [True, True, False, False, False]

    between = build_depth_interval_mask(depths, "between", 200.0, 300.0)
    assert between.tolist() == [False, True, False, True, False]

    outside = build_depth_interval_mask(depths, "outside", 200.0, 300.0)
    assert outside.tolist() == [True, False, False, False, True]


def test_gap_safe_depth_shift_never_interpolates_across_unlogged_gaps():
    """Shifting a log with a large unlogged gap must preserve NaNs across the gap."""
    # Two continuous runs at 0.5 m spacing separated by a 500 m blank gap
    d_upper = np.arange(1000.0, 1010.0, 0.5)
    d_gap = np.arange(1010.0, 1510.0, 0.5)
    d_lower = np.arange(1510.0, 1520.0, 0.5)
    depths = np.concatenate([d_upper, d_gap, d_lower])

    vals = np.full(depths.shape, np.nan)
    vals[: d_upper.size] = 50.0
    vals[d_upper.size + d_gap.size :] = 150.0

    shifted = gap_safe_depth_shift(depths, vals, shift=1.0)

    # Interior of upper run shifted down by +1.0 m should equal 50.0
    assert np.allclose(shifted[2 : d_upper.size], 50.0)
    # Interior of the 500 m unlogged gap must stay NaN (no straight line bridging 50 -> 150!)
    gap_slice = shifted[d_upper.size + 4 : d_upper.size + d_gap.size - 4]
    assert np.all(np.isnan(gap_slice))
    # Interior of lower run shifted down by +1.0 m should equal 150.0
    assert np.allclose(shifted[d_upper.size + d_gap.size + 2 :], 150.0)


def test_detect_stray_depth_islands_flags_deep_fragment_and_ignores_ori():
    """Reproduces a main logged run (11,155-11,920 ft) + stray SP/RT/RS fragment (14,500-15,000 ft)."""
    d_main = np.arange(11155.0, 11920.0, 0.5) * M_PER_FT
    d_stray = np.arange(14500.0, 15000.0, 0.5) * M_PER_FT
    # Surface tie-in station at 0.0 ft in TVD/TVDSS (synthesized from WellSurvey) must be ignored
    depths = np.concatenate([[0.0], d_main, d_stray])

    n_main = d_main.size
    n_total = depths.size
    gr = np.full(n_total, np.nan)
    gr[1 : 1 + n_main] = 65.0
    rt = np.full(n_total, np.nan)
    rt[1 : 1 + n_main] = 20.0
    rt[1 + n_main :] = 15.0
    sp = np.full(n_total, np.nan)
    sp[1 + n_main :] = -12.0
    # Backup *_ORI curve only in stray zone must be ignored
    ori_only = np.full(n_total, np.nan)
    ori_only[1 + n_main :] = 99.0
    tvd = np.full(n_total, np.nan)
    tvd[0] = 0.0
    tvdss = np.full(n_total, np.nan)
    tvdss[0] = -25.0

    islands = detect_stray_depth_islands(
        depths,
        {"GR": gr, "RT": rt, "SP": sp, "GR_ORI": ori_only, "TVD": tvd, "TVDSS": tvdss},
    )
    assert len(islands) == 1
    isl = islands[0]
    assert isl["position"] == "below_main"
    assert isl["suggested_condition"] == "below"
    assert isl["curves"] == ["RT", "SP"]
    assert isl["gap_m"] == pytest.approx((14500.0 - 11919.5) * M_PER_FT, abs=1.0)
    assert d_main[-1] < isl["suggested_cutoff_m"] < d_stray[0]


def test_v1_depth_interval_preview_apply_restore_and_rbac(tmp_path, monkeypatch):
    """End-to-end test of v1 preview/apply/snapshots/restore, UoM rejection, RBAC, and ancillary safety."""
    monkeypatch.setenv("QPP_PARQUET_STORE_DIR", str(tmp_path / "parquet"))

    from quick_pp.app.backend.main import app, get_db_connector
    from quick_pp.app.backend.services.database import (
        _get_merged_dataframe_sync,
        invalidate_well_cache,
    )
    from quick_pp.app.backend.utils.auth import create_jwt_token, hash_password
    from quick_pp.app.backend.utils.db import get_db
    from quick_pp.database import models as db_models
    from quick_pp.database.parquet_store import reset_parquet_curve_store

    reset_parquet_curve_store()
    get_db_connector()
    uniq = uuid.uuid4().hex[:8]
    now = datetime.now(timezone.utc)
    well_name = f"WELL-TRIM-{uniq}"

    # Main run: 11,200 - 11,900 ft (step 10 ft); Stray run: 14,500 - 14,800 ft (step 10 ft)
    d_main_ft = np.arange(11200.0, 11910.0, 10.0)
    d_stray_ft = np.arange(14500.0, 14810.0, 10.0)
    d_main_m = d_main_ft * M_PER_FT
    d_stray_m = d_stray_ft * M_PER_FT

    with get_db() as session:
        viewer = db_models.User(
            username=f"viewer_trim_{uniq}",
            email=f"viewer_trim_{uniq}@example.com",
            hashed_password=hash_password("ValidPass123!"),
            role="user",
            status="ACTIVE",
            is_active=1,
            created_at=now,
        )
        editor = db_models.User(
            username=f"editor_trim_{uniq}",
            email=f"editor_trim_{uniq}@example.com",
            hashed_password=hash_password("ValidPass123!"),
            role="user",
            status="ACTIVE",
            is_active=1,
            created_at=now,
        )
        session.add_all([viewer, editor])
        session.flush()

        proj = db_models.Project(
            name=f"TrimProject_{uniq}",
            created_by=editor.user_id,
            created_at=now,
            updated_at=now,
        )
        session.add(proj)
        session.flush()

        well = db_models.Well(
            project_id=proj.project_id,
            name=well_name,
            uwi=f"UWI-TRIM-{uniq}",
            depth_uom="m",
            header_data={
                "start_depth": float(d_main_m[0]),
                "stop_depth": float(d_stray_m[-1]),
            },
            config_data={
                "focus_min_depth": float(d_main_m[0]),
                "focus_max_depth": float(d_stray_m[-1]),
            },
            created_at=now,
            updated_at=now,
        )
        session.add(well)
        session.flush()

        gr_curve = db_models.Curve(
            well_id=well.well_id, mnemonic="GR", data_type="numeric"
        )
        rt_curve = db_models.Curve(
            well_id=well.well_id, mnemonic="RT", data_type="numeric"
        )
        sp_curve = db_models.Curve(
            well_id=well.well_id, mnemonic="SP", data_type="numeric"
        )
        rt_ori = db_models.Curve(
            well_id=well.well_id, mnemonic="RT_ORI", data_type="numeric"
        )
        session.add_all([gr_curve, rt_curve, sp_curve, rt_ori])
        session.flush()

        for d in d_main_m:
            session.add(
                db_models.CurveData(
                    curve_id=gr_curve.curve_id, depth=float(d), value_numeric=60.0
                )
            )
            session.add(
                db_models.CurveData(
                    curve_id=rt_curve.curve_id, depth=float(d), value_numeric=15.0
                )
            )
            session.add(
                db_models.CurveData(
                    curve_id=rt_ori.curve_id, depth=float(d), value_numeric=15.0
                )
            )
        for d in d_stray_m:
            session.add(
                db_models.CurveData(
                    curve_id=rt_curve.curve_id, depth=float(d), value_numeric=22.0
                )
            )
            session.add(
                db_models.CurveData(
                    curve_id=sp_curve.curve_id, depth=float(d), value_numeric=-18.0
                )
            )
            session.add(
                db_models.CurveData(
                    curve_id=rt_ori.curve_id, depth=float(d), value_numeric=22.0
                )
            )

        # Add a FormationTop and WellSurvey station deeper than 12,000 ft to verify ancillary safety
        session.add(
            db_models.FormationTop(
                well_id=well.well_id,
                name="DeepMarker",
                depth=float(14600.0 * M_PER_FT),
            )
        )
        session.add(
            db_models.WellSurvey(
                well_id=well.well_id,
                md=float(14700.0 * M_PER_FT),
                inc=2.0,
                azim=120.0,
            )
        )

        session.add_all(
            [
                db_models.ProjectMember(
                    project_id=proj.project_id, user_id=viewer.user_id, role="viewer"
                ),
                db_models.ProjectMember(
                    project_id=proj.project_id, user_id=editor.user_id, role="editor"
                ),
            ]
        )

        pid = int(proj.project_id)
        wid = int(well.well_id)
        viewer_token = create_jwt_token(viewer.user_id)
        editor_token = create_jwt_token(editor.user_id)

    try:
        invalidate_well_cache(project_id=pid, well_name=well_name)
        client = TestClient(app)
        if True:
            base = f"/api/v1/wells/projects/{pid}/wells/{well_name}/depth-interval"

            # 1. Invalid UoM raises RFC 7807 422
            r_uom = client.post(
                f"{base}/preview",
                json={
                    "mode": "trim_well",
                    "condition": "below",
                    "top_depth": 12000.0,
                    "depth_unit": "leagues",
                },
                headers={"Authorization": f"Bearer {viewer_token}"},
            )
            assert r_uom.status_code == 422
            assert r_uom.json()["error_code"] == "UNRECOGNIZED_OR_INCOMPATIBLE_UNIT"

            # 2. Preview trim_well > 12,000 ft
            r_prev = client.post(
                f"{base}/preview",
                json={
                    "mode": "trim_well",
                    "condition": "below",
                    "top_depth": 12000.0,
                    "depth_unit": "ft",
                },
                headers={"Authorization": f"Bearer {viewer_token}"},
            )
            assert r_prev.status_code == 200, r_prev.text
            prev = r_prev.json()
            assert prev["would_empty_well"] is False
            affected_map = {
                c["curve"]: c["samples_removed"] for c in prev["affected_curves"]
            }
            assert affected_map == {
                "RT": len(d_stray_m),
                "RT_ORI": len(d_stray_m),
                "SP": len(d_stray_m),
            }
            assert prev["new_range_m"]["max"] == pytest.approx(
                float(d_main_m[-1]), abs=0.05
            )
            assert prev["ancillary_in_interval"]["counts"]["formation_tops"] == 1
            assert prev["ancillary_in_interval"]["counts"]["survey_points"] == 1
            assert len(prev["stray_islands"]) == 1

            # 3. RBAC: viewer cannot apply trim
            r_forbid = client.post(
                f"{base}/apply",
                json={
                    "mode": "trim_well",
                    "condition": "below",
                    "top_depth": 12000.0,
                    "depth_unit": "ft",
                    "confirm": True,
                },
                headers={"Authorization": f"Bearer {viewer_token}"},
            )
            assert r_forbid.status_code == 403
            assert r_forbid.json()["error_code"] == "TENANT_ACCESS_DENIED"

            # 4. Missing confirm=True rejected
            r_noconf = client.post(
                f"{base}/apply",
                json={
                    "mode": "trim_well",
                    "condition": "below",
                    "top_depth": 12000.0,
                    "depth_unit": "ft",
                    "confirm": False,
                },
                headers={"Authorization": f"Bearer {editor_token}"},
            )
            assert r_noconf.status_code == 422

            # 5. Guard against wiping entire well
            r_wipe = client.post(
                f"{base}/apply",
                json={
                    "mode": "trim_well",
                    "condition": "below",
                    "top_depth": 0.0,
                    "depth_unit": "ft",
                    "confirm": True,
                },
                headers={"Authorization": f"Bearer {editor_token}"},
            )
            assert r_wipe.status_code == 422

            # 6. Apply confirmed trim > 12,000 ft (creates Parquet snapshot v1, preserves ancillary by default)
            r_apply = client.post(
                f"{base}/apply",
                json={
                    "mode": "trim_well",
                    "condition": "below",
                    "top_depth": 12000.0,
                    "depth_unit": "ft",
                    "snapshot_before_delete": True,
                    "prune_ancillary": False,
                    "confirm": True,
                },
                headers={"Authorization": f"Bearer {editor_token}"},
            )
            assert r_apply.status_code == 200, r_apply.text
            app_body = r_apply.json()
            assert app_body["applied"] is True
            assert app_body["snapshot_version"] == 1

            # Verify DB merged DataFrame now ends at 11,900 ft and ancillary rows were preserved
            trimmed_df = _get_merged_dataframe_sync(pid, well_name)
            assert float(trimmed_df["DEPTH"].max()) == pytest.approx(
                float(d_main_m[-1]), abs=0.05
            )
            with get_db() as session:
                assert (
                    session.query(db_models.FormationTop)
                    .filter(db_models.FormationTop.well_id == wid)
                    .count()
                    == 1
                )
                assert (
                    session.query(db_models.WellSurvey)
                    .filter(db_models.WellSurvey.well_id == wid)
                    .count()
                    == 1
                )

            # 7. List snapshots & restore snapshot v1
            r_snaps = client.get(
                f"{base}/snapshots",
                headers={"Authorization": f"Bearer {viewer_token}"},
            )
            assert r_snaps.status_code == 200
            snaps = r_snaps.json()["snapshots"]
            assert len(snaps) == 1
            assert snaps[0]["curve_version"] == 1

            r_rest = client.post(
                f"{base}/restore",
                json={"curve_version": 1},
                headers={"Authorization": f"Bearer {editor_token}"},
            )
            assert r_rest.status_code == 200, r_rest.text
            assert r_rest.json()["restored_version"] == 1

            restored_df = _get_merged_dataframe_sync(pid, well_name)
            assert float(restored_df["DEPTH"].max()) == pytest.approx(
                float(d_stray_m[-1]), abs=0.05
            )

            # 8. Curve-scoped nullify_curves only removes SP in [14500, 14800 ft], keeping RT intact
            r_null = client.post(
                f"{base}/apply",
                json={
                    "mode": "nullify_curves",
                    "condition": "between",
                    "top_depth": 14500.0,
                    "bottom_depth": 14800.0,
                    "depth_unit": "ft",
                    "curves": ["SP"],
                    "snapshot_before_delete": False,
                    "confirm": True,
                },
                headers={"Authorization": f"Bearer {editor_token}"},
            )
            assert r_null.status_code == 200, r_null.text
            after_null = _get_merged_dataframe_sync(pid, well_name)
            assert "SP" not in after_null.columns or after_null["SP"].isna().all()
            assert int(after_null["RT"].notna().sum()) == len(d_main_m) + len(d_stray_m)
    finally:
        reset_parquet_curve_store()
