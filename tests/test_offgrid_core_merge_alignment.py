"""Regression tests for snapping and consolidating off-grid discrete core rows.

Guards against depth-shifted core LAS/curve imports injecting interleaved
wireline-NaN rows into a continuous wireline depth grid (which fractures plots
and depth-step integrations) while preserving 100% of core plugs and real
unlogged gaps.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from quick_pp.database.models import Base, Curve, CurveData
from quick_pp.database.objects import Project, Well
from quick_pp.las_handler import (
    consolidate_offgrid_sparse_rows,
    merge_well_curves_with_dedup,
)


def _wireline_frame(
    start: float = 3230.0, n: int = 80, step: float = 0.1524
) -> pd.DataFrame:
    depths = np.round(start + np.arange(n) * step, 4)
    return pd.DataFrame(
        {
            "DEPTH": depths,
            "WELL_NAME": "2-5-H1",
            "GR": 45.0 + 15.0 * np.sin(np.linspace(0, 6, n)),
            "RHOB": 2.30 + 0.15 * np.cos(np.linspace(0, 6, n)),
            "NPHI": 0.22 - 0.04 * np.sin(np.linspace(0, 6, n)),
            "CALI": np.full(n, 8.5),
            "RT": np.full(n, 15.0),
        }
    )


def _shifted_core_frame(start: float = 3232.0, n: int = 20) -> pd.DataFrame:
    # Non-uniform stretch-shifted depths (~0.3755 m spacing, mimicking 2-5-H1)
    depths = np.round(start + np.arange(n) * 0.3755 + 0.041, 4)
    return pd.DataFrame(
        {
            "DEPTH": depths,
            "WELL_NAME": "2-5-H1",
            "DEPTH_ORIG": 10605.0 + np.arange(n, dtype=float),
            "CPOR": np.linspace(0.12, 0.26, n),
            "CPORE": np.linspace(0.12, 0.26, n),
            "CKHL": np.geomspace(1.0, 250.0, n),
            "CGD": np.full(n, 2.65),
        }
    )


def test_merge_snaps_offgrid_core_onto_wireline_grid():
    wl = _wireline_frame()
    core = _shifted_core_frame()

    merged, summary = merge_well_curves_with_dedup(wl, core)

    assert len(merged) == len(wl)
    assert merged["GR"].isna().sum() == 0
    assert merged["RHOB"].isna().sum() == 0
    assert merged["CPOR"].notna().sum() == len(core)
    assert merged["CKHL"].notna().sum() == len(core)
    assert set(core["CPOR"].round(6)) == set(merged["CPOR"].dropna().round(6))
    assert "CPOR" in summary["appended_curves"]


def test_merge_snaps_existing_core_when_wireline_imported_second():
    wl = _wireline_frame()
    core = _shifted_core_frame()

    merged, summary = merge_well_curves_with_dedup(core, wl)

    assert len(merged) == len(wl)
    assert merged["GR"].isna().sum() == 0
    assert merged["CPOR"].notna().sum() == len(core)
    assert "CPOR" in summary["realigned_curves"]
    assert "CPOR" in summary["appended_curves"]
    assert "GR" in summary["appended_curves"]


def test_merge_does_not_snap_core_plug_inside_unlogged_gap():
    wl_top = _wireline_frame(start=3200.0, n=30)
    wl_bot = _wireline_frame(start=3220.0, n=30)
    wl = pd.concat([wl_top, wl_bot], ignore_index=True)

    # One plug inside the continuous top interval and one inside the 15 m unlogged gap
    plug_in_log = round(float(wl_top["DEPTH"].iloc[10]) + 0.05, 4)
    plug_in_gap = round(float(wl_top["DEPTH"].iloc[-1]) + 0.05, 4)
    core = pd.DataFrame(
        {
            "DEPTH": [plug_in_log, plug_in_gap],
            "CPOR": [0.18, 0.21],
            "CKHL": [12.0, 35.0],
        }
    )

    merged, _ = merge_well_curves_with_dedup(wl, core)

    # Plug in continuous log snapped; plug inside real gap stayed at its exact depth
    assert len(merged) == len(wl) + 1
    assert merged["CPOR"].notna().sum() == 2
    gap_row = merged[np.isclose(merged["DEPTH"], plug_in_gap, atol=1e-4)]
    assert len(gap_row) == 1
    assert pd.isna(gap_row["GR"].iloc[0])
    assert float(gap_row["CPOR"].iloc[0]) == 0.21


def test_merge_collision_safe_preserves_closely_spaced_plugs():
    wl = _wireline_frame(start=3230.0, n=40)
    target = float(wl["DEPTH"].iloc[15])
    # Two plugs both closest to `target` (one 0.01 m above, one 0.04 m below)
    core = pd.DataFrame(
        {
            "DEPTH": [round(target - 0.01, 4), round(target + 0.04, 4)],
            "CPOR": [0.19, 0.24],
        }
    )

    merged, _ = merge_well_curves_with_dedup(wl, core)

    # Closest plug snaps onto `target`; colliding plug is preserved untouched (no silent drop)
    assert merged["CPOR"].notna().sum() == 2
    assert set(merged["CPOR"].dropna().round(6)) == {0.19, 0.24}


def test_consolidate_offgrid_sparse_rows_restores_continuous_wireline_grid():
    # Build a short 100%-cored interval where raw interleaved DEPTH diffs have median < 0.1524 m
    wl = _wireline_frame(start=3230.0, n=40)
    core = _shifted_core_frame(start=3230.3, n=15)
    # Simulate legacy outer-union merge that left 15 off-grid core-only rows
    union_df = (
        pd.concat([wl, core], ignore_index=True)
        .sort_values("DEPTH")
        .reset_index(drop=True)
    )
    assert union_df["GR"].isna().sum() == len(core)

    cleaned = consolidate_offgrid_sparse_rows(union_df, depth_col="DEPTH")

    assert len(cleaned) == len(wl)
    assert cleaned["GR"].isna().sum() == 0
    assert cleaned["RHOB"].isna().sum() == 0
    assert cleaned["CPOR"].notna().sum() == len(core)
    assert set(core["CPOR"].round(6)) == set(cleaned["CPOR"].dropna().round(6))


def test_consolidate_preserves_dense_depth_orig_and_real_wireline_nulls():
    wl = _wireline_frame(start=3200.0, n=50)
    wl["DEPTH_ORIG"] = np.round(wl["DEPTH"] / 0.3048, 2)
    # Real unlogged GR interval on rows 15..24 while other logs & DEPTH_ORIG exist
    wl.loc[15:24, "GR"] = np.nan

    cleaned = consolidate_offgrid_sparse_rows(wl, depth_col="DEPTH")

    assert len(cleaned) == len(wl)
    assert cleaned["GR"].isna().sum() == 10
    assert cleaned["DEPTH_ORIG"].notna().sum() == len(wl)


def test_well_db_roundtrip_consolidates_legacy_offgrid_core_curves():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)

    wl = _wireline_frame(start=3230.0, n=40)
    core = _shifted_core_frame(start=3231.0, n=10)

    with Session() as session:
        proj = Project(session, name="CoreConsolidationTest")
        session.flush()
        well = Well(session, project_id=proj.project_id, name="2-5-H1", uwi="2-5-H01")
        session.add(well._orm_well)
        session.flush()

        # Insert wireline curves on the regular 0.1524 m grid and core curves on off-grid depths
        for col in ("GR", "RHOB", "NPHI"):
            orm_c = Curve(
                well_id=well.well_id, mnemonic=col, unit="", data_type="numeric"
            )
            session.add(orm_c)
            session.flush()
            session.add_all(
                [
                    CurveData(
                        curve_id=orm_c.curve_id,
                        depth=float(d),
                        value_numeric=float(v),
                    )
                    for d, v in zip(wl["DEPTH"], wl[col], strict=True)
                ]
            )

        for col in ("CPOR", "CKHL"):
            orm_c = Curve(
                well_id=well.well_id, mnemonic=col, unit="", data_type="numeric"
            )
            session.add(orm_c)
            session.flush()
            session.add_all(
                [
                    CurveData(
                        curve_id=orm_c.curve_id,
                        depth=float(d),
                        value_numeric=float(v),
                    )
                    for d, v in zip(core["DEPTH"], core[col], strict=True)
                ]
            )
        session.commit()

        well_loaded = proj.get_well("2-5-H1")
        df_opt = well_loaded.get_data_optimized()
        df_orm = well_loaded.get_data()

        for df_res in (df_opt, df_orm):
            assert len(df_res) == len(wl)
            assert df_res["GR"].isna().sum() == 0
            assert df_res["CPOR"].notna().sum() == len(core)
            assert df_res["CKHL"].notna().sum() == len(core)


def test_consolidate_handles_offgrid_core_rows_when_tvd_tvdss_and_flags_present():
    wl = _wireline_frame(start=3230.0, n=50)
    core = _shifted_core_frame(start=3230.5, n=12)
    union_df = (
        pd.concat([wl, core], ignore_index=True)
        .sort_values("DEPTH")
        .reset_index(drop=True)
    )
    # Simulate Survey TVD/TVDSS, BS, and BADHOLE populated on every row (including off-grid core rows)
    union_df["TVD"] = union_df["DEPTH"] * 0.96
    union_df["TVDSS"] = union_df["TVD"] - 47.85
    union_df["BS"] = 12.25
    union_df["BADHOLE"] = 0.0

    cleaned = consolidate_offgrid_sparse_rows(union_df, depth_col="DEPTH")

    assert len(cleaned) == len(wl)
    assert cleaned["GR"].isna().sum() == 0
    assert cleaned["RHOB"].isna().sum() == 0
    assert cleaned["CPOR"].notna().sum() == len(core)
    assert cleaned["TVD"].notna().sum() == len(wl)
    assert cleaned["TVDSS"].notna().sum() == len(wl)


def test_consolidate_drops_orphan_tvd_ghost_rows_while_preserving_real_gaps():
    wl = _wireline_frame(start=3230.0, n=50)
    # Create a real 1-sample gap (index 15) and a real 3-sample gap (indices 30..32)
    wl.loc[15, ["GR", "RHOB", "NPHI", "CALI", "RT"]] = np.nan
    wl.loc[30:32, ["GR", "RHOB", "NPHI", "CALI", "RT"]] = np.nan

    # Inject 5 off-grid ghost TVD/TVDSS-only rows strictly between contiguous wireline samples
    # (simulating deleted core curves after Survey TVD/TVDSS was written on the union grid)
    ghost_depths = [
        round(float(wl["DEPTH"].iloc[i]) + 0.055, 4) for i in (5, 8, 10, 22, 40)
    ]
    ghost_df = pd.DataFrame(
        {
            "DEPTH": ghost_depths,
            "WELL_NAME": "2-5-H1",
            "GR": np.nan,
            "RHOB": np.nan,
            "NPHI": np.nan,
            "CALI": np.nan,
            "RT": np.nan,
        }
    )
    combined = (
        pd.concat([wl, ghost_df], ignore_index=True)
        .sort_values("DEPTH")
        .reset_index(drop=True)
    )
    combined["TVD"] = combined["DEPTH"] * 0.96
    combined["TVDSS"] = combined["TVD"] - 47.85

    cleaned = consolidate_offgrid_sparse_rows(combined, depth_col="DEPTH")

    # All 5 off-grid ghost rows dropped; all 50 original wireline rows (including the 4 real gap rows) preserved!
    assert len(cleaned) == len(wl)
    assert cleaned["GR"].isna().sum() == 4
    # No ghost depth remains
    for gd in ghost_depths:
        assert not np.any(np.isclose(cleaned["DEPTH"].to_numpy(), gd, atol=1e-4))


def test_survey_minimum_curvature_writes_tvd_on_wireline_grid_not_offgrid_stations():
    from quick_pp.app.backend.services.ancillary import (
        _apply_survey_minimum_curvature_to_well,
    )

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)

    wl = _wireline_frame(start=3230.0, n=40)
    # Off-grid survey station MDs that do not align with the 0.1524 m wireline grid
    surveys = [
        {"md": 3229.11, "inc": 10.0, "azim": 45.0},
        {"md": 3232.33, "inc": 12.0, "azim": 46.0},
        {"md": 3235.77, "inc": 14.0, "azim": 47.0},
        {"md": 3238.91, "inc": 15.0, "azim": 48.0},
    ]

    with Session() as session:
        proj = Project(session, name="SurveyGridAlignmentTest")
        session.flush()
        well = Well(
            session, project_id=proj.project_id, name="2-5-H1", uwi="2-5-H01-SURV"
        )
        session.add(well._orm_well)
        session.flush()
        # Import via update_data_from_las_parse (which strips WELL_NAME curve from DB)
        well.update_data_from_las_parse(wl, pd.DataFrame())
        session.flush()

        res = _apply_survey_minimum_curvature_to_well(
            well, surveys, df_elevation_override=47.85
        )
        session.commit()

        assert res["tvd_points"] == len(wl)
        df_after = well.get_data_optimized()
        assert len(df_after) == len(wl)
        assert df_after["GR"].isna().sum() == 0
        assert df_after["TVD"].notna().sum() == len(wl)
        assert df_after["TVDSS"].notna().sum() == len(wl)


def test_add_curve_data_float32_endpoint_and_replace_all_no_unique_violation():
    """Regression for PostgreSQL REAL (float32) endpoint UniqueViolation at 3316.224 m."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)

    # > 800 points ending at 3316.224 (where float32 rounds up to 3316.22412109375 > 3316.224 + 1e-4)
    n = 920
    depths = np.round(3316.224 - np.arange(n - 1, -1, -1) * 0.1524, 4)
    assert float(depths[-1]) == 3316.224

    with Session() as session:
        proj = Project(session, name="Float32EndpointTest")
        session.flush()
        well = Well(
            session, project_id=proj.project_id, name="2-5-H1", uwi="2-5-H01-F32"
        )
        session.add(well._orm_well)
        session.flush()

        # Pre-seed curve_data with float32-rounded depths + an out-of-range stale depth
        existing_map = {float(np.float32(d)): float(d * 0.97) for d in depths}
        existing_map[0.0] = 0.0
        well.add_curve_data("TVD", existing_map, unit="m")
        session.flush()

        # 1. Partial range replacement (replace_all=False) with >800 float64 keys ending at 3316.224
        update_map = {float(d): float(d * 0.96) for d in depths}
        well.add_curve_data("TVD", update_map, unit="m", replace_all=False)
        session.flush()

        # 2. Full curve replacement (replace_all=True) purges stale 0.0 row cleanly
        well.add_curve_data("TVD", update_map, unit="m", replace_all=True)
        session.commit()

        tvd_curve = next(c for c in well._orm_well.curves if c.mnemonic == "TVD")
        saved_depths = [float(r.depth) for r in tvd_curve.data]
        assert len(saved_depths) == n
        assert 0.0 not in saved_depths
