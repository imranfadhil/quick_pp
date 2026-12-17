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
