"""Regression tests ensuring SCAL/RCA ancillary imports never wipe LAS-imported
CPORE/CPERM curves, while explicit pure-RCA deletions stay non-circular.
"""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.utils.db import get_db
from quick_pp.database import objects as db_objects


def _create_las_well_with_core_curves(
    well_name: str,
    n_log: int = 80,
    n_poro: int = 25,
    n_perm: int = 20,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Create a project and well with LAS-imported wireline + CPORE/CPERM curves."""
    depths = np.round(3230.0 + np.arange(n_log) * 0.1524, 4)
    gr = 50.0 + 10.0 * np.sin(np.linspace(0, 4, n_log))
    cpore = np.full(n_log, np.nan)
    cperm = np.full(n_log, np.nan)

    poro_idx = np.linspace(5, n_log - 6, n_poro, dtype=int)
    perm_idx = poro_idx[:n_perm]
    cpore[poro_idx] = np.linspace(0.14, 0.25, n_poro)
    cperm[perm_idx] = np.geomspace(2.0, 400.0, n_perm)

    las_df = pd.DataFrame(
        {
            "DEPTH": depths,
            "WELL_NAME": well_name,
            "GR": gr,
            "CPORE": cpore,
            "CPERM": cperm,
        }
    )

    with get_db() as session:
        proj = db_objects.Project(session, name=f"ScalLasCore-{uuid4().hex[:8]}")
        session.flush()
        well = db_objects.Well(
            session,
            project_id=proj.project_id,
            name=well_name,
            uwi=f"UWI-{uuid4().hex[:8]}",
            header_data={
                "curve_lineage": [
                    {"raw_curve": "GR", "stored_curve": "GR"},
                    {"raw_curve": "CPORE", "stored_curve": "CPORE"},
                    {"raw_curve": "CPERM", "stored_curve": "CPERM"},
                ]
            },
        )
        session.add(well._orm_well)
        session.flush()
        well.update_data_from_las_parse(las_df, pd.DataFrame())
        session.commit()
        pid = proj.project_id

    db_service.invalidate_well_cache(project_id=pid, well_name=well_name)
    return pid, depths, poro_idx, perm_idx


def test_adding_scal_preserves_las_imported_cpore_and_cperm():
    well_name = f"2-5-H1-{uuid4().hex[:6]}"
    pid, depths, poro_idx, perm_idx = _create_las_well_with_core_curves(
        well_name, n_log=80, n_poro=25, n_perm=20
    )

    before = db_service._get_merged_dataframe_sync(pid, well_name)
    assert before["CPORE"].notna().sum() == 25
    assert before["CPERM"].notna().sum() == 20

    # Add SCAL capillary pressure data for only 3 plugs (with plug poro/perm)
    scal_rows = []
    for k, p_i in enumerate(poro_idx[:3], start=1):
        for pc, sw in ((1.0, 0.85), (5.0, 0.45), (20.0, 0.22)):
            scal_rows.append(
                {
                    "sample_name": f"SCAL-{k}",
                    "depth": float(depths[p_i]),
                    "porosity": 0.20 + 0.01 * k,
                    "permeability": 50.0 * k,
                    "pc": pc,
                    "sw": sw,
                    "experiment_type": "porous_plate",
                    "cycle": "drainage",
                }
            )

    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=pid)
        well = proj.get_well(well_name)
        well.replace_scal_pc_data(scal_rows, append=False)
        saved_pc = well.get_scal_pc_data()
        session.commit()

    assert len(saved_pc) == 9
    db_service.invalidate_well_cache(project_id=pid, well_name=well_name)

    after = db_service._get_merged_dataframe_sync(pid, well_name)
    # All 25 LAS CPORE and 20 LAS CPERM points must remain intact (never reduced to 3)
    assert after["CPORE"].notna().sum() == 25
    assert after["CPERM"].notna().sum() == 20
    # Uncovered LAS plugs keep their exact original LAS values
    uncovered_i = int(poro_idx[-1])
    assert float(after["CPORE"].iloc[uncovered_i]) == pytest.approx(
        float(before["CPORE"].iloc[uncovered_i]), rel=1e-4
    )
    uncovered_k = int(perm_idx[-1])
    assert float(after["CPERM"].iloc[uncovered_k]) == pytest.approx(
        float(before["CPERM"].iloc[uncovered_k]), rel=1e-4
    )


def test_adding_scal_with_porosity_only_preserves_las_cperm():
    well_name = f"2-5-H1-PoroOnly-{uuid4().hex[:6]}"
    pid, depths, poro_idx, _ = _create_las_well_with_core_curves(
        well_name, n_log=60, n_poro=15, n_perm=12
    )

    scal_rows = [
        {
            "sample_name": "SCAL-1",
            "depth": float(depths[poro_idx[0]]),
            "porosity": 0.215,
            "pc": 4.0,
            "sw": 0.40,
        },
        {
            "sample_name": "SCAL-2",
            "depth": float(depths[poro_idx[1]]),
            "porosity": 0.195,
            "pc": 8.0,
            "sw": 0.30,
        },
    ]

    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=pid)
        well = proj.get_well(well_name)
        well.replace_scal_pc_data(scal_rows, append=False)
        session.commit()

    db_service.invalidate_well_cache(project_id=pid, well_name=well_name)
    after = db_service._get_merged_dataframe_sync(pid, well_name)
    assert after["CPORE"].notna().sum() == 15
    assert after["CPERM"].notna().sum() == 12


def test_pure_rca_deletion_does_not_resurrect_from_curve_data():
    """Anti-circularity: on a pure-RCA well whose shifted CPORE/CPERM were also saved
    to curve_data, deleting RCA plugs must remove them without ghost resurrection.
    """
    well_name = f"Pure-RCA-Well-{uuid4().hex[:6]}"
    n_log = 50
    depths = np.round(2500.0 + np.arange(n_log) * 0.1524, 4)
    wl_df = pd.DataFrame(
        {
            "DEPTH": depths,
            "WELL_NAME": well_name,
            "GR": np.full(n_log, 60.0),
        }
    )

    rca_indices = [5, 10, 15, 20, 25, 30]
    rca_samples = [
        {
            "sample_name": f"RCA-{k + 1}",
            "depth": float(depths[i]),
            "porosity": 0.16 + 0.01 * k,
            "permeability": 10.0 * (k + 1),
        }
        for k, i in enumerate(rca_indices)
    ]

    with get_db() as session:
        proj = db_objects.Project(session, name=f"PureRcaDel-{uuid4().hex[:8]}")
        session.flush()
        well = db_objects.Well(
            session,
            project_id=proj.project_id,
            name=well_name,
            uwi=f"UWI-{uuid4().hex[:8]}",
            header_data={"curve_lineage": [{"raw_curve": "GR", "stored_curve": "GR"}]},
        )
        session.add(well._orm_well)
        session.flush()
        well.update_data_from_las_parse(wl_df, pd.DataFrame())
        well.replace_rca_samples(rca_samples, append=False)
        # Simulate Core Depth Shift / Overburden persisting mirrored CPORE/CPERM to curve_data
        cp_arr = np.full(n_log, np.nan)
        ck_arr = np.full(n_log, np.nan)
        for k, i in enumerate(rca_indices):
            cp_arr[i] = 0.16 + 0.01 * k
            ck_arr[i] = 10.0 * (k + 1)
        well.update_data(
            pd.DataFrame({"DEPTH": depths, "CPORE": cp_arr, "CPERM": ck_arr})
        )
        session.commit()
        pid = proj.project_id

    db_service.invalidate_well_cache(project_id=pid, well_name=well_name)
    before = db_service._get_merged_dataframe_sync(pid, well_name)
    assert before["CPORE"].notna().sum() == 6
    assert before["CPERM"].notna().sum() == 6

    # Explicitly delete 2 RCA plugs (leaving 4)
    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=pid)
        well = proj.get_well(well_name)
        well.replace_rca_samples(rca_samples[:4], append=False)
        session.commit()

    db_service.invalidate_well_cache(project_id=pid, well_name=well_name)
    after = db_service._get_merged_dataframe_sync(pid, well_name)
    assert after["CPORE"].notna().sum() == 4
    assert after["CPERM"].notna().sum() == 4


def test_clearing_rca_on_las_well_preserves_las_core_curves():
    """Clearing RCA samples on a well whose CPORE/CPERM came from LAS must not erase LAS curves."""
    well_name = f"LAS-Plus-SCAL-{uuid4().hex[:6]}"
    pid, depths, poro_idx, _ = _create_las_well_with_core_curves(
        well_name, n_log=60, n_poro=20, n_perm=15
    )

    scal_rows = [
        {
            "sample_name": f"SCAL-{k + 1}",
            "depth": float(depths[poro_idx[k]]),
            "porosity": 0.21,
            "permeability": 45.0,
            "pc": 5.0,
            "sw": 0.35,
        }
        for k in range(3)
    ]

    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=pid)
        well = proj.get_well(well_name)
        well.replace_scal_pc_data(scal_rows, append=False)
        session.commit()

    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=pid)
        well = proj.get_well(well_name)
        well.replace_rca_samples([], append=False)
        session.commit()

    db_service.invalidate_well_cache(project_id=pid, well_name=well_name)
    after = db_service._get_merged_dataframe_sync(pid, well_name)
    assert after["CPORE"].notna().sum() == 20
    assert after["CPERM"].notna().sum() == 15


def test_extract_discrete_rca_samples_respects_discreteness_and_converts_ft_depth_orig():
    from quick_pp.las_handler import extract_discrete_rca_samples_from_df

    n = 100
    depths_m = np.round(3230.0 + np.arange(n) * 0.1524, 4)
    df = pd.DataFrame(
        {
            "DEPTH": depths_m,
            "GR": np.full(n, 55.0),
            "CPORE": np.full(n, np.nan),
            "CKHL": np.full(n, np.nan),
            "CGD": np.full(n, np.nan),
            "DEPTH_ORIG": np.full(n, np.nan),
        }
    )
    plug_idx = [10, 20, 30, 40, 50]
    for k, i in enumerate(plug_idx):
        df.loc[i, "CPORE"] = 18.0 + k  # percent -> must normalize to v/v
        df.loc[i, "CKHL"] = 15.0 * (k + 1)
        df.loc[i, "CGD"] = 2.65
        # Original depth in feet, shifted by +12.5 ft (3.81 m)
        df.loc[i, "DEPTH_ORIG"] = round((depths_m[i] - 3.81) / 0.3048, 2)

    samples = extract_discrete_rca_samples_from_df(df)
    assert len(samples) == 5
    assert samples[0]["porosity"] == pytest.approx(0.18, abs=1e-4)
    assert samples[0]["permeability"] == pytest.approx(15.0, abs=1e-3)
    assert samples[0]["grain_density"] == pytest.approx(2.65, abs=1e-3)
    assert samples[0]["shift_m"] == pytest.approx(3.81, abs=0.02)

    # Discreteness guard: a continuous interpolated CPORE curve on every wireline row must NOT be extracted
    df_cont = pd.DataFrame(
        {
            "DEPTH": depths_m,
            "GR": np.full(n, 55.0),
            "CPORE": np.linspace(0.10, 0.25, n),
        }
    )
    assert extract_discrete_rca_samples_from_df(df_cont) == []


def test_seed_rca_samples_from_las_is_idempotent_and_preserves_scal():
    from quick_pp.las_handler import extract_discrete_rca_samples_from_df

    well_name = f"Seed-Idempotent-{uuid4().hex[:6]}"
    pid, depths, poro_idx, _ = _create_las_well_with_core_curves(
        well_name, n_log=80, n_poro=12, n_perm=10
    )

    # First attach SCAL data on 2 of the depths
    scal_rows = [
        {
            "sample_name": "SCAL-A",
            "depth": float(depths[poro_idx[0]]),
            "porosity": 0.222,
            "permeability": 88.0,
            "pc": 5.0,
            "sw": 0.35,
        },
        {
            "sample_name": "SCAL-B",
            "depth": float(depths[poro_idx[1]]),
            "porosity": 0.191,
            "permeability": 44.0,
            "pc": 10.0,
            "sw": 0.25,
        },
    ]

    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=pid)
        well = proj.get_well(well_name)
        well.replace_scal_pc_data(scal_rows, append=False)
        session.flush()

        df_well = well.get_data_optimized()
        extracted = extract_discrete_rca_samples_from_df(df_well)
        assert len(extracted) == 12

        res1 = well.seed_rca_samples_from_las(extracted)
        assert res1["added"] == 10  # 2 depths already occupied by SCAL-A & SCAL-B
        # Running a second time must be a complete no-op
        res2 = well.seed_rca_samples_from_las(extracted)
        assert res2["added"] == 0
        assert res2["enriched"] == 0

        core_map = well.get_core_data()
        assert len(core_map) == 12
        assert "SCAL-A" in core_map
        assert "SCAL-B" in core_map
        # SCAL Pc data and original SCAL porosity preserved intact
        scal_after = well.get_scal_pc_data()
        assert len(scal_after) == 2
        session.commit()
