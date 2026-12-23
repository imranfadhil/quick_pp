"""Domain tests for Parquet read-through caching, selective curve pushdown, and Choo SHF fast loading."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from quick_pp.database.models import Base
from quick_pp.database.objects import Project
from quick_pp.database.parquet_store import (
    get_parquet_curve_store,
    reset_parquet_curve_store,
)


def test_well_parquet_read_cache_selective_pushdown_and_strict_invalidation(
    tmp_path, monkeypatch
):
    """Verify full reads populate Parquet read cache, selective column pushdown hits it,
    and mutations via update_data / add_curve_data strictly invalidate stale values.
    """
    monkeypatch.setenv("QPP_PARQUET_STORE_DIR", str(tmp_path / "parquet_store"))
    reset_parquet_curve_store()

    db_file = tmp_path / "well_cache.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)

    n = 120
    depths = np.linspace(2000.0, 2059.5, n)
    raw_df = pd.DataFrame(
        {
            "WELL_NAME": "CACHE-W1",
            "DEPTH": depths,
            "GR": np.linspace(30.0, 90.0, n),
            "RHOB": np.full(n, 2.40),
            "NPHI": np.full(n, 0.22),
            "RT": np.full(n, 25.0),
            "PHIT": np.full(n, 0.20),
            "SWT": np.full(n, 0.35),
        }
    )

    with SessionLocal() as session:
        proj = Project(db_session=session, name="CacheProj", description="cache test")
        proj.save()
        proj.read_dataframe(raw_df)
        proj.save()
        session.commit()
        pid = int(proj.project_id)
        wid = int(proj.get_well("CACHE-W1").well_id)

    store = get_parquet_curve_store()
    # Read cache is populated on first clean full read and never bumps vN snapshot versions
    with SessionLocal() as session:
        proj = Project.load(session, project_id=pid)
        well = proj.get_well("CACHE-W1")
        full_df = well.get_data_optimized()
        assert len(full_df) == n
        assert {"DEPTH", "WELL_NAME", "GR", "RHOB", "PHIT", "SWT"}.issubset(
            set(full_df.columns)
        )
        assert store.list_versions(pid, wid) == []
        assert store._read_cache_path(pid, wid).is_file()

        # Selective pushdown reads only requested columns + DEPTH/WELL_NAME
        subset = well.get_data_optimized(columns=["GR", "PHIT"])
        assert set(subset.columns) == {"DEPTH", "WELL_NAME", "GR", "PHIT"}
        assert len(subset) == n
        assert np.allclose(subset["PHIT"].to_numpy(), 0.20, atol=1e-5)

    # Updating a curve via Well.update_data must invalidate cache and serve fresh values
    with SessionLocal() as session:
        proj = Project.load(session, project_id=pid)
        well = proj.get_well("CACHE-W1")
        patch_df = pd.DataFrame({"DEPTH": depths, "PHIT": np.full(n, 0.28)})
        well.update_data(patch_df)
        session.commit()
        assert not store._read_cache_path(pid, wid).is_file()

    with SessionLocal() as session:
        proj = Project.load(session, project_id=pid)
        well = proj.get_well("CACHE-W1")
        # Selective SQL fallback before cache rebuild must already see 0.28
        sub_after = well.get_data_optimized(columns=["PHIT"])
        assert np.allclose(sub_after["PHIT"].to_numpy(), 0.28, atol=1e-5)
        # Full read rebuilds fresh cache with 0.28
        full_after = well.get_data_optimized()
        assert np.allclose(full_after["PHIT"].to_numpy(), 0.28, atol=1e-5)
        assert store._read_cache_path(pid, wid).is_file()

    # add_curve_data must also invalidate the read cache
    with SessionLocal() as session:
        proj = Project.load(session, project_id=pid)
        well = proj.get_well("CACHE-W1")
        well.add_curve_data("PERM", {float(d): 125.0 for d in depths}, replace_all=True)
        session.commit()

    with SessionLocal() as session:
        proj = Project.load(session, project_id=pid)
        well = proj.get_well("CACHE-W1")
        perm_sub = well.get_data_optimized(columns=["PERM"])
        assert "PERM" in perm_sub.columns
        assert np.allclose(perm_sub["PERM"].to_numpy(), 125.0, atol=1e-4)

    engine.dispose()
    reset_parquet_curve_store()


def test_choo_shf_uses_selective_column_loader_not_full_well_merge(
    tmp_path, monkeypatch
):
    """Choo SHF endpoint must load only needed curves rather than invoking full-well merge."""
    from quick_pp.app.backend.api.v1.deps import AuthorizedWellContext
    from quick_pp.app.backend.api.v1.routers import choo_shf as choo_router
    from quick_pp.app.backend.services.database import _merged_data_cache

    monkeypatch.setenv("QPP_PARQUET_STORE_DIR", str(tmp_path / "parquet_choo"))
    reset_parquet_curve_store()

    db_file = tmp_path / "choo_selective.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)

    from contextlib import contextmanager

    @contextmanager
    def _fake_get_db():
        s = SessionLocal()
        try:
            yield s
            s.commit()
        finally:
            s.close()

    n = 60
    depths = np.linspace(3000.0, 3059.0, n)
    tvdss = depths - 30.0
    swt = np.clip(0.18 + 0.80 * ((tvdss - tvdss[0]) / 45.0) ** 2, 0.12, 1.0)
    wide_cols = {
        "WELL_NAME": "CHOO-W1",
        "DEPTH": depths,
        "TVDSS": tvdss,
        "PERM": np.full(n, 80.0),
        "PHIT": np.full(n, 0.22),
        "PHIE": np.full(n, 0.19),
        "SWT": swt,
    }
    # Add 30 unrelated raw curves to verify selective read skips them
    for idx in range(30):
        wide_cols[f"RAW_EXTRA_{idx}"] = np.full(n, float(idx))

    with _fake_get_db() as s:
        proj = Project(db_session=s, name="ChooFastProj", description="choo perf")
        proj.save()
        proj.read_dataframe(pd.DataFrame(wide_cols))
        proj.save()
        pid = int(proj.project_id)
        wid = int(proj.get_well("CHOO-W1").well_id)

    # Ensure merged cache is completely cold
    _merged_data_cache.pop(f"{pid}_CHOO-W1_0.16", None)

    def _forbid_full_merge(*_args, **_kwargs):
        raise AssertionError(
            "Choo SHF should not trigger full-well _get_filtered_well_df"
        )

    monkeypatch.setattr(choo_router, "get_db", _fake_get_db)
    monkeypatch.setattr(choo_router, "_get_filtered_well_df", _forbid_full_merge)
    monkeypatch.setattr(
        choo_router,
        "_load_well_depth_and_curve_units",
        lambda *_a, **_kw: ("m", {"TVDSS": "m"}),
    )
    monkeypatch.setattr(
        choo_router,
        "_update_in_memory_well_cache",
        lambda *_a, **_kw: None,
    )

    req = choo_router.ChooShfCrossCheckRequest(
        estimate_fwl=True,
        b0=0.4,
        gw=1.0,
        ghc=0.75,
        ift=30.0,
        theta=0.0,
        save=False,
    )
    ctx = AuthorizedWellContext(
        project_id=pid,
        user=None,
        effective_role="editor",
        well_id=wid,
        well_name="CHOO-W1",
    )
    res = choo_router.evaluate_choo_shf_crosscheck_v1(req, ctx=ctx)
    assert res["well_name"] == "CHOO-W1"
    assert res["fwl_used_m"] is not None
    assert np.isfinite(float(res["fwl_used_m"]))

    engine.dispose()
    reset_parquet_curve_store()
