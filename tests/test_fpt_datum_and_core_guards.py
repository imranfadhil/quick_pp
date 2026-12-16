"""Tests for mandatory multi-well FPT TVDSS datum enforcement, core tie-point
inversion/strain guards, and API RP 40 core stress-state / permeability-basis validation.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.services import ancillary as anc_service
from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services import fpt as fpt_service
from quick_pp.app.backend.services import perm_transform as perm_service
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.core_analysis import (
    InvalidCoreBasisError,
    MixedCoreBasisError,
    normalize_core_basis_metadata,
    validate_core_calibration_basis,
)
from quick_pp.database.models import Base
from quick_pp.database.objects import Project, Well
from quick_pp.depth_alignment import (
    DepthInversionError,
    analyze_tie_point_segments,
    validate_core_tie_points,
)


def test_multi_well_fpt_blocks_missing_datum_and_converts_shallow_imperial_wells(
    monkeypatch,
):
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

    monkeypatch.setattr(fpt_service, "get_db", _get_db)
    monkeypatch.setattr(db_service, "get_db", _get_db)
    monkeypatch.setattr(ws_service, "get_db", _get_db)
    db_service.invalidate_well_cache()

    proj = Project(db_session=session, name="datum_guard_proj")
    proj.save()

    # Well-1 has explicit KB elevation; Well-2 is missing KB/DFE and TVDSS curve
    w1 = Well(
        db_session=session,
        project_id=proj.project_id,
        name="WELL-DATUM-OK",
        uwi="W1",
        header_data={"kb_elev": 25.0, "datum_unit": "m"},
    )
    w2 = Well(
        db_session=session,
        project_id=proj.project_id,
        name="WELL-NO-DATUM",
        uwi="W2",
    )
    # Shallow imperial well (MD < 1000 ft) with explicit KB elevation in ft
    w3 = Well(
        db_session=session,
        project_id=proj.project_id,
        name="WELL-SHALLOW-FT",
        uwi="W3",
        depth_uom="ft",
        header_data={"kb_elev": 100.0, "datum_unit": "ft"},
    )
    for w in (w1, w2, w3):
        w.save()
        w.add_well_surveys(
            [
                {"md": 0.0, "inc": 0.0, "azim": 0.0},
                {"md": 3000.0, "inc": 0.0, "azim": 0.0},
            ]
        )

    w1.add_pressure_tests(
        [
            {
                "depth": 2000.0,
                "pressure": 3000.0,
                "fluid_type": "OIL",
                "mobility": 20.0,
            },
            {
                "depth": 2010.0,
                "pressure": 3011.0,
                "fluid_type": "OIL",
                "mobility": 20.0,
            },
        ]
    )
    w2.add_pressure_tests(
        [
            {
                "depth": 2020.0,
                "pressure": 3025.0,
                "fluid_type": "WATER",
                "mobility": 30.0,
            },
            {
                "depth": 2030.0,
                "pressure": 3040.0,
                "fluid_type": "WATER",
                "mobility": 30.0,
            },
        ]
    )
    w3.add_pressure_tests(
        [{"depth": 500.0, "pressure": 250.0, "fluid_type": "WATER", "mobility": 15.0}]
    )

    # Multi-well FPT analyze must block with HTTP 422 MissingDatumError
    req_strict = fpt_service.FPTAnalysisRequest(
        well_names=["WELL-DATUM-OK", "WELL-NO-DATUM"],
        include_log_reconciliation=False,
        n_simulations=0,
    )
    with pytest.raises(HTTPException) as exc_info:
        fpt_service.fpt_analyze(proj.project_id, req_strict)
    assert exc_info.value.status_code == 422
    assert exc_info.value.detail["error_code"] == "MISSING_DATUM_ELEVATION"
    assert exc_info.value.detail["missing_wells"] == ["WELL-NO-DATUM"]

    # Explicit opt-out (require_datum=False) succeeds with explicit warning
    req_opt_out = fpt_service.FPTAnalysisRequest(
        well_names=["WELL-DATUM-OK", "WELL-NO-DATUM"],
        include_log_reconciliation=False,
        n_simulations=0,
        require_datum=False,
    )
    res = fpt_service.fpt_analyze(proj.project_id, req_opt_out)
    assert any("WELL-NO-DATUM" in w for w in res["warnings"])

    # Verify shallow imperial well (500 ft MD, 100 ft KB -> 400 ft TVDSS = 121.92 m)
    pts_ft = fpt_service._collect_fpt_points(proj.project_id, ["WELL-SHALLOW-FT"])
    assert len(pts_ft) == 1
    assert pts_ft[0]["md"] == pytest.approx(500.0 * 0.3048, rel=1e-5)
    assert pts_ft[0]["tvdss"] == pytest.approx(400.0 * 0.3048, rel=1e-5)
    assert pts_ft[0]["datum_source"] == "header_kb_df"


def test_core_tie_point_inversion_blocked_and_strain_warned():
    # Crossing tie-points must raise DepthInversionError
    inverted = [(2000.0, 2005.0), (2010.0, 2003.0)]
    segs = analyze_tie_point_segments(inverted)
    assert segs[0]["inverted"] is True
    assert segs[0]["severity"] == "bad"

    with pytest.raises(DepthInversionError) as exc_info:
        validate_core_tie_points(inverted)
    assert exc_info.value.to_dict()["error_code"] == "CORE_DEPTH_INVERSION"

    core_df = pd.DataFrame(
        {"depth": [2000.0, 2005.0, 2010.0], "CPOR": [0.2, 0.22, 0.18]}
    )
    with pytest.raises(DepthInversionError):
        anc_service.align_and_shift_core_depths(core_df, shift_table=inverted)

    # Elevated stretch (+15% strain) succeeds with warning and preserves immutable CORE_DEPTH_DRILLER
    stretched = [(2000.0, 2001.0), (2010.0, 2012.5)]
    shifted_1 = anc_service.align_and_shift_core_depths(core_df, shift_table=stretched)
    assert "CORE_DEPTH_DRILLER" in shifted_1.columns
    np.testing.assert_allclose(
        shifted_1["CORE_DEPTH_DRILLER"], [2000.0, 2005.0, 2010.0]
    )
    assert shifted_1.attrs["tie_point_analysis"]["has_strain_warning"] is True

    # Re-shifting must not overwrite original CORE_DEPTH_DRILLER
    shifted_2 = anc_service.align_and_shift_core_depths(
        shifted_1, shift_table=[(2000.0, 2002.0), (2010.0, 2012.0)]
    )
    np.testing.assert_allclose(
        shifted_2["CORE_DEPTH_DRILLER"], [2000.0, 2005.0, 2010.0]
    )
    np.testing.assert_allclose(shifted_2["depth"], [2002.0, 2007.0, 2012.0])


def test_core_basis_validation_and_mixed_basis_blocking(monkeypatch):
    # Canonical normalization
    meta = normalize_core_basis_metadata("overburden", "klinkenberg")
    assert meta == {"stress_state": "nob_corrected", "perm_basis": "k_klinkenberg"}

    # Invalid tags rejected
    with pytest.raises(InvalidCoreBasisError):
        normalize_core_basis_metadata("underwater", "k_air")
    with pytest.raises(InvalidCoreBasisError):
        normalize_core_basis_metadata("ambient", "k_helium_bogus")

    # Consistent multi-well basis passes
    ok = validate_core_calibration_basis(
        [
            {
                "well_name": "W1",
                "stress_state": "nob_corrected",
                "perm_basis": "k_klinkenberg",
            },
            {"well_name": "W2", "stress_state": "stressed", "perm_basis": "kl"},
        ]
    )
    assert ok["is_mixed"] is False
    assert ok["stress_states"] == ["nob_corrected"]
    assert ok["perm_bases"] == ["k_klinkenberg"]

    # Mixed stress_state or perm_basis blocked by default
    with pytest.raises(MixedCoreBasisError) as exc_info:
        validate_core_calibration_basis(
            [
                {"well_name": "W1", "stress_state": "ambient", "perm_basis": "k_air"},
                {
                    "well_name": "W2",
                    "stress_state": "nob_corrected",
                    "perm_basis": "k_klinkenberg",
                },
            ]
        )
    assert exc_info.value.to_dict()["error_code"] == "MIXED_CORE_BASIS"

    # Integration with perm_transform.get_poroperm_fits (HTTP 422 on mixed core basis)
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

    monkeypatch.setattr(perm_service, "get_db", _get_db)
    proj = Project(db_session=session, name="core_basis_proj")
    proj.save()
    w1 = Well(db_session=session, project_id=proj.project_id, name="CB-1", uwi="CB-1")
    w2 = Well(db_session=session, project_id=proj.project_id, name="CB-2", uwi="CB-2")
    w1.save()
    w2.save()
    w1._orm_well.config_data = {
        "core_basis": {"stress_state": "ambient", "perm_basis": "k_air"}
    }
    w2._orm_well.config_data = {
        "core_basis": {"stress_state": "nob_corrected", "perm_basis": "k_klinkenberg"}
    }
    session.commit()

    with pytest.raises(HTTPException) as exc_http:
        asyncio.run(perm_service.get_poroperm_fits(proj.project_id))
    assert exc_http.value.status_code == 422
    assert exc_http.value.detail["error_code"] == "MIXED_CORE_BASIS"
