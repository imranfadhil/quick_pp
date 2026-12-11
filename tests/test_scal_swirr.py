"""Tests for multi-well SCAL Swirr extraction and Lab vs Reservoir Pc domain handling."""

import numpy as np

from quick_pp.app.backend.services.workspace import (
    WorkspaceSwirrFitRequest,
    _extract_plug_swirr_at_ref_pc,
)


def test_extract_plug_swirr_at_ref_pc_modes():
    """Verify Swirr extraction under cutoff_pc and interp_pc modes."""
    pc = np.array([1.0, 5.0, 15.0, 50.0, 203.0])
    sw = np.array([0.95, 0.70, 0.45, 0.25, 0.15])

    # Mode 1: cutoff_pc at ref_pc = 50 psi (max Pc 203 >= 50 -> valid)
    ext_swirr, valid, max_pc, sw_at_max = _extract_plug_swirr_at_ref_pc(
        pc, sw, "cutoff_pc", 50.0
    )
    assert valid is True
    assert max_pc == 203.0
    assert sw_at_max == 0.15
    assert ext_swirr == 0.15

    # If ref_pc is higher than max Pc
    ext_swirr_high, valid_high, _, _ = _extract_plug_swirr_at_ref_pc(
        pc, sw, "cutoff_pc", 500.0
    )
    assert valid_high is False

    # Mode 2: interp_pc interpolates Sw at ref_pc
    ext_swirr_interp, valid_interp, _, _ = _extract_plug_swirr_at_ref_pc(
        pc, sw, "interp_pc", 50.0
    )
    assert valid_interp is True
    assert 0.15 <= ext_swirr_interp <= 0.35


def test_pc_domain_request_schema():
    """Verify WorkspaceSwirrFitRequest accepts pc_domain and pcDomain."""
    req1 = WorkspaceSwirrFitRequest(pc_domain="lab")
    assert req1.pc_domain == "lab"

    req2 = WorkspaceSwirrFitRequest(pcDomain="reservoir")
    assert req2.pcDomain == "reservoir"


def test_canonical_well_token():
    """Verify canonical well token handles slashes, dashes, spaces, and leading zeros."""
    from quick_pp.app.backend.services.ancillary import _canonical_well_token

    assert _canonical_well_token("21/30-8") == "21308"
    assert _canonical_well_token("21-30-8") == "21308"
    assert _canonical_well_token("21/030-08") == "21308"
    assert _canonical_well_token("21/25-3") == "21253"
    assert _canonical_well_token("21-25-3") == "21253"


def test_experiment_type_case_insensitive_detection():
    """Verify case-insensitive method detection from core sample pc table."""
    import pandas as pd

    # Case 1: lowercase 'type' with 'micp'
    pc_df1 = pd.DataFrame(
        {
            "saturation": [0.9, 0.5, 0.1],
            "pressure": [10.0, 100.0, 2000.0],
            "type": ["micp", "micp", "micp"],
            "cycle": ["drainage", "drainage", "drainage"],
        }
    )
    col_map = {str(c).strip().upper(): c for c in pc_df1.columns}
    exp_type = "porous_plate"
    for tc in ("TYPE", "EXPERIMENT_TYPE", "METHOD", "TEST_TYPE"):
        if tc in col_map:
            vals = pc_df1[col_map[tc]].dropna().astype(str).tolist()
            if vals and vals[0].strip():
                exp_type = vals[0].strip().lower()
                break
    assert exp_type == "micp"

    # Case 2: uppercase 'EXPERIMENT_TYPE' with 'porous_plate'
    pc_df2 = pd.DataFrame(
        {
            "saturation": [0.9, 0.5, 0.2],
            "pressure": [1.0, 5.0, 203.0],
            "EXPERIMENT_TYPE": ["porous_plate", "porous_plate", "porous_plate"],
        }
    )
    col_map2 = {str(c).strip().upper(): c for c in pc_df2.columns}
    exp_type2 = "unknown"
    for tc in ("TYPE", "EXPERIMENT_TYPE", "METHOD", "TEST_TYPE"):
        if tc in col_map2:
            vals = pc_df2[col_map2[tc]].dropna().astype(str).tolist()
            if vals and vals[0].strip():
                exp_type2 = vals[0].strip().lower()
                break
    assert exp_type2 == "porous_plate"


def test_resolve_scal_fluid_system_and_leverett_j_invariance():
    """Verify MICP, Air-Brine, Lab Oil-Brine, and Reservoir fluid systems produce consistent J regardless of reservoir IFT/theta."""
    from quick_pp.app.backend.services.workspace import _resolve_scal_fluid_system
    from quick_pp.core_analysis import leverett_j

    # MICP (Hg-Air: 485 dyn/cm, 140 deg) vs Air-Brine (72 dyn/cm, 0 deg) measuring the exact same pore throat
    sys_micp, ift_m, th_m, den_m, res1 = _resolve_scal_fluid_system(
        "micp", 1500.0, ift_res=30.0, theta_res=30.0
    )
    sys_ab, ift_ab, th_ab, den_ab, _ = _resolve_scal_fluid_system(
        "porous_plate", 120.0, ift_res=30.0, theta_res=30.0
    )
    sys_oil, ift_o, th_o, den_o, _ = _resolve_scal_fluid_system(
        "centrifuge", 80.0, ift_res=30.0, theta_res=30.0, fluid_override="lab_oil_brine"
    )
    assert sys_micp == "micp" and ift_m == 485.0 and th_m == 140.0
    assert sys_ab == "air_brine" and ift_ab == 72.0 and th_ab == 0.0
    assert sys_oil == "lab_oil_brine" and ift_o == 48.0 and th_o == 30.0

    # Suppose true reservoir Pc = 25 psi at IFT=30, theta=30 -> equivalent lab pressures:
    pc_res_true = 25.0
    pc_lab_micp = pc_res_true * (den_m / res1)
    pc_lab_ab = pc_res_true * (den_ab / res1)

    j_from_micp = float(leverett_j(pc_lab_micp, ift_m, th_m, 100.0, 0.20))
    j_from_ab = float(leverett_j(pc_lab_ab, ift_ab, th_ab, 100.0, 0.20))
    j_from_res = float(leverett_j(pc_res_true, 30.0, 30.0, 100.0, 0.20))

    assert np.isclose(j_from_micp, j_from_ab, rtol=1e-6)
    assert np.isclose(j_from_micp, j_from_res, rtol=1e-6)


def test_swirr_and_shf_override_schemas():
    """Verify WorkspaceSwirrFitRequest and WorkspaceShfRequest accept RT/fluid overrides and fit_scope."""
    from quick_pp.app.backend.services.workspace import WorkspaceShfRequest

    req_swirr = WorkspaceSwirrFitRequest(
        plugRtOverrides={"Well-A::P1": 2},
        plugFluidOverrides={"Well-A::P1": "micp"},
    )
    assert req_swirr.plugRtOverrides == {"Well-A::P1": 2}
    assert req_swirr.plugFluidOverrides == {"Well-A::P1": "micp"}

    req_shf = WorkspaceShfRequest(
        fit_scope="global",
        fluid_lab_overrides={"air_brine": {"ift_lab": 68.0, "theta_lab": 10.0}},
    )
    assert req_shf.fit_scope == "global"
    assert req_shf.fluid_lab_overrides == {
        "air_brine": {"ift_lab": 68.0, "theta_lab": 10.0}
    }


def test_workspace_shf_compute_respects_scal_methods_cycles_and_fluid_lab_overrides(
    monkeypatch,
):
    """Verify workspace_shf_compute honors swirr_config.methods, cycles, and fluid_lab_overrides."""
    import pandas as pd
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from quick_pp.app.backend.services import database as db_service
    from quick_pp.app.backend.services import rock_typing as rt_service
    from quick_pp.app.backend.services import workspace as ws_service
    from quick_pp.app.backend.services.workspace import (
        WorkspaceShfRequest,
        workspace_shf_compute,
    )
    from quick_pp.database.models import Base
    from quick_pp.database.objects import Project, Well

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    proj = Project(db_session=session, name="scal_filter_shf_test")
    proj.save()

    depths = np.linspace(2000.0, 2050.0, 50)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "TVDSS": depths,
            "WELL_NAME": ["W1"] * len(depths),
            "PHIT": np.full_like(depths, 0.22),
            "PHIE": np.full_like(depths, 0.20),
            "PERM": np.full_like(depths, 120.0),
            "PERM_TRANS": np.full_like(depths, 120.0),
            "SWT": np.full_like(depths, 0.25),
            "SWE": np.full_like(depths, 0.22),
            "VSHALE": np.full_like(depths, 0.08),
            "ROCK_FLAG": np.ones(len(depths), dtype=int),
            "ZONES": ["ZoneA"] * len(depths),
        }
    )
    well = Well(db_session=session, project_id=proj.project_id, name="W1", uwi="W1-UWI")
    well.save()
    proj.update_data(df)

    # Add one porous_plate plug (with 4 drainage + 2 imbibition points) and one MICP plug (4 drainage points)
    proj.update_ancillary_data(
        {
            "W1": {
                "core_data": [
                    {
                        "sample_name": "PP-1",
                        "depth": 2010.0,
                        "measurements": [
                            {"property_name": "CPORE", "value": 0.22, "unit": "v/v"},
                            {"property_name": "CPERM", "value": 150.0, "unit": "mD"},
                        ],
                        "pc_data": [
                            {
                                "pressure": 1.0,
                                "saturation": 0.90,
                                "experiment_type": "porous_plate",
                                "cycle": "drainage",
                            },
                            {
                                "pressure": 3.0,
                                "saturation": 0.55,
                                "experiment_type": "porous_plate",
                                "cycle": "drainage",
                            },
                            {
                                "pressure": 8.0,
                                "saturation": 0.30,
                                "experiment_type": "porous_plate",
                                "cycle": "drainage",
                            },
                            {
                                "pressure": 14.0,
                                "saturation": 0.20,
                                "experiment_type": "porous_plate",
                                "cycle": "drainage",
                            },
                            {
                                "pressure": 5.0,
                                "saturation": 0.45,
                                "experiment_type": "porous_plate",
                                "cycle": "imbibition",
                            },
                            {
                                "pressure": 2.0,
                                "saturation": 0.70,
                                "experiment_type": "porous_plate",
                                "cycle": "imbibition",
                            },
                        ],
                    },
                    {
                        "sample_name": "MICP-1",
                        "depth": 2020.0,
                        "measurements": [
                            {"property_name": "CPORE", "value": 0.22, "unit": "v/v"},
                            {"property_name": "CPERM", "value": 150.0, "unit": "mD"},
                        ],
                        "pc_data": [
                            {
                                "pressure": 15.0,
                                "saturation": 0.92,
                                "experiment_type": "micp",
                                "cycle": "drainage",
                            },
                            {
                                "pressure": 80.0,
                                "saturation": 0.50,
                                "experiment_type": "micp",
                                "cycle": "drainage",
                            },
                            {
                                "pressure": 400.0,
                                "saturation": 0.22,
                                "experiment_type": "micp",
                                "cycle": "drainage",
                            },
                            {
                                "pressure": 2000.0,
                                "saturation": 0.10,
                                "experiment_type": "micp",
                                "cycle": "drainage",
                            },
                        ],
                    },
                ]
            }
        }
    )
    proj.save()
    session.commit()

    class DummyCtx:
        def __init__(self, s):
            self._s = s

        def __enter__(self):
            return self._s

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(db_service, "get_db", lambda: DummyCtx(session))
    monkeypatch.setattr(rt_service, "get_db", lambda: DummyCtx(session))
    monkeypatch.setattr(ws_service, "get_db", lambda: DummyCtx(session))

    try:
        # 1. Method filter = porous_plate + cycle filter = drainage -> only 4 PP drainage points
        res_pp = workspace_shf_compute(
            proj.project_id,
            WorkspaceShfRequest(
                well_names=["W1"],
                fwl=2060.0,
                ift=30.0,
                theta=30.0,
                swirr_config={"methods": ["porous_plate"], "cycles": ["drainage"]},
            ),
        )
        scal_pp = res_pp["scal_data"]
        assert scal_pp["samples"] == ["PP-1"] * 4
        # Point IDs must retain full sorted-curve indices (pressures sorted: 1, 2(imb), 3, 5(imb), 8, 14 -> indices 0, 2, 4, 5)
        assert scal_pp["point_ids"] == [
            "W1::PP-1::0",
            "W1::PP-1::2",
            "W1::PP-1::4",
            "W1::PP-1::5",
        ]

        # 2. Method filter = centrifuge (0 matching plugs) -> must NOT inject synthetic SYN_RT curves
        res_empty = workspace_shf_compute(
            proj.project_id,
            WorkspaceShfRequest(
                well_names=["W1"],
                fwl=2060.0,
                ift=30.0,
                theta=30.0,
                swirr_config={"methods": ["centrifuge"]},
            ),
        )
        assert res_empty["scal_data"]["samples"] == []

        # 3. Lab fluid override scales reservoir Pc & J proportionally
        res_ov = workspace_shf_compute(
            proj.project_id,
            WorkspaceShfRequest(
                well_names=["W1"],
                fwl=2060.0,
                ift=30.0,
                theta=30.0,
                swirr_config={"methods": ["porous_plate"], "cycles": ["drainage"]},
                fluid_lab_overrides={"air_brine": {"ift_lab": 36.0, "theta_lab": 0.0}},
            ),
        )
        # Halving lab IFT (72 -> 36) doubles Pc_res and J
        np.testing.assert_allclose(
            np.array(res_ov["scal_data"]["j"]),
            np.array(scal_pp["j"]) * 2.0,
            rtol=1e-3,
        )
    finally:
        session.close()
        engine.dispose()
