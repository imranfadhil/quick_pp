"""API tests for the multi-well Formation Pressure & Contacts (FPT) module.

Endpoint functions are invoked directly (sync FastAPI handlers) to avoid event-loop / HTTP
transport dependencies; request bodies are validated through the same Pydantic models.
"""

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services import fpt as fpt_service
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.database.models import Base
from quick_pp.database.objects import Project, Well

PSI_PER_M_OIL = 0.33 / 0.3048
PSI_PER_M_WATER = 0.45 / 0.3048
OWC_M = 1006.0
P_OWC = 2100.0


def _p(z: float, grad: float) -> float:
    return P_OWC + grad * (z - OWC_M)


@pytest.fixture
def fpt_client(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()

    proj = Project(db_session=session, name="fpt_test_proj")
    proj.save()
    depths = np.linspace(990.0, 1015.0, 51)
    wells = []
    for wn in ("FPT-1", "FPT-2"):
        w = Well(
            db_session=session,
            project_id=proj.project_id,
            name=wn,
            uwi=wn,
            header_data={"kb_elev": 0.0, "datum_unit": "m"},
        )
        w.save()
        wells.append(w)
    df = pd.concat(
        [
            pd.DataFrame(
                {"DEPTH": depths, "WELL_NAME": wn, "GR": 50.0, "ZONES": "Sand-A"}
            )
            for wn in ("FPT-1", "FPT-2")
        ]
    )
    proj.update_data(df)
    proj.save()
    for w in wells:
        w.add_well_surveys(
            [
                {"md": 0.0, "inc": 0.0, "azim": 0.0},
                {"md": 2000.0, "inc": 0.0, "azim": 0.0},
            ]
        )
        w.add_formation_tops([{"name": "Sand-A", "depth": 990.0}])
    # Oil points in FPT-1, water points in FPT-2 (field-wide compartment)
    wells[0].add_pressure_tests(
        [
            {
                "depth": z,
                "pressure": _p(z, PSI_PER_M_OIL),
                "fluid_type": "OIL",
                "mobility": 25.0,
            }
            for z in (995.0, 998.0, 1001.0, 1004.0)
        ]
        + [
            {
                "depth": 1002.5,
                "pressure": _p(1002.5, PSI_PER_M_OIL) + 40.0,
                "fluid_type": "OIL",
            }
        ]
    )
    wells[1].add_pressure_tests(
        [
            {"depth": z, "pressure": _p(z, PSI_PER_M_WATER), "fluid_type": "water"}
            for z in (1008.0, 1010.0, 1012.0, 1014.0)
        ]
    )
    session.commit()

    class DummyCtx:
        def __enter__(self):
            return session

        def __exit__(self, *exc):
            return False

    for mod in (db_service, ws_service, fpt_service):
        monkeypatch.setattr(mod, "get_db", lambda: DummyCtx())
    db_service.invalidate_well_cache()
    yield proj.project_id, session
    session.close()


def _points(pid):
    return fpt_service.fpt_list_points(pid, well_names=None)


def _analyze(pid, **body):
    return fpt_service.fpt_analyze(pid, fpt_service.FPTAnalysisRequest(**body))


def test_points_resolve_tvdss_and_zone(fpt_client):
    pid, _ = fpt_client
    body = _points(pid)
    assert body["n_points"] == 9
    assert body["n_missing_tvdss"] == 0
    pt = next(p for p in body["points"] if p["md"] == 995.0)
    assert pt["tvdss"] == pytest.approx(995.0, abs=0.05)
    assert pt["zone"] == "Sand-A"
    assert {p["fluid_type"] for p in body["points"]} == {"OIL", "WATER"}


def test_analyze_patch_and_apply_contacts(fpt_client):
    pid, session = fpt_client
    pts = _points(pid)["points"]
    outlier = next(p for p in pts if p["md"] == 1002.5)

    # Unsaved UI exclusion of the supercharged point via point_overrides
    res = _analyze(
        pid,
        pressure_unit="psi",
        depth_unit="m",
        point_overrides={str(outlier["id"]): {"test_quality": "SUPERCHARGED"}},
        n_simulations=300,
    )
    assert res["gradients"]["OIL"]["density_gcc"] == pytest.approx(
        0.33 / 0.433527, rel=1e-3
    )
    fwl = res["contacts"]["FWL"]
    assert fwl["tvdss_p50"] == pytest.approx(OWC_M, abs=0.1)
    assert fwl["tvdss_p50_m"] == pytest.approx(OWC_M, abs=0.1)
    assert fwl["label"] == "FWL"
    assert fwl["fluid_pair"] == "OIL_WATER"
    assert "OIL" in res["plot_lines"] and "WATER" in res["plot_lines"]
    assert (
        next(p for p in res["points"] if p["id"] == outlier["id"])[
            "test_quality_stored"
        ]
        == "VALID"
    )
    # Valid oil points carry near-zero fit_residual; supercharged outlier shows ~+40 psi residual
    assert next(p for p in res["points"] if p["id"] == outlier["id"])[
        "fit_residual"
    ] == pytest.approx(40.0, abs=0.5)

    # Same analysis in psi/ft returns contact in ft
    r_ft = _analyze(
        pid,
        depth_unit="ft",
        point_overrides={str(outlier["id"]): {"test_quality": "EXCLUDED"}},
    )
    assert r_ft["gradients"]["OIL"]["gradient"] == pytest.approx(0.33, abs=2e-4)
    assert r_ft["contacts"]["FWL"]["tvdss_p50"] == pytest.approx(
        OWC_M / 0.3048, abs=0.5
    )

    # Auto-classify flags the +40 psi point as supercharged
    r_auto = _analyze(
        pid, auto_classify={"ransac_residual_threshold": 0, "assign_unassigned": False}
    )
    assert (
        next(p for p in r_auto["points"] if p["id"] == outlier["id"])["test_quality"]
        == "SUPERCHARGED"
    )

    # Persist the exclusion
    r = fpt_service.fpt_patch_points(
        pid,
        fpt_service.FPTPointsPatchRequest(
            updates=[
                {
                    "test_id": outlier["id"],
                    "well_name": "FPT-1",
                    "test_quality": "SUPERCHARGED",
                }
            ]
        ),
    )
    assert r["updated"] == 1
    session.expire_all()
    pts2 = _points(pid)["points"]
    assert (
        next(p for p in pts2 if p["id"] == outlier["id"])["test_quality"]
        == "SUPERCHARGED"
    )

    # Write contact into wells as FWL (MD == TVDSS for vertical survey)
    r = fpt_service.fpt_apply_contacts(
        pid, fpt_service.FPTApplyContactsRequest(contacts={"FWL": fwl["tvdss_p50_m"]})
    )
    assert r["n_wells_written"] == 2
    session.expire_all()
    w1 = Project.load(session, project_id=pid).get_well("FPT-1")
    contacts = w1.get_fluid_contacts()
    assert contacts.loc[contacts["name"] == "FWL", "depth"].iloc[0] == pytest.approx(
        OWC_M, abs=0.2
    )


def test_router_registered():
    from quick_pp.app.backend.main import app

    paths = set(app.openapi().get("paths", {}).keys())
    for suffix in ("/fpt/points", "/fpt/analyze", "/fpt/apply-contacts"):
        assert f"/quick_pp/workspace/projects/{{project_id}}{suffix}" in paths


def test_single_well_save_preserves_interpretation(fpt_client):
    pid, session = fpt_client
    w2 = Project.load(session, project_id=pid).get_well("FPT-2")
    df = w2.get_pressure_tests()
    assert set(df["fluid_type"]) == {"WATER"}
    # Re-save rows (as the single-well grid does in replace mode) keeping interpretation fields
    w2.add_pressure_tests(
        df.drop(columns=["test_id"]).to_dict(orient="records"), replace=True
    )
    session.commit()
    session.expire_all()
    assert set(w2.get_pressure_tests()["fluid_type"]) == {"WATER"}


def test_analyze_by_zone(fpt_client):
    pid, session = fpt_client
    proj = Project.load(session, project_id=pid)
    w2 = proj.get_well("FPT-2")
    # Add tops and points in a distinct deeper zone Sand-B (1800m, completely different pressure)
    w2.add_formation_tops([{"name": "Sand-B", "depth": 1800.0}])
    w2.add_pressure_tests(
        [
            {
                "depth": 1805.0,
                "pressure": 3500.0,
                "fluid_type": "OIL",
                "zone": "Sand-B",
            },
            {
                "depth": 1810.0,
                "pressure": 3500.0 + PSI_PER_M_OIL * 5.0,
                "fluid_type": "OIL",
                "zone": "Sand-B",
            },
            {
                "depth": 1815.0,
                "pressure": 3500.0 + PSI_PER_M_OIL * 10.0,
                "fluid_type": "WATER",
                "zone": "Sand-B",
            },
            {
                "depth": 1820.0,
                "pressure": 3500.0 + PSI_PER_M_OIL * 10.0 + PSI_PER_M_WATER * 5.0,
                "fluid_type": "WATER",
                "zone": "Sand-B",
            },
        ]
    )
    session.commit()
    session.expire_all()

    # Analyze with group_by_zone=True
    r = _analyze(pid, group_by_zone=True)
    assert "by_zone" in r
    assert "Sand-A" in r["by_zone"]
    assert "Sand-B" in r["by_zone"]
    assert r["active_zone"] == "ALL"

    # Sand-B gradients are independently fitted and realistic
    g_b = r["by_zone"]["Sand-B"]["gradients"]
    assert g_b["OIL"]["gradient"] == pytest.approx(PSI_PER_M_OIL, abs=0.05)
    assert 0.65 <= g_b["OIL"]["density_gcc"] <= 0.85
    assert g_b["WATER"]["gradient"] == pytest.approx(PSI_PER_M_WATER, abs=0.05)
    assert 0.95 <= g_b["WATER"]["density_gcc"] <= 1.15

    # Sand-B contact estimated independently without cross-zone crosstalk
    c_b = r["by_zone"]["Sand-B"]["contacts"]["FWL"]
    assert c_b["tvdss_p50"] == pytest.approx(1815.0, abs=1.0)

    # When using RANSAC or excluding the outlier, Sand-A is also cleanly fitted
    r_ransac = _analyze(pid, group_by_zone=True, regression_method="ransac")
    g_a_clean = r_ransac["by_zone"]["Sand-A"]["gradients"]
    assert g_a_clean["OIL"]["gradient"] == pytest.approx(PSI_PER_M_OIL, abs=0.05)
    assert 0.65 <= g_a_clean["OIL"]["density_gcc"] <= 0.85

    # Query with specific active_zone="Sand-B"
    r_b = _analyze(pid, group_by_zone=True, active_zone="Sand-B")
    assert r_b["active_zone"] == "Sand-B"
    assert r_b["gradients"]["OIL"]["gradient"] == pytest.approx(PSI_PER_M_OIL, abs=0.05)
    assert r_b["contacts"]["FWL"]["tvdss_p50"] == pytest.approx(1815.0, abs=1.0)


def test_zone_filtering_case_insensitive_and_aliases(fpt_client):
    pid, _ = fpt_client
    # Lowercase / uppercase zone filter should cleanly match Sand-A
    r_lower = _analyze(pid, zones=["sand-a"], n_simulations=100)
    assert r_lower["n_points"] == 9
    assert all("Sand-A" in p["zone"] for p in r_lower["points"])

    r_upper = _analyze(pid, zones=["SAND-A"], n_simulations=100)
    assert r_upper["n_points"] == 9

    # Alias / substring filter: 'Sand-A Formation' matching 'Sand-A'
    r_alias = _analyze(pid, zones=["Sand-A Formation"], n_simulations=100)
    assert r_alias["n_points"] == 9


def test_zone_resolution_from_well_logs_and_unit_alignment():
    # Test _resolve_fpt_point_zone directly
    from quick_pp.app.backend.services.fpt import _resolve_fpt_point_zone

    # Case 1: Stored zone wins
    z, src = _resolve_fpt_point_zone(1000.0, "Fulmar", None, [])
    assert z == "Fulmar"
    assert src == "stored"

    # Case 2: Resolved from well_df ZONES curve with depth in meters
    wdf_m = pd.DataFrame(
        {
            "DEPTH": np.linspace(2400.0, 2500.0, 101),
            "ZONES": ["Fulmar"] * 60 + ["Skagerrak"] * 41,
        }
    )
    z_m, src_m = _resolve_fpt_point_zone(2420.0, None, wdf_m, [])
    assert z_m == "Fulmar"
    assert src_m == "well_logs"

    # Case 3: md in feet (7939.6 ft ~ 2420 m) while well_df is in meters
    z_ft, src_ft = _resolve_fpt_point_zone(7939.6, None, wdf_m, [])
    assert z_ft == "Fulmar"
    assert src_ft == "well_logs"

    # Case 4: Fallback to formation tops with unit alignment (md in ft, tops in m)
    tops_m = [
        {"name": "Fulmar", "depth": 2400.0},
        {"name": "Skagerrak", "depth": 2492.0},
    ]
    z_top, src_top = _resolve_fpt_point_zone(7940.0, None, None, tops_m)
    assert z_top == "Fulmar"
    assert src_top == "tops"


def test_zone_overrides_case_insensitive_and_fallback(fpt_client):
    pid, _ = fpt_client

    # 1. Zone override matching case-insensitively ('sand-a' matching 'Sand-A')
    res_ov = _analyze(
        pid,
        group_by_zone=True,
        overrides_by_zone={
            "sand-a": {
                "OIL": {
                    "density_gcc": 0.80,
                    "mode": "fixed",
                }
            }
        },
        n_simulations=100,
    )
    assert "Sand-A" in res_ov["by_zone"]
    sand_a_oil = res_ov["by_zone"]["Sand-A"]["gradients"]["OIL"]
    assert sand_a_oil["density_gcc"] == pytest.approx(0.80, abs=0.01)
    assert sand_a_oil["method"] == "fixed_gradient"

    # 2. Substring / alias zone override ('Sand-A Reservoir' matching 'Sand-A')
    res_alias_ov = _analyze(
        pid,
        group_by_zone=True,
        overrides_by_zone={
            "Sand-A Reservoir": {
                "OIL": {
                    "density_gcc": 0.72,
                    "mode": "fixed",
                }
            }
        },
        n_simulations=100,
    )
    assert "Sand-A" in res_alias_ov["by_zone"]
    sand_a_alias_oil = res_alias_ov["by_zone"]["Sand-A"]["gradients"]["OIL"]
    assert sand_a_alias_oil["density_gcc"] == pytest.approx(0.72, abs=0.01)


def test_tvdss_feet_unit_reconciliation_preventing_inflation(fpt_client):
    """Verify that TVDSS provided in feet (e.g. 8090 ft) for a metric well (MD ~ 2491.7 m)
    does not shoot to 26542 ft (~3.28x / 4x) when analyzed in display unit 'ft'.
    """
    pid, session = fpt_client
    w = Well(
        db_session=session, project_id=pid, name="21-25-2", uwi="21-25-2", depth_uom="m"
    )
    w.save()

    # Pressure tests with MD in metres (2491.7 m) and TVDSS stored in feet (8090.0 ft)
    w.add_pressure_tests(
        [
            {"depth": 2491.7, "pressure": 5848.0, "tvdss": 8090.0, "fluid_type": "OIL"},
            {"depth": 2507.0, "pressure": 5863.0, "tvdss": 8139.4, "fluid_type": "OIL"},
            {"depth": 2516.3, "pressure": 5869.0, "tvdss": 8164.4, "fluid_type": "OIL"},
            {"depth": 2551.8, "pressure": 5892.0, "tvdss": 8287.5, "fluid_type": "OIL"},
        ]
    )
    session.commit()

    pts_res = fpt_service.fpt_list_points(pid, well_names=["21-25-2"])
    pts = pts_res["points"]
    p0 = next(p for p in pts if p["md"] == pytest.approx(2491.7, abs=0.1))
    # Stored canonical TVDSS should be converted to metres (~2465.8 m), NOT left at 8090 m
    assert p0["tvdss"] == pytest.approx(8090.0 * 0.3048, abs=0.5)

    # When analyzed in feet ('ft'):
    # TVDSS should display as 8090 ft, NOT shoot to 26542 ft!
    res_ft = _analyze(
        pid,
        well_names=["21-25-2"],
        depth_unit="ft",
        pressure_unit="psi",
        n_simulations=100,
    )
    p0_ft = next(
        p for p in res_ft["points"] if p["md"] == pytest.approx(2491.7, abs=0.1)
    )
    assert p0_ft["tvdss_display"] == pytest.approx(8090.0, abs=1.0)
    assert p0_ft["tvdss_display"] < 10000.0  # Must not shoot to ~26542 ft!

    # Oil gradient must be ~0.22 psi/ft (not 0.0711 psi/ft)
    oil_grad = res_ft["gradients"]["OIL"]["gradient"]
    assert 0.18 < oil_grad < 0.28
    # Oil density must be ~0.51 g/cc (not 0.164 g/cc)
    oil_rho = res_ft["gradients"]["OIL"]["density_gcc"]
    assert 0.45 < oil_rho < 0.65


def test_resolve_well_tvd_array_unit_alignment():
    """Verify _resolve_well_tvd_array reconciles when well_df TVDSS is in feet and target MD in metres."""
    # Well log dataframe with DEPTH in metres (~2500m) and TVDSS in feet (~8090ft)
    depths_m = np.linspace(2480.0, 2560.0, 81)
    tvdss_ft = depths_m * (1.0 / 0.3048) - 85.0  # ~8050 to 8315 ft
    well_df = pd.DataFrame({"DEPTH": depths_m, "TVDSS": tvdss_ft})

    target_md_m = np.array([2491.7, 2507.0, 2551.8])
    resolved_m = ws_service._resolve_well_tvd_array(target_md_m, well_df, None)

    # Resolved TVDSS must be in metres (~2465 m), not in feet (~8090 ft)
    assert np.all(resolved_m < 3000.0)
    assert np.all(resolved_m > 2400.0)
    expected_m = (target_md_m * (1.0 / 0.3048) - 85.0) * 0.3048
    assert resolved_m == pytest.approx(expected_m, abs=0.5)


def test_zone_groups_pool_communicating_zones_and_fan_out_contacts(fpt_client):
    """Communicating zones (Upper-A oil-only, Upper-B water-only) grouped into one pressure system
    yield a joint OWC contact, while an isolated Deep-C compartment remains independent."""
    pid, session = fpt_client
    w = Well(db_session=session, project_id=pid, name="GRP-1", uwi="GRP-1")
    w.save()
    depths = np.linspace(1490.0, 1850.0, 181)
    proj = Project.load(session, project_id=pid)
    df_new = pd.DataFrame(
        {"DEPTH": depths, "WELL_NAME": "GRP-1", "GR": 50.0, "ZONES": "Upper-A"}
    )
    proj.update_data(df_new)
    proj.save()
    w.add_well_surveys(
        [{"md": 0.0, "inc": 0.0, "azim": 0.0}, {"md": 2000.0, "inc": 0.0, "azim": 0.0}]
    )

    owc_upper = 1520.0
    p_owc_upper = 2500.0
    owc_deep = 1815.0
    p_owc_deep = 3600.0  # +~660 psi step vs upper hydrostatic

    w.add_pressure_tests(
        # Upper-A: oil leg only
        [
            {
                "depth": z,
                "pressure": p_owc_upper + PSI_PER_M_OIL * (z - owc_upper),
                "fluid_type": "OIL",
                "zone": "Upper-A",
            }
            for z in (1500.0, 1506.0, 1512.0)
        ]
        # Upper-B: communicating aquifer only (same pressure system)
        + [
            {
                "depth": z,
                "pressure": p_owc_upper + PSI_PER_M_WATER * (z - owc_upper),
                "fluid_type": "WATER",
                "zone": "Upper-B",
            }
            for z in (1525.0, 1532.0, 1540.0)
        ]
        # Deep-C: isolated overpressured compartment
        + [
            {
                "depth": z,
                "pressure": p_owc_deep + PSI_PER_M_OIL * (z - owc_deep),
                "fluid_type": "OIL",
                "zone": "Deep-C",
            }
            for z in (1800.0, 1805.0, 1810.0)
        ]
        + [
            {
                "depth": z,
                "pressure": p_owc_deep + PSI_PER_M_WATER * (z - owc_deep),
                "fluid_type": "WATER",
                "zone": "Deep-C",
            }
            for z in (1820.0, 1828.0, 1836.0)
        ]
    )
    session.commit()
    session.expire_all()

    # 1. Ungrouped: Upper-A & Upper-B have no FWL individually
    r_sep = _analyze(pid, well_names=["GRP-1"], group_by_zone=True, n_simulations=100)
    assert set(r_sep["by_zone"].keys()) == {"Upper-A", "Upper-B", "Deep-C"}
    assert "FWL" not in r_sep["by_zone"]["Upper-A"]["contacts"]
    assert "FWL" not in r_sep["by_zone"]["Upper-B"]["contacts"]
    assert r_sep["by_zone"]["Deep-C"]["contacts"]["FWL"]["tvdss_p50"] == pytest.approx(
        owc_deep, abs=0.2
    )

    # 2. Grouped: Upper-A + Upper-B share "Upper System" and resolve FWL = 1520 m
    r_grp = _analyze(
        pid,
        well_names=["GRP-1"],
        group_by_zone=True,
        zone_groups=[{"name": "Upper System", "zones": ["Upper-A", "Upper-B"]}],
        n_simulations=100,
    )
    assert r_grp["available_zones"] == ["Deep-C", "Upper-A", "Upper-B"]
    assert r_grp["available_groups"] == ["Upper System", "Deep-C"]
    assert set(r_grp["by_zone"].keys()) == {"Upper System", "Deep-C"}
    upper_res = r_grp["by_zone"]["Upper System"]
    assert upper_res["member_zones"] == ["Upper-A", "Upper-B"]
    assert upper_res["contacts"]["FWL"]["tvdss_p50"] == pytest.approx(
        owc_upper, abs=0.2
    )
    assert upper_res["zone_offsets"] == []

    # Points preserve raw geological zone while carrying resolved zone_group
    upper_pts = [p for p in r_grp["points"] if p["zone_group"] == "Upper System"]
    assert {p["zone"] for p in upper_pts} == {"Upper-A", "Upper-B"}

    # 3. Shared excess-pressure baseline reveals the overpressure step in Deep-C vs Upper System
    upper_w_exc = [
        p["excess_pressure"]
        for p in r_grp["points"]
        if p["zone"] == "Upper-B" and p["fluid_type"] == "WATER"
    ]
    deep_w_exc = [
        p["excess_pressure"]
        for p in r_grp["points"]
        if p["zone"] == "Deep-C" and p["fluid_type"] == "WATER"
    ]
    assert np.mean(np.abs(deep_w_exc)) > 100.0 or np.mean(np.abs(upper_w_exc)) > 100.0
    assert abs(np.mean(deep_w_exc) - np.mean(upper_w_exc)) > 500.0

    # In per_group mode, both compartments center their water points near 0 excess pressure
    r_pg = _analyze(
        pid,
        well_names=["GRP-1"],
        group_by_zone=True,
        zone_groups=[{"name": "Upper System", "zones": ["Upper-A", "Upper-B"]}],
        excess_reference_mode="per_group",
        n_simulations=100,
    )
    for z_chk in ("Upper-B", "Deep-C"):
        exc = [
            p["excess_pressure"]
            for p in r_pg["points"]
            if p["zone"] == z_chk and p["fluid_type"] == "WATER"
        ]
        assert np.max(np.abs(exc)) < 1.0

    # 4. Grouping hydraulically disconnected zones (Upper-B + Deep-C) triggers offset diagnostic
    r_bad = _analyze(
        pid,
        well_names=["GRP-1"],
        group_by_zone=True,
        zone_groups=[{"name": "Bad Pool", "zones": ["Upper-B", "Deep-C"]}],
        n_simulations=100,
    )
    bad_res = r_bad["by_zone"]["Bad Pool"]
    assert len(bad_res["zone_offsets"]) >= 1
    assert any(
        "pressure offset between grouped zones" in w for w in bad_res["warnings"]
    )

    # 5. Zone-tagged apply-contacts writes contacts for each member zone without clobbering Deep-C
    r_apply_u = fpt_service.fpt_apply_contacts(
        pid,
        fpt_service.FPTApplyContactsRequest(
            contacts={"OWC": owc_upper},
            well_names=["GRP-1"],
            owc_name="FWL",
            zones=["Upper-A", "Upper-B"],
            group_name="Upper System",
        ),
    )
    assert r_apply_u["n_wells_written"] == 1
    r_apply_d = fpt_service.fpt_apply_contacts(
        pid,
        fpt_service.FPTApplyContactsRequest(
            contacts={"OWC": owc_deep},
            well_names=["GRP-1"],
            owc_name="FWL",
            zones=["Deep-C"],
            group_name="Deep-C",
        ),
    )
    assert r_apply_d["n_wells_written"] == 1
    session.expire_all()
    fc_df = Project.load(session, project_id=pid).get_well("GRP-1").get_fluid_contacts()
    assert set(fc_df["zone"]) == {"Upper-A", "Upper-B", "Deep-C"}
    assert fc_df.loc[fc_df["zone"] == "Upper-A", "tvdss"].iloc[0] == pytest.approx(
        owc_upper, abs=0.1
    )
    assert fc_df.loc[fc_df["zone"] == "Upper-B", "tvdss"].iloc[0] == pytest.approx(
        owc_upper, abs=0.1
    )
    assert fc_df.loc[fc_df["zone"] == "Deep-C", "tvdss"].iloc[0] == pytest.approx(
        owc_deep, abs=0.1
    )


def test_per_group_allowed_fluids_and_override_isolation(fpt_client):
    """Each compartment can use its own fluid system (e.g. Gas+Water vs Oil+Water) and
    compartment overrides do not leak into other compartments."""
    pid, session = fpt_client
    w = Well(db_session=session, project_id=pid, name="FL-1", uwi="FL-1")
    w.save()
    w.add_well_surveys(
        [{"md": 0.0, "inc": 0.0, "azim": 0.0}, {"md": 2500.0, "inc": 0.0, "azim": 0.0}]
    )
    psi_m_gas = 0.09 / 0.3048
    w.add_pressure_tests(
        # Zone G: Gas + Water (GWC = 1210 m)
        [
            {
                "depth": z,
                "pressure": 2000.0 + psi_m_gas * (z - 1210.0),
                "fluid_type": "GAS",
                "zone": "Zone-G",
            }
            for z in (1195.0, 1200.0, 1205.0)
        ]
        + [
            {
                "depth": z,
                "pressure": 2000.0 + PSI_PER_M_WATER * (z - 1210.0),
                "fluid_type": "WATER",
                "zone": "Zone-G",
            }
            for z in (1215.0, 1220.0, 1225.0)
        ]
        # Zone O: Oil + Water (OWC = 1610 m)
        + [
            {
                "depth": z,
                "pressure": 3000.0 + PSI_PER_M_OIL * (z - 1610.0),
                "fluid_type": "OIL",
                "zone": "Zone-O",
            }
            for z in (1595.0, 1600.0, 1605.0)
        ]
        + [
            {
                "depth": z,
                "pressure": 3000.0 + PSI_PER_M_WATER * (z - 1610.0),
                "fluid_type": "WATER",
                "zone": "Zone-O",
            }
            for z in (1615.0, 1620.0, 1625.0)
        ]
    )
    session.commit()
    session.expire_all()

    res = _analyze(
        pid,
        well_names=["FL-1"],
        group_by_zone=True,
        allowed_fluids=["OIL", "WATER"],
        allowed_fluids_by_zone={"Zone-G": ["GAS", "WATER"]},
        overrides_by_zone={"Zone-O": {"OIL": {"density_gcc": 0.80}}},
        manual_overrides={},
        n_simulations=100,
    )
    assert "FWL" in res["by_zone"]["Zone-G"]["contacts"]
    assert res["by_zone"]["Zone-G"]["contacts"]["FWL"]["fluid_pair"] == "GAS_WATER"
    assert res["by_zone"]["Zone-G"]["contacts"]["FWL"]["tvdss_p50"] == pytest.approx(
        1210.0, abs=0.2
    )
    assert "FWL" in res["by_zone"]["Zone-O"]["contacts"]
    assert res["by_zone"]["Zone-O"]["contacts"]["FWL"]["fluid_pair"] == "OIL_WATER"
    assert res["by_zone"]["Zone-O"]["gradients"]["OIL"]["density_gcc"] == pytest.approx(
        0.80, abs=0.01
    )
    # Zone-G gas gradient unaffected by Zone-O override
    assert res["by_zone"]["Zone-G"]["gradients"]["GAS"]["method"] == "ols"


def test_shared_regional_water_line_across_systems(fpt_client):
    """When two separate HC compartments each have only 1 water point on a common regional
    aquifer, shared_regional_water=True pools them to resolve contacts for both systems while
    keeping HC gradients independent, centering excess pressure on the regional aquifer, and
    allowing explicit per-compartment WATER overrides."""
    pid, session = fpt_client
    w = Well(db_session=session, project_id=pid, name="REG-1", uwi="REG-1")
    w.save()
    w.add_well_surveys(
        [{"md": 0.0, "inc": 0.0, "azim": 0.0}, {"md": 2500.0, "inc": 0.0, "azim": 0.0}]
    )

    # Regional aquifer: P_w(z) = 2000 + PSI_PER_M_WATER * (z - 1400)
    def p_aquifer(z: float) -> float:
        return 2000.0 + PSI_PER_M_WATER * (z - 1400.0)

    psi_m_gas = 0.08 / 0.3048
    gwc_s1 = 1380.0
    owc_s2 = 1540.0

    w.add_pressure_tests(
        # System 1: Gas + 1 water point
        [
            {
                "depth": z,
                "pressure": p_aquifer(gwc_s1) + psi_m_gas * (z - gwc_s1),
                "fluid_type": "GAS",
                "zone": "Sys1",
            }
            for z in (1350.0, 1360.0, 1370.0)
        ]
        + [
            {
                "depth": 1400.0,
                "pressure": p_aquifer(1400.0),
                "fluid_type": "WATER",
                "zone": "Sys1",
            }
        ]
        # System 2: Oil + 1 water point on same regional aquifer
        + [
            {
                "depth": z,
                "pressure": p_aquifer(owc_s2) + PSI_PER_M_OIL * (z - owc_s2),
                "fluid_type": "OIL",
                "zone": "Sys2",
            }
            for z in (1510.0, 1520.0, 1530.0)
        ]
        + [
            {
                "depth": 1560.0,
                "pressure": p_aquifer(1560.0),
                "fluid_type": "WATER",
                "zone": "Sys2",
            }
        ]
    )
    session.commit()
    session.expire_all()

    # 1. Without shared_regional_water: neither system can compute a contact (only 1 water pt each)
    r_off = _analyze(
        pid,
        well_names=["REG-1"],
        group_by_zone=True,
        allowed_fluids=["GAS", "OIL", "WATER"],
        shared_regional_water=False,
        n_simulations=100,
    )
    assert "FWL" not in r_off["by_zone"]["Sys1"]["contacts"]
    assert "FWL" not in r_off["by_zone"]["Sys2"]["contacts"]
    assert r_off["regional_water"] is None

    # 2. With shared_regional_water=True: regional water fit unlocks both Gas-Water FWL (Sys1) & Oil-Water FWL (Sys2)
    r_on = _analyze(
        pid,
        well_names=["REG-1"],
        group_by_zone=True,
        allowed_fluids=["GAS", "OIL", "WATER"],
        shared_regional_water=True,
        n_simulations=100,
    )
    assert r_on["shared_regional_water"] is True
    rw = r_on["regional_water"]
    assert rw is not None
    assert rw["n_points"] == 2
    assert rw["gradient"] == pytest.approx(PSI_PER_M_WATER, abs=1e-3)
    assert len(rw["plot_line"]) == 2
    assert rw["offsets"] == []

    # Both compartments resolve accurate contacts while keeping HC gradients independent
    assert r_on["by_zone"]["Sys1"]["contacts"]["FWL"]["fluid_pair"] == "GAS_WATER"
    assert r_on["by_zone"]["Sys1"]["contacts"]["FWL"]["tvdss_p50"] == pytest.approx(
        gwc_s1, abs=0.2
    )
    assert r_on["by_zone"]["Sys2"]["contacts"]["FWL"]["fluid_pair"] == "OIL_WATER"
    assert r_on["by_zone"]["Sys2"]["contacts"]["FWL"]["tvdss_p50"] == pytest.approx(
        owc_s2, abs=0.2
    )
    assert r_on["by_zone"]["Sys1"]["gradients"]["WATER"]["method"].startswith(
        "regional"
    )

    # Shared excess-pressure baseline centers on the regional aquifer (water points ~ 0 excess)
    assert r_on["shared_reference"]["source_group"] == "Regional Aquifer"
    water_exc = [
        p["excess_pressure"] for p in r_on["points"] if p["fluid_type"] == "WATER"
    ]
    assert np.max(np.abs(water_exc)) < 0.5

    # 3. Explicit per-compartment WATER override still takes precedence over regional water
    r_ov = _analyze(
        pid,
        well_names=["REG-1"],
        group_by_zone=True,
        allowed_fluids=["GAS", "OIL", "WATER"],
        shared_regional_water=True,
        overrides_by_zone={"Sys2": {"WATER": {"density_gcc": 1.10}}},
        n_simulations=100,
    )
    assert r_ov["by_zone"]["Sys2"]["gradients"]["WATER"][
        "density_gcc"
    ] == pytest.approx(1.10, abs=0.01)
    assert r_ov["by_zone"]["Sys2"]["gradients"]["WATER"]["method"] == "fixed_gradient"
    assert r_ov["by_zone"]["Sys1"]["gradients"]["WATER"]["method"].startswith(
        "regional"
    )


def test_group_by_well_preserves_per_well_systems_and_contacts(fpt_client):
    """When comparing 2 wells with group_by_well=True, each well's saved pressure systems,
    overrides, and per-well regional water remain isolated side-by-side even if raw zone names
    overlap, while group_by_well=False pools across wells."""
    pid, session = fpt_client
    wa = Well(
        db_session=session,
        project_id=pid,
        name="CMP-A",
        uwi="CMP-A",
        header_data={"kb_elev": 0.0, "datum_unit": "m"},
    )
    wb = Well(
        db_session=session,
        project_id=pid,
        name="CMP-B",
        uwi="CMP-B",
        header_data={"kb_elev": 0.0, "datum_unit": "m"},
    )
    wa.save()
    wb.save()
    for w in (wa, wb):
        w.add_well_surveys(
            [
                {"md": 0.0, "inc": 0.0, "azim": 0.0},
                {"md": 2500.0, "inc": 0.0, "azim": 0.0},
            ]
        )

    owc_a, p_a = 1420.0, 2200.0
    owc_b, p_b = 1450.0, 2020.0  # Depleted / distinct fault block (-~180 psi)

    wa.add_pressure_tests(
        [
            {
                "depth": z,
                "pressure": p_a + PSI_PER_M_OIL * (z - owc_a),
                "fluid_type": "OIL",
                "zone": "S1",
            }
            for z in (1400.0, 1408.0, 1415.0)
        ]
        + [
            {
                "depth": z,
                "pressure": p_a + PSI_PER_M_WATER * (z - owc_a),
                "fluid_type": "WATER",
                "zone": "S2",
            }
            for z in (1425.0, 1435.0, 1445.0)
        ]
    )
    wb.add_pressure_tests(
        [
            {
                "depth": z,
                "pressure": p_b + PSI_PER_M_OIL * (z - owc_b),
                "fluid_type": "OIL",
                "zone": "S1",
            }
            for z in (1425.0, 1435.0, 1442.0)
        ]
        + [
            {
                "depth": z,
                "pressure": p_b + PSI_PER_M_WATER * (z - owc_b),
                "fluid_type": "WATER",
                "zone": "S2",
            }
            for z in (1455.0, 1465.0, 1475.0)
        ]
    )
    session.commit()
    session.expire_all()

    r_cmp = _analyze(
        pid,
        well_names=["CMP-A", "CMP-B"],
        group_by_zone=True,
        group_by_well=True,
        zone_groups=[
            {"name": "CMP-A · System 1", "zones": ["S1", "S2"], "well_name": "CMP-A"},
            {"name": "CMP-B · System 1", "zones": ["S1", "S2"], "well_name": "CMP-B"},
        ],
        overrides_by_zone={"CMP-A · System 1": {"OIL": {"density_gcc": 0.78}}},
        n_simulations=100,
    )
    assert set(r_cmp["by_zone"].keys()) == {"CMP-A · System 1", "CMP-B · System 1"}
    assert r_cmp["by_zone"]["CMP-A · System 1"]["well_name"] == "CMP-A"
    assert r_cmp["by_zone"]["CMP-B · System 1"]["well_name"] == "CMP-B"
    assert r_cmp["by_zone"]["CMP-A · System 1"]["contacts"]["FWL"][
        "tvdss_p50"
    ] == pytest.approx(owc_a, abs=1.0)
    assert r_cmp["by_zone"]["CMP-B · System 1"]["contacts"]["FWL"][
        "tvdss_p50"
    ] == pytest.approx(owc_b, abs=0.3)
    # Override on CMP-A does not leak into CMP-B
    assert r_cmp["by_zone"]["CMP-A · System 1"]["gradients"]["OIL"][
        "density_gcc"
    ] == pytest.approx(0.78, abs=0.01)
    assert r_cmp["by_zone"]["CMP-B · System 1"]["gradients"]["OIL"]["method"] == "ols"

    # With group_by_well=False and un-scoped zone group, both wells pool into one compartment
    r_pool = _analyze(
        pid,
        well_names=["CMP-A", "CMP-B"],
        group_by_zone=True,
        group_by_well=False,
        zone_groups=[{"name": "Field System", "zones": ["S1", "S2"]}],
        n_simulations=100,
    )
    assert set(r_pool["by_zone"].keys()) == {"Field System"}
    assert r_pool["by_zone"]["Field System"]["n_points"] == 12


def test_tops_driven_grouping_modes_and_block_aware_custom_groups(fpt_client):
    """Live Tops-driven grouping separates same-named zones across fault blocks, falls back to raw
    zone for untagged intervals, supports pressure_system / fault_block / zone / none modes, and
    keeps block-scoped custom groups disjoint without zone-name collisions."""
    pid, session = fpt_client

    # Four wells: N1 & N2 in Block-North, S1 & S2 in Block-South.
    # All four penetrate Sand-A (pressure_system="Upper") with distinct block OWCs;
    # N1 also penetrates untagged Sand-C (fault_block=None, pressure_system=None).
    specs = [
        ("N1", "Block-North", "Upper", 1500.0, 2300.0),
        ("N2", "Block-North", "Upper", 1500.0, 2300.0),
        ("S1", "Block-South", "Upper", 1540.0, 2120.0),
        ("S2", "Block-South", "Upper", 1540.0, 2120.0),
    ]
    for wn, fb, ps, owc_m, p_owc in specs:
        w = Well(
            db_session=session,
            project_id=pid,
            name=wn,
            uwi=wn,
            header_data={"kb_elev": 0.0, "datum_unit": "m"},
        )
        w.save()
        w.add_well_surveys(
            [
                {"md": 0.0, "inc": 0.0, "azim": 0.0},
                {"md": 2500.0, "inc": 0.0, "azim": 0.0},
            ]
        )
        tops = [
            {
                "name": "Sand-A",
                "depth": 1450.0,
                "fault_block": fb,
                "pressure_system": ps,
            }
        ]
        if wn == "N1":
            tops.append({"name": "Sand-C", "depth": 1700.0})
        w.add_formation_tops(tops)

        pts = []
        if wn in ("N1", "S1"):
            pts.extend(
                {
                    "depth": z,
                    "pressure": p_owc + PSI_PER_M_OIL * (z - owc_m),
                    "fluid_type": "OIL",
                    "zone": "Sand-A",
                }
                for z in (owc_m - 25.0, owc_m - 15.0, owc_m - 5.0)
            )
        else:
            pts.extend(
                {
                    "depth": z,
                    "pressure": p_owc + PSI_PER_M_WATER * (z - owc_m),
                    "fluid_type": "WATER",
                    "zone": "Sand-A",
                }
                for z in (owc_m + 5.0, owc_m + 15.0, owc_m + 25.0)
            )
        if wn == "N1":
            pts.extend(
                [
                    {
                        "depth": 1710.0,
                        "pressure": 2600.0,
                        "fluid_type": "OIL",
                        "zone": "Sand-C",
                    },
                    {
                        "depth": 1720.0,
                        "pressure": 2600.0 + PSI_PER_M_OIL * 10.0,
                        "fluid_type": "OIL",
                        "zone": "Sand-C",
                    },
                ]
            )
        w.add_pressure_tests(pts)

    session.commit()
    session.expire_all()

    w_scope = ["N1", "N2", "S1", "S2"]

    # 1. Default live Tops grouping ("tops"): separates Block-North & Block-South, falls back to Sand-C
    r_tops = _analyze(pid, well_names=w_scope, group_by_well=False, n_simulations=100)
    assert r_tops["group_mode"] == "tops"
    assert set(r_tops["by_zone"].keys()) == {
        "Block-North · Upper",
        "Block-South · Upper",
        "Sand-C",
    }
    bn = r_tops["by_zone"]["Block-North · Upper"]
    bs = r_tops["by_zone"]["Block-South · Upper"]
    sc = r_tops["by_zone"]["Sand-C"]

    assert bn["fault_block"] == "Block-North"
    assert bn["pressure_system"] == "Upper"
    assert bn["wells"] == ["N1", "N2"]
    assert bn["source"] == "tops"
    assert bn["contacts"]["FWL"]["tvdss_p50"] == pytest.approx(1500.0, abs=0.3)

    assert bs["fault_block"] == "Block-South"
    assert bs["pressure_system"] == "Upper"
    assert bs["wells"] == ["S1", "S2"]
    assert bs["source"] == "tops"
    assert bs["contacts"]["FWL"]["tvdss_p50"] == pytest.approx(1540.0, abs=0.3)

    assert sc["fault_block"] is None
    assert sc["pressure_system"] is None
    assert sc["source"] == "zone"

    # 2. Pressure System mode pools both blocks sharing pressure_system="Upper"
    r_ps = _analyze(
        pid,
        well_names=w_scope,
        group_mode="pressure_system",
        group_by_well=False,
        n_simulations=50,
    )
    assert set(r_ps["by_zone"].keys()) == {"Upper", "Sand-C"}
    assert r_ps["by_zone"]["Upper"]["n_points"] == 12
    assert r_ps["by_zone"]["Upper"]["fault_block"] is None
    assert r_ps["by_zone"]["Upper"]["fault_blocks"] == ["Block-North", "Block-South"]

    # 3. Fault Block mode groups strictly by fault_block
    r_fb = _analyze(
        pid,
        well_names=w_scope,
        group_mode="fault_block",
        group_by_well=False,
        n_simulations=50,
    )
    assert set(r_fb["by_zone"].keys()) == {"Block-North", "Block-South", "Sand-C"}

    # 4. Zone mode ignores Block/System tags
    r_z = _analyze(
        pid,
        well_names=w_scope,
        group_mode="zone",
        group_by_well=False,
        n_simulations=50,
    )
    assert set(r_z["by_zone"].keys()) == {"Sand-A", "Sand-C"}
    assert r_z["by_zone"]["Sand-A"]["source"] == "zone"

    # 5. Orthogonal group_by_well=True splits live Tops compartments per well
    r_well = _analyze(
        pid,
        well_names=["N1", "N2"],
        group_mode="tops",
        group_by_well=True,
        n_simulations=50,
    )
    assert set(r_well["by_zone"].keys()) == {
        "N1 · Block-North · Upper",
        "N1 · Sand-C",
        "N2 · Block-North · Upper",
    }

    # 6. Block-aware custom groups handle same-named Sand-A in two fault blocks without collision
    r_custom = _analyze(
        pid,
        well_names=w_scope,
        group_mode="custom",
        group_by_well=False,
        zone_groups=[
            {
                "name": "North Custom",
                "zones": ["Sand-A"],
                "fault_block": "Block-North",
                "pressure_system": "Upper",
            },
            {
                "name": "South Custom",
                "zones": ["Sand-A"],
                "fault_block": "Block-South",
                "pressure_system": "Upper",
            },
        ],
        n_simulations=100,
    )
    assert set(r_custom["by_zone"].keys()) == {"North Custom", "South Custom", "Sand-C"}
    assert r_custom["by_zone"]["North Custom"]["source"] == "custom"
    assert r_custom["by_zone"]["North Custom"]["fault_block"] == "Block-North"
    assert r_custom["by_zone"]["North Custom"]["contacts"]["FWL"][
        "tvdss_p50"
    ] == pytest.approx(1500.0, abs=0.3)
    assert r_custom["by_zone"]["South Custom"]["fault_block"] == "Block-South"
    assert r_custom["by_zone"]["South Custom"]["contacts"]["FWL"][
        "tvdss_p50"
    ] == pytest.approx(1540.0, abs=0.3)

    # 7. Pool-all mode ("none") fits globally with empty by_zone
    r_none = _analyze(
        pid,
        well_names=w_scope,
        group_mode="none",
        group_by_well=False,
        n_simulations=50,
    )
    assert r_none["group_mode"] == "none"
    assert r_none["by_zone"] == {}
    assert r_none["active_zone"] == "ALL"


def test_log_reconciliation_flags_poor_sand_wut_above_fwl(fpt_client):
    """Reproduces S7.4 (oil, ODT ~4955 ft) + shale + S7.7 (poor wet sand, WUT ~4995 ft)
    with FPT FWL at ~5032.8 ft: API must emit FWL (never OWC/FWL) and flag WATER_ABOVE_FWL
    with the implied capillary buoyancy pressure."""
    from quick_pp.fluid_type import density_to_gradient

    pid, session = fpt_client
    proj = Project.load(session, project_id=pid)
    w = Well(db_session=session, project_id=pid, name="POOR-1", uwi="POOR-1")
    w.save()

    # Work in metres internally (storage contract): 4900..5080 ft -> ~1493.5..1548.4 m
    ft_to_m = 0.3048
    tvd_ft = np.arange(4900.0, 5080.0, 2.0)
    tvd_m = tvd_ft * ft_to_m
    zones = np.where(
        tvd_ft < 4955.0, "S7.4", np.where(tvd_ft < 4995.0, "Shale", "S7.7")
    )
    vsh = np.where(zones == "Shale", 0.85, np.where(zones == "S7.7", 0.30, 0.08))
    phit = np.where(zones == "Shale", 0.03, np.where(zones == "S7.7", 0.14, 0.24))
    swt = np.where(zones == "S7.4", 0.25, 1.0)
    oil_flag = np.where(zones == "S7.4", 1, 0)
    gas_flag = np.zeros_like(oil_flag)

    wdf = pd.DataFrame(
        {
            "WELL_NAME": "POOR-1",
            "DEPTH": tvd_m,
            "TVDSS": tvd_m,
            "ZONES": zones,
            "PHIT": phit,
            "VSHALE": vsh,
            "SWT": swt,
            "OIL_FLAG": oil_flag,
            "GAS_FLAG": gas_flag,
        }
    )
    proj.update_data(wdf)
    w.add_well_surveys(
        [{"md": 0.0, "inc": 0.0, "azim": 0.0}, {"md": 2000.0, "inc": 0.0, "azim": 0.0}]
    )
    w.add_formation_tops(
        [
            {
                "name": "S7.4",
                "depth": 4900.0 * ft_to_m,
                "fault_block": "B1",
                "pressure_system": "S2",
            },
            {"name": "Shale", "depth": 4955.0 * ft_to_m},
            {
                "name": "S7.7",
                "depth": 4995.0 * ft_to_m,
                "fault_block": "B1",
                "pressure_system": "S2",
            },
        ]
    )

    m_o_ft = density_to_gradient(0.84, "psi", "ft")
    m_w_ft = density_to_gradient(1.03, "psi", "ft")
    fwl_ft = 5032.8
    p_fwl = 2300.0
    w.add_pressure_tests(
        [
            {
                "depth": z_ft * ft_to_m,
                "pressure": p_fwl + m_o_ft * (z_ft - fwl_ft),
                "fluid_type": "OIL",
                "zone": "S7.4",
            }
            for z_ft in (4915.0, 4932.0, 4950.0)
        ]
        + [
            {
                "depth": z_ft * ft_to_m,
                "pressure": p_fwl + m_w_ft * (z_ft - fwl_ft),
                "fluid_type": "WATER",
                "zone": "S7.7",
            }
            for z_ft in (4996.0, 5025.0, 5055.0)
        ]
    )
    session.commit()
    session.expire_all()
    db_service.invalidate_well_cache(project_id=pid, well_name="POOR-1")

    res = _analyze(
        pid,
        well_names=["POOR-1"],
        depth_unit="ft",
        pressure_unit="psi",
        gauge_uncertainty=1.0,
        n_simulations=500,
    )
    comp = res["by_zone"]["B1 · S2"]
    fwl_c = comp["contacts"]["FWL"]
    assert fwl_c["label"] == "FWL"
    assert fwl_c["tvdss_deterministic"] == pytest.approx(fwl_ft, abs=0.3)
    assert fwl_c["tvdss_p50"] == pytest.approx(fwl_ft, abs=5.0)
    assert fwl_c["is_extrapolated"] is True
    assert fwl_c["tvdss_p10"] < fwl_c["tvdss_p50"] < fwl_c["tvdss_p90"]

    recon = comp["log_reconciliation"]
    assert recon is not None
    assert recon["status"] == "WATER_ABOVE_FWL"
    assert recon["wut_tvdss"] == pytest.approx(4996.0, abs=2.0)
    assert recon["water_above_fwl"] == pytest.approx(36.8, abs=2.5)
    assert recon["implied_buoyancy_pressure"] == pytest.approx(3.0, abs=0.5)
    assert any("Log WUT" in w for w in comp["warnings"])


def test_log_reconciliation_tops_slicing_coal_exclusion_and_per_zone_wut_vs_odt(
    fpt_client,
):
    """Validates that log reconciliation:
    1. Slices wdf via Formation Tops when no ZONES curve exists (ignores deeper unrelated pay).
    2. Excludes coal (VCOAL) and stale OIL_FLAG when SWT >= 0.85, plus 1-sample noise spikes.
    3. Keeps ODT (S7.4B ~4955 ft) distinct from WUT (S7.7T ~4995 ft, ~39 ft above FWL 5033.7 ft)
       even when another well in the same pressure system has deeper ODT."""
    from quick_pp.fluid_type import density_to_gradient

    pid, session = fpt_client
    proj = Project.load(session, project_id=pid)
    ft_to_m = 0.3048
    kb_ft = 90.0  # MD = TVDSS + 90 ft (vertical well with 90 ft KB)

    w = Well(db_session=session, project_id=pid, name="BAYAN-TEST", uwi="BAYAN-TEST")
    w.save()

    # No ZONES column in wdf! Zones exist ONLY in Formation Tops.
    # Include: S7.4T (oil 4880..4955 TVDSS), S7.4B (shale 4955..4995),
    # S7.7T (wet poor sand 4995..5105 with 1-sample noise spike & stale OIL_FLAG at 5085),
    # S7.7cT (coal 5105..5120 with low Sw), S8T (deeper unrelated oil sand 5140..5180).
    tvdss_ft = np.arange(4880.0, 5180.0, 1.0)
    md_m = (tvdss_ft + kb_ft) * ft_to_m
    tvdss_m = tvdss_ft * ft_to_m

    vsh = np.where((tvdss_ft >= 4955.0) & (tvdss_ft < 4995.0), 0.85, 0.15)
    phit = np.where((tvdss_ft >= 4955.0) & (tvdss_ft < 4995.0), 0.03, 0.20)
    vcoal = np.where((tvdss_ft >= 5105.0) & (tvdss_ft < 5120.0), 0.90, 0.0)
    swt = np.where(
        (tvdss_ft < 4955.0)
        | ((tvdss_ft >= 5105.0) & (tvdss_ft < 5120.0))
        | (tvdss_ft >= 5140.0),
        0.25,
        1.0,
    )
    oil_flag = np.where(swt < 0.65, 1, 0)
    # Inject stale OIL_FLAG=1 in 100% water S7.7T and a single-sample Sw spike at 5085 ft
    oil_flag[(tvdss_ft >= 5075.0) & (tvdss_ft <= 5090.0)] = 1
    swt[tvdss_ft == 5085.0] = 0.40

    wdf = pd.DataFrame(
        {
            "WELL_NAME": "BAYAN-TEST",
            "DEPTH": md_m,
            "TVDSS": tvdss_m,
            "PHIT": phit,
            "VSHALE": vsh,
            "VCOAL": vcoal,
            "SWT": swt,
            "OIL_FLAG": oil_flag,
            "GAS_FLAG": np.zeros_like(oil_flag),
        }
    )
    proj.update_data(wdf)
    w.add_well_surveys(
        [
            {"md": 0.0, "inc": 0.0, "azim": 0.0, "tvdss": -kb_ft * ft_to_m},
            {"md": 2000.0, "inc": 0.0, "azim": 0.0, "tvdss": 2000.0 - kb_ft * ft_to_m},
        ]
    )
    w.add_formation_tops(
        [
            {
                "name": "S7.4T",
                "depth": (4880.0 + kb_ft) * ft_to_m,
                "fault_block": "B1",
                "pressure_system": "S2",
            },
            {"name": "S7.4B", "depth": (4955.0 + kb_ft) * ft_to_m},
            {
                "name": "S7.7T",
                "depth": (4995.0 + kb_ft) * ft_to_m,
                "fault_block": "B1",
                "pressure_system": "S2",
            },
            {"name": "S7.7cT", "depth": (5105.0 + kb_ft) * ft_to_m},
            {
                "name": "S8T",
                "depth": (5140.0 + kb_ft) * ft_to_m,
                "fault_block": "B1",
                "pressure_system": "S3",
            },
        ]
    )

    m_o_ft = density_to_gradient(0.84, "psi", "ft")
    m_w_ft = density_to_gradient(1.03, "psi", "ft")
    fwl_ft = 5033.7
    p_fwl = 2300.0
    w.add_pressure_tests(
        [
            {
                "depth": (z_ft + kb_ft) * ft_to_m,
                "tvdss": z_ft * ft_to_m,
                "pressure": p_fwl + m_o_ft * (z_ft - fwl_ft),
                "fluid_type": "OIL",
                "zone": "S7.4T",
            }
            for z_ft in (4915.0, 4932.0, 4950.0)
        ]
        + [
            {
                "depth": (z_ft + kb_ft) * ft_to_m,
                "tvdss": z_ft * ft_to_m,
                "pressure": p_fwl + m_w_ft * (z_ft - fwl_ft),
                "fluid_type": "WATER",
                "zone": "S7.7T",
            }
            for z_ft in (4996.0, 5025.0, 5085.0)
        ]
    )
    session.commit()
    session.expire_all()
    db_service.invalidate_well_cache(project_id=pid, well_name="BAYAN-TEST")

    res = _analyze(
        pid,
        well_names=["BAYAN-TEST"],
        depth_unit="ft",
        pressure_unit="psi",
        gauge_uncertainty=0.0,
        n_simulations=100,
    )
    comp = res["by_zone"]["B1 · S2"]
    recon = comp["log_reconciliation"]
    assert recon is not None
    # Must NOT trigger HC_BELOW_FWL from coal, stale OIL_FLAG, 1-sample spike, or deeper S8T!
    assert recon["status"] == "WATER_ABOVE_FWL"
    assert recon["hc_below_fwl"] is None
    # ODT is S7.4B (~4954 ft), WUT is S7.7T (~4995 ft) -> ~39 ft above FWL (NOT ~79 ft!)
    assert recon["odt_tvdss"] == pytest.approx(4954.0, abs=1.5)
    assert recon["wut_tvdss"] == pytest.approx(4995.0, abs=1.5)
    assert recon["water_above_fwl"] == pytest.approx(5033.7 - 4995.0, abs=2.0)


def test_log_reconciliation_honors_res_flag_pay_flag_and_ignores_upper_wet_sands(
    fpt_client,
):
    """Validates that:
    1. Evaluated RES_FLAG (net reservoir) and PAY_FLAG (net pay) are strictly honored —
       non-reservoir silts (RES_FLAG=0) and non-pay intervals (PAY_FLAG=0) are excluded.
    2. A shallower wet sand (S7.3 at 4731 ft) above the hydrocarbon column (S7.4 at 4880..4955 ft)
       in the same well/system is NEVER selected as basal WUT — WUT is picked at S7.7T (4995 ft),
       ~39 ft above FWL (5033.7 ft)."""
    from quick_pp.fluid_type import density_to_gradient

    pid, session = fpt_client
    proj = Project.load(session, project_id=pid)
    ft_to_m = 0.3048

    w = Well(db_session=session, project_id=pid, name="NETFLAG-1", uwi="NETFLAG-1")
    w.save()

    tvdss_ft = np.arange(4720.0, 5100.0, 1.0)
    tvdss_m = tvdss_ft * ft_to_m

    # S7.3T (4720..4800): upper wet sand above pay (RES_FLAG=1, PAY_FLAG=0, SWT=1.0)
    # S7.4T (4880..4955): oil net pay (RES_FLAG=1, PAY_FLAG=1, SWT=0.25)
    # S7.4B (4955..4995): non-reservoir silty shale with PHIT=0.08, VSH=0.45 but RES_FLAG=0!
    # S7.7T (4995..5090): poor wet net reservoir below pay (RES_FLAG=1, PAY_FLAG=0, SWT=1.0),
    #   with a non-net tight streak at 4995..4997 (RES_FLAG=0) so net reservoir WUT starts at 4998 ft
    #   and a non-pay oil show at 5060..5065 (SWT=0.55, OIL_FLAG=1, but PAY_FLAG=0).
    res_flag = np.zeros_like(tvdss_ft, dtype=int)
    pay_flag = np.zeros_like(tvdss_ft, dtype=int)
    res_flag[(tvdss_ft >= 4731.0) & (tvdss_ft <= 4780.0)] = 1  # S7.3 upper wet sand
    res_flag[(tvdss_ft >= 4880.0) & (tvdss_ft < 4955.0)] = 1  # S7.4 net reservoir
    pay_flag[(tvdss_ft >= 4880.0) & (tvdss_ft < 4955.0)] = 1  # S7.4 net pay
    res_flag[(tvdss_ft >= 4998.0) & (tvdss_ft <= 5090.0)] = (
        1  # S7.7 net reservoir (starts 4998 ft)
    )

    swt = np.ones_like(tvdss_ft, dtype=float)
    swt[(tvdss_ft >= 4880.0) & (tvdss_ft < 4955.0)] = 0.25
    swt[(tvdss_ft >= 5060.0) & (tvdss_ft <= 5065.0)] = 0.55  # non-pay show (PAY_FLAG=0)
    oil_flag = np.where(swt < 0.65, 1, 0)

    wdf = pd.DataFrame(
        {
            "WELL_NAME": "NETFLAG-1",
            "DEPTH": tvdss_m,
            "TVDSS": tvdss_m,
            "PHIT": np.full_like(tvdss_ft, 0.15),
            "VSHALE": np.full_like(tvdss_ft, 0.25),
            "SWT": swt,
            "RES_FLAG": res_flag,
            "PAY_FLAG": pay_flag,
            "OIL_FLAG": oil_flag,
            "GAS_FLAG": np.zeros_like(oil_flag),
        }
    )
    proj.update_data(wdf)
    w.add_well_surveys(
        [{"md": 0.0, "inc": 0.0, "azim": 0.0}, {"md": 2000.0, "inc": 0.0, "azim": 0.0}]
    )
    w.add_formation_tops(
        [
            {
                "name": "S7.3T",
                "depth": 4720.0 * ft_to_m,
                "fault_block": "B1",
                "pressure_system": "S2",
            },
            {
                "name": "S7.4T",
                "depth": 4880.0 * ft_to_m,
                "fault_block": "B1",
                "pressure_system": "S2",
            },
            {"name": "S7.4B", "depth": 4955.0 * ft_to_m},
            {
                "name": "S7.7T",
                "depth": 4995.0 * ft_to_m,
                "fault_block": "B1",
                "pressure_system": "S2",
            },
        ]
    )

    m_o_ft = density_to_gradient(0.84, "psi", "ft")
    m_w_ft = density_to_gradient(1.03, "psi", "ft")
    fwl_ft = 5033.7
    p_fwl = 2300.0
    w.add_pressure_tests(
        [
            {
                "depth": z_ft * ft_to_m,
                "tvdss": z_ft * ft_to_m,
                "pressure": p_fwl + m_o_ft * (z_ft - fwl_ft),
                "fluid_type": "OIL",
                "zone": "S7.4T",
            }
            for z_ft in (4915.0, 4932.0, 4950.0)
        ]
        + [
            {
                "depth": z_ft * ft_to_m,
                "tvdss": z_ft * ft_to_m,
                "pressure": p_fwl + m_w_ft * (z_ft - fwl_ft),
                "fluid_type": "WATER",
                "zone": "S7.7T",
            }
            for z_ft in (5005.0, 5040.0, 5075.0)
        ]
    )
    session.commit()
    session.expire_all()
    db_service.invalidate_well_cache(project_id=pid, well_name="NETFLAG-1")

    res = _analyze(
        pid,
        well_names=["NETFLAG-1"],
        depth_unit="ft",
        pressure_unit="psi",
        gauge_uncertainty=0.0,
        n_simulations=100,
    )
    recon = res["by_zone"]["B1 · S2"]["log_reconciliation"]
    assert recon is not None
    # Non-pay show at 5060..5065 (PAY_FLAG=0) must NOT trigger HC_BELOW_FWL!
    assert recon["status"] == "WATER_ABOVE_FWL"
    assert recon["hc_below_fwl"] is None
    assert recon["odt_tvdss"] == pytest.approx(4954.0, abs=1.5)
    # Must ignore upper wet S7.3T (4731 ft) AND non-reservoir tight top (4995..4997, RES_FLAG=0)!
    assert recon["wut_tvdss"] == pytest.approx(4998.0, abs=1.5)
    assert recon["water_above_fwl"] == pytest.approx(5033.7 - 4998.0, abs=2.0)


def test_tight_zero_pressure_points_retained_with_null_excess_and_residual(fpt_client):
    """Tight/dry pretests recorded with pressure <= 0 remain in the dataset for stratigraphic
    context, but must not receive spurious negative excess pressure or fit residuals."""
    pid, session = fpt_client
    baseline = _analyze(
        pid,
        pressure_unit="psi",
        depth_unit="m",
        excess_reference_mode="shared",
        n_simulations=100,
    )
    proj = Project.load(session, project_id=pid)
    w = proj.get_well("FPT-1")
    w.add_pressure_tests(
        [
            {
                "depth": 1003.0,
                "pressure": 0.0,
                "fluid_type": "OIL",
                "test_quality": "TIGHT",
                "remarks": "Dry test",
            },
            {
                "depth": 1005.0,
                "pressure": 0.0,
                "fluid_type": "UNASSIGNED",
                "test_quality": "TIGHT",
                "remarks": "Tight formation",
            },
        ]
    )
    session.commit()

    for ref_mode in ("shared", "per_group"):
        res = _analyze(
            pid,
            pressure_unit="psi",
            depth_unit="m",
            excess_reference_mode=ref_mode,
            n_simulations=100,
        )
        tight_pts = [p for p in res["points"] if p["pressure_display"] <= 0]
        assert len(tight_pts) == 2
        for tp in tight_pts:
            assert tp["test_quality"] == "TIGHT"
            assert tp["tvdss_display"] is not None
            assert tp["excess_pressure"] is None
            assert tp["fit_residual"] is None
            assert tp["used_in_fit"] is False

        valid_pts = [p for p in res["points"] if p["test_quality"] == "VALID"]
        assert len(valid_pts) >= 4
        assert all(p["excess_pressure"] is not None for p in valid_pts)
        # Fitted gradients are completely unaffected by zero-pressure tight stations
        assert res["gradients"]["OIL"]["density_gcc"] == pytest.approx(
            baseline["gradients"]["OIL"]["density_gcc"], rel=1e-9
        )
        assert res["gradients"]["WATER"]["density_gcc"] == pytest.approx(
            baseline["gradients"]["WATER"]["density_gcc"], rel=1e-9
        )
