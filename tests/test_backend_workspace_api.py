import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.main import app
from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services import rock_typing as rt_service
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.database.models import Base
from quick_pp.database.objects import Project, Well


@pytest.fixture
def client_and_project(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    proj = Project(db_session=session, name="workspace_test_proj")
    proj.save()

    depths = np.linspace(1000.0, 1009.0, 10)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "WELL_NAME": ["Well-A"] * 10,
            "GR": np.linspace(30.0, 110.0, 10),
            "NPHI": np.linspace(0.12, 0.28, 10),
            "RHOB": np.linspace(2.25, 2.55, 10),
            "RT": np.linspace(25.0, 4.0, 10),
            "DTC": np.linspace(62.0, 52.0, 10),
            "ZONES": ["Zone-1"] * 5 + ["Zone-2"] * 5,
            "CPORE": [
                0.22,
                np.nan,
                0.19,
                np.nan,
                0.17,
                np.nan,
                0.15,
                np.nan,
                0.13,
                np.nan,
            ],
            "CPERM": [
                150.0,
                np.nan,
                80.0,
                np.nan,
                40.0,
                np.nan,
                15.0,
                np.nan,
                5.0,
                np.nan,
            ],
        }
    )
    well_a = Well(
        db_session=session, project_id=proj.project_id, name="Well-A", uwi="WELL-A-1"
    )
    well_a.save()
    proj.update_data(df)
    proj.save()

    well_a.add_formation_tops(
        [{"name": "Zone-1", "depth": 1000.0}, {"name": "Zone-2", "depth": 1005.0}]
    )
    session.commit()

    # Also add an empty well to verify multi-well endpoints skip empty wells gracefully
    well_empty = Well(
        db_session=session, project_id=proj.project_id, name="Well-Empty", uwi="EMPTY-1"
    )
    well_empty.save()
    session.commit()

    class DummyCtx:
        def __init__(self, s):
            self._s = s

        def __enter__(self):
            return self._s

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(db_service, "get_db", lambda: DummyCtx(session))
    monkeypatch.setattr(ws_service, "get_db", lambda: DummyCtx(session))
    monkeypatch.setattr(rt_service, "get_db", lambda: DummyCtx(session))
    from quick_pp.app.backend.utils import auth as auth_mod
    from quick_pp.app.backend.utils import db as utils_db

    monkeypatch.setattr(auth_mod, "get_db", lambda: DummyCtx(session))
    monkeypatch.setattr(auth_mod, "bootstrap_default_admin", lambda: None)
    monkeypatch.setattr(utils_db, "get_db", lambda: DummyCtx(session))
    db_service.invalidate_well_cache()
    ws_service._batch_previews.clear()

    client = TestClient(app)
    yield client, proj.project_id
    session.close()


def test_porosity_save_preserves_lithology(client_and_project):
    client, pid = client_and_project
    path = f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology"
    payload = {
        "model": "vsh_gr",
        "badhole_treatment": "none",
        "save": True,
        "gr_clean": 20.0,
        "gr_clay": 120.0,
    }
    initial = client.post(path, json=payload)
    assert initial.status_code == 200, initial.text
    expected = initial.json()["data"]["VCLAY"]
    porosity = client.post(
        path.replace("lithology", "porosity"),
        json={
            "lithology_model": "vsh_gr",
            "method": "den",
            "save": True,
        },
    )
    assert porosity.status_code == 200, porosity.text

    from sqlalchemy import select

    from quick_pp.database.models import Curve, CurveData
    from quick_pp.database.models import Well as WellModel

    with ws_service.get_db() as session:
        rows = session.execute(
            select(CurveData.depth, CurveData.value_numeric)
            .join(Curve, CurveData.curve_id == Curve.curve_id)
            .join(WellModel, Curve.well_id == WellModel.well_id)
            .where(
                WellModel.project_id == pid,
                WellModel.name == "Well-A",
                Curve.mnemonic == "VCLAY",
            )
            .order_by(CurveData.depth)
        ).all()
    assert [row.value_numeric for row in rows] == pytest.approx(expected)


@pytest.mark.parametrize(
    "method",
    [
        "sonic_wyllie",
        "sonic_hunt_raymer",
        "avg_weighted",
        "avg_arithmetic",
        "avg_gaymard",
    ],
)
def test_workspace_porosity_methods_use_lithology_and_fluid(client_and_project, method):
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    lith = client.post(f"{base}/lithology", json={"model": "ssc"})
    assert lith.status_code == 200, lith.text
    response = client.post(
        f"{base}/porosity",
        json={
            "method": method,
            "lithology_model": "ssc",
            "fluid_point": [1.0, 1.1],
            "sonic_fluid_dt": 210,
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()["data"]
    lith_data = lith.json()["data"]
    vols = np.array([lith_data[c][0] for c in ("VSAND", "VSILT", "VCLAY")])
    vols /= vols.sum()
    if method.startswith("sonic_"):
        dt_ma = np.dot(vols, [52.9, 52.9, 120.0])
        if method == "sonic_wyllie":
            expected = (62.0 - dt_ma) / (210.0 - dt_ma)
        else:
            c = dt_ma / (2 * 210.0) - 1
            expected = -c - np.sqrt(c * c + dt_ma / 62.0 - 1)
    else:
        phid = result["PHID"][0]
        assert phid == pytest.approx(
            (result["RHOM"][0] - 2.25) / (result["RHOM"][0] - 1.1)
        )
        expected = {
            "avg_weighted": (2 * phid + 0.12) / 3,
            "avg_arithmetic": (phid + 0.12) / 2,
            "avg_gaymard": np.sqrt((phid**2 + 0.12**2) / 2),
        }[method]
    assert result["PHIT"][0] == pytest.approx(np.clip(expected, 0, 1), abs=1e-6)


def test_grain_density_correlation_provenance_reported(client_and_project):
    """The porosity endpoint reports that the correlation replaced the mineral-model rho_ma."""
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    assert client.post(f"{base}/lithology", json={"model": "ssc"}).status_code == 200

    payload = {
        "method": "den",
        "lithology_model": "ssc",
        "fluid_point": [1.0, 1.0],
        "grain_density_correlation": {
            "enabled": True,
            "driver_col": "GR",
            "driver_cols": ["GR"],
            "coef": [0.05],
            "center": [70.0],
            "scale": [25.0],
            "intercept": 2.70,
            "rho_ma_clean": 2.65,
            "rho_ma_min": 2.55,
            "rho_ma_max": 3.0,
        },
    }
    result = client.post(f"{base}/porosity", json=payload)
    assert result.status_code == 200, result.text
    body = result.json()
    provenance = body["grain_density_correlation"]
    assert provenance["applied"] is True
    assert provenance["mode"] == "multivariate"
    assert provenance["drivers"] == ["GR"]
    assert provenance["points_replaced"] == provenance["points_total"] > 0
    # The correlation anchors near 2.70 while the SSC mineral model is lighter, so the
    # applied matrix density must differ from the pure mineral-model value.
    assert provenance["rho_ma_mean"] == pytest.approx(2.70, abs=0.05)
    assert provenance["delta_abs_mean"] > 0.0


def test_grain_density_correlation_disabled_leaves_mineral_model(client_and_project):
    """An absent/disabled correlation must not report provenance and must leave RHOM untouched."""
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    assert client.post(f"{base}/lithology", json={"model": "ssc"}).status_code == 200

    baseline = client.post(
        f"{base}/porosity",
        json={"method": "den", "lithology_model": "ssc", "fluid_point": [1.0, 1.0]},
    )
    assert baseline.status_code == 200, baseline.text
    assert baseline.json()["grain_density_correlation"] is None

    disabled = client.post(
        f"{base}/porosity",
        json={
            "method": "den",
            "lithology_model": "ssc",
            "fluid_point": [1.0, 1.0],
            "grain_density_correlation": {"enabled": False, "driver_col": "GR"},
        },
    )
    assert disabled.status_code == 200, disabled.text
    assert disabled.json()["grain_density_correlation"] is None
    assert disabled.json()["data"]["RHOM"] == baseline.json()["data"]["RHOM"]


def test_sonic_missing_samples_stay_null_and_missing_curve_is_rejected(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    assert client.post(f"{base}/lithology", json={"model": "ssc"}).status_code == 200
    original = ws_service._get_filtered_well_df

    def missing_sample(*args, **kwargs):
        df = original(*args, **kwargs).copy()
        df.loc[df.index[1], "DTC"] = np.nan
        return df

    monkeypatch.setattr(ws_service, "_get_filtered_well_df", missing_sample)
    result = client.post(
        f"{base}/porosity", json={"method": "sonic_wyllie", "lithology_model": "ssc"}
    )
    assert result.status_code == 200, result.text
    assert result.json()["data"]["PHIT"][1] is None

    def missing_curve(*args, **kwargs):
        return original(*args, **kwargs).drop(columns="DTC")

    monkeypatch.setattr(ws_service, "_get_filtered_well_df", missing_curve)
    result = client.post(
        f"{base}/porosity", json={"method": "sonic_wyllie", "lithology_model": "ssc"}
    )
    assert result.status_code == 400
    assert "requires a DTC or DT curve" in result.json()["detail"]


def test_sonic_uses_extended_mineral_and_rejects_invalid_fluid_dt(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    original = ws_service._get_filtered_well_df

    def illite_lithology(*args, **kwargs):
        df = original(*args, **kwargs).copy()
        for column in ws_service.ALL_LITHOLOGY_VOL_COLS:
            df[column] = 0.0
        df["VILLI"] = 1.0
        df["DTC"] = 130.0
        return df

    monkeypatch.setattr(ws_service, "_get_filtered_well_df", illite_lithology)
    payload = {
        "method": "sonic_wyllie",
        "lithology_model": "multi_mineral",
        "sonic_fluid_dt": 210,
    }
    result = client.post(f"{base}/porosity", json=payload)
    assert result.status_code == 200, result.text
    assert result.json()["data"]["PHIT"][0] == pytest.approx((130 - 110) / (210 - 110))
    result = client.post(f"{base}/porosity", json={**payload, "sonic_fluid_dt": 100})
    assert result.status_code == 400
    assert "No valid sonic porosity results" in result.json()["detail"]


def test_sonic_save_clears_previously_saved_porosity_at_missing_samples(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    assert (
        client.post(
            f"{base}/lithology", json={"model": "ssc", "save": True}
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"{base}/porosity",
            json={"method": "den", "lithology_model": "ssc", "save": True},
        ).status_code
        == 200
    )
    original = ws_service._get_filtered_well_df

    def missing_sample(*args, **kwargs):
        df = original(*args, **kwargs).copy()
        df.loc[df.index[1], "DTC"] = np.nan
        return df

    monkeypatch.setattr(ws_service, "_get_filtered_well_df", missing_sample)
    response = client.post(
        f"{base}/porosity",
        json={"method": "sonic_wyllie", "lithology_model": "ssc", "save": True},
    )
    assert response.status_code == 200, response.text
    from sqlalchemy import select

    from quick_pp.database.models import Curve, CurveData
    from quick_pp.database.models import Well as WellModel

    with ws_service.get_db() as session:
        depths = (
            session.execute(
                select(CurveData.depth)
                .join(Curve, CurveData.curve_id == Curve.curve_id)
                .join(WellModel, Curve.well_id == WellModel.well_id)
                .where(
                    WellModel.project_id == pid,
                    WellModel.name == "Well-A",
                    Curve.mnemonic == "PHIT",
                )
            )
            .scalars()
            .all()
        )
    assert 1001.0 not in depths
    assert 1000.0 in depths


@pytest.mark.parametrize("method", ["sonic_wyllie", "avg_arithmetic"])
def test_new_porosity_methods_honor_gr_badhole_treatment(
    client_and_project, monkeypatch, method
):
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    original = ws_service._get_filtered_well_df

    def with_badhole(*args, **kwargs):
        df = original(*args, **kwargs).copy()
        df["BADHOLE"] = 0
        df.loc[df.index[0], "BADHOLE"] = 1
        return df

    monkeypatch.setattr(ws_service, "_get_filtered_well_df", with_badhole)
    response = client.post(
        f"{base}/porosity",
        json={
            "method": method,
            "lithology_model": "vsh_gr",
            "badhole_treatment": "vsh_gr",
            "gr_clean": 20,
            "gr_clay": 120,
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    if method == "sonic_wyllie":
        dt_ma = 0.9 * 52.9 + 0.1 * 120.0
        expected = (62.0 - dt_ma) / (190.0 - dt_ma)
    else:
        expected = (data["PHID"][0] + 0.12) / 2
    assert data["PHIT"][0] == pytest.approx(expected)


def test_porosity_comparison_is_isolated_and_matches_active_method(client_and_project):
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    assert client.post(f"{base}/lithology", json={"model": "ssc"}).status_code == 200
    payload = {
        "method": "avg_weighted",
        "lithology_model": "ssc",
        "sonic_fluid_dt": 210,
    }
    active = client.post(f"{base}/porosity", json=payload)
    assert active.status_code == 200, active.text
    before = ws_service._get_filtered_well_df(pid, "Well-A").copy()
    before_config = dict(ws_service._ephemeral_well_configs.get((pid, "Well-A"), {}))
    comparison = client.post(f"{base}/porosity_comparison", json=payload)
    assert comparison.status_code == 200, comparison.text
    body = comparison.json()
    assert len(body["curves"]) == 7
    assert body["curves"]["avg_weighted"] == pytest.approx(
        active.json()["data"]["PHIT"]
    )
    assert body["rhom"] == pytest.approx(active.json()["data"]["RHOM"])
    assert body["rho_fluid"] == pytest.approx(1.0)
    assert body["gr_source"] == "GR"
    assert body["gr"] == pytest.approx(before["GR"].tolist())
    assert "rho_fl_diagnostics" in body
    pd.testing.assert_frame_equal(
        before, ws_service._get_filtered_well_df(pid, "Well-A")
    )
    assert before_config == ws_service._ephemeral_well_configs.get((pid, "Well-A"), {})
    assert (
        client.post(
            f"{base}/porosity_comparison", json={**payload, "save": True}
        ).status_code
        == 400
    )
    assert (
        client.post(
            f"{base}/porosity_comparison",
            json={**payload, "lithology_model": "vsh_bulk"},
        ).status_code
        == 400
    )


def test_porosity_comparison_surfaces_rho_fl_diagnostics(client_and_project):
    """The rho_fl engine QC curves are reported by the comparison endpoint, not the well plot."""
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    assert client.post(f"{base}/lithology", json={"model": "ssc"}).status_code == 200
    payload = {
        "method": "den",
        "lithology_model": "ssc",
        "fluid_point": [1.0, 1.0],
        "fluid_density": {
            "mode": "iterative_sxo",
            "mud_type": "WBM",
            "mud_salinity_ppm": 180000.0,
            "rt_curve": "RT",
            "water_salinity_ppm": 180000.0,
        },
    }
    comparison = client.post(f"{base}/porosity_comparison", json=payload)
    assert comparison.status_code == 200, comparison.text
    body = comparison.json()
    diagnostics = body["rho_fl_diagnostics"]
    for curve in ("RHO_FL", "RHO_MF", "SXO_EST", "PHID", "PHID_RAW_100", "RHO_FL_TIER"):
        assert curve in diagnostics, curve
        assert len(diagnostics[curve]) == len(body["depth"])
    # The comparison must stay read-only: no diagnostic curves leak into the well data.
    assert "RHO_FL" not in ws_service._get_filtered_well_df(pid, "Well-A").columns


def test_porosity_comparison_reports_unavailable_sonic_methods(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    original = ws_service._get_filtered_well_df
    monkeypatch.setattr(
        ws_service,
        "_get_filtered_well_df",
        lambda *args, **kwargs: original(*args, **kwargs).drop(
            columns="DTC", errors="ignore"
        ),
    )
    response = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity_comparison",
        json={"lithology_model": "ssc"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["curves"]) == 5
    assert set(body["errors"]) == {"sonic_wyllie", "sonic_hunt_raymer"}


def test_workspace_porosity_continuous_rho_fluid_engine(client_and_project):
    """The iterative RHO_FL engine emits diagnostic curves and corrects PHID."""
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    assert client.post(f"{base}/lithology", json={"model": "ssc"}).status_code == 200

    static = client.post(
        f"{base}/porosity",
        json={"method": "den", "lithology_model": "ssc", "fluid_point": [1.0, 1.0]},
    )
    assert static.status_code == 200, static.text
    static_data = static.json()["data"]
    assert "RHO_FL" not in static_data

    engine = client.post(
        f"{base}/porosity",
        json={
            "method": "den",
            "lithology_model": "ssc",
            "fluid_point": [1.0, 1.0],
            "fluid_density": {
                "mode": "iterative_sxo",
                "mud_type": "WBM",
                "mud_salinity_ppm": 180000.0,
                "rt_curve": "RT",
                "water_salinity_ppm": 180000.0,
            },
        },
    )
    assert engine.status_code == 200, engine.text
    body = engine.json()
    data = body["data"]
    for curve in ("RHO_FL", "RHO_MF", "SXO_EST", "PHID_RAW_100", "RHO_FL_TIER"):
        assert curve in data, curve
        assert len(data[curve]) == len(data["DEPTH"])
    assert body["fluid_density_mode"] == "iterative_sxo"
    # Saline filtrate profile sits above 1.0 g/cc
    finite_mf = [v for v in data["RHO_MF"] if v is not None]
    assert finite_mf and min(finite_mf) > 1.0
    # rho_fl stays in a physically plausible band and is fully finite
    finite_rho = [v for v in data["RHO_FL"] if v is not None]
    assert finite_rho and all(0.5 <= v <= 1.35 for v in finite_rho)
    # The engine actually shifts PHID relative to the static 1.0 g/cc reference
    deltas = [
        abs(corr - raw)
        for corr, raw in zip(data["PHID"], data["PHID_RAW_100"], strict=True)
        if corr is not None and raw is not None
    ]
    assert deltas and max(deltas) > 1e-4
    # Tier codes stay within the documented 1-3 range
    tiers = {int(v) for v in data["RHO_FL_TIER"] if v is not None}
    assert tiers and tiers <= {1, 2, 3}


def test_workspace_porosity_rho_fluid_saves_diagnostic_curves(client_and_project):
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    assert client.post(f"{base}/lithology", json={"model": "ssc"}).status_code == 200
    response = client.post(
        f"{base}/porosity",
        json={
            "method": "den",
            "lithology_model": "ssc",
            "save": True,
            "fluid_density": {
                "mode": "zonal_coupled",
                "mud_type": "OBM",
                "obm_filtrate_density": 0.80,
            },
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["saved"] is True

    from sqlalchemy import select

    from quick_pp.database.models import Curve
    from quick_pp.database.models import Well as WellModel

    with ws_service.get_db() as session:
        mnemonics = {
            row[0]
            for row in session.execute(
                select(Curve.mnemonic)
                .join(WellModel, Curve.well_id == WellModel.well_id)
                .where(WellModel.project_id == pid, WellModel.name == "Well-A")
            ).all()
        }
    assert {"RHO_FL", "RHO_MF", "SXO_EST", "PHID_RAW_100", "RHO_FL_TIER"} <= mnemonics


@pytest.mark.parametrize("use_ts", [False, True])
def test_permeability_comparison_is_isolated_and_matches_active_method(
    client_and_project, use_ts
):
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    payload = {
        "method": "choo",
        "m": 2.2,
        "A": 800000,
        "B": 2.5,
        "C": 1.5,
        "s": 0.02,
        "swirr": 0.25,
        "use_thomas_stieber": use_ts,
        "depths": list(np.linspace(1000, 1009, 10)),
        "phit": [0.2] * 10,
        "vclay": [0.1] * 10,
        "vsilt": [0.05] * 10,
        "phit_sand": [0.3] * 10,
        "vsh_lam": [0.2] * 10,
        "vsh_dis": [0.04] * 10,
    }
    active = client.post(f"{base}/permeability", json=payload)
    assert active.status_code == 200, active.text
    before = ws_service._get_filtered_well_df(pid, "Well-A").copy()
    before_config = dict(ws_service._ephemeral_well_configs.get((pid, "Well-A"), {}))
    comparison = client.post(f"{base}/permeability_comparison", json=payload)
    assert comparison.status_code == 200, comparison.text
    body = comparison.json()
    assert set(body["curves"]) == {
        "choo",
        "kozeny_carman",
        "timur",
        "tixier",
        "coates",
        "morris_biggs",
        "morris_biggs_modified",
    }
    assert body["curves"]["choo"] == pytest.approx(active.json()["data"]["PERM"])
    assert len(body["vshale"]) == len(body["depth"])
    assert all(v is None or 0.0 <= v <= 1.0 for v in body["vshale"])
    pd.testing.assert_frame_equal(
        before, ws_service._get_filtered_well_df(pid, "Well-A")
    )
    assert before_config == ws_service._ephemeral_well_configs.get((pid, "Well-A"), {})
    for method in (
        "kozeny_carman",
        "timur",
        "tixier",
        "coates",
        "morris_biggs",
        "morris_biggs_modified",
    ):
        independent = client.post(
            f"{base}/permeability", json={**payload, "method": method}
        )
        assert independent.status_code == 200, independent.text
        assert body["curves"][method] == pytest.approx(
            independent.json()["data"]["PERM"]
        )
    assert (
        client.post(
            f"{base}/permeability_comparison", json={**payload, "save": True}
        ).status_code
        == 400
    )


def test_permeability_comparison_reports_per_method_errors(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    original = ws_service._get_filtered_well_df

    def no_lithology(*args, **kwargs):
        df = original(*args, **kwargs).copy()
        df["PHIT"] = 0.2
        return df.drop(
            columns=["NPHI", "RHOB", "VCLAY", "VSILT", "VSHALE"], errors="ignore"
        )

    monkeypatch.setattr(ws_service, "_get_filtered_well_df", no_lithology)
    response = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/permeability_comparison",
        json={},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body["curves"]) == {
        "kozeny_carman",
        "timur",
        "tixier",
        "coates",
        "morris_biggs",
        "morris_biggs_modified",
    }
    assert "VCLAY" in body["errors"]["choo"]


def test_choo_grain_radius_prefactor_modes(client_and_project):
    """Choo (2010) eq. 9 prefactor from constant rg and from a depth-varying rg curve."""
    from quick_pp.permeability import choo_prefactor_from_grain_radius

    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    common = {
        "method": "choo",
        "B": 2.5,
        "depths": list(np.linspace(1000, 1009, 10)),
        "phit": [0.2] * 10,
        "vclay": [0.1] * 10,
        "vsilt": [0.05] * 10,
    }
    rg_um = 150.0

    def perm(payload):
        r = client.post(f"{base}/permeability", json={**common, **payload})
        assert r.status_code == 200, r.text
        return r.json()

    a_mode = perm({"A": choo_prefactor_from_grain_radius(rg_um * 1000.0)})
    rg_const = perm({"choo_prefactor_source": "rg_constant", "rg_um": rg_um})
    assert rg_const["data"]["PERM"] == pytest.approx(a_mode["data"]["PERM"])
    assert rg_const["choo_rg_info"]["source"] == "rg_constant"

    # Diameter curve in mm (0.3 mm diameter == 150 um radius); one null row.
    rg_diam_mm = [0.3] * 10
    rg_diam_mm[3] = None
    curve_payload = {
        "choo_prefactor_source": "rg_curve",
        "rg_curve": "RG_TEST",
        "rg_curve_unit": "mm",
        "rg_curve_is_diameter": True,
        "rg_values": rg_diam_mm,
    }
    filled = perm({**curve_payload, "rg_fallback": "constant", "rg_um": rg_um})
    assert filled["data"]["PERM"] == pytest.approx(a_mode["data"]["PERM"])
    info = filled["choo_rg_info"]
    assert info["unit"] == "mm" and info["unit_origin"] == "declared"
    assert info["rg_um_p50"] == pytest.approx(rg_um)
    assert info["coverage_pct"] == pytest.approx(90.0)

    nulled = perm({**curve_payload, "rg_fallback": "null"})
    perm_n = nulled["data"]["PERM"]
    depth_n = nulled["data"]["DEPTH"]
    idx = int(np.argmin(np.abs(np.asarray(depth_n, dtype=float) - common["depths"][3])))
    assert perm_n[idx] is None

    bad_unit = client.post(
        f"{base}/permeability",
        json={**common, **curve_payload, "rg_curve_unit": "furlongs"},
    )
    assert bad_unit.status_code == 400

    cal = client.post(
        f"{base}/permeability/calibrate", json={**common, **curve_payload}
    )
    assert cal.status_code == 400
    assert "grain-size curve" in cal.json()["detail"]

    # LAS unitless placeholder ("NONE") falls back to declared rg_curve_unit instead of failing.
    from quick_pp.app.backend.services import workspace as ws_service

    key = (pid, "Well-A")
    prev_hdr = ws_service._ephemeral_well_headers.get(key)
    ws_service._ephemeral_well_headers[key] = {"curve_units": {"RG_TEST": "NONE"}}
    try:
        placeholder = perm({**curve_payload, "rg_fallback": "constant", "rg_um": rg_um})
        assert placeholder["data"]["PERM"] == pytest.approx(a_mode["data"]["PERM"])
        assert placeholder["choo_rg_info"]["unit"] == "mm"
        assert placeholder["choo_rg_info"]["unit_origin"] == "declared"
        assert placeholder["provenance"]["units"]["choo_rg_um_p50"] == "um"
    finally:
        if prev_hdr is None:
            ws_service._ephemeral_well_headers.pop(key, None)
        else:
            ws_service._ephemeral_well_headers[key] = prev_hdr


def test_project_summary_endpoint(client_and_project):
    client, pid = client_and_project
    r = client.get(f"/quick_pp/database/projects/{pid}/summary")
    assert r.status_code == 200
    body = r.json()
    assert body["project_id"] == pid
    assert body["well_count"] == 2
    assert "Zone-1" in body["all_zones"]
    assert "NPHI" in body["all_curves"]
    well_a = next(w for w in body["wells"] if w["name"] == "Well-A")
    assert well_a["min_depth"] == 1000.0
    assert well_a["max_depth"] == 1009.0
    assert well_a["total_depth"] == 9.0
    assert well_a["row_count"] == 10
    assert well_a["core_sample_count"] == 5
    assert well_a["core_availability_pct"] == 50.0


def test_workspace_zone_filter_requires_zone_data(monkeypatch):
    merged = pd.DataFrame(
        {"DEPTH": [1000.0, 1001.0], "NPHI": [0.2, 0.25], "RHOB": [2.4, 2.5]}
    )
    monkeypatch.setattr(
        ws_service, "_get_merged_dataframe_sync", lambda *args, **kwargs: merged
    )

    with pytest.raises(ValueError, match="no zone data or formation tops"):
        ws_service._get_filtered_well_df(1, "Well-A", zones=["Zone-1"])
    assert len(ws_service._get_filtered_well_df(1, "Well-A")) == 2


def test_zone_filtered_lithology_rejects_missing_zone_data(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    merged = pd.DataFrame(
        {"DEPTH": [1000.0, 1001.0], "NPHI": [0.2, 0.25], "RHOB": [2.4, 2.5]}
    )
    monkeypatch.setattr(
        ws_service, "_get_merged_dataframe_sync", lambda *args, **kwargs: merged
    )

    response = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={"zones": ["Zone-1"]},
    )
    assert response.status_code == 400
    assert "no zone data or formation tops" in response.json()["detail"]


def test_workspace_zone_filter_uses_matching_rows(monkeypatch):
    merged = pd.DataFrame({"DEPTH": [1000.0, 1001.0], "ZONES": ["Zone-1", "Zone-2"]})
    monkeypatch.setattr(
        ws_service, "_get_merged_dataframe_sync", lambda *args, **kwargs: merged
    )

    filtered = ws_service._get_filtered_well_df(1, "Well-A", zones=["Zone-1"])
    assert filtered["DEPTH"].tolist() == [1000.0]
    with pytest.raises(ValueError, match="No data rows remain"):
        ws_service._get_filtered_well_df(1, "Well-A", zones=["Missing"])


def test_batch_preview_is_isolated_and_apply_checks_staleness(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    monkeypatch.setattr(ws_service, "is_demo_mode", lambda: False)
    endpoint = f"/quick_pp/workspace/projects/{pid}/batch_evaluation"
    payload = {
        "well_names": ["Well-A", "Well-Empty"],
        "zones": ["Zone-1", "Missing"],
        "lithology": {"model": "ssc"},
        "porosity": {"method": "den", "lithology_model": "ssc"},
        "permeability": {"method": "choo"},
        "saturation": {"method": "archie"},
        "parameter_snapshots": {
            "litho-poro": {"litho": {"model": "ssc"}, "ts": {}},
            "perm": {"method": "choo"},
            "saturation": {"method": "archie"},
        },
    }
    original = db_service._get_merged_dataframe_sync(pid, "Well-A")
    response = client.post(f"{endpoint}/preview", json=payload)
    assert response.status_code == 200, response.text
    results = response.json()["results"]
    ready = next(
        r for r in results if r["well_name"] == "Well-A" and r["zone"] == "Zone-1"
    )
    assert ready["status"] == "ready", ready
    assert ready["rows"] == 5
    assert ready["metrics"]["PHIT"]["valid"] > 0
    assert all(r["status"] == "error" for r in results if r is not ready)
    profile = client.get(
        f"{endpoint}/{response.json()['preview_id']}/profile",
        params={"well_name": "Well-A", "zone": "Zone-1"},
    ).json()["profiles"]["PHIT"]
    pd.testing.assert_frame_equal(
        original, db_service._get_merged_dataframe_sync(pid, "Well-A")
    )
    apply_body = {
        "preview_id": response.json()["preview_id"],
        "fingerprints": {"Well-A": {"Zone-1": "invalid"}},
    }
    stale = client.post(f"{endpoint}/apply", json=apply_body)
    assert stale.status_code == 200, stale.text
    assert stale.json()["results"][0]["status"] == "error"
    apply_body["fingerprints"]["Well-A"]["Zone-1"] = ready["fingerprint"]
    monkeypatch.setattr(
        ws_service,
        "_batch_evaluate_zone",
        lambda *args: pytest.fail("Apply must not calculate again"),
    )
    applied = client.post(f"{endpoint}/apply", json=apply_body)
    assert applied.status_code == 200, applied.text
    assert applied.json()["results"][0]["status"] == "saved", applied.text
    repeated = client.post(f"{endpoint}/apply", json=apply_body).json()["results"][0]
    assert repeated["status"] == "error"
    assert "already saved" in repeated["error"]
    db_service.invalidate_well_cache()
    saved = db_service._get_merged_dataframe_sync(pid, "Well-A")
    assert saved.loc[saved["ZONES"] == "Zone-1", "PHIT"].notna().any()
    expected = pd.DataFrame(profile).set_index("DEPTH")["after"]
    actual = saved.set_index("DEPTH").loc[expected.index, "PHIT"]
    np.testing.assert_allclose(actual, expected, equal_nan=True)
    assert saved.loc[saved["ZONES"] == "Zone-2", "PHIT"].isna().all()
    assert saved.loc[saved["ZONES"] == "Zone-1", "PHIT_SH"].notna().any()
    assert saved.loc[saved["ZONES"] == "Zone-1", "SWT_ARCHIE"].notna().any()
    assert saved.loc[saved["ZONES"] == "Zone-1", "RW"].notna().any()
    config = client.get(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/bundle"
    ).json()["config"]
    assert config["module_params"]["perm"]["zone:Zone-1"]["params"]["method"] == "choo"


def test_batch_apply_multiple_zones_and_uses_new_porosity(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    monkeypatch.setattr(ws_service, "is_demo_mode", lambda: False)
    endpoint = f"/quick_pp/workspace/projects/{pid}/batch_evaluation"
    prior = pd.DataFrame(
        {
            "DEPTH": np.linspace(1000, 1009, 10),
            "PHIT": [0.01] * 10,
            "PERM": [0.01] * 10,
        }
    )
    ws_service._save_curves_to_well(pid, "Well-A", prior)
    payload = {
        "well_names": ["Well-A"],
        "zones": ["Zone-1", "Zone-2"],
        "lithology": {"model": "ssc"},
        "porosity": {"method": "den", "lithology_model": "ssc"},
        "permeability": {"method": "choo"},
        "saturation": {"method": "archie"},
    }
    response = client.post(f"{endpoint}/preview", json=payload)
    assert response.status_code == 200, response.text
    results = response.json()["results"]
    assert all(r["status"] == "ready" for r in results), results
    assert all(r["metrics"]["PHIT"]["after"] > 0.01 for r in results)
    assert all(r["metrics"]["PERM"]["after"] != pytest.approx(0.01) for r in results)
    ws_service._save_curves_to_well(
        pid,
        "Well-A",
        pd.DataFrame(
            {"DEPTH": prior["DEPTH"], "PHIT": [0.55] * 10, "PHIT_SH": [0.55] * 10}
        ),
    )
    changed_response = client.post(f"{endpoint}/preview", json=payload).json()
    changed = changed_response["results"]
    for before, after in zip(results, changed, strict=False):
        assert before["metrics"]["PERM"]["after"] == pytest.approx(
            after["metrics"]["PERM"]["after"]
        )
        assert before["metrics"]["SWT"]["after_all"] == pytest.approx(
            after["metrics"]["SWT"]["after_all"]
        )
    results = changed
    fingerprints = {"Well-A": {r["zone"]: r["fingerprint"] for r in results}}
    applied = client.post(
        f"{endpoint}/apply",
        json={
            "preview_id": changed_response["preview_id"],
            "fingerprints": fingerprints,
        },
    )
    assert applied.status_code == 200, applied.text
    assert [r["status"] for r in applied.json()["results"]] == ["saved", "saved"], (
        applied.text
    )


def test_batch_preview_supports_thomas_stieber_and_rejects_mismatched_correction(
    client_and_project,
):
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/batch_evaluation/preview"
    payload = {
        "well_names": ["Well-A"],
        "zones": ["Zone-1"],
        "lithology": {"model": "ssc"},
        "porosity": {"lithology_model": "ssc"},
        "permeability": {"use_thomas_stieber": True},
        "saturation": {"use_thomas_stieber": True},
        "thomas_stieber": {"use_hc_corrected": False},
    }
    response = client.post(endpoint, json=payload)
    assert response.status_code == 200, response.text
    assert response.json()["results"][0]["status"] == "ready", response.text
    payload["lithology"]["use_hc_corrected"] = True
    response = client.post(endpoint, json=payload)
    assert response.json()["results"][0]["status"] == "error"
    assert "settings do not match" in response.json()["results"][0]["error"]


def test_thomas_stieber_emits_structural_shale_and_exact_partition(client_and_project):
    client, pid = client_and_project

    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    payload = {
        "use_existing_phit_vsh": False,
        "dry_sand_poro": 0.32,
        "dry_shale_poro": 0.10,
        "estimate_structural_shale": True,
    }
    response = client.post(f"{base}/thomas_stieber", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()

    for curve in (
        "VSH_LAM",
        "VSH_DIS",
        "VSH_STR",
        "PHIT_SAND",
        "PHISAND_TS",
        "PHIT_TS",
        "PHIE_TS",
    ):
        assert curve in body["data"], f"missing {curve} in response"
        assert any(v is not None for v in body["data"][curve]), f"{curve} is all-null"

    def to_arr(curve: str) -> np.ndarray:
        return np.array([np.nan if v is None else v for v in body["data"][curve]])

    vsh_lam = to_arr("VSH_LAM")
    vsh_dis = to_arr("VSH_DIS")
    vsh_str = to_arr("VSH_STR")
    valid = np.isfinite(vsh_lam) & np.isfinite(vsh_dis) & np.isfinite(vsh_str)

    # Three-way partition must reproduce the bulk VCLAY exactly
    phit_v = to_arr("PHIT_TS")
    vsh_bulk = to_arr("VSH_TS")
    valid = valid & np.isfinite(vsh_bulk)
    assert np.allclose(
        vsh_lam[valid] + vsh_dis[valid] + vsh_str[valid], vsh_bulk[valid], atol=1e-9
    )

    # Structural classification must match the region geometry of the ThinBeds model
    phi_lam_line = 0.32 + (0.10 - 0.32) * np.clip(vsh_bulk, 0.0, 1.0)
    # Above the laminated line no dispersed shale may be assigned
    above = valid & (phit_v > phi_lam_line)
    assert np.all(vsh_dis[above] <= 1e-12)
    # Below the laminated line no structural shale may be assigned
    below = valid & (phit_v <= phi_lam_line)
    assert np.all(vsh_str[below] <= 1e-12)

    summary = body["summary"]
    assert "mean_vsh_str" in summary
    assert summary["mean_vsh_str"] == pytest.approx(
        float(np.nanmean(vsh_str[valid])), abs=1e-3
    )

    # Disabling structural estimation keeps the legacy two-way partition
    legacy = client.post(
        f"{base}/thomas_stieber", json={**payload, "estimate_structural_shale": False}
    )
    assert legacy.status_code == 200, legacy.text
    legacy_str = np.array(
        [np.nan if v is None else v for v in legacy.json()["data"]["VSH_STR"]]
    )
    assert not np.any(legacy_str[np.isfinite(legacy_str)] > 1e-12)


def test_batch_preview_rejects_blank_zone(client_and_project):
    client, pid = client_and_project
    response = client.post(
        f"/quick_pp/workspace/projects/{pid}/batch_evaluation/preview",
        json={
            "well_names": ["Well-A"],
            "zones": [" "],
            "lithology": {},
            "porosity": {},
            "permeability": {},
            "saturation": {},
        },
    )
    assert response.status_code == 422


def test_batch_full_profile_is_loaded_on_demand_and_preview_expires(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    depths = np.arange(301, dtype=float) + 1000
    merged = pd.DataFrame(
        {
            "DEPTH": depths,
            "ZONES": ["Zone-1"] * 300 + ["Zone-2"],
            "GR": np.full(301, 60.0),
            "NPHI": np.full(301, 0.2),
            "RHOB": np.full(301, 2.4),
            "RT": np.full(301, 10.0),
            "PHIT": np.full(301, 0.2),
        }
    )
    merged.loc[100, "PHIT"] = np.nan
    monkeypatch.setattr(
        ws_service, "_get_merged_dataframe_sync", lambda *a, **k: merged.copy()
    )
    endpoint = f"/quick_pp/workspace/projects/{pid}/batch_evaluation"
    payload = {
        "well_names": ["Well-A"],
        "zones": ["Zone-1"],
        "lithology": {},
        "porosity": {"lithology_model": "ssc"},
        "permeability": {},
        "saturation": {},
    }
    response = client.post(f"{endpoint}/preview", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["results"][0]["status"] == "ready", body
    assert "profiles" not in body["results"][0]
    profile_url = f"{endpoint}/{body['preview_id']}/profile"
    profile = client.get(profile_url, params={"well_name": "Well-A", "zone": "Zone-1"})
    assert profile.status_code == 200, profile.text
    for points in profile.json()["profiles"].values():
        assert [p["DEPTH"] for p in points] == depths[:300].tolist()
    assert profile.json()["profiles"]["PHIT"][100]["before"] is None
    assert (
        client.get(
            profile_url, params={"well_name": "Well-A", "zone": "Zone-2"}
        ).status_code
        == 404
    )
    assert (
        client.get(
            profile_url.replace(f"projects/{pid}", f"projects/{pid + 1}"),
            params={"well_name": "Well-A", "zone": "Zone-1"},
        ).status_code
        == 404
    )
    unknown = client.post(
        f"{endpoint}/apply",
        json={
            "preview_id": body["preview_id"],
            "fingerprints": {"Well-A": {"Zone-2": "x"}},
        },
    ).json()["results"][0]
    assert unknown["status"] == "error"
    assert "not in this preview" in unknown["error"]
    ws_service._batch_previews[body["preview_id"]].expires_at = 0
    assert (
        client.get(
            profile_url, params={"well_name": "Well-A", "zone": "Zone-1"}
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"{endpoint}/apply",
            json={"preview_id": body["preview_id"], "fingerprints": {}},
        ).status_code
        == 404
    )


def test_batch_preview_release_and_storage_limit(client_and_project, monkeypatch):
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/batch_evaluation"
    payload = {
        "well_names": ["Well-A"],
        "zones": ["Zone-1"],
        "lithology": {},
        "porosity": {"lithology_model": "ssc"},
        "permeability": {},
        "saturation": {},
    }
    monkeypatch.setattr(ws_service, "_BATCH_PREVIEW_MAX_COUNT", 1)
    first = client.post(f"{endpoint}/preview", json=payload)
    assert first.status_code == 200, first.text
    preview_id = first.json()["preview_id"]
    assert client.post(f"{endpoint}/preview", json=payload).status_code == 503
    assert client.delete(f"{endpoint}/{preview_id}").status_code == 200
    assert (
        client.get(
            f"{endpoint}/{preview_id}/profile",
            params={"well_name": "Well-A", "zone": "Zone-1"},
        ).status_code
        == 404
    )
    assert client.post(f"{endpoint}/preview", json=payload).status_code == 200


def test_batch_apply_detects_real_input_changes_and_preserves_other_zones(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    monkeypatch.setattr(ws_service, "is_demo_mode", lambda: False)
    depths = np.linspace(1000, 1009, 10)
    ws_service._save_curves_to_well(
        pid, "Well-A", pd.DataFrame({"DEPTH": depths, "PHIT": [0.17] * 10})
    )
    endpoint = f"/quick_pp/workspace/projects/{pid}/batch_evaluation"
    payload = {
        "well_names": ["Well-A"],
        "zones": ["Zone-1"],
        "lithology": {},
        "porosity": {"lithology_model": "ssc"},
        "permeability": {},
        "saturation": {},
    }
    preview_response = client.post(f"{endpoint}/preview", json=payload).json()
    preview = preview_response["results"][0]
    ws_service._save_curves_to_well(
        pid, "Well-A", pd.DataFrame({"DEPTH": [1000.0], "RHOB": [2.35]})
    )
    apply = {
        "preview_id": preview_response["preview_id"],
        "fingerprints": {"Well-A": {"Zone-1": preview["fingerprint"]}},
    }
    stale = client.post(f"{endpoint}/apply", json=apply).json()["results"][0]
    assert stale["status"] == "error"
    assert "preview again" in stale["error"]
    fresh_response = client.post(f"{endpoint}/preview", json=payload).json()
    fresh = fresh_response["results"][0]
    apply["preview_id"] = fresh_response["preview_id"]
    apply["fingerprints"]["Well-A"]["Zone-1"] = fresh["fingerprint"]
    assert (
        client.post(f"{endpoint}/apply", json=apply).json()["results"][0]["status"]
        == "saved"
    )
    db_service.invalidate_well_cache()
    saved = db_service._get_merged_dataframe_sync(pid, "Well-A")
    assert saved.loc[saved["ZONES"] == "Zone-2", "PHIT"].tolist() == pytest.approx(
        [0.17] * 5
    )


def test_batch_apply_rolls_back_curves_if_parameter_save_fails(
    client_and_project, monkeypatch
):
    from contextlib import contextmanager

    client, pid = client_and_project
    monkeypatch.setattr(ws_service, "is_demo_mode", lambda: False)
    original_get_db = ws_service.get_db

    @contextmanager
    def transactional_db():
        with original_get_db() as session:
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise

    monkeypatch.setattr(ws_service, "get_db", transactional_db)
    endpoint = f"/quick_pp/workspace/projects/{pid}/batch_evaluation"
    payload = {
        "well_names": ["Well-A"],
        "zones": ["Zone-1"],
        "lithology": {},
        "porosity": {"lithology_model": "ssc"},
        "permeability": {},
        "saturation": {},
        "parameter_snapshots": {"perm": {"method": "choo"}},
    }
    preview_response = client.post(f"{endpoint}/preview", json=payload).json()
    preview = preview_response["results"][0]
    assert preview["status"] == "ready", preview

    def fail_params(*args, **kwargs):
        raise ValueError("snapshot failure")

    monkeypatch.setattr(ws_service, "_merge_module_params", fail_params)
    response = client.post(
        f"{endpoint}/apply",
        json={
            "preview_id": preview_response["preview_id"],
            "fingerprints": {"Well-A": {"Zone-1": preview["fingerprint"]}},
        },
    )
    assert response.json()["results"][0]["status"] == "error"
    db_service.invalidate_well_cache()
    saved = db_service._get_merged_dataframe_sync(pid, "Well-A")
    assert "PHIT" not in saved.columns or saved["PHIT"].isna().all()


def test_imputation_persists_new_curve_and_matrix(client_and_project, monkeypatch):
    client, pid = client_and_project
    monkeypatch.setattr(ws_service, "is_demo_mode", lambda: False)
    endpoint = f"/quick_pp/workspace/projects/{pid}/qaqc"
    matrix = client.post(f"{endpoint}/missing_matrix", json={"well_name": "Well-A"})
    assert matrix.status_code == 200, matrix.text
    matrix_data = matrix.json()
    assert matrix_data["matrix"][matrix_data["curves"].index("CPORE")] == [1, 0] * 5
    response = client.post(
        f"{endpoint}/impute",
        json={"well_names": ["Well-A"], "curves": ["CPORE"], "method": "mean"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["summaries"][0]["filled"] == 5
    db_service.invalidate_well_cache()
    merged = db_service._get_merged_dataframe_sync(pid, "Well-A")
    assert merged["CPORE"].isna().sum() == 5
    assert merged["CPORE_IMP"].notna().sum() == 10
    assert merged.loc[merged["CPORE"].isna(), "CPORE_IMP"].tolist() == pytest.approx(
        [0.172] * 5
    )


def test_imputation_persists_only_filtered_depths(client_and_project, monkeypatch):
    client, pid = client_and_project
    monkeypatch.setattr(ws_service, "is_demo_mode", lambda: False)
    endpoint = f"/quick_pp/workspace/projects/{pid}/qaqc/impute"
    response = client.post(
        endpoint,
        json={
            "well_names": ["Well-A"],
            "curves": ["CPORE"],
            "method": "mean",
            "min_depth": 1002,
            "max_depth": 1006,
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["summaries"][0]["filled"] == 2
    db_service.invalidate_well_cache()
    merged = db_service._get_merged_dataframe_sync(pid, "Well-A")
    assert merged.loc[~merged["DEPTH"].between(1002, 1006), "CPORE_IMP"].isna().all()
    assert merged.loc[merged["DEPTH"].between(1002, 1006), "CPORE_IMP"].notna().all()


def test_imputation_replacement_preserves_full_original_backup(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    monkeypatch.setattr(ws_service, "is_demo_mode", lambda: False)
    endpoint = f"/quick_pp/workspace/projects/{pid}/qaqc/impute"
    original = db_service._get_merged_dataframe_sync(pid, "Well-A")["CPORE"].copy()
    request = {
        "well_names": ["Well-A"],
        "curves": ["CPORE"],
        "method": "linear",
        "min_depth": 1002,
        "max_depth": 1006,
        "replace_original": True,
    }
    response = client.post(endpoint, json=request)
    assert response.status_code == 200, response.text
    assert response.json()["summaries"][0]["target_curve"] == "CPORE"
    db_service.invalidate_well_cache()
    merged = db_service._get_merged_dataframe_sync(pid, "Well-A")
    np.testing.assert_allclose(merged["CPORE_ORI"], original, equal_nan=True)
    np.testing.assert_allclose(
        merged.loc[merged["DEPTH"].between(1002, 1006), "CPORE"],
        [0.19, 0.18, 0.17, 0.16, 0.15],
    )
    np.testing.assert_allclose(
        merged.loc[~merged["DEPTH"].between(1002, 1006), "CPORE"],
        original.loc[~merged["DEPTH"].between(1002, 1006)],
        equal_nan=True,
    )
    request.update(method="mean", min_depth=1000, max_depth=1009)
    response = client.post(endpoint, json=request)
    assert response.status_code == 200, response.text
    db_service.invalidate_well_cache()
    merged = db_service._get_merged_dataframe_sync(pid, "Well-A")
    np.testing.assert_allclose(merged["CPORE_ORI"], original, equal_nan=True)


def test_merged_well_data_columnar_and_cache(client_and_project):
    client, pid = client_and_project
    # Columnar request
    r = client.get(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/merged?format=columnar&min_depth=1002&max_depth=1006"
    )
    assert r.status_code == 200
    body = r.json()
    assert body["row_count"] == 5
    assert "DEPTH" in body["columns"]
    assert len(body["data"]["DEPTH"]) == 5

    # Verify cache was populated
    stats = client.get("/quick_pp/database/cache/stats").json()
    assert stats["cache_size"] == 1

    # Verify /merged/generate returns synchronously by default
    r_gen = client.post(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/merged/generate"
    )
    assert r_gen.status_code == 200
    gen_body = r_gen.json()
    assert gen_body["task_id"] == "sync"
    assert gen_body["status"] == "success"
    assert len(gen_body["result"]) == 10

    # Verify /workspace/projects/{pid}/wells/Well-A/bundle single-request bundle endpoint
    r_bundle = client.get(f"/quick_pp/workspace/projects/{pid}/wells/Well-A/bundle")
    assert r_bundle.status_code == 200
    bundle = r_bundle.json()
    assert bundle["row_count"] == 10
    assert "DEPT" in bundle["curves"]
    assert "GR" in bundle["curves"]
    assert "GR" in bundle["stats"]
    assert len(bundle["tops"]) == 2


def test_bundle_surfaces_rca_grain_density(client_and_project, monkeypatch):
    """RCA grain density (CGRAIN_DENSITY) must be flattened onto bundle core_samples."""
    client, pid = client_and_project
    from quick_pp.app.backend.services import ancillary as anc_service

    monkeypatch.setattr(anc_service, "get_db", ws_service.get_db)
    r = client.post(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/core_samples",
        json={
            "samples": [
                {
                    "sample_name": "PLUG-GD-1",
                    "depth": 1002.0,
                    "porosity": 0.21,
                    "permeability": 120.0,
                    "grain_density": 2.71,
                },
                {
                    "sample_name": "PLUG-GD-2",
                    "depth": 1006.0,
                    "porosity": 0.18,
                    "permeability": 45.0,
                    "grain_density": 2.68,
                },
            ]
        },
    )
    assert r.status_code == 200, r.text
    db_service.invalidate_well_cache()

    r_bundle = client.get(f"/quick_pp/workspace/projects/{pid}/wells/Well-A/bundle")
    assert r_bundle.status_code == 200, r_bundle.text
    core = r_bundle.json()["core_samples"]
    by_name = {s["sample_name"]: s for s in core}
    assert "PLUG-GD-1" in by_name and "PLUG-GD-2" in by_name
    assert by_name["PLUG-GD-1"]["grain_density"] == pytest.approx(2.71)
    assert by_name["PLUG-GD-2"]["grain_density"] == pytest.approx(2.68)
    # Porosity/permeability flattening must keep working alongside grain density
    assert by_name["PLUG-GD-1"]["porosity"] == pytest.approx(0.21)
    assert by_name["PLUG-GD-1"]["permeability"] == pytest.approx(120.0)


def test_bundle_surfaces_and_updates_rca_facies(client_and_project, monkeypatch):
    """Geological facies saved via Data Ancillary RCA batch endpoint must persist and surface on the well bundle."""
    client, pid = client_and_project
    from quick_pp.app.backend.services import ancillary as anc_service

    monkeypatch.setattr(anc_service, "get_db", ws_service.get_db)
    r = client.post(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/core_samples",
        json={
            "samples": [
                {
                    "sample_name": "PLUG-F-1",
                    "depth": 1002.0,
                    "porosity": 0.21,
                    "permeability": 120.0,
                    "facies": "Channel Sand",
                },
                {
                    "sample_name": "PLUG-F-2",
                    "depth": 1006.0,
                    "porosity": 0.14,
                    "permeability": 8.0,
                    "facies": "Muddy Heterolithics",
                },
            ]
        },
    )
    assert r.status_code == 200, r.text
    db_service.invalidate_well_cache()

    r_bundle = client.get(f"/quick_pp/workspace/projects/{pid}/wells/Well-A/bundle")
    assert r_bundle.status_code == 200, r_bundle.text
    by_name = {s["sample_name"]: s for s in r_bundle.json()["core_samples"]}
    assert by_name["PLUG-F-1"]["facies"] == "Channel Sand"
    assert by_name["PLUG-F-2"]["facies"] == "Muddy Heterolithics"

    # Editing and clearing facies from Data Ancillary must persist
    r_upd = client.post(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/core_samples",
        json={
            "samples": [
                {
                    "sample_name": "PLUG-F-1",
                    "depth": 1002.0,
                    "porosity": 0.21,
                    "permeability": 120.0,
                    "facies": "Upper Shoreface",
                },
                {
                    "sample_name": "PLUG-F-2",
                    "depth": 1006.0,
                    "porosity": 0.14,
                    "permeability": 8.0,
                    "facies": "",
                },
            ]
        },
    )
    assert r_upd.status_code == 200, r_upd.text
    db_service.invalidate_well_cache()

    r_bundle2 = client.get(f"/quick_pp/workspace/projects/{pid}/wells/Well-A/bundle")
    assert r_bundle2.status_code == 200, r_bundle2.text
    by_name2 = {s["sample_name"]: s for s in r_bundle2.json()["core_samples"]}
    assert by_name2["PLUG-F-1"]["facies"] == "Upper Shoreface"
    assert by_name2["PLUG-F-2"]["facies"] is None


def test_rock_typing_facies_ordinal_comparison_and_curve_save(
    client_and_project, monkeypatch
):
    """Multi-well rock typing must rank string facies 1..N (lower=better), compute Facies vs DRT metrics, and optionally save CORE_FACIES_CODE."""
    client, pid = client_and_project
    from quick_pp.app.backend.services import ancillary as anc_service
    from quick_pp.rock_type import compute_facies_drt_comparison

    # 1. Unit check: many-to-one grouping + DRT 0 non-reservoir monotonic handling
    unit_res = compute_facies_drt_comparison(
        facies_list=["sf", "sf", "mss", "ms", "sc", "sc"],
        rock_flags=[1, 1, 1, 2, 0, 0],
        phit=[0.26, 0.25, 0.22, 0.16, 0.06, 0.05],
        perm=[400.0, 320.0, 150.0, 25.0, 0.05, 0.02],
        fzi=[6.0, 5.5, 4.0, 1.8, 0.2, 0.15],
        facies_rank_map={"sf": 1, "mss": 1, "ms": 2, "sc": 3},
    )
    assert unit_res["has_facies"] is True
    assert unit_res["rank_map"] == {"sf": 1, "mss": 1, "ms": 2, "sc": 3}
    assert unit_res["facies_codes"] == [1, 1, 1, 2, 3, 3]
    # DRT 0 is placed at worst ordinal rank (3) so Spearman rho is +1.0 and exact match is 100%
    assert unit_res["metrics"]["spearman_rho"] == pytest.approx(1.0)
    assert unit_res["metrics"]["exact_agreement_pct"] == pytest.approx(100.0)
    assert unit_res["contingency"]["drt_labels"] == [1, 2, 0]

    # 2. End-to-end API check via /rock_typing/compute
    monkeypatch.setattr(anc_service, "get_db", ws_service.get_db)
    monkeypatch.setattr(rt_service, "get_db", ws_service.get_db)
    r_core = client.post(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/core_samples",
        json={
            "samples": [
                {
                    "sample_name": "P1",
                    "depth": 1000.0,
                    "porosity": 0.25,
                    "permeability": 500.0,
                    "facies": "sf",
                },
                {
                    "sample_name": "P2",
                    "depth": 1002.0,
                    "porosity": 0.22,
                    "permeability": 160.0,
                    "facies": "sf",
                },
                {
                    "sample_name": "P3",
                    "depth": 1004.0,
                    "porosity": 0.18,
                    "permeability": 40.0,
                    "facies": "mss",
                },
                {
                    "sample_name": "P4",
                    "depth": 1006.0,
                    "porosity": 0.14,
                    "permeability": 8.0,
                    "facies": "ms",
                },
                {
                    "sample_name": "P5",
                    "depth": 1008.0,
                    "porosity": 0.08,
                    "permeability": 0.4,
                    "facies": "sc",
                },
            ]
        },
    )
    assert r_core.status_code == 200, r_core.text
    db_service.invalidate_well_cache()

    r_rt = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "data_source": "core",
            "method": "fzi",
            "cutoffs": [0.5, 1.5, 3.0],
            "auto_find_cutoffs": False,
            "facies_auto_rank_by": "fzi",
            "save": True,
            "save_core_facies_code": True,
        },
    )
    assert r_rt.status_code == 200, r_rt.text
    body = r_rt.json()
    fc = body["diagnostics"]["facies_comparison"]
    assert fc["has_facies"] is True
    assert fc["n_unique_facies"] == 4
    assert fc["n_overlap"] == 5
    # Auto-rank by FZI: sf (best=1) < mss (2) < ms (3) < sc (worst=4)
    assert fc["rank_map"]["sf"] == 1
    assert fc["rank_map"]["sc"] == 4
    assert fc["metrics"]["spearman_rho"] is not None
    assert fc["metrics"]["spearman_rho"] > 0.8
    assert body["data"]["facies_codes"][0] == 1
    assert body["data"]["facies_codes"][-1] == 4

    # Manual rank override should be respected
    r_rt_override = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "data_source": "core",
            "method": "fzi",
            "cutoffs": [0.5, 1.5, 3.0],
            "auto_find_cutoffs": False,
            "facies_rank_map": {"sf": 1, "mss": 1, "ms": 2, "sc": 3},
            "save": False,
        },
    )
    assert r_rt_override.status_code == 200, r_rt_override.text
    fc_ovr = r_rt_override.json()["diagnostics"]["facies_comparison"]
    assert fc_ovr["rank_map"] == {"sf": 1, "mss": 1, "ms": 2, "sc": 3}

    # Verify CORE_FACIES_CODE was saved to the well bundle
    db_service.invalidate_well_cache()
    r_bundle = client.get(f"/quick_pp/workspace/projects/{pid}/wells/Well-A/bundle")
    assert r_bundle.status_code == 200, r_bundle.text
    curves = r_bundle.json()["curves"]
    assert "CORE_FACIES_CODE" in curves
    non_null_fc = [v for v in curves["CORE_FACIES_CODE"] if v is not None]
    assert len(non_null_fc) >= 5
    assert min(non_null_fc) == pytest.approx(1.0)
    assert max(non_null_fc) == pytest.approx(4.0)


def test_end_to_end_workspace_compute_workflow(client_and_project):
    client, pid = client_and_project

    # 1. HC Correction (save=True)
    r_hc = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction",
        json={"rho_water": 1.0, "rho_hc": 0.8, "hi_hc": 0.9, "save": True},
    )
    assert r_hc.status_code == 200
    hc_body = r_hc.json()
    assert hc_body["saved"] is True
    assert hc_body["saved_rows"] == 10
    assert len(hc_body["data"]["NPHI_HC"]) == 10

    # 2. Lithology SSC (save=True, using HC corrected logs)
    r_lith = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={
            "model": "ssc",
            "use_hc_corrected": True,
            "dry_silt_point": [0.151, 2.74],
            "silt_line_angle": 116.0,
            "save": True,
        },
    )
    assert r_lith.status_code == 200
    lith_body = r_lith.json()
    assert lith_body["saved_rows"] == 10
    assert "VSAND" in lith_body["data"]
    assert "VCLAY" in lith_body["data"]
    assert "VSHALE" in lith_body["data"]
    for vclay, vsilt, vshale in zip(
        lith_body["data"]["VCLAY"],
        lith_body["data"]["VSILT"],
        lith_body["data"]["VSHALE"],
        strict=True,
    ):
        assert np.isclose(vshale, vclay + vsilt)

    assert lith_body["crossplot"]["dry_silt_point"][1] == 2.68
    expected_silt_nphi = 1.0 + ((2.68 - 1.0) / np.tan(np.deg2rad(116.0)))
    assert np.isclose(lith_body["crossplot"]["dry_silt_point"][0], expected_silt_nphi)

    # 3. Porosity (save=True)
    r_poro = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "neu_den", "use_hc_corrected": True, "save": True},
    )
    assert r_poro.status_code == 200
    poro_body = r_poro.json()
    assert poro_body["saved_rows"] == 10
    assert poro_body["core_metrics"]["curve"] == "PHIE"
    assert poro_body["core_metrics"]["count"] == 5
    assert poro_body["core_metrics"]["rmse"] is not None
    assert poro_body["core_metrics"]["bias"] is not None
    assert poro_body["core_metrics"]["phie"]["count"] == 5
    assert poro_body["core_metrics"]["phit"]["count"] == 5
    assert (
        poro_body["core_metrics"]["rmse"] == poro_body["core_metrics"]["phie"]["rmse"]
    )

    # 4. Permeability Choo (save=True)
    r_perm = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/permeability",
        json={"method": "choo", "save": True},
    )
    assert r_perm.status_code == 200
    perm_body = r_perm.json()
    assert perm_body["saved_rows"] == 10
    assert perm_body["core_metrics"]["count"] == 5

    # 5. Saturation (single-pass Archie and alternative models, save=True)
    r_sat = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation",
        json={"method": "waxman_smits", "water_salinity": 35000.0, "save": True},
    )
    assert r_sat.status_code == 200
    sat_body = r_sat.json()
    assert sat_body["saved_rows"] == 10
    assert len(sat_body["data"]["SWT"]) == 10
    assert len(sat_body["data"]["SWT_ARCHIE"]) == 10
    assert len(sat_body["data"]["SWT_WAXMAN"]) == 10

    r_sat_crossplot = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation",
        json={
            "method": "waxman_smits",
            "qv_method": "crossplot",
            "cec_clay": 0.2,
            "rho_dry_clay": 2.71,
            "water_salinity": 35000.0,
            "save": False,
        },
    )
    assert r_sat_crossplot.status_code == 200
    assert len(r_sat_crossplot.json()["data"]["SWT_WAXMAN"]) == 10

    # 6. Rock Typing across project (including empty well) & Perm Transform
    r_rt_winland = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={"method": "winland", "cutoffs": [0.5, 2.0, 5.0], "save": False},
    )
    assert r_rt_winland.status_code == 200
    assert r_rt_winland.json()["method"] == "winland"
    assert "r35" in r_rt_winland.json()["data"]

    r_rt_lucia = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={"method": "lucia", "cutoffs": [1.5, 2.5, 3.5], "save": False},
    )
    assert r_rt_lucia.status_code == 200
    assert r_rt_lucia.json()["method"] == "lucia"
    assert r_rt_lucia.json()["higher_is_better"] is False
    assert "rfn" in r_rt_lucia.json()["data"]

    r_rt_vsh_gmm = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "vshale",
            "vsh_curve": "auto",
            "auto_find_cutoffs": True,
            "cutoff_method": "gmm",
            "auto_k": True,
            "include_non_reservoir": True,
            "non_res_vsh_cutoff": 0.65,
            "propagate_vsh_cutoff_to_logs": True,
            "save": False,
        },
    )
    assert r_rt_vsh_gmm.status_code == 200
    vsh_gmm_body = r_rt_vsh_gmm.json()
    assert vsh_gmm_body["method"] == "vshale"
    assert vsh_gmm_body["higher_is_better"] is False
    assert "vsh" in vsh_gmm_body["data"]
    assert "nphi" in vsh_gmm_body["data"]
    assert "rhob" in vsh_gmm_body["data"]
    assert "phi_k_separation" in vsh_gmm_body["diagnostics"]
    assert vsh_gmm_body["diagnostics"]["direct_vsh_log_propagated"] is True
    assert all(0.0 <= c <= 0.65 for c in vsh_gmm_body["cutoffs"])

    r_rt_vsh_lorenz = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "vshale",
            "data_source": "log",
            "vsh_curve": "VCLAY",
            "auto_find_cutoffs": True,
            "cutoff_method": "lorenz",
            "auto_k": True,
            "propagate_vsh_cutoff_to_logs": False,
            "save": False,
        },
    )
    assert r_rt_vsh_lorenz.status_code == 200
    vsh_lor_body = r_rt_vsh_lorenz.json()
    assert vsh_lor_body["method"] == "vshale"
    assert vsh_lor_body["vsh_label"] == "VCLAY"
    assert vsh_lor_body["diagnostics"]["direct_vsh_log_propagated"] is False
    assert (
        vsh_lor_body["diagnostics"]["lorenz"]["lorenz_curve"].get("indicator_is_log")
        is False
    )
    assert len(vsh_lor_body["diagnostics"]["lorenz"]["lorenz_curve"]["storage_cdf"]) > 2

    # Verify DRT 1 is cleanest rock (lowest Vshale) and out-of-range cutoffs (>1) are sanitized
    r_rt_vsh_order = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "vshale",
            "data_source": "log",
            "cutoffs": [0.204, 1.413],
            "higher_is_better": True,  # Even if True is passed, Vshale must enforce DRT 1 = lowest Vsh
            "include_non_reservoir": False,
            "save": False,
        },
    )
    assert r_rt_vsh_order.status_code == 200
    ord_body = r_rt_vsh_order.json()
    assert ord_body["higher_is_better"] is False
    assert ord_body["cutoffs"] == [0.204]
    drt1_vsh = [
        v
        for v, rf in zip(
            ord_body["data"]["vsh"], ord_body["data"]["rock_flags"], strict=True
        )
        if rf == 1 and v is not None
    ]
    drt2_vsh = [
        v
        for v, rf in zip(
            ord_body["data"]["vsh"], ord_body["data"]["rock_flags"], strict=True
        )
        if rf == 2 and v is not None
    ]
    if drt1_vsh and drt2_vsh:
        assert max(drt1_vsh) < min(drt2_vsh)

    r_rt_gmm = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "fzi",
            "auto_find_cutoffs": True,
            "cutoff_method": "gmm",
            "auto_k": True,
            "lucia_vuggy_override": True,
            "phi_sec_cutoff": 0.01,
            "save": False,
        },
    )
    assert r_rt_gmm.status_code == 200
    assert "diagnostics" in r_rt_gmm.json()
    assert r_rt_gmm.json()["diagnostics"]["carbonate"]["has_sonic_data"] is True

    r_rt_lorenz = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "fzi",
            "auto_find_cutoffs": True,
            "cutoff_method": "lorenz",
            "auto_k": True,
            "save": False,
        },
    )
    assert r_rt_lorenz.status_code == 200
    assert "lorenz" in r_rt_lorenz.json()["diagnostics"]

    r_rt = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={"method": "fzi", "cutoffs": [0.5, 1.5, 3.0], "save": True},
    )
    assert r_rt.status_code == 200
    assert r_rt.json()["saved_wells"] == 1

    r_pt = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={"save": True},
    )
    assert r_pt.status_code == 200
    assert r_pt.json()["saved_wells"] == 1

    # 7. Reservoir Summary + Upscaling + Uncertainty
    r_res = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/reservoir_summary",
        json={
            "sat_basis": "total",
            "cut_offs": {"VSHALE": 0.6, "PHIT": 0.01, "SWT": 0.99},
            "include_upscaling": True,
            "cell_size": 2.0,
            "include_uncertainty": True,
            "n_samples": 40,
        },
    )
    assert r_res.status_code == 200
    res_body = r_res.json()
    assert len(res_body["summary"]) >= 1
    assert "upscaling" in res_body
    assert res_body["upscaling"]["n_cells"] >= 1
    assert "uncertainty" in res_body
    assert len(res_body["uncertainty"]["zone_summary"]) >= 1
    z0 = res_body["uncertainty"]["zone_summary"][0]
    assert z0.get("ZONE") is not None
    assert z0.get("STOIIP_MMBBL_P50") is not None

    # 7b. Multi-well Volumetric Assessment (Area mode & GRV mode)
    r_vol_area = client.post(
        f"/quick_pp/workspace/projects/{pid}/multi_well_volumetrics",
        json={"mode": "area", "n_samples": 200, "seed": 42, "save_to_project": True},
    )
    assert r_vol_area.status_code == 200
    vol_area_body = r_vol_area.json()
    assert vol_area_body["mode"] == "area"
    assert len(vol_area_body["well_summary"]) >= 1
    assert len(vol_area_body["zonal_summary"]) >= 1
    assert "field_totals" in vol_area_body
    assert vol_area_body["field_totals"]["stoiip"]["p50"] > 0
    assert len(vol_area_body["field_totals"]["exceedance_curve"]) == 100
    assert len(vol_area_body["zonal_summary"][0]["tornado"]) >= 1

    r_vol_grv = client.post(
        f"/quick_pp/workspace/projects/{pid}/multi_well_volumetrics",
        json={"mode": "grv", "n_samples": 200, "seed": 42},
    )
    assert r_vol_grv.status_code == 200
    assert r_vol_grv.json()["mode"] == "grv"
    assert r_vol_grv.json()["field_totals"]["stoiip"]["p50"] > 0

    # 8. Saturation Height Function (Leverett-J / Skelt-Harrison / Cuddy)
    r_shf = client.post(
        f"/quick_pp/workspace/projects/{pid}/shf/compute",
        json={
            "fwl": 1020.0,
            "model": "leverett_j",
            "leverett_a": 0.2,
            "leverett_b": -0.5,
            "save": True,
        },
    )
    assert r_shf.status_code == 200
    shf_body = r_shf.json()
    assert shf_body["saved_wells"] == 1
    assert len(shf_body["data"]["shf"]) == 10
    assert "scal_data" in shf_body
    assert len(shf_body["scal_data"]["pc"]) > 0

    for shf_model in ("skelt_harrison", "cuddy"):
        r_m = client.post(
            f"/quick_pp/workspace/projects/{pid}/shf/compute",
            json={
                "fwl": 1020.0,
                "fwl_by_zone": {"Unknown": 1015.0},
                "model": shf_model,
                "save": False,
            },
        )
        assert r_m.status_code == 200
        m_body = r_m.json()
        assert m_body["model"] == shf_model
        assert m_body["fwl_by_zone"].get("Unknown") == 1015.0
        assert len(m_body["fits"]) >= 1
        assert len(m_body["data"]["shf"]) == 10

    # 8b. Global SCAL Fit Scope (all RTs share identical fitted parameters) & Swirr plug overrides
    r_shf_global = client.post(
        f"/quick_pp/workspace/projects/{pid}/shf/compute",
        json={
            "fwl": 1020.0,
            "model": "leverett_j",
            "fit_scope": "global",
            "cutoffs": [0.5, 1.5, 3.0],
            "swirr_config": {
                "pointRtOverrides": {"Well-A::SYN_RT1_1::0": 2},
            },
            "save": False,
        },
    )
    assert r_shf_global.status_code == 200
    g_body = r_shf_global.json()
    assert g_body["fit_scope"] == "global"
    g_fits = g_body["fits"]
    assert len(g_fits) >= 2
    first_fit = next(iter(g_fits.values()))
    for fit_val in g_fits.values():
        assert fit_val["a"] == first_fit["a"]
        assert fit_val["b"] == first_fit["b"]

    r_swirr_init = client.post(
        f"/quick_pp/workspace/projects/{pid}/swirr/fit",
        json={"pc_domain": "lab"},
    )
    assert r_swirr_init.status_code == 200
    init_plugs = r_swirr_init.json()["plugs"]
    assert len(init_plugs) >= 1
    target_pid = init_plugs[0]["plug_id"]
    orig_auto_rt = init_plugs[0]["auto_rt"]
    new_target_rt = orig_auto_rt + 1

    r_swirr_ov = client.post(
        f"/quick_pp/workspace/projects/{pid}/swirr/fit",
        json={
            "pc_domain": "lab",
            "plug_rt_overrides": {target_pid: new_target_rt},
        },
    )
    assert r_swirr_ov.status_code == 200
    swirr_ov_body = r_swirr_ov.json()
    reassigned_plugs = [p for p in swirr_ov_body["plugs"] if p["plug_id"] == target_pid]
    assert len(reassigned_plugs) == 1
    assert reassigned_plugs[0]["rt"] == new_target_rt
    assert reassigned_plugs[0]["auto_rt"] == orig_auto_rt
    assert "pc_lab_curve" in reassigned_plugs[0]
    assert "pc_res_curve" in reassigned_plugs[0]

    # 9. Columnar PUT well data
    r_put = client.put(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/data",
        json={"data": {"DEPTH": [1000.0, 1001.0], "CUSTOM_CURVE": [1.5, 2.5]}},
    )
    assert r_put.status_code == 200
    assert r_put.json()["rows"] == 2


def test_dynamic_hc_correction_returns_depth_aligned_fluid_curves(client_and_project):
    client, pid = client_and_project
    response = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction",
        json={
            "mode": "dynamic",
            "temp_grad": 35.0,
            "pres_grad": 12.0,
            "gas_gravity": 0.7,
            "oil_api": 32.0,
            "gor": 250.0,
            "salinity_ppm": 45000.0,
        },
    )

    assert response.status_code == 200
    curves = response.json()["data"]
    for curve in (
        "TEMP_FL",
        "PRES_FL",
        "RHO_W",
        "RHO_O",
        "RHO_G",
        "HI_W",
        "HI_O",
        "HI_G",
        "RHO_H",
        "HI_H",
        "Z_FACTOR",
    ):
        assert len(curves[curve]) == 10
    np.testing.assert_allclose(curves["RHO_H"], curves["RHO_O"])
    np.testing.assert_allclose(curves["HI_H"], curves["HI_O"])
    assert response.json()["stats"]["RHO_H"]["count"] == 10


def test_dynamic_hc_correction_rejects_measured_depth_without_tvd(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    well_df = ws_service._get_filtered_well_df(
        pid, "Well-A", min_depth=None, max_depth=None, zones=None
    )
    well_df = well_df.drop(
        columns=[
            "DEPT_TVD",
            "DEPTH_TVD",
            "TVDSS",
            "DEPT_TVDSS",
            "DEPTH_TVDSS",
            "TVD_SS",
        ],
        errors="ignore",
    )
    well_df["TVD"] = np.nan
    monkeypatch.setattr(
        ws_service, "_get_filtered_well_df", lambda *args, **kwargs: well_df
    )

    response = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction",
        json={"mode": "dynamic"},
    )

    assert response.status_code == 400
    assert "TVD or TVDSS curve" in response.json()["detail"]
    assert "Measured depth" in response.json()["detail"]

    # Explicit vertical-well opt-in (allow_md_as_tvd=True) succeeds and reports tvd_source
    r_vert = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction",
        json={"mode": "dynamic", "allow_md_as_tvd": True},
    )
    assert r_vert.status_code == 200
    assert r_vert.json()["hc_summary"]["tvd_source"] == "md_vertical_fallback"
    assert len(r_vert.json()["data"]["RHO_H"]) == len(well_df)


def test_dynamic_hc_correction_accepts_tvdss(client_and_project, monkeypatch):
    client, pid = client_and_project
    well_df = ws_service._get_filtered_well_df(
        pid, "Well-A", min_depth=None, max_depth=None, zones=None
    )
    well_df = well_df.drop(columns=["TVD"])
    well_df["TVDSS"] = np.linspace(900.0, 909.0, len(well_df))
    monkeypatch.setattr(
        ws_service, "_get_filtered_well_df", lambda *args, **kwargs: well_df
    )

    response = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction",
        json={"mode": "dynamic"},
    )

    assert response.status_code == 200
    assert len(response.json()["data"]["RHO_H"]) == len(well_df)


@pytest.mark.parametrize("method", ["crossplot", "invaded_zone_standard"])
def test_hc_correction_defaults_to_bulk_target(client_and_project, method):
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction"
    params = {
        "correction_method": method,
        "mud_filtrate_density": 1.0,
        "mud_filtrate_salinity": 0.0,
        "rho_hc": 0.1,
        "hi_hc": 0.22,
        "gr_clean": 30.0,
        "gr_clay": 110.0,
        "flag_mode": "vsh_gr",
        "vsh_tol": 0.0,
    }
    results = []
    for mode in (None, "solid", "bulk"):
        payload = dict(params)
        if mode is not None:
            payload["target_mode"] = mode
        response = client.post(endpoint, json=payload)
        assert response.status_code == 200, response.text
        results.append(response.json()["data"])

    default, solid, bulk = results
    for curve in ("NPHI_HC", "RHOB_HC", "HC_FLAG"):
        np.testing.assert_allclose(default[curve], bulk[curve])
    assert not np.allclose(default["RHOB_HC"], solid["RHOB_HC"])


def test_standard_invaded_zone_correction_returns_saturation_curve(client_and_project):
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction"
    missing_metadata = client.post(
        endpoint,
        json={"correction_method": "invaded_zone_standard"},
    )
    assert missing_metadata.status_code == 400
    assert "mud-filtrate density" in missing_metadata.json()["detail"]

    response = client.post(
        endpoint,
        json={
            "mode": "dynamic",
            "correction_method": "invaded_zone_standard",
            "mud_filtrate_density": 1.0,
            "mud_filtrate_salinity": 200000.0,
            "lithology_coeff": 1.0,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["hc_summary"]["correction_method"] == "invaded_zone_standard"
    assert len(body["data"]["SHC_INV"]) == 10
    assert body["stats"]["SHC_INV"]["count"] > 0


def test_dynamic_hc_correction_phase_override_tvd_gap_fill_and_provenance(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction"

    # 1. Explicit gas vs oil phase override in Dynamic (P-T) mode
    r_oil = client.post(
        endpoint,
        json={
            "mode": "dynamic",
            "hc_fluid_type": "oil",
            "use_apparent_elec_density": True,
            "salinity_ppm": 35000.0,
            "oil_api": 35.0,
            "gor": 160.3,
        },
    )
    r_gas = client.post(
        endpoint,
        json={
            "mode": "dynamic",
            "hc_fluid_type": "gas",
            "use_apparent_elec_density": True,
            "salinity_ppm": 35000.0,
            "gas_gravity": 0.65,
        },
    )
    assert r_oil.status_code == 200, r_oil.text
    assert r_gas.status_code == 200, r_gas.text
    s_oil, s_gas = r_oil.json()["hc_summary"], r_gas.json()["hc_summary"]
    assert s_oil["phase_source"] == "manual:oil"
    assert s_oil["oil_pct"] == 100.0 and s_oil["gas_pct"] == 0.0
    assert s_gas["phase_source"] == "manual:gas"
    assert s_gas["gas_pct"] == 100.0 and s_gas["oil_pct"] == 0.0
    assert s_gas["corr_angle"] < s_oil["corr_angle"]
    # Backend uses HI_W - HI_H matching frontend theoretical angle
    expected_oil_ang = np.degrees(
        np.arctan2(
            s_oil["median_rho_w"] - s_oil["median_rho_h"],
            s_oil["median_hi_w"] - s_oil["median_hi_h"],
        )
    )
    assert s_oil["corr_angle"] == pytest.approx(expected_oil_ang, abs=0.5)

    # 2. Row-wise TVD NaN gap filling from TVDSS so flagged points are still shifted
    well_df = ws_service._get_filtered_well_df(
        pid, "Well-A", min_depth=None, max_depth=None, zones=None
    ).copy()
    tvd_partial = well_df["TVD"].to_numpy(dtype=float).copy()
    tvd_partial[:5] = np.nan
    well_df["TVD"] = tvd_partial
    well_df["TVDSS"] = np.linspace(1500.0, 1509.0, len(well_df))
    monkeypatch.setattr(
        ws_service, "_get_filtered_well_df", lambda *args, **kwargs: well_df
    )
    r_gap = client.post(
        endpoint,
        json={
            "mode": "dynamic",
            "hc_fluid_type": "gas",
            "flag_mode": "vsh_gr",
            "vsh_tol": 0.0,
        },
    )
    assert r_gap.status_code == 200, r_gap.text
    s_gap = r_gap.json()["hc_summary"]
    assert s_gap["tvd_valid_pct"] == 100.0
    assert "curve:TVD" in s_gap["tvd_source"] and "curve:TVDSS" in s_gap["tvd_source"]


def test_hc_qc_assertion_warns_on_zero_shift_and_standalone_invaded_zone(
    client_and_project,
):
    # Zero shift over flagged samples must WARN rather than PASS
    zero_checks = ws_service._evaluate_hc_qc_assertions(
        nphi_raw=pd.Series([0.22, 0.10, 0.34]),
        rhob_raw=pd.Series([2.35, 2.15, 2.55]),
        nphi_hc=pd.Series([0.22, 0.10, 0.34]),
        rhob_hc=pd.Series([2.35, 2.15, 2.55]),
        hc_flag=pd.Series([0.0, 1.0, 0.0]),
        vsh_gr=pd.Series([0.05, 0.25, 0.80]),
        correction_method="crossplot",
    )
    by_id = {c["id"]: c for c in zero_checks}
    assert by_id["hc_shift_direction"]["status"] == "warn"
    assert "0/1 flagged samples shifted" in by_id["hc_shift_direction"]["detail"]

    # Standalone /qaqc/hc_correction invaded_zone_standard unpacks 4-tuple cleanly
    client, _ = client_and_project
    r_inv = client.post(
        "/quick_pp/qaqc/hc_correction",
        json={
            "correction_method": "invaded_zone_standard",
            "mud_type": "WBM",
            "mud_filtrate_density": 1.0,
            "mud_filtrate_salinity": 0.0,
            "rho_hc": 0.15,
            "data": [
                {"nphi": 0.10, "rhob": 2.20, "vsh_gr": 0.05},
                {"nphi": 0.32, "rhob": 2.55, "vsh_gr": 0.85},
            ],
        },
    )
    assert r_inv.status_code == 200, r_inv.text
    rows = r_inv.json()
    assert len(rows) == 2
    assert rows[0]["rhob"] > 2.20
    assert rows[0]["shc_inv"] > 0.0


def test_saturation_model_comparison_curves_and_archie_default(client_and_project):
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation"
    fallback = {
        "depths": np.linspace(1000.0, 1009.0, 10).tolist(),
        "phit": np.linspace(0.12, 0.25, 10).tolist(),
        "phie": np.full(10, 0.01).tolist(),
        "vclay": np.linspace(0.1, 0.4, 10).tolist(),
        "save": False,
    }

    default_response = client.post(endpoint, json=fallback)
    assert default_response.status_code == 200, default_response.text
    default_body = default_response.json()
    assert default_body["method"] == "archie"
    assert default_body["data"]["SWT"] == default_body["data"]["SWT_ARCHIE"]
    expected_archie = np.sqrt(
        np.asarray(default_body["data"]["RW"], dtype=float)
        / (
            np.asarray(default_body["data"]["RT"], dtype=float)
            * np.asarray(fallback["phit"], dtype=float) ** 2
        )
    ).clip(0.0, 1.0)
    np.testing.assert_allclose(
        default_body["data"]["SWT_ARCHIE"], expected_archie, equal_nan=True
    )

    model_curves = {
        "waxman_smits": "SWT_WAXMAN",
        "simandoux": "SWT_SIMANDOUX",
        "indonesian": "SWT_INDONESIAN",
        "dual_water": "SWT_DUAL_WATER",
    }
    for method, curve in model_curves.items():
        response = client.post(endpoint, json={**fallback, "method": method})
        assert response.status_code == 200
        body = response.json()
        assert body["method"] == method
        assert len(body["data"][curve]) == 10
        assert any(value is not None for value in body["data"][curve])
        assert body["data"]["SWT"] == body["data"][curve]
        assert len(body["data"]["SWT_ARCHIE"]) == 10


def test_saturation_continuous_sandstone_m_and_unit_a_guard(client_and_project):
    """Verify sandstone empirical continuous m(phi) models and automatic a=1.0 guard."""
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation"
    phit = np.linspace(0.05, 0.30, 10)
    base_payload = {
        "depths": np.linspace(1000.0, 1009.0, 10).tolist(),
        "phit": phit.tolist(),
        "phie": (phit * 0.85).tolist(),
        "vclay": np.full(10, 0.10).tolist(),
        "rt": np.full(10, 12.0).tolist(),
        "rw_mode": "pickett",
        "rw": 0.05,
        "apply_continuous_m": True,
        "continuous_m_model": "sethi",
        "save": False,
    }

    # With a = 1.0: no unit-a warning, M_CALC matches Sethi (2.05 - phit)
    resp_unit_a = client.post(endpoint, json={**base_payload, "a": 1.0})
    assert resp_unit_a.status_code == 200, resp_unit_a.text
    body_unit_a = resp_unit_a.json()
    np.testing.assert_allclose(body_unit_a["data"]["M_CALC"], 2.05 - phit, atol=1e-4)
    assert not any("double-counting" in w for w in body_unit_a.get("warnings", []))

    # With a = 0.62: backend enforces a = 1.0 to prevent double-counting and emits a warning
    resp_non_unit_a = client.post(endpoint, json={**base_payload, "a": 0.62})
    assert resp_non_unit_a.status_code == 200, resp_non_unit_a.text
    body_non_unit_a = resp_non_unit_a.json()
    np.testing.assert_allclose(
        body_non_unit_a["data"]["SWT_ARCHIE"],
        body_unit_a["data"]["SWT_ARCHIE"],
        atol=1e-6,
    )
    assert any("a = 1.0" in w for w in body_non_unit_a.get("warnings", []))

    # Byrnes & Cluff tight gas sandstone model responds to water_salinity
    resp_bc = client.post(
        endpoint,
        json={
            **base_payload,
            "a": 1.0,
            "continuous_m_model": "byrnes_cluff",
            "water_salinity": 200000.0,
        },
    )
    assert resp_bc.status_code == 200, resp_bc.text
    m_bc = np.asarray(resp_bc.json()["data"]["M_CALC"], dtype=float)
    assert m_bc[0] < m_bc[-1] <= 1.9501


def test_saturation_manual_overrides_fluid_type_and_swt(client_and_project):
    """Verify manual interval overrides update FLUID_TYPE, flags, SWT, and coupled volumetrics."""
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation"
    depths = [1000.0, 1001.0, 1002.0, 1003.0, 1004.0]
    rt = [50.0, 50.0, 50.0, 50.0, 50.0]
    phit = [0.25, 0.25, 0.25, 0.25, 0.25]
    vclay = [0.10, 0.10, 0.10, 0.10, 0.10]

    # Baseline request without overrides
    res_base = client.post(
        endpoint,
        json={
            "depths": depths,
            "rt": rt,
            "phit": phit,
            "vclay": vclay,
            "method": "archie",
        },
    )
    assert res_base.status_code == 200
    base_data = res_base.json()["data"]
    assert "FLUID_TYPE" in base_data

    # Now request with manual overrides:
    # 1. Force water leg below 1003m
    # 2. Force Gas at 1000m-1001m with fixed Swt 0.15
    res_ov = client.post(
        endpoint,
        json={
            "depths": depths,
            "rt": rt,
            "phit": phit,
            "vclay": vclay,
            "method": "archie",
            "manual_overrides": [
                {
                    "id": "ov-gas",
                    "top": 1000.0,
                    "bottom": 1001.0,
                    "fluid_type": "GAS",
                    "swt_mode": "fixed_value",
                    "swt_value": 0.15,
                },
                {
                    "id": "ov-water",
                    "top": 1003.0,
                    "bottom": 1004.0,
                    "fluid_type": "WATER",
                    "swt_mode": "force_water_leg",
                },
            ],
        },
    )
    assert res_ov.status_code == 200
    ov_data = res_ov.json()["data"]

    # At 1000m and 1001m: GAS, Swt=0.15, GAS_FLAG=1, OIL_FLAG=0, VOIL=0
    assert ov_data["FLUID_TYPE"][0] == "GAS"
    assert ov_data["FLUID_TYPE"][1] == "GAS"
    assert ov_data["GAS_FLAG"][0] == 1
    assert ov_data["GAS_FLAG"][1] == 1
    np.testing.assert_allclose(ov_data["SWT"][0], 0.15, atol=1e-3)
    np.testing.assert_allclose(ov_data["VGAS"][0], 0.25 * (1.0 - 0.15), atol=1e-3)
    assert ov_data["VOIL"][0] == 0.0

    # At 1003m and 1004m: WATER, Swt=1.0, HC_FLAG=0, GAS_FLAG=0, OIL_FLAG=0, BVHC=0
    assert ov_data["FLUID_TYPE"][3] == "WATER"
    assert ov_data["FLUID_TYPE"][4] == "WATER"
    assert ov_data["HC_FLAG"][3] == 0
    assert ov_data["GAS_FLAG"][3] == 0
    assert ov_data["OIL_FLAG"][3] == 0
    np.testing.assert_allclose(ov_data["SWT"][3], 1.0, atol=1e-3)
    np.testing.assert_allclose(ov_data["BVHC"][3], 0.0, atol=1e-3)
    np.testing.assert_allclose(ov_data["BVW"][3], 0.25 * 1.0, atol=1e-3)


def test_saturation_with_rdeep_alias_curve(client_and_project, monkeypatch):
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation"

    import quick_pp.app.backend.services.workspace as ws

    orig_get = ws._get_filtered_well_df

    def mock_filtered(*args, **kwargs):
        df = orig_get(*args, **kwargs)
        # Simulate a well having RDEEP, RMED, and VSHALE, but NO RT or VCLAY
        if "RT" in df.columns:
            df["RDEEP"] = df["RT"]
            df = df.drop(columns=["RT"])
        if "VCLAY" in df.columns:
            df["VSHALE"] = df["VCLAY"]
            df = df.drop(columns=["VCLAY"])
        return df

    monkeypatch.setattr(ws, "_get_filtered_well_df", mock_filtered)

    fallback = {
        "depths": np.linspace(1000.0, 1009.0, 10).tolist(),
        "phit": np.linspace(0.12, 0.25, 10).tolist(),
        "save": False,
    }

    res = client.post(endpoint, json=fallback)
    assert res.status_code == 200, res.text
    body = res.json()
    assert "SWT" in body["data"]
    assert "RT" in body["data"]
    assert any(v is not None for v in body["data"]["RT"])


def test_petrophysical_mcp_server_and_agent_assistant(client_and_project):
    client, pid = client_and_project

    # 1. Provider catalog & MCP tools listing
    r_prov = client.get("/quick_pp/assistant/providers")
    assert r_prov.status_code == 200
    prov_body = r_prov.json()
    provider_ids = [p["id"] for p in prov_body["providers"]]
    assert "native_mcp" in provider_ids
    assert "openrouter" in provider_ids
    assert "ollama" in provider_ids
    tool_names = [t["name"] for t in prov_body["mcp_tools"]]
    assert "inspect_well" in tool_names
    assert "run_well_qaqc" in tool_names
    assert "run_multi_mineral" in tool_names
    assert "run_shf_evaluation" in tool_names
    assert "evaluate_with_conformal_bounds" in tool_names
    assert "control_workbench_ui" in tool_names

    # 2. Standard MCP JSON-RPC 2.0 protocol (initialize + tools/list + tools/call)
    r_init = client.post(
        "/quick_pp/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
    )
    assert r_init.status_code == 200
    assert r_init.json()["result"]["serverInfo"]["name"] == "quick_pp-petrophysics-mcp"

    r_list = client.post(
        "/quick_pp/mcp",
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    )
    assert r_list.status_code == 200
    assert len(r_list.json()["result"]["tools"]) >= 6

    r_call = client.post(
        "/quick_pp/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "inspect_well",
                "arguments": {"project_id": pid, "well_name": "Well-A"},
            },
        },
    )
    assert r_call.status_code == 200
    structured = r_call.json()["result"]["structuredContent"]
    assert structured["well_name"] == "Well-A"
    assert structured["row_count"] == 10
    assert len(structured["zonal_breakdown"]) == 2

    # 3. Agentic Assistant end-to-end evaluation (QAQC + Multi-Mineral + SHF + On-the-fly Conformal Bounds)
    r_chat = client.post(
        "/quick_pp/assistant/chat",
        json={
            "message": "Run a full evaluation (qaqc, multi-mineral, shf, and conformal prediction bounds) and explain.",
            "project_id": pid,
            "well_name": "Well-A",
            "alpha": 0.20,
            "provider": "native_mcp",
        },
    )
    assert r_chat.status_code == 200
    chat_body = r_chat.json()
    executed_names = [tc["name"] for tc in chat_body["tool_calls"]]
    assert "inspect_well" in executed_names
    assert "run_well_qaqc" in executed_names
    assert "run_multi_mineral" in executed_names
    assert "run_shf_evaluation" in executed_names
    assert "evaluate_with_conformal_bounds" in executed_names

    # Verify live computed curves include P10/P90 conformal bounds and QAQC / SHF curves
    curves = chat_body["computed_curves"]
    for expected_col in (
        "NPHI_HC",
        "RHOB_HC",
        "PHIT",
        "PHIT_P10",
        "PHIT_P90",
        "SWT",
        "SW_P10",
        "SW_P90",
        "PERM",
        "PERM_P10",
        "PERM_P90",
        "SHF",
    ):
        assert expected_col in curves
        assert len(curves[expected_col]) == 10

    # Verify P10 <= Prediction <= P90 monotonicity across all samples
    for p10, pred, p90 in zip(
        curves["PHIT_P10"], curves["PHIT"], curves["PHIT_P90"], strict=False
    ):
        assert p10 <= pred + 1e-6
        assert pred <= p90 + 1e-6

    assert "Conformal Prediction Bounds" in chat_body["reply"]


def test_badhole_flagging_and_litho_poro_badhole_treatments(client_and_project):
    """Verify /badhole_flagging endpoint and all 4 badhole_treatment modes in /lithology and /porosity."""
    client, pid = client_and_project

    # Inject CALI, DRHO, and a washout spike at depth index 2 (1002.0 m) on Well-A
    cali_vals = [8.5, 8.5, 13.0, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5]
    drho_vals = [0.01, 0.01, 0.25, 0.02, 0.01, 0.01, 0.02, 0.01, 0.01, 0.01]
    rhob_vals = [2.25, 2.28, 1.65, 2.34, 2.38, 2.41, 2.45, 2.48, 2.52, 2.55]
    r_put = client.put(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/data",
        json={
            "data": {
                "DEPTH": list(np.linspace(1000.0, 1009.0, 10)),
                "CALI": cali_vals,
                "DRHO": drho_vals,
                "RHOB": rhob_vals,
            }
        },
    )
    assert r_put.status_code == 200

    # 1. Run /badhole_flagging
    r_bh = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/badhole_flagging",
        json={
            "use_cali": True,
            "cali_threshold": 2.5,
            "auto_bitsize": False,
            "bitsize_default": 8.5,
            "use_drho": True,
            "drho_threshold": 0.15,
            "use_rhob_nphi": True,
            "rhob_min": 1.95,
            "rhob_max": 2.95,
            "nphi_max": 0.45,
            "exclude_coal": True,
            "use_rugosity": False,
            "save": True,
        },
    )
    assert r_bh.status_code == 200
    bh_body = r_bh.json()
    assert bh_body["badhole_summary"]["flagged_count"] == 1
    assert bh_body["data"]["BADHOLE"][2] == 1.0
    assert bh_body["data"]["BADHOLE"][0] == 0.0
    assert np.isclose(bh_body["data"]["DCALI"][2], 4.5)

    # 2. Treatment = 'ignore': index 2 nullifies lithology (None) and zeroes porosity (0.0, emulating coal)
    r_lith_ign = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={"model": "ssc", "badhole_treatment": "ignore", "save": False},
    )
    assert r_lith_ign.status_code == 200
    lith_ign = r_lith_ign.json()["data"]
    assert lith_ign["VCLAY"][2] is None
    assert lith_ign["VSAND"][2] is None
    assert lith_ign["VSHALE"][2] is None
    assert lith_ign["VCLAY"][1] is not None

    r_poro_ign = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "neu_den", "badhole_treatment": "ignore", "save": False},
    )
    assert r_poro_ign.status_code == 200
    poro_ign = r_poro_ign.json()
    assert poro_ign["data"]["PHIT"][2] == 0.0
    assert poro_ign["data"]["PHIE"][2] == 0.0
    assert poro_ign["data"]["PHID"][2] == 0.0
    # Index 2 had a core sample (CPORE=0.19), so excluding badhole leaves 4 core comparison points
    assert poro_ign["core_metrics"]["count"] == 4

    # 3. Treatment = 'interpolate': index 2 is linearly interpolated between index 1 and index 3
    r_lith_interp = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={"model": "ssc", "badhole_treatment": "interpolate", "save": False},
    )
    assert r_lith_interp.status_code == 200
    lith_interp = r_lith_interp.json()["data"]
    assert np.isclose(
        lith_interp["VCLAY"][2],
        0.5 * (lith_interp["VCLAY"][1] + lith_interp["VCLAY"][3]),
        atol=1e-4,
    )
    assert np.isclose(
        lith_interp["VSHALE"][2],
        lith_interp["VCLAY"][2] + lith_interp["VSILT"][2],
        atol=1e-6,
    )

    r_poro_interp = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "neu_den", "badhole_treatment": "interpolate", "save": False},
    )
    assert r_poro_interp.status_code == 200
    poro_interp = r_poro_interp.json()["data"]
    assert np.isclose(
        poro_interp["PHIT"][2],
        0.5 * (poro_interp["PHIT"][1] + poro_interp["PHIT"][3]),
        atol=1e-4,
    )

    # 4. Treatment = 'vsh_gr': index 2 uses GR-based VCLAY, VSILT=0, and reconstructed porosity
    r_lith_gr = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={
            "model": "ssc",
            "gr_clean": 30.0,
            "gr_clay": 110.0,
            "badhole_treatment": "vsh_gr",
            "save": True,
        },
    )
    assert r_lith_gr.status_code == 200
    lith_gr = r_lith_gr.json()["data"]
    assert lith_gr["VSILT"][2] == 0.0
    assert lith_gr["VCLAY"][2] is not None and 0.0 <= lith_gr["VCLAY"][2] <= 1.0
    assert np.isclose(lith_gr["VSHALE"][2], lith_gr["VCLAY"][2])

    r_lith_vsh_gr = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={
            "model": "vsh_gr",
            "gr_clean": 30.0,
            "gr_clay": 110.0,
            "save": False,
        },
    )
    assert r_lith_vsh_gr.status_code == 200
    lith_vsh_gr = r_lith_vsh_gr.json()["data"]
    assert np.allclose(lith_vsh_gr["VSHALE"], lith_vsh_gr["VCLAY"])

    r_poro_gr = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={
            "method": "neu_den",
            "gr_clean": 30.0,
            "gr_clay": 110.0,
            "badhole_treatment": "vsh_gr",
            "save": True,
        },
    )
    assert r_poro_gr.status_code == 200
    poro_gr = r_poro_gr.json()["data"]
    # Without vsh_gr reconstruction, RHOB=1.65 at index 2 would yield anomalously high porosity (>0.40)
    # With vsh_gr reconstruction via den_correction, PHIT[2] is realistic (~0.10 - 0.30)
    assert poro_gr["PHIT"][2] is not None
    assert 0.05 < poro_gr["PHIT"][2] < 0.35

    # 5. Switching from saved vsh_gr to 'ignore' (nullify) must persist through Perm & Saturation
    #    without reverting PHIT to stale DB/cache values, and must emulate coal:
    #    PHIT=0, PHIE=0, PERM=0.001, SWT=1.0, SWE=1.0, BVW=0, BVHC=0, FLUID_TYPE='NON_RESERVOIR'.
    r_lith_ign_live = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={"model": "ssc", "badhole_treatment": "ignore", "save": False},
    )
    assert r_lith_ign_live.status_code == 200
    lith_live = r_lith_ign_live.json()["data"]
    assert lith_live["VCLAY"][2] is None

    r_poro_ign_live = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "neu_den", "badhole_treatment": "ignore", "save": False},
    )
    assert r_poro_ign_live.status_code == 200
    poro_live = r_poro_ign_live.json()["data"]
    assert poro_live["PHIT"][2] == 0.0
    assert poro_live["PHIE"][2] == 0.0

    # Run Permeability right after live preview (sending live curves just like InspectorPerm)
    r_perm_ign = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/permeability",
        json={
            "method": "choo",
            "depths": poro_live["DEPTH"],
            "phit": poro_live["PHIT"],
            "vclay": lith_live["VCLAY"],
            "vsilt": lith_live["VSILT"],
            "vshale": lith_live["VSHALE"],
            "save": False,
        },
    )
    assert r_perm_ign.status_code == 200, r_perm_ign.text
    perm_ign = r_perm_ign.json()["data"]
    assert perm_ign["PHIT"][2] == 0.0
    assert np.isclose(perm_ign["PERM"][2], 0.001)
    assert perm_ign["PERM"][1] is not None and perm_ign["PERM"][1] > 0.001

    # Run Saturation right after live preview (sending live curves just like InspectorSaturation)
    r_sat_ign = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation",
        json={
            "method": "waxman_smits",
            "water_salinity": 35000.0,
            "depths": poro_live["DEPTH"],
            "phit": poro_live["PHIT"],
            "phie": poro_live["PHIE"],
            "vclay": lith_live["VCLAY"],
            "vshale": lith_live["VSHALE"],
            "save": False,
        },
    )
    assert r_sat_ign.status_code == 200, r_sat_ign.text
    sat_ign = r_sat_ign.json()["data"]
    assert sat_ign["PHIT"][2] == 0.0
    assert sat_ign["PHIE"][2] == 0.0
    for sw_col in (
        "SWT",
        "SWT_ARCHIE",
        "SWT_WAXMAN",
        "SWT_SIMANDOUX",
        "SWT_INDONESIAN",
        "SWT_DUAL_WATER",
        "SWE",
    ):
        assert sat_ign[sw_col][2] == 1.0, (
            f"{sw_col}[2] should be 1.0 in nullified badhole"
        )
    assert sat_ign["BVW"][2] == 0.0
    assert sat_ign["BVHC"][2] == 0.0
    assert sat_ign["HC_FLAG"][2] == 0
    assert sat_ign["FLUID_TYPE"][2] == "NON_RESERVOIR"

    # 6. Persist 'ignore' to DB, invalidate cache completely, and verify DB reload + Perm/Sat preserve it
    r_lith_save = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={"model": "ssc", "badhole_treatment": "ignore", "save": True},
    )
    assert r_lith_save.status_code == 200
    r_poro_save = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "neu_den", "badhole_treatment": "ignore", "save": True},
    )
    assert r_poro_save.status_code == 200

    ws_service.invalidate_well_cache(project_id=pid, well_name="Well-A")
    reloaded = ws_service._get_filtered_well_df(pid, "Well-A", None, None, None)
    assert pd.isna(reloaded.loc[2, "VCLAY"])
    assert pd.isna(reloaded.loc[2, "VSAND"])
    assert reloaded.loc[2, "PHIT"] == 0.0
    assert reloaded.loc[2, "PHIE"] == 0.0

    # Perm & Saturation without client fallback arrays read directly from persisted DB
    r_perm_db = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/permeability",
        json={"method": "choo", "save": True},
    )
    assert r_perm_db.status_code == 200, r_perm_db.text
    assert r_perm_db.json()["data"]["PHIT"][2] == 0.0
    assert np.isclose(r_perm_db.json()["data"]["PERM"][2], 0.001)

    r_sat_db = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation",
        json={"method": "waxman_smits", "water_salinity": 35000.0, "save": True},
    )
    assert r_sat_db.status_code == 200, r_sat_db.text
    assert r_sat_db.json()["data"]["PHIT"][2] == 0.0
    assert r_sat_db.json()["data"]["SWT"][2] == 1.0
    assert r_sat_db.json()["data"]["SWE"][2] == 1.0


def test_workspace_stick_plot(client_and_project):
    client, pid = client_and_project
    res = client.post(
        f"/quick_pp/workspace/projects/{pid}/stick_plot",
        json={"max_points_per_well": 500},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["project_id"] == pid
    assert "wells" in payload
    assert len(payload["wells"]) == 1
    w = payload["wells"][0]
    assert w["well_name"] == "Well-A"
    assert "tvd" in w and len(w["tvd"]) == 10
    assert "bvo" in w and len(w["bvo"]) == 10
    assert "top_reservoir_tvd" in w
    assert "cum_hcpv" in w
    assert len(w["tops"]) == 2


def test_stick_plot_batches_ancillary_depths_using_full_well(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    get_ancillary = Project.get_well_ancillary_data
    get_merged = ws_service._get_merged_dataframe_sync
    resolve_tvd = ws_service._resolve_well_tvd_array
    resolved_depths = []

    def nonlinear_tvd(project_id, well_name):
        df = get_merged(project_id, well_name)
        if not df.empty:
            tvd = 1000 + (df["DEPTH"] - 1000) ** 2 * 0.1
            df["TVD"] = tvd
            df["TVDSS"] = tvd
        return df

    def ancillary_with_contacts_and_perfs(project, well_name):
        anc = get_ancillary(project, well_name)
        anc["fluid_contacts"] = [{"name": "OWC", "depth": 1003.5}]
        anc["perforations"] = [
            {"name": "P1", "top": 1008.0, "bottom": 1007.0},
            {"name": "P2", "top": 999.0},
        ]
        return anc

    def track_resolutions(md_values, well_df, surveys_df, df_elev=0.0):
        resolved_depths.append(md_values.copy())
        return resolve_tvd(md_values, well_df, surveys_df, df_elev)

    monkeypatch.setattr(
        Project, "get_well_ancillary_data", ancillary_with_contacts_and_perfs
    )
    monkeypatch.setattr(ws_service, "_get_merged_dataframe_sync", nonlinear_tvd)
    monkeypatch.setattr(ws_service, "_resolve_well_tvd_array", track_resolutions)

    res = client.post(
        f"/quick_pp/workspace/projects/{pid}/stick_plot",
        json={"min_depth": 1003, "max_depth": 1006},
    )
    assert res.status_code == 200, res.text
    well = res.json()["wells"][0]
    assert well["contacts"] == [
        {"name": "OWC", "type": "OWC", "depth": 1003.5, "tvd": 1001.25}
    ]
    assert well["tops"] == [
        {"name": "Zone-1", "depth": 1000.0, "tvd": 1000.0},
        {"name": "Zone-2", "depth": 1005.0, "tvd": 1002.5},
    ]
    assert well["perforations"] == [
        {
            "name": "P2",
            "top": 999.0,
            "bottom": 999.0,
            "top_tvd": 999.5,
            "bottom_tvd": 999.5,
            "description": "",
        },
        {
            "name": "P1",
            "top": 1007.0,
            "bottom": 1008.0,
            "top_tvd": 1004.9,
            "bottom_tvd": 1006.4,
            "description": "",
        },
    ]
    assert well["fluid_flag"] == [-1, 0, 0, 0]
    assert len(resolved_depths) == 2
    np.testing.assert_array_equal(
        resolved_depths[1], [1003.5, 1000, 1005, 1007, 1008, 999, 999]
    )


@pytest.mark.parametrize(
    ("well_df", "surveys"),
    [
        (pd.DataFrame({"DEPTH": [100, 200, 300], "TVDSS": [-90, -180, -260]}), None),
        (
            pd.DataFrame({"DEPTH": [100, 200, 300]}),
            pd.DataFrame({"md": [100, 200, 300], "tvd": [90, 180, 260]}),
        ),
        (
            pd.DataFrame({"DEPTH": [100, 200, 300]}),
            pd.DataFrame(
                {"md": [0, 200, 300], "inc": [5, 15, 30], "azim": [0, 10, 20]}
            ),
        ),
    ],
)
def test_batched_tvd_resolution_matches_individual_depths(well_df, surveys):
    depths = np.array([50.0, 150.0, 300.0, 350.0])
    expected = np.concatenate(
        [
            ws_service._resolve_well_tvd_array(np.array([depth]), well_df, surveys)
            for depth in depths
        ]
    )
    actual = ws_service._resolve_well_tvd_array(depths, well_df, surveys)
    np.testing.assert_allclose(actual, expected)


def test_hc_correction_angle_and_den_correction_protects_hc_rows(client_and_project):
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"

    r_hc = client.post(
        f"{base}/hc_correction",
        json={
            "rho_water": 1.0,
            "rho_hc": 0.3,
            "hi_hc": 0.66,
            "gr_clean": 30.0,
            "gr_clay": 110.0,
            "save": True,
        },
    )
    assert r_hc.status_code == 200
    hc_body = r_hc.json()
    # Angle measured from the NPHI axis: atan2(0.7, 0.34) ~= 64.09 deg
    assert hc_body["corr_angle"] == pytest.approx(64.09, abs=0.01)
    hc_flag = np.asarray(hc_body["data"]["HC_FLAG"], dtype=float)
    assert hc_flag.sum() >= 1
    nphi_hc = np.asarray(hc_body["data"]["NPHI_HC"], dtype=float)
    rhob_hc = np.asarray(hc_body["data"]["RHOB_HC"], dtype=float)

    r_bad_mode = client.post(f"{base}/hc_correction", json={"flag_mode": "bogus"})
    assert r_bad_mode.status_code == 400

    r_den = client.post(
        f"{base}/den_correction",
        json={"scope": "full", "gr_clean": 30.0, "gr_clay": 110.0, "save": False},
    )
    assert r_den.status_code == 200
    den_body = r_den.json()
    den_data = den_body["data"]
    assert "RHOB_DEN_CORR" in den_data
    assert "RHOB_CORR" not in den_data
    np.testing.assert_allclose(
        np.asarray(den_data["RHOB_DEN_CORR"], dtype=float),
        np.asarray(den_data["RHOB_HC"], dtype=float),
    )
    hc_rows = hc_flag >= 0.5
    np.testing.assert_allclose(
        np.asarray(den_data["HC_FLAG"], dtype=float)[hc_rows], 1.0
    )
    np.testing.assert_allclose(
        np.asarray(den_data["DEN_CORR_FLAG"], dtype=float)[hc_rows], 0.0
    )
    np.testing.assert_allclose(
        np.asarray(den_data["NPHI_HC"], dtype=float)[hc_rows], nphi_hc[hc_rows]
    )
    np.testing.assert_allclose(
        np.asarray(den_data["RHOB_HC"], dtype=float)[hc_rows], rhob_hc[hc_rows]
    )
    assert den_body["den_summary"]["hc_protected_count"] == int(hc_rows.sum())


def test_workspace_multi_mineral_phi_max_and_pef_linearization(client_and_project):
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"

    payload = {
        "model": "multi_mineral",
        "minerals": ["QUARTZ", "CALCITE", "SHALE"],
        "phi_max": 0.35,
        "linearize_pef": True,
        "save": False,
    }
    r = client.post(f"{base}/lithology", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == "multi_mineral"
    assert "data" in body
    data = body["data"]
    assert "PHIT_CONSTRUCTED" in data
    assert "VSAND" in data
    assert "VCALC" in data
    assert "VCLAY" in data

    # Verify phi_max ceiling was honoured
    phit_c = [v for v in data["PHIT_CONSTRUCTED"] if v is not None and not np.isnan(v)]
    assert len(phit_c) > 0
    assert all(v <= 0.35001 for v in phit_c)

    # Stage 2 fluid partition is QC-only and must not shadow the Saturation step's curves
    for qc_col in ("VOIL_MM", "VGAS_MM", "VWATER_MM", "SWT_MM", "BVW_MM"):
        assert qc_col in data
    for sat_col in ("VOIL", "VGAS", "VWATER", "SWT", "BVW"):
        assert sat_col not in data

    # Verify quality metrics & summary
    assert "multi_mineral_summary" in body
    mm_sum = body["multi_mineral_summary"]
    assert mm_sum is not None
    assert "chi2_mean" in mm_sum
    assert "avg_error_mean" in mm_sum
    assert "success_rate" in mm_sum
    assert mm_sum.get("rt_curve") == "RT"
    assert mm_sum.get("sw_mean") is not None
    assert "CHI2_ERROR" in body["stats"]
    assert "AVG_ERROR" in body["stats"]
    assert "MISFIT_RMS" in body["stats"]
    assert "SWT_MM" in body["stats"]
    assert "SWT" not in body["stats"]
    assert isinstance(mm_sum.get("per_log_misfit"), list)
    assert mm_sum["per_log_misfit"], "per-log misfit breakdown should not be empty"


def test_workspace_source_rock_endpoint(client_and_project):
    client, proj_id = client_and_project
    well_name = "Well-A"
    base = f"/quick_pp/workspace/projects/{proj_id}/wells/{well_name}"

    payload = {
        "porosity_type": "sonic",
        "r_baseline": 2.0,
        "poro_baseline": 80.0,
        "maturity_mode": "lom",
        "lom": 10.5,
        "toc_baseline": 0.8,
        "clamp_negative": True,
        "save": False,
    }
    r = client.post(f"{base}/source_rock", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["well_name"] == well_name
    assert body["porosity_type"] == "sonic"
    assert "DELTA_LOG_R" in body["data"]
    assert "TOC" in body["data"]
    assert "stats" in body
    assert "TOC" in body["stats"]


def test_workspace_save_computed_curves_with_fluid_type(client_and_project):
    """Verify /save_computed endpoint accepts FLUID_TYPE strings without 422 validation errors."""
    client, proj_id = client_and_project
    well_name = "Well-A"
    endpoint = f"/quick_pp/workspace/projects/{proj_id}/wells/{well_name}/save_computed"

    depths = [1000.0, 1001.0, 1002.0]
    payload = {
        "module": "saturation",
        "depths": depths,
        "curves": {
            "SWT": [0.25, 0.35, 1.0],
            "BVW": [0.05, 0.07, 0.20],
            "FLUID_TYPE": ["GAS", "OIL", "NON_RESERVOIR"],
        },
    }
    r = client.post(endpoint, json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["saved"] is True
    assert "FLUID_TYPE" in body["saved_curves"]
    assert "SWT" in body["saved_curves"]


def test_environmental_corrections_endpoint_returns_qc_and_weights_inputs(
    client_and_project,
):
    """Env corrections return QC/sigma/assumptions; downstream porosity uses weighted inputs."""
    client, pid = client_and_project
    cali_vals = [8.5, 8.5, 14.0, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5]
    drho_vals = [0.01, 0.01, 0.30, 0.02, 0.01, 0.01, 0.02, 0.01, 0.01, 0.01]
    r_put = client.put(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/data",
        json={
            "data": {
                "DEPTH": list(np.linspace(1000.0, 1009.0, 10)),
                "BS": [8.5] * 10,
                "CALI": cali_vals,
                "DRHO": drho_vals,
            }
        },
    )
    assert r_put.status_code == 200

    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    r0 = client.post(f"{base}/porosity", json={"method": "density", "save": False})
    assert r0.status_code == 200, r0.text

    r = client.post(
        f"{base}/environmental_corrections",
        json={
            "tool_type": "LWD",
            "mud_type": "OBM",
            "depth_unit": "m",
            "water_depth": 300.0,
            "save": True,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    data = body["data"]
    for col in (
        "RHOB_ENV_CORR",
        "RHOB_QC_CONF",
        "RHOB_SIGMA",
        "RHOB_QC_STATUS",
        "ENV_QC_REASON",
        "HOLE_SEVERITY",
        "ENV_TEMP_C",
        "RT_ENV_CORR",
    ):
        assert col in data, col
    assert data["RHOB_QC_CONF"][2] < data["RHOB_QC_CONF"][0]
    assert body["environment"]["offshore"] is True
    assert body["environment"]["mud_type"] == "OBM"
    assert body["qc_summary"]["RHOB"]["samples"] == 10
    assert isinstance(body["assumptions"], list) and body["assumptions"]

    # Downstream: weighted density at the washout differs from the raw-input result
    r1 = client.post(f"{base}/porosity", json={"method": "density", "save": False})
    r2 = client.post(
        f"{base}/porosity",
        json={
            "method": "density",
            "save": False,
            "confidence_weighting": False,
            "use_env_corrected": False,
        },
    )
    assert r1.status_code == 200 and r2.status_code == 200, (r1.text, r2.text)
    phit_w = r1.json()["data"].get("PHIT")
    phit_raw = r2.json()["data"].get("PHIT")
    assert phit_w is not None and phit_raw is not None
    assert phit_raw == r0.json()["data"].get("PHIT")
    assert phit_w[2] != phit_raw[2]
    assert np.isclose(phit_w[0], phit_raw[0], atol=1e-6)


def test_workspace_perm_transform_global_and_semilog(client_and_project):
    """Verify perm_transform/compute supports global vs per_rt scopes and power_law vs semilog_exp."""
    client, pid = client_and_project

    # First compute porosity and rock typing so multiple ROCK_FLAG bins exist
    r_poro = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "density", "save": True},
    )
    assert r_poro.status_code == 200

    r_rt = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={"method": "fzi", "cutoffs": [1.5, 3.0], "save": True},
    )
    assert r_rt.status_code == 200

    # 1. Global fit with Semi-Log Exponential: K = a * 10^(b * Phi)
    r_glob_semi = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "fit_scope": "global",
            "equation_type": "semilog_exp",
            "save": False,
        },
    )
    assert r_glob_semi.status_code == 200, r_glob_semi.text
    b_semi = r_glob_semi.json()
    assert b_semi["fit_scope"] == "global"
    assert b_semi["equation_type"] == "semilog_exp"
    assert "global_fit" in b_semi
    gf_semi = b_semi["global_fit"]
    assert gf_semi["count"] >= 4
    assert gf_semi["a"] > 0
    assert gf_semi["b"] > 0
    assert gf_semi["r2"] is not None and gf_semi["r2"] > 0.85
    assert gf_semi["rmse"] is not None and gf_semi["rmse"] >= 0.0
    # In global scope, all RT entries in fits mirror the shared global fit
    for fit_entry in b_semi["fits"].values():
        assert fit_entry["a"] == gf_semi["a"]
        assert fit_entry["b"] == gf_semi["b"]
    # Predicted PERM_TRANS matches a * 10^(b * log_phit)
    log_phit_arr = b_semi["data"]["log_phit"]
    perm_pred_arr = b_semi["data"]["perm_pred"]
    rf_arr = b_semi["data"]["rock_flags"]
    checked = 0
    for p_v, pt_v, rf_v in zip(log_phit_arr, perm_pred_arr, rf_arr, strict=False):
        if rf_v != 0 and p_v is not None and p_v > 0 and pt_v is not None:
            expected = gf_semi["a"] * (10.0 ** (gf_semi["b"] * p_v))
            assert np.isclose(pt_v, expected, rtol=1e-4)
            checked += 1
    assert checked >= 5

    # 2. Global fit with Power-Law and custom manual global override
    r_glob_pow_custom = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "fit_scope": "global",
            "equation_type": "power_law",
            "fits": {"global": {"a": 12000.0, "b": 3.2}},
            "save": False,
        },
    )
    assert r_glob_pow_custom.status_code == 200, r_glob_pow_custom.text
    b_pow = r_glob_pow_custom.json()
    assert b_pow["fit_scope"] == "global"
    assert b_pow["equation_type"] == "power_law"
    assert b_pow["global_fit"]["a"] == 12000.0
    assert b_pow["global_fit"]["b"] == 3.2
    for p_v, pt_v, rf_v in zip(
        b_pow["data"]["log_phit"],
        b_pow["data"]["perm_pred"],
        b_pow["data"]["rock_flags"],
        strict=False,
    ):
        if rf_v != 0 and p_v is not None and p_v > 0 and pt_v is not None:
            assert np.isclose(pt_v, 12000.0 * (p_v**3.2), rtol=1e-4)

    # 3. Per-RT fit with Semi-Log Exponential also returns global_fit for Copy-from-Global support
    r_rt_semi = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "fit_scope": "per_rt",
            "equation_type": "semilog_exp",
            "save": True,
        },
    )
    assert r_rt_semi.status_code == 200, r_rt_semi.text
    b_rt_semi = r_rt_semi.json()
    assert b_rt_semi["fit_scope"] == "per_rt"
    assert b_rt_semi["equation_type"] == "semilog_exp"
    assert b_rt_semi["global_fit"]["count"] >= 4
    assert b_rt_semi["saved_wells"] == 1


def test_perm_transform_returns_core_curves_for_parity(client_and_project):
    """Verify the perm-transform payload exposes raw CPORE/CPERM for the Core Parity plot
    even when the transform is fitted on calculated logs."""
    client, pid = client_and_project

    r_poro = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "density", "save": True},
    )
    assert r_poro.status_code == 200

    r_perm = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/permeability",
        json={"method": "choo", "save": True},
    )
    assert r_perm.status_code == 200, r_perm.text

    r_rt = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={"method": "fzi", "cutoffs": [1.5, 3.0], "save": True},
    )
    assert r_rt.status_code == 200

    # Fit on calculated logs; the raw core curves must still be returned for parity.
    r_pt = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "data_source": "log",
            "fit_scope": "per_rt",
            "equation_type": "power_law",
        },
    )
    assert r_pt.status_code == 200, r_pt.text
    data = r_pt.json()["data"]
    assert "perm_core" in data and "phit_core" in data
    assert len(data["perm_core"]) == len(data["well_names"])
    assert len(data["perm_core"]) == len(data["perm"])

    # Core curve is populated at the cored rows, null elsewhere, and independent of the
    # log-series perm used for fitting.
    core_vals = [v for v in data["perm_core"] if v is not None]
    assert len(core_vals) == 5
    assert max(core_vals) == pytest.approx(150.0)
    assert min(core_vals) == pytest.approx(5.0)
    core_phit = [v for v in data["phit_core"] if v is not None]
    assert len(core_phit) == 5
    assert all(0 < v < 1 for v in core_phit)

    # A paired (CPERM, PERM_TRANS) sample exists so the parity plot has data to draw.
    paired = [
        (kc, kp)
        for kc, kp in zip(data["perm_core"], data["perm_pred"], strict=False)
        if kc is not None and kp is not None
    ]
    assert len(paired) >= 2


def test_rock_typing_vshale_edge_cases_and_perm_trans_exclusion(client_and_project):
    """Verify Vshale DRT excludes PERM_TRANS, handles 0/1 spikes & coal, and returns litho_endpoints."""
    client, pid = client_and_project

    # Save lithology (SSC) + porosity + PERM (with NaN on shaly/coal rows) + PERM_TRANS leak candidate
    r_lith = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={
            "model": "ssc",
            "dry_sand_point": [-0.03, 2.65],
            "dry_silt_point": [0.25, 2.66],
            "dry_clay_point": [0.45, 2.55],
            "fluid_point": [1.0, 1.0],
            "save": True,
        },
    )
    assert r_lith.status_code == 200, r_lith.text

    depths = np.linspace(1000.0, 1009.0, 10)
    # Construct boundary spikes at VSHALE=0.0 and VSHALE=1.0, plus a coal row (VSHALE=0.0, COAL_FLAG=1),
    # and a row where PERM is NaN while PERM_TRANS is 999.0 (must NOT leak into rock typing!).
    custom_df = pd.DataFrame(
        {
            "DEPTH": depths,
            "PHIT": [0.24, 0.23, 0.21, 0.19, 0.17, 0.15, 0.13, 0.11, 0.25, 0.18],
            "PERM": [350.0, 280.0, 90.0, 45.0, 12.0, 3.0, 0.4, 0.05, 100.0, np.nan],
            "PERM_TRANS": [
                350.0,
                280.0,
                90.0,
                45.0,
                12.0,
                3.0,
                0.4,
                0.05,
                100.0,
                999.0,
            ],
            "VSHALE": [0.0, 0.0, 0.12, 0.22, 0.38, 0.55, 0.78, 1.0, 0.0, 0.65],
            "COAL_FLAG": [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            "NPHI_HC": [0.19, 0.20, 0.22, 0.24, 0.26, 0.29, 0.33, 0.42, 0.35, 0.31],
            "RHOB_HC": [2.25, 2.27, 2.31, 2.35, 2.40, 2.45, 2.50, 2.54, 1.45, 2.48],
        }
    )
    ws_service._save_curves_to_well(pid, "Well-A", custom_df)
    db_service.invalidate_well_cache()

    r_rt = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "vshale",
            "cutoff_method": "gmm",
            "auto_find_cutoffs": True,
            "auto_k": False,
            "no_of_cutoffs": 2,
            "data_source": "log",
            "vsh_curve": "VSHALE",
            "include_non_reservoir": True,
            "non_res_vsh_cutoff": 0.70,
            "lucia_vuggy_override": True,  # Must be ignored for vshale method
            "propagate_vsh_cutoff_to_logs": True,
            "save": True,
        },
    )
    assert r_rt.status_code == 200, r_rt.text
    body = r_rt.json()
    assert body["method"] == "vshale"
    cutoffs = body["cutoffs"]
    assert len(cutoffs) == 2
    assert all(0.02 <= c <= 0.69 for c in cutoffs), cutoffs

    data = body["data"]
    # Depth 1009.0 had PERM=NaN and PERM_TRANS=999.0 -> must be excluded (only 9 valid PERM rows)
    assert len(data["depths"]) == 9
    assert 1009.0 not in data["depths"]
    assert 999.0 not in data["perm"]

    # Check litho_endpoints and HC-corrected NPHI/RHOB preference
    assert data["litho_endpoints"] is not None
    assert data["litho_endpoints"]["model"] == "ssc"
    assert data["litho_endpoints"]["dry_sand_point"] == [-0.03, 2.65]
    assert np.isclose(data["nphi"][0], 0.19)
    assert np.isclose(data["rhob"][0], 2.25)

    depth_to_rf = dict(zip(data["depths"], data["rock_flags"], strict=False))
    # Boundary VSHALE = 0.0 (non-coal) -> strictly DRT 1
    assert depth_to_rf[1000.0] == 1
    assert depth_to_rf[1001.0] == 1
    # Boundary VSHALE = 1.0 (>= 0.70 non-reservoir cutoff) -> DRT 0 (never DRT 1)
    assert depth_to_rf[1007.0] == 0
    # Coal row (depth 1008.0, VSHALE = 0.0, COAL_FLAG = 1) -> DRT 0 (never DRT 1)
    assert depth_to_rf[1008.0] == 0

    # Direct full-log propagation also guards coal and classifies depth 1009.0 (VSHALE=0.65)
    db_service.invalidate_well_cache()
    saved_df = db_service._get_merged_dataframe_sync(pid, "Well-A").set_index("DEPTH")
    assert int(saved_df.loc[1000.0, "ROCK_FLAG"]) == 1
    assert int(saved_df.loc[1007.0, "ROCK_FLAG"]) == 0
    assert int(saved_df.loc[1008.0, "ROCK_FLAG"]) == 0
    assert int(saved_df.loc[1009.0, "ROCK_FLAG"]) in (2, 3)


def test_workspace_rock_typing_and_perm_transform_phie_default_and_phit_toggle(
    client_and_project,
):
    """Verify multi-well rock typing & perm transform default to log PHIE and toggle to PHIT."""
    client, pid = client_and_project

    # Save distinct PHIE and PHIT + PERM curves on Well-A
    r_lith = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={"model": "ssc", "save": True},
    )
    assert r_lith.status_code == 200
    r_poro = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "neu_den", "save": True},
    )
    assert r_poro.status_code == 200
    r_perm = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/permeability",
        json={"method": "choo", "save": True},
    )
    assert r_perm.status_code == 200

    # Rock typing in log mode defaults to PHIT (project SSOT)
    r_rt_phit = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "data_source": "log",
            "method": "fzi",
            "cutoffs": [1.0, 2.5],
            "save": False,
        },
    )
    assert r_rt_phit.status_code == 200, r_rt_phit.text
    b_rt_phit = r_rt_phit.json()
    assert b_rt_phit["log_poro_curve"] == "PHIT"
    assert b_rt_phit["poro_label"] == "PHIT"

    # Rock typing in log mode toggled to PHIE
    r_rt_phie = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "data_source": "log",
            "log_poro_curve": "PHIE",
            "method": "fzi",
            "cutoffs": [1.0, 2.5],
            "save": False,
        },
    )
    assert r_rt_phie.status_code == 200, r_rt_phie.text
    b_rt_phie = r_rt_phie.json()
    assert b_rt_phie["log_poro_curve"] == "PHIE"
    assert b_rt_phie["poro_label"] == "PHIE"

    # Perm transform in log mode defaults to PHIT (project SSOT) and toggles to PHIE
    r_pt_phit = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={"data_source": "log", "fit_scope": "global", "save": False},
    )
    assert r_pt_phit.status_code == 200, r_pt_phit.text
    b_pt_phit = r_pt_phit.json()
    assert b_pt_phit["log_poro_curve"] == "PHIT"
    assert b_pt_phit["poro_label"] == "PHIT"

    r_pt_phie = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "data_source": "log",
            "log_poro_curve": "PHIE",
            "fit_scope": "global",
            "save": False,
        },
    )
    assert r_pt_phie.status_code == 200, r_pt_phie.text
    b_pt_phie = r_pt_phie.json()
    assert b_pt_phie["log_poro_curve"] == "PHIE"
    assert b_pt_phie["poro_label"] == "PHIE"
    assert b_pt_phie["data"]["log_phit"] != b_pt_phit["data"]["log_phit"]


def test_multivariate_perm_transform_core_vs_log_and_constraints(client_and_project):
    """Verify multivariate log-linear perm transform for both equation forms, VSHALE/SWIRR/DT,
    physical bounds (on by default), CPERM vs log at core depths, and manual coeff overrides."""
    from quick_pp.core_analysis import (
        eval_multivariate_poroperm,
        fit_multivariate_poroperm,
    )

    # 1. Core library math: exact recovery for both power_law and semilog_exp forms
    rng = np.random.default_rng(42)
    n = 40
    phi = rng.uniform(0.08, 0.30, n)
    vsh = rng.uniform(0.0, 0.45, n)
    swirr = rng.uniform(0.08, 0.55, n)
    dt = rng.uniform(55.0, 95.0, n)

    k_power = 2500.0 * (phi**3.2) * (10.0 ** (-2.4 * vsh + 0.01 * dt)) * (swirr**-1.5)
    fit_p = fit_multivariate_poroperm(
        phi,
        k_power,
        equation_type="power_law",
        extra_values={"VSHALE": vsh, "SWIRR": swirr, "DT": dt},
        constrain_physical=True,
    )
    assert fit_p["r2"] > 0.999
    assert fit_p["b"] == pytest.approx(3.2, abs=0.05)
    assert fit_p["extra_coeffs"]["VSHALE"] == pytest.approx(-2.4, abs=0.05)
    assert fit_p["extra_coeffs"]["SWIRR"] == pytest.approx(-1.5, abs=0.05)
    assert fit_p["extra_coeffs"]["DT"] == pytest.approx(0.01, abs=0.002)
    assert fit_p["physical_warning"] is False

    k_semi = 0.08 * (10.0 ** (14.5 * phi - 3.1 * vsh))
    fit_s = fit_multivariate_poroperm(
        phi,
        k_semi,
        equation_type="semilog_exp",
        extra_values={"VSHALE": vsh},
        constrain_physical=True,
    )
    assert fit_s["r2"] > 0.999
    assert fit_s["b"] == pytest.approx(14.5, abs=0.1)
    assert fit_s["extra_coeffs"]["VSHALE"] == pytest.approx(-3.1, abs=0.05)
    assert fit_s["c"] == pytest.approx(-3.1, abs=0.05)

    # Physical constraint prevents inverted positive VSHALE slope by default
    k_inverted = 10.0 * (10.0 ** (10.0 * phi + 2.0 * vsh))
    fit_constrained = fit_multivariate_poroperm(
        phi,
        k_inverted,
        equation_type="semilog_exp",
        extra_values={"VSHALE": vsh},
        constrain_physical=True,
    )
    assert fit_constrained["extra_coeffs"]["VSHALE"] <= 0.0
    assert fit_constrained["physical_warning"] is False

    fit_unconstrained = fit_multivariate_poroperm(
        phi,
        k_inverted,
        equation_type="semilog_exp",
        extra_values={"VSHALE": vsh},
        constrain_physical=False,
    )
    assert fit_unconstrained["extra_coeffs"]["VSHALE"] > 0.5
    assert fit_unconstrained["physical_warning"] is True

    # Scalar & array eval consistency
    k_eval = eval_multivariate_poroperm(
        0.2,
        fit_s["a"],
        fit_s["b"],
        equation_type="semilog_exp",
        extra_values={"VSHALE": 0.1},
        extra_coeffs=fit_s["extra_coeffs"],
    )
    assert k_eval == pytest.approx(0.08 * (10.0 ** (14.5 * 0.2 - 3.1 * 0.1)), rel=0.03)

    # 2. Backend API test: CPERM vs log (PHIE + VSHALE + SWIRR + DT) at core depths + Calculated Logs mode
    client, pid = client_and_project
    depths = np.linspace(1000.0, 1009.0, 10)
    phie_vals = np.array([0.24, 0.22, 0.20, 0.18, 0.17, 0.16, 0.14, 0.13, 0.11, 0.10])
    phit_vals = phie_vals + 0.03
    vsh_vals = np.array([0.05, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40])
    swirr_vals = np.array([0.12, 0.15, 0.18, 0.22, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50])
    dt_vals = np.linspace(60.0, 78.0, 10)
    # Synthetic ground-truth log-linear permeability in semilog form
    perm_true = 1.2 * (10.0 ** (12.0 * phie_vals - 2.5 * vsh_vals)) * (swirr_vals**-1.2)
    cperm_vals = np.array([perm_true[i] if i % 2 == 0 else np.nan for i in range(10)])

    with ws_service.get_db() as session:
        proj = Project.load(session, project_id=pid)
        w_obj = proj.get_well("Well-A")
        w_obj.update_data(
            pd.DataFrame(
                {
                    "DEPTH": depths,
                    "PHIE": phie_vals,
                    "PHIT": phit_vals,
                    "VSHALE": vsh_vals,
                    "SWIRR": swirr_vals,
                    "DT": dt_vals,
                    "PERM": perm_true,
                    "CPERM": cperm_vals,
                    "ROCK_FLAG": [1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
                }
            )
        )
        w_obj.save()
        proj.save()
    db_service.invalidate_well_cache()

    # Core mode + multivariate fits CPERM against log PHIE + VSHALE at core depths
    r_core_mv = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "data_source": "core",
            "log_poro_curve": "PHIE",
            "fit_scope": "global",
            "equation_type": "semilog_exp",
            "extra_predictors": ["VSHALE"],
            "constrain_physical": True,
            "save": False,
        },
    )
    assert r_core_mv.status_code == 200, r_core_mv.text
    b_core = r_core_mv.json()
    assert b_core["poro_label"] == "PHIE"
    assert b_core["perm_label"] == "CPERM"
    assert b_core["extra_predictors"] == ["VSHALE"]
    assert b_core["constrain_physical"] is True
    gf_core = b_core["global_fit"]
    assert gf_core["count"] == 5
    assert gf_core["b"] >= 0.0
    assert gf_core["extra_coeffs"]["VSHALE"] <= 0.0
    assert gf_core["r2"] > 0.98
    # Continuous predictions generated across all 10 depths
    assert sum(v is not None for v in b_core["data"]["perm_pred"]) == 10
    assert len(b_core["data"]["log_vsh"]) == 10

    # Calculated logs mode + power_law + VSHALE + SWIRR + DT
    r_log_mv = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "data_source": "log",
            "log_poro_curve": "PHIE",
            "fit_scope": "global",
            "equation_type": "power_law",
            "extra_predictors": ["VSHALE", "SWIRR", "DT"],
            "constrain_physical": True,
            "save": False,
        },
    )
    assert r_log_mv.status_code == 200, r_log_mv.text
    b_log = r_log_mv.json()
    assert b_log["extra_predictors"] == ["VSHALE", "SWIRR", "DT"]
    gf_log = b_log["global_fit"]
    assert gf_log["count"] == 10
    assert gf_log["b"] >= 0.0
    assert gf_log["extra_coeffs"]["VSHALE"] <= 0.0
    assert gf_log["extra_coeffs"]["SWIRR"] <= 0.0
    assert "DT" in gf_log["extra_coeffs"]
    assert gf_log["r2"] > 0.99

    # Manual custom fits with extra_coeffs round-trip cleanly
    r_manual = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "data_source": "log",
            "log_poro_curve": "PHIE",
            "fit_scope": "global",
            "equation_type": "semilog_exp",
            "extra_predictors": ["VSHALE", "SWIRR"],
            "fits": {
                "global": {
                    "a": 1.2,
                    "b": 12.0,
                    "extra_coeffs": {"VSHALE": -2.5, "SWIRR": -1.2},
                }
            },
            "save": False,
        },
    )
    assert r_manual.status_code == 200, r_manual.text
    b_man = r_manual.json()
    assert b_man["global_fit"]["r2"] == pytest.approx(1.0, abs=1e-3)
    assert b_man["data"]["perm_pred"][0] == pytest.approx(perm_true[0], rel=1e-3)


def test_env_and_hc_qc_assertions():
    """Automated env & HC QC assertions detect bounds, barite PEF, vendor double-corr, and water-zone null."""
    import quick_pp.app.backend.services.workspace as ws_service

    df_raw = pd.DataFrame(
        {
            "DEPTH": [1000.0, 1001.0, 1002.0],
            "CALI": [8.5, 10.5, 10.5],
            "GR": [50.0, 60.0, 70.0],
            "NPHI": [0.22, 0.25, 0.26],
            "RHOB": [2.35, 2.30, 2.28],
        }
    )
    corr_df = pd.DataFrame(
        {
            "BS": [8.5, 8.5, 8.5],
            "GR_ENV_CORR": [50.0, 65.0, 75.0],
            "GR_CORR_DELTA": [0.0, 5.0, 5.0],
            "NPHI_ENV_CORR": [0.22, 0.22, 0.23],
            "NPHI_CORR_DELTA": [0.0, -0.03, -0.03],
            "RHOB_ENV_CORR": [2.35, 2.32, 2.30],
            "PEF_ENV_CORR": [np.nan, np.nan, 2.1],
            "ENV_QC_REASON": [2048, 2048, 0],
        }
    )

    checks = ws_service._evaluate_env_qc_assertions(
        df_raw,
        corr_df,
        vendor_detected={"GR": ["HCGR"], "NPHI": ["TNPH"]},
        skip_curves=["GR"],
    )
    by_id = {c["id"]: c for c in checks}
    assert by_id["rhob_bounds"]["status"] == "pass"
    assert by_id["nphi_bounds"]["status"] == "pass"
    assert by_id["nphi_enlarged_dir"]["status"] == "pass"
    assert by_id["barite_pef"]["status"] == "warn"
    assert by_id["vendor_double_corr"]["status"] == "warn"
    assert "NPHI" in by_id["vendor_double_corr"]["detail"]
    assert "GR" not in by_id["vendor_double_corr"]["detail"]

    # Skipping all detected vendor curves clears the vendor warning
    checks_skipped = ws_service._evaluate_env_qc_assertions(
        df_raw,
        corr_df,
        vendor_detected={"GR": ["HCGR"], "NPHI": ["TNPH"]},
        skip_curves=["GR", "NPHI"],
    )
    assert {c["id"]: c["status"] for c in checks_skipped}[
        "vendor_double_corr"
    ] == "pass"

    # HC QC assertions: water-zone unchanged, HC density restored, shale protected, SHC_INV in [0, 1]
    hc_checks = ws_service._evaluate_hc_qc_assertions(
        nphi_raw=pd.Series([0.22, 0.08, 0.34]),
        rhob_raw=pd.Series([2.35, 2.02, 2.55]),
        nphi_hc=pd.Series([0.22, 0.22, 0.34]),
        rhob_hc=pd.Series([2.35, 2.26, 2.55]),
        hc_flag=pd.Series([0.0, 1.0, 0.0]),
        shc_inv=pd.Series([0.0, 0.45, 0.0]),
        vsh_gr=pd.Series([0.05, 0.05, 0.80]),
        correction_method="sxo_flushed_zone",
    )
    hc_by_id = {c["id"]: c for c in hc_checks}
    assert hc_by_id["hc_physical_bounds"]["status"] == "pass"
    assert hc_by_id["water_zone_null"]["status"] == "pass"
    assert hc_by_id["hc_shift_direction"]["status"] == "pass"
    assert hc_by_id["shale_protection"]["status"] == "pass"
    assert hc_by_id["sxo_bounds"]["status"] == "pass"


def test_standalone_rest_api_alignment(client_and_project):
    """Standalone /lithology/hc_corr, /qaqc/hc_correction, and /qaqc/environmental_corrections accept Phase 1-3 fields."""
    client, _ = client_and_project
    # 1. /lithology/hc_corr preserves vsh_gr and SSC fluid/silt endpoints
    r_litho = client.post(
        "/quick_pp/lithology/hc_corr",
        json={
            "dry_sand_point": [-0.02, 2.65],
            "dry_silt_point": [0.06, 2.68],
            "dry_clay_point": [0.33, 2.70],
            "fluid_point": [1.0, 1.02],
            "wet_clay_point": [0.30, 2.40],
            "method": "ssc",
            "corr_angle": 50.0,
            "data": [
                {"nphi": 0.10, "rhob": 2.08, "vsh_gr": 0.10},
                {"nphi": 0.32, "rhob": 2.48, "vsh_gr": 0.85},
            ],
        },
    )
    assert r_litho.status_code == 200, r_litho.text
    rows_litho = r_litho.json()
    assert len(rows_litho) == 2
    assert all("VSAND" in r and "VCLAY" in r for r in rows_litho)

    # 2. /qaqc/hc_correction supports sxo_flushed_zone mode with exact water-zone null
    r_hc = client.post(
        "/quick_pp/qaqc/hc_correction",
        json={
            "correction_method": "sxo_flushed_zone",
            "mud_type": "WBM",
            "mud_filtrate_density": 1.0,
            "rho_hc": 0.20,
            "shale_cutoff": 0.50,
            "data": [
                {"nphi": 0.22, "rhob": 2.30, "sxo": 1.0, "vsh_gr": 0.05},
                {"nphi": 0.10, "rhob": 2.05, "sxo": 0.5, "vsh_gr": 0.05},
            ],
        },
    )
    assert r_hc.status_code == 200, r_hc.text
    rows_hc = r_hc.json()
    assert rows_hc[0]["rhob"] == pytest.approx(2.30, abs=1e-6)
    assert rows_hc[0]["nphi"] == pytest.approx(0.22, abs=1e-6)
    assert rows_hc[1]["rhob"] > 2.05
    assert rows_hc[1]["shc_inv"] == pytest.approx(0.5, abs=1e-6)

    # 3. /qaqc/environmental_corrections supports kcl_pct, barite, matrix conversion & skip_curves
    r_env = client.post(
        "/quick_pp/qaqc/environmental_corrections",
        json={
            "bitsize_default": 8.5,
            "mud_weight": 10.5,
            "kcl_pct": 5.0,
            "barite": True,
            "skip_curves": ["NPHI"],
            "data": [
                {
                    "DEPTH": 2000.0,
                    "CALI": 10.0,
                    "BS": 8.5,
                    "GR": 80.0,
                    "NPHI": 0.24,
                    "RHOB": 2.32,
                    "PEF": 2.5,
                }
            ],
        },
    )
    assert r_env.status_code == 200, r_env.text
    body_env = r_env.json()
    row0 = body_env["data"][0]
    assert row0["NPHI_ENV_CORR"] == pytest.approx(0.24, abs=1e-6)
    assert row0["PEF_ENV_CORR"] is None
    assert row0["PEF_QC_STATUS"] == 2


def test_porosity_phit_source_requires_multi_mineral_constructed(client_and_project):
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    assert client.post(f"{base}/lithology", json={"model": "ssc"}).status_code == 200
    response = client.post(
        f"{base}/porosity",
        json={
            "method": "den",
            "lithology_model": "ssc",
            "phit_source": "multi_mineral",
        },
    )
    assert response.status_code == 400, response.text
    assert "PHIT_CONSTRUCTED" in response.text


def test_porosity_phit_source_uses_multi_mineral_constructed(client_and_project):
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    lith = client.post(f"{base}/lithology", json={"model": "multi_mineral"})
    assert lith.status_code == 200, lith.text
    constructed = np.array(lith.json()["data"]["PHIT_CONSTRUCTED"], dtype=float)
    assert np.isfinite(constructed).any()

    result = client.post(
        f"{base}/porosity",
        json={
            "method": "den",
            "lithology_model": "multi_mineral",
            "phit_source": "multi_mineral",
        },
    )
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["phit_source"] == "multi_mineral"
    phit = np.array(body["data"]["PHIT"], dtype=float)
    mask = np.isfinite(constructed)
    assert phit[mask] == pytest.approx(np.clip(constructed[mask], 0, 1), abs=1e-6)

    default = client.post(
        f"{base}/porosity",
        json={"method": "den", "lithology_model": "multi_mineral"},
    )
    assert default.status_code == 200, default.text
    assert default.json()["phit_source"] == "method"


def test_perm_transform_apply_fits_nullifies_newly_defined_non_reservoir(
    client_and_project,
):
    """Apply Fits and Save All Wells must nullify PERM_TRANS at newly defined non-reservoir depths
    in the response, in-memory well cache, and persisted DB (no remnants from prior runs)."""
    client, pid = client_and_project
    well_base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"

    # 1. Compute Vshale (ramps 0.1 -> 0.9 with depth) and porosity (ramps high -> low with depth)
    assert (
        client.post(
            f"{well_base}/lithology",
            json={
                "model": "vsh_gr",
                "badhole_treatment": "none",
                "gr_clean": 20.0,
                "gr_clay": 120.0,
                "save": True,
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"{well_base}/porosity",
            json={"method": "density", "save": True},
        ).status_code
        == 200
    )

    # 2. Initial Rock Typing WITHOUT non-reservoir gate -> all 10 depths are reservoir (ROCK_FLAG >= 1)
    r_rt1 = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "vshale",
            "cutoffs": [0.2, 0.5, 0.75],
            "propagate_vsh_cutoff_to_logs": True,
            "include_non_reservoir": False,
            "save": True,
        },
    )
    assert r_rt1.status_code == 200, r_rt1.text

    # Initial Perm Transform run -> populates PERM_TRANS across all depths and saves to DB
    r_pt1 = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "method": "vshale",
            "cutoffs": [0.2, 0.5, 0.75],
            "fit_scope": "per_rt",
            "equation_type": "power_law",
            "include_non_reservoir": False,
            "rock_flag_source": "cutoff_only",
            "save": True,
        },
    )
    assert r_pt1.status_code == 200, r_pt1.text
    b_pt1 = r_pt1.json()
    prior_fits = {
        k: {"a": v["a"], "b": v["b"]}
        for k, v in b_pt1["fits"].items()
        if str(k).isdigit() and int(k) >= 1
    }
    assert len(prior_fits) >= 2

    db_service.invalidate_well_cache()
    df_initial = db_service._get_merged_dataframe_sync(pid, "Well-A")
    assert df_initial["PERM_TRANS"].notna().sum() >= 8

    # Identify depths that originally had PERM_TRANS and will become newly defined non-reservoir (VSHALE > 0.50)
    vsh_cut = 0.50
    nr_depths = {
        round(float(d), 4)
        for d, v in zip(df_initial["DEPTH"], df_initial["VSHALE"], strict=False)
        if pd.notna(v) and float(v) > vsh_cut
    }
    nr_previously_populated = {
        round(float(d), 4)
        for d, v, k in zip(
            df_initial["DEPTH"],
            df_initial["VSHALE"],
            df_initial["PERM_TRANS"],
            strict=False,
        )
        if pd.notna(v) and float(v) > vsh_cut and pd.notna(k)
    }
    res_depths = {
        round(float(d), 4)
        for d, v in zip(df_initial["DEPTH"], df_initial["VSHALE"], strict=False)
        if pd.notna(v) and float(v) <= vsh_cut
    }
    assert len(nr_previously_populated) >= 3
    assert len(res_depths) >= 4

    # 3. Apply Fits with newly tightened non-reservoir gate (even BEFORE re-running Rock Typing)
    r_apply_direct = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "method": "vshale",
            "cutoffs": [0.2, 0.5, 0.75],
            "fit_scope": "per_rt",
            "equation_type": "power_law",
            "include_non_reservoir": True,
            "non_res_phit_cutoff": 0.05,
            "non_res_vsh_cutoff": vsh_cut,
            "non_res_perm_cutoff": 0.01,
            "rock_flag_source": "cutoff_only",
            "fits": prior_fits,
            "save": False,
        },
    )
    assert r_apply_direct.status_code == 200, r_apply_direct.text
    d_direct = r_apply_direct.json()["data"]
    for depth_v, rf_v, pt_v in zip(
        d_direct["depths"], d_direct["rock_flags"], d_direct["perm_pred"], strict=False
    ):
        dk = round(float(depth_v), 4)
        if dk in nr_depths:
            assert rf_v == 0, f"Expected DRT 0 at non-res depth {dk}, got {rf_v}"
            assert pt_v is None, (
                f"Expected null PERM_TRANS at non-res depth {dk}, got {pt_v}"
            )
        elif dk in res_depths:
            assert pt_v is not None and pt_v > 0

    # In-memory cache must immediately have NaN (not remnants from run 1) at non-res depths
    df_cached = db_service._get_merged_dataframe_sync(pid, "Well-A")
    for depth_v, pt_v in zip(df_cached["DEPTH"], df_cached["PERM_TRANS"], strict=False):
        dk = round(float(depth_v), 4)
        if dk in nr_depths:
            assert pd.isna(pt_v), f"Stale cached PERM_TRANS={pt_v} persisted at {dk}"
        elif dk in res_depths:
            assert pd.notna(pt_v) and float(pt_v) > 0

    # 4. Re-run Rock Typing with non-reservoir enabled, then Apply Fits + Save All Wells (/save_multi_well_computed)
    r_rt2 = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "vshale",
            "cutoffs": [0.2, 0.5, 0.75],
            "propagate_vsh_cutoff_to_logs": True,
            "include_non_reservoir": True,
            "non_res_phit_cutoff": 0.05,
            "non_res_vsh_cutoff": vsh_cut,
            "non_res_perm_cutoff": 0.01,
            "save": True,
        },
    )
    assert r_rt2.status_code == 200, r_rt2.text

    r_apply_after_rt = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "method": "vshale",
            "cutoffs": [0.2, 0.5, 0.75],
            "fit_scope": "per_rt",
            "equation_type": "power_law",
            "include_non_reservoir": True,
            "non_res_phit_cutoff": 0.05,
            "non_res_vsh_cutoff": vsh_cut,
            "non_res_perm_cutoff": 0.01,
            "rock_flag_source": "cutoff_only",
            "fits": prior_fits,
            "save": False,
        },
    )
    assert r_apply_after_rt.status_code == 200, r_apply_after_rt.text
    d_after = r_apply_after_rt.json()["data"]

    r_save_mw = client.post(
        f"/quick_pp/workspace/projects/{pid}/save_multi_well_computed",
        json={
            "module": "perm-transform",
            "well_names": d_after["well_names"],
            "depths": d_after["depths"],
            "curves": {"PERM_TRANS": d_after["perm_pred"]},
        },
    )
    assert r_save_mw.status_code == 200, r_save_mw.text

    # Invalidate cache to force reload from DB -> old PERM_TRANS remnants must be deleted from DB
    db_service.invalidate_well_cache()
    df_db = db_service._get_merged_dataframe_sync(pid, "Well-A")
    for depth_v, pt_v in zip(df_db["DEPTH"], df_db["PERM_TRANS"], strict=False):
        dk = round(float(depth_v), 4)
        if dk in nr_depths:
            assert pd.isna(pt_v), f"Stale DB PERM_TRANS={pt_v} persisted at {dk}"
        elif dk in res_depths:
            assert pd.notna(pt_v) and float(pt_v) > 0

    # 5. Global scope Apply Fits with save=True must also nullify non-reservoir in response, cache, and DB
    r_glob_apply = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "method": "vshale",
            "cutoffs": [0.2, 0.5, 0.75],
            "fit_scope": "global",
            "equation_type": "power_law",
            "include_non_reservoir": True,
            "non_res_phit_cutoff": 0.05,
            "non_res_vsh_cutoff": vsh_cut,
            "non_res_perm_cutoff": 0.01,
            "rock_flag_source": "cutoff_only",
            "fits": {"global": {"a": 10000.0, "b": 3.0}},
            "save": True,
        },
    )
    assert r_glob_apply.status_code == 200, r_glob_apply.text
    db_service.invalidate_well_cache()
    df_db_glob = db_service._get_merged_dataframe_sync(pid, "Well-A")
    for depth_v, pt_v in zip(
        df_db_glob["DEPTH"], df_db_glob["PERM_TRANS"], strict=False
    ):
        dk = round(float(depth_v), 4)
        if dk in nr_depths:
            assert pd.isna(pt_v), f"Global Apply Fits left DB PERM_TRANS={pt_v} at {dk}"
        elif dk in res_depths:
            assert pd.notna(pt_v) and float(pt_v) > 0


def test_badhole_phase1_to_3_and_brush_override_api(client_and_project):
    """Verify /badhole_flagging Phase 1-3 curves and /badhole_brush manual mark/clear/reset preserving BADHOLE_BASE."""
    client, pid = client_and_project
    depths = list(np.linspace(1000.0, 1009.0, 10))
    r_put = client.put(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/data",
        json={
            "data": {
                "DEPTH": depths,
                "CALI": [8.5, 8.5, 12.5, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5],
                "DRHO": [0.01, 0.01, 0.25, 0.01, -0.12, 0.01, 0.01, 0.01, 0.01, 0.01],
                "RHOB": [2.35, 2.36, 1.75, 2.37, 2.35, 2.38, 2.39, 2.40, 2.41, 2.42],
                "DTC": [82.0, 81.5, 82.0, 81.0, 81.5, 80.5, 80.0, 79.5, 79.0, 78.5],
            }
        },
    )
    assert r_put.status_code == 200

    # 1. Run /badhole_flagging with asymmetric DRHO (-0.10) + RHOB-DTC
    r_bh = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/badhole_flagging",
        json={
            "use_cali": True,
            "cali_threshold": 2.0,
            "undergauge_thold": 0.0,
            "auto_bitsize": False,
            "bitsize_default": 8.5,
            "use_drho": True,
            "drho_threshold": 0.15,
            "drho_neg_threshold": 0.10,
            "use_rhob_dtc": True,
            "rhob_dtc_threshold": 0.15,
            "rhob_dtc_min_run": 1,
            "save": True,
        },
    )
    assert r_bh.status_code == 200, r_bh.text
    body = r_bh.json()
    assert body["data"]["BADHOLE"][2] == 1.0
    assert body["data"]["BADHOLE"][4] == 1.0  # negative DRHO -0.12 < -0.10
    assert body["data"]["BADHOLE_SEV"][2] == 2.0
    assert "BADHOLE_REASON" in body["data"]
    assert "RHOB_DTC_PRED" in body["data"]
    assert "RHOB_DTC_RESID" in body["data"]

    # 2. Manual brush mark on index 6 (1006.0 m)
    r_mark = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/badhole_brush",
        json={"action": "mark", "depths": [1006.0], "save": True},
    )
    assert r_mark.status_code == 200, r_mark.text
    mark_body = r_mark.json()
    assert mark_body["modified_count"] == 1
    assert mark_body["data"]["BADHOLE"][6] == 1.0
    assert mark_body["data"]["BADHOLE_BASE"][6] == 0.0  # base preserved!

    # 3. Manual brush clear on index 4 (1004.0 m)
    r_clear = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/badhole_brush",
        json={"action": "clear", "depths": [1004.0], "save": True},
    )
    assert r_clear.status_code == 200, r_clear.text
    clear_body = r_clear.json()
    assert clear_body["data"]["BADHOLE"][4] == 0.0
    assert clear_body["data"]["BADHOLE_BASE"][4] == 1.0

    # 4. Reset back to auto BADHOLE_BASE
    r_reset = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/badhole_brush",
        json={"action": "reset_to_base", "depths": [], "save": True},
    )
    assert r_reset.status_code == 200, r_reset.text
    reset_body = r_reset.json()
    assert reset_body["data"]["BADHOLE"][6] == 0.0
    assert reset_body["data"]["BADHOLE"][4] == 1.0
    assert reset_body["data"]["BADHOLE"][2] == 1.0
