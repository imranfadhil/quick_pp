import numpy as np
import pandas as pd
import pytest

from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services import workspace as ws_service
from tests._workspace_api_fixtures import build_workspace_client_and_project


@pytest.fixture
def client_and_project(monkeypatch):
    yield from build_workspace_client_and_project(monkeypatch)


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

