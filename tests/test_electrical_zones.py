"""Tests for project-level Electrical Zones (a, m_mode, m, n), dual-porosity continuous m
(Nugent, Lucia VPR, Rasmus), vectorized saturation solvers, SCAL M_CORE/N_CORE summary,
saturation curve persistence (M_CALC, N_CALC, A_CALC), handover round-trip, and uncertainty anchoring."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.main import app
from quick_pp.app.backend.services import ancillary as anc_service
from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services import electrical_zones as ez_service
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.database.models import Base
from quick_pp.database.objects import Project, Well
from quick_pp.handover import (
    build_handover_archive_bytes,
    collect_well_handover_dict,
    import_handover_archive,
)
from quick_pp.saturation import (
    archie_saturation,
    compute_continuous_m,
    dual_water_saturation,
    estimate_flushed_zone_saturation,
    estimate_m_lucia_vug,
    estimate_m_nugent,
    estimate_m_rasmus,
    indonesian_saturation,
    normalized_waxman_smits_saturation,
    simandoux_saturation,
    waxman_smits_saturation,
)
from quick_pp.uncertainty import run_log_uncertainty


class _Ctx:
    def __init__(self, s):
        self._s = s

    def __enter__(self):
        return self._s

    def __exit__(self, exc_type, exc, tb):
        return False


@pytest.fixture
def client_and_project(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()

    proj = Project(db_session=session, name="elec_zones_test_proj")
    proj.save()
    depths = np.linspace(2000.0, 2011.0, 12)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "WELL_NAME": ["Well-E"] * 12,
            "GR": np.full(12, 30.0),
            "NPHI": np.full(12, 0.22),
            "RHOB": np.full(12, 2.30),
            "RT": np.full(12, 18.0),
            "PHIT": np.full(12, 0.20),
            "PHIE": np.full(12, 0.18),
            "PHIS": np.array(
                [0.20, 0.20, 0.20, 0.20, 0.14, 0.14, 0.14, 0.14, 0.20, 0.20, 0.20, 0.20]
            ),
            "PHI_VUG": np.array(
                [0.0, 0.0, 0.0, 0.0, 0.06, 0.06, 0.06, 0.06, 0.0, 0.0, 0.0, 0.0]
            ),
            "VCLAY": np.full(12, 0.05),
            "VSHALE": np.full(12, 0.05),
        }
    )
    well = Well(
        db_session=session, project_id=proj.project_id, name="Well-E", uwi="WELL-E-1"
    )
    well.save()
    proj.update_data(df)
    proj.save()
    well.add_formation_tops(
        [
            {"name": "Sand_A", "depth": 2000.0},
            {"name": "Carb_B", "depth": 2004.0},
            {"name": "Unset_C", "depth": 2008.0},
        ]
    )
    for sname, sdepth, por, mc, nc in (
        ("P1", 2001.0, 0.21, 1.82, 1.90),
        ("P2", 2002.0, 0.20, 1.86, 1.96),
        ("P3", 2003.0, 0.19, 1.84, 1.93),
        ("P4", 2005.5, 0.18, 2.38, 2.60),
    ):
        well.add_core_sample_with_measurements(
            sample_name=sname,
            depth=sdepth,
            measurements=[
                {"property_name": "CPORE", "value": por, "unit": "v/v"},
                {"property_name": "M_CORE", "value": mc, "unit": "unitless"},
                {"property_name": "N_CORE", "value": nc, "unit": "unitless"},
            ],
        )
    session.commit()

    for mod in (db_service, ws_service, anc_service):
        monkeypatch.setattr(mod, "get_db", lambda: _Ctx(session))
    from quick_pp.app.backend.utils import auth as auth_mod
    from quick_pp.app.backend.utils import db as utils_db

    monkeypatch.setattr(auth_mod, "get_db", lambda: _Ctx(session))
    monkeypatch.setattr(auth_mod, "bootstrap_default_admin", lambda: None)
    monkeypatch.setattr(utils_db, "get_db", lambda: _Ctx(session))
    db_service.invalidate_well_cache()

    with TestClient(app) as client:
        yield client, proj.project_id, session

    db_service.invalidate_well_cache()
    session.close()


# ---------------------------------------------------------------------------
# 1. Dual-porosity continuous m(z) models & vectorized a/n saturation solvers
# ---------------------------------------------------------------------------


def test_dual_porosity_m_models_nugent_lucia_rasmus():
    phi = np.array([0.20, 0.20, 0.15])
    phis = np.array([0.20, 0.14, 0.10])
    phi_vug = np.array([0.00, 0.06, 0.05])

    # Nugent: equals matrix_m when no vugs, rises > 2 when separate vugs exist
    m_nug = estimate_m_nugent(phi, phis=phis, matrix_m=2.0)
    assert np.isclose(m_nug[0], 2.0)
    assert np.isclose(m_nug[1], 2.0 * np.log(0.14) / np.log(0.20), atol=1e-6)
    assert m_nug[1] > 2.4

    # Lucia VPR: m = 2.14 * (phi_sv / phi) + 1.76
    m_luc = estimate_m_lucia_vug(phi, phi_vug=phi_vug)
    assert np.isclose(m_luc[0], 1.76, atol=1e-6)
    assert np.isclose(m_luc[1], 2.14 * (0.06 / 0.20) + 1.76, atol=1e-6)

    # Rasmus: equals 2.0 exactly when phis == phi, drops < 2.0 when fractures exist
    m_ras = estimate_m_rasmus(phi, phis=phis)
    assert np.isclose(m_ras[0], 2.0, atol=1e-6)
    assert 1.2 < m_ras[1] < 1.85
    # Pure fracture (phis == 0) -> m == 1.0
    m_frac = estimate_m_rasmus(np.array([0.10]), phis=np.array([0.0]))
    assert np.isclose(m_frac[0], 1.0, atol=1e-6)

    # compute_continuous_m dispatches all new modes including external 'curve'
    ext_m = np.array([1.75, 2.35, np.nan])
    m_cur = compute_continuous_m(phi, method="curve", m_curve=ext_m, default_m=1.95)
    assert np.allclose(m_cur, [1.75, 2.35, 1.95])


def test_vectorized_a_m_n_across_all_five_saturation_models():
    rt = np.array([15.0, 15.0, 15.0])
    rw = np.array([0.05, 0.05, 0.05])
    phi = np.array([0.20, 0.20, 0.20])
    vsh = np.array([0.15, 0.15, 0.15])
    a_arr = np.array([1.0, 0.81, 1.0])
    m_arr = np.array([1.8, 2.0, 2.3])
    n_arr = np.array([1.8, 2.0, 3.0])

    sw_a = archie_saturation(rt, rw, phi, a=a_arr, m=m_arr, n=n_arr)
    for i in range(3):
        ref = archie_saturation(
            rt[i], rw[i], phi[i], a=a_arr[i], m=m_arr[i], n=n_arr[i]
        )
        assert np.isclose(sw_a[i], ref, atol=1e-6)

    qv = np.full(3, 0.25)
    b = np.full(3, 4.0)
    sw_ws = waxman_smits_saturation(rt, rw, phi, Qv=qv, B=b, m=m_arr, n=n_arr, a=a_arr)
    for i in range(3):
        # Verify residual of Waxman-Smits equation == 0
        res = (
            sw_ws[i] ** n_arr[i]
            + rw[i] * b[i] * qv[i] * sw_ws[i] ** (n_arr[i] - 1.0)
            - a_arr[i] * rw[i] / (phi[i] ** m_arr[i] * rt[i])
        )
        assert abs(res) < 1e-6

    sw_nws = normalized_waxman_smits_saturation(
        rt,
        rw,
        phi,
        vshale=vsh,
        phit_shale=np.full(3, 0.15),
        rt_shale=2.0,
        a=a_arr,
        m=m_arr,
        n=n_arr,
    )
    assert np.all(np.isfinite(sw_nws)) and np.all((sw_nws > 0) & (sw_nws < 1.5))

    sw_ind = indonesian_saturation(
        rt, rw, phi, vsh, np.full(3, 2.0), a_arr, m_arr, n_arr
    )
    assert np.all(np.isfinite(sw_ind)) and sw_ind[2] > sw_ind[0]

    # Bardon-Pied (Sw-dependent shale term) generalized for arbitrary array n (including n != 2)
    sw_sim = simandoux_saturation(
        rt, rw, phi, vsh, 2.0, a_arr, m_arr, n=n_arr, variant="bardon_pied"
    )
    for i in range(3):
        lhs = (phi[i] ** m_arr[i] / (a_arr[i] * rw[i])) * (sw_sim[i] ** n_arr[i]) + (
            vsh[i] / 2.0
        ) * sw_sim[i]
        assert np.isclose(lhs, 1.0 / rt[i], rtol=1e-5)

    # Original Simandoux (1963): shale term independent of Sw
    sw_orig = simandoux_saturation(rt, rw, phi, vsh, 2.0, a_arr, m_arr, n=n_arr)
    for i in range(3):
        if sw_orig[i] > 0:
            lhs = (phi[i] ** m_arr[i] / (a_arr[i] * rw[i])) * (
                sw_orig[i] ** n_arr[i]
            ) + vsh[i] / 2.0
            assert np.isclose(lhs, 1.0 / rt[i], rtol=1e-5)

    sw_dw = dual_water_saturation(
        rt, rw, phi, a_arr, m_arr, n_arr, np.full(3, 0.15), np.full(3, 0.10)
    )
    assert np.all(np.isfinite(sw_dw))

    # Flushed-zone saturation accepts array a and array n
    sxo = estimate_flushed_zone_saturation(
        swt=np.clip(sw_a, 0.0, 1.0),
        phit=phi,
        phie=phi * 0.9,
        method="simandoux",
        rxo=np.array([25.0, 25.0, 25.0]),
        rmf=np.array([0.2, 0.2, 0.2]),
        a=a_arr,
        m=m_arr,
        n=n_arr,
        vshale=vsh,
    )
    assert np.all(np.isfinite(sxo["SXOT"]))


# ---------------------------------------------------------------------------
# 2. Resolver logic, fallback modes, and technical QC guardrails
# ---------------------------------------------------------------------------


def test_resolve_electrical_params_precedence_and_guardrails():
    df = pd.DataFrame(
        {
            "ZONES": ["Sand_A", "Sand_A", "Carb_B", "Carb_B", "Unset_C", "Unset_C"],
            "PHIT": [0.22, 0.24, 0.20, 0.20, 0.18, 0.25],
            "PHIS": [0.22, 0.24, 0.14, 0.15, 0.18, 0.25],
        }
    )
    zones_map = {
        "sand_a": {
            "zone_name": "Sand_A",
            "a": 0.81,
            "m_mode": "constant",
            "m": 1.85,
            "n": 1.90,
            "m_source": "scal_ambient",
            "n_source": "scal_cleaned",
            "exponent_basis": "apparent",
            "wettability": "oil_wet",
        },
        "carb_b": {
            "zone_name": "Carb_B",
            "a": 1.2,  # should be overridden to 1.0 by unit-a nugent model
            "m_mode": "nugent",
            "m": 2.0,
            "n": 2.65,
            "m_source": "correlation",
            "n_source": "scal_restored",
        },
    }

    res = ez_service.resolve_electrical_params(
        df=df,
        zones_map=zones_map,
        phit=df["PHIT"].to_numpy(),
        phis=df["PHIS"].to_numpy(),
        default_a=1.0,
        default_m=2.0,
        default_n=2.0,
        continuous_m_model="sethi",
        fallback_mode="correlation",
        saturation_method="waxman_smits",
    )

    # Sand_A keeps custom a=0.81, m=1.85, n=1.90
    assert np.allclose(res["a"][:2], 0.81)
    assert np.allclose(res["m_phit"][:2], 1.85)
    assert np.allclose(res["n"][:2], 1.90)

    # Carb_B enforces a=1.0 for Nugent, computes m > 2.3 from PHIS < PHIT, uses n=2.65
    assert np.allclose(res["a"][2:4], 1.0)
    assert np.all(res["m_phit"][2:4] > 2.3)
    assert np.allclose(res["n"][2:4], 2.65)
    assert "Carb_B" in res["unit_a_enforced_zones"]

    # Unset_C falls back to Sethi correlation (2.05 - phi) + fallback n=2.0
    assert np.allclose(res["m_phit"][4:], [2.05 - 0.18, 2.05 - 0.25], atol=1e-6)
    assert np.allclose(res["n"][4:], 2.0)

    # Guardrail warnings triggered for Sand_A (apparent vs waxman_smits, scal_ambient, oil_wet + scal_cleaned)
    joined = " | ".join(res["warnings"])
    assert "apparent" in joined
    assert "scal_ambient" in joined
    assert "oil_wet" in joined
    assert res["meta"]["untagged_zones"] == ["Unset_C"]


# ---------------------------------------------------------------------------
# 3. API CRUD, Core SCAL summary, workspace_saturation persistence, Handover, Uncertainty
# ---------------------------------------------------------------------------


def test_electrical_zones_api_saturation_persistence_and_handover(client_and_project):
    client, pid, session = client_and_project

    # GET auto-seeds zone names from FormationTops (empty properties)
    r_list = client.get(f"/quick_pp/database/projects/{pid}/electrical_zones")
    assert r_list.status_code == 200
    names = [z["zone_name"] for z in r_list.json()["electrical_zones"]]
    assert set(names) == {"Sand_A", "Carb_B", "Unset_C"}

    # Core SCAL M_CORE / N_CORE aggregation by zone
    r_core = client.get(
        f"/quick_pp/database/projects/{pid}/electrical_zones/core_summary"
    )
    assert r_core.status_code == 200
    core_by_zone = {z["zone_name"]: z for z in r_core.json()["zones"]}
    assert core_by_zone["Sand_A"]["m_count"] == 3
    assert np.isclose(core_by_zone["Sand_A"]["m_median"], 1.84, atol=1e-3)
    assert np.isclose(core_by_zone["Sand_A"]["n_median"], 1.93, atol=1e-3)
    assert core_by_zone["Carb_B"]["m_count"] == 1
    assert any("Low core m" in w for w in core_by_zone["Carb_B"]["warnings"])

    # POST electrical zones (Sand_A constant from SCAL, Carb_B Nugent + n=2.6, Unset_C left blank)
    r_save = client.post(
        f"/quick_pp/database/projects/{pid}/electrical_zones",
        json={
            "replace": True,
            "zones": [
                {
                    "zone_name": "Sand_A",
                    "a": 1.0,
                    "m_mode": "constant",
                    "m": 1.84,
                    "n": 1.93,
                    "m_source": "scal_nobp",
                    "n_source": "scal_restored",
                },
                {
                    "zone_name": "Carb_B",
                    "a": 1.0,
                    "m_mode": "nugent",
                    "m": 2.0,
                    "n": 2.60,
                    "m_source": "correlation",
                    "n_source": "scal_restored",
                },
                {"zone_name": "Unset_C"},  # blank -> should stay unpersisted
            ],
        },
    )
    assert r_save.status_code == 200

    # Run workspace saturation with save=True and fallback_mode='correlation' (sethi)
    r_sat = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-E/saturation",
        json={
            "method": "archie",
            "use_zone_electrical": True,
            "electrical_fallback_mode": "correlation",
            "continuous_m_model": "sethi",
            "a": 1.0,
            "m": 2.0,
            "n": 2.0,
            "save": True,
        },
    )
    assert r_sat.status_code == 200, r_sat.text
    body = r_sat.json()
    assert body["zone_electrical_applied"] is not None
    assert set(body["zone_electrical_applied"]["zones"].keys()) == {"Sand_A", "Carb_B"}
    assert body["zone_electrical_applied"]["untagged_zones"] == ["Unset_C"]

    m_calc = np.asarray(body["data"]["M_CALC"], dtype=float)
    n_calc = np.asarray(body["data"]["N_CALC"], dtype=float)
    a_calc = np.asarray(body["data"]["A_CALC"], dtype=float)
    swt = np.asarray(body["data"]["SWT"], dtype=float)

    # Verify per-zone electrical profiles
    assert np.allclose(m_calc[:4], 1.84, atol=1e-3)
    assert np.all(m_calc[4:8] > 2.4)  # Nugent vuggy carbonate
    assert np.allclose(m_calc[8:], 2.05 - 0.20, atol=1e-3)  # Sethi fallback on Unset_C
    assert np.allclose(n_calc[:4], 1.93, atol=1e-3)
    assert np.allclose(n_calc[4:8], 2.60, atol=1e-3)
    assert np.allclose(n_calc[8:], 2.00, atol=1e-3)
    assert np.allclose(a_calc, 1.0, atol=1e-3)
    # Higher m & n in Carb_B yield higher Sw than Sand_A at identical Rt & PHIT
    assert float(np.mean(swt[4:8])) > float(np.mean(swt[:4]))

    # Verify M_CALC, N_CALC, A_CALC were actually persisted to the Well DB curves
    proj = Project.load(session, project_id=pid)
    well_df = proj.get_well("Well-E").get_data()
    for col in ("M_CALC", "N_CALC", "A_CALC"):
        assert col in well_df.columns
        assert well_df[col].notna().all()

    # Verify Monte Carlo uncertainty runs cleanly anchored to persisted M_CALC/N_CALC/A_CALC
    mc = run_log_uncertainty(
        well_df,
        saturation_method="archie",
        n_samples=15,
        anchor_to_interpreted=True,
    )
    assert "SW_P50" in mc.columns
    assert np.isfinite(mc["SW_P50"]).all()

    # Verify Handover export includes electrical_zones.csv and round-trips into a fresh project
    zip_bytes = build_handover_archive_bytes(
        project_name="elec_zones_test_proj",
        project_description="",
        wells_bundle=[collect_well_handover_dict(proj.get_well("Well-E"))],
        include_las=False,
        include_excel=False,
        electrical_zones=proj.get_electrical_zones(include_tops_zones=False),
    )
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        assert any(n.endswith("electrical_zones.csv") for n in zf.namelist())

    res_imp = import_handover_archive(
        session, zip_bytes, target_project_name="elec_zones_reimported"
    )
    imp_proj = Project.load(session, project_id=res_imp["project_id"])
    imp_ez = imp_proj.get_electrical_zones(include_tops_zones=False)
    assert set(imp_ez["zone_name"].tolist()) == {"Sand_A", "Carb_B"}
    carb_row = imp_ez.loc[imp_ez["zone_name"] == "Carb_B"].iloc[0]
    assert carb_row["m_mode"] == "nugent"
    assert np.isclose(carb_row["n"], 2.60)
