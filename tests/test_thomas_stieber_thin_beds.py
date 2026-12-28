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
from quick_pp.lithology.thin_beds import ThinBeds


@pytest.fixture
def ts_workspace_client(monkeypatch):
    """Self-contained SQLite workspace fixture with laminated sand-shale, coal, and badhole rows."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    proj = Project(db_session=session, name="thomas_stieber_test_proj")
    proj.save()

    depths = np.linspace(2000.0, 2019.0, 20)
    # Mix clean sand, laminated shaly sand, pure shale, and a coal/badhole sample
    vclay = np.array(
        [
            0.05,
            0.15,
            0.30,
            0.45,
            0.60,
            0.25,
            0.35,
            0.40,
            0.50,
            0.55,
            0.65,
            0.20,
            0.10,
            0.85,
            0.95,
            0.40,
            0.30,
            0.20,
            0.50,
            0.70,
        ],
        dtype=float,
    )
    phit = np.array(
        [
            0.29,
            0.26,
            0.23,
            0.20,
            0.17,
            0.24,
            0.22,
            0.21,
            0.18,
            0.16,
            0.12,
            0.25,
            0.28,
            0.12,
            0.10,
            0.02,
            0.38,
            0.25,
            0.19,
            0.14,
        ],
        dtype=float,
    )
    phie = np.clip(phit - vclay * 0.10, 0.0, phit)
    rt = np.array(
        [
            20.0,
            12.0,
            6.0,
            4.0,
            2.8,
            7.0,
            5.5,
            4.8,
            3.6,
            3.0,
            2.2,
            8.0,
            15.0,
            1.7,
            1.5,
            25.0,
            18.0,
            9.0,
            3.5,
            2.0,
        ],
        dtype=float,
    )
    coal_flag = np.zeros(20, dtype=float)
    coal_flag[0] = 1.0
    badhole = np.zeros(20, dtype=float)
    badhole[1] = 1.0

    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "WELL_NAME": ["Well-TS"] * 20,
            "GR": 20.0 + 100.0 * vclay,
            "NPHI": np.clip(phit + 0.15 * vclay, 0.02, 0.60),
            "RHOB": np.clip(2.65 * (1.0 - phit) + 1.0 * phit, 1.8, 2.75),
            "RT": rt,
            "PHIT": phit,
            "PHIE": phie,
            "VCLAY": vclay,
            "VSAND": 1.0 - vclay,
            "COAL_FLAG": coal_flag,
            "BADHOLE": badhole,
            "ZONES": ["Zone-A"] * 10 + ["Zone-B"] * 10,
        }
    )
    well = Well(
        db_session=session, project_id=proj.project_id, name="Well-TS", uwi="WELL-TS-1"
    )
    well.save()
    proj.update_data(df)
    proj.save()
    well.add_formation_tops(
        [{"name": "Zone-A", "depth": 2000.0}, {"name": "Zone-B", "depth": 2010.0}]
    )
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
    yield client, proj.project_id, depths
    session.close()


def test_thomas_stieber_effective_porosity_excludes_all_shale_cbw():
    """PHIE_TS must exclude clay-bound water from laminated, dispersed, and structural shale."""
    phi_sd, phi_sh = 0.30, 0.10
    tb = ThinBeds(dry_sand_poro=phi_sd, dry_shale_poro=phi_sh)

    # Clean sand vertex A=(0, phi_sd): phie == phi_sd
    _, _, _, _, _, _, phie_a = tb.litho_poro_fraction(phi_sd, 0.0)
    assert np.isclose(phie_a, phi_sd, atol=1e-6)

    # Pure shale vertex B=(1, phi_sh): phie == 0 (all porosity is clay-bound water)
    _, _, _, _, _, _, phie_b = tb.litho_poro_fraction(phi_sh, 1.0)
    assert np.isclose(phie_b, 0.0, atol=1e-6)

    # Dispersed vertex C=(phi_sd, phi_sd*phi_sh): phie == 0
    _, _, _, _, _, _, phie_c = tb.litho_poro_fraction(phi_sd * phi_sh, phi_sd)
    assert np.isclose(phie_c, 0.0, atol=1e-6)

    # Structural vertex D=(1-phi_sd, phi_sd + (1-phi_sd)*phi_sh): phie == phi_sd
    v_str_d = 1.0 - phi_sd
    phi_d = phi_sd + v_str_d * phi_sh
    _, _, _, _, _, _, phie_d = tb.litho_poro_fraction(phi_d, v_str_d)
    assert np.isclose(phie_d, phi_sd, atol=1e-6)

    # Laminated sand-shale (Vlam=0.40): bulk phi=0.22, phie=(1-0.40)*0.30=0.18
    vlam, vdis, _, phi_sand, vstr, _, phie_lam = tb.litho_poro_fraction(0.22, 0.40)
    assert np.isclose(vlam, 0.40, atol=1e-5)
    assert np.isclose(vdis, 0.0, atol=1e-5)
    assert np.isclose(vstr, 0.0, atol=1e-5)
    assert np.isclose(phi_sand, 0.30, atol=1e-5)
    assert np.isclose(phie_lam, 0.18, atol=1e-5)


def test_hagiwara_invert_sand_resistivity_dip_wet_sand_and_singularity():
    """Dip-aware Hagiwara inverse must recover Rsand exactly across dip angles, wet sands, and singularities."""
    tb = ThinBeds(dry_sand_poro=0.30, dry_shale_poro=0.10)
    rh_sh, rv_sh = 1.5, 4.0

    # 1. Vertical well (theta=0 deg), hydrocarbon laminated sand (Rsand=20 ohm.m)
    vlam = np.array([0.40])
    ra_0 = tb.resistivity_modelling(
        vlam, rsand=20.0, rv_shale=rv_sh, rh_shale=rh_sh, theta=0.0
    )
    r_inv_0, sing_0 = tb.invert_sand_resistivity(
        ra_0, vlam, rh_shale=rh_sh, rv_shale=rv_sh, theta=0.0
    )
    assert sing_0[0] == 0
    assert np.isclose(r_inv_0[0], 20.0, rtol=1e-4)

    # 2. Deviated well (theta=60 deg), hydrocarbon laminated sand (Rsand=20 ohm.m)
    ra_60 = tb.resistivity_modelling(
        vlam, rsand=20.0, rv_shale=rv_sh, rh_shale=rh_sh, theta=60.0
    )
    r_inv_60, sing_60 = tb.invert_sand_resistivity(
        ra_60, vlam, rh_shale=rh_sh, rv_shale=rv_sh, theta=60.0
    )
    assert sing_60[0] == 0
    assert np.isclose(r_inv_60[0], 20.0, rtol=1e-4)

    # 3. Saline wet sand where true Rsand (0.5 ohm.m) < measured Rt < Rh_shale (1.5 ohm.m)
    ra_wet = tb.resistivity_modelling(
        vlam, rsand=0.5, rv_shale=rv_sh, rh_shale=rh_sh, theta=0.0
    )
    r_inv_wet, sing_wet = tb.invert_sand_resistivity(
        ra_wet, vlam, rh_shale=rh_sh, rv_shale=rv_sh, theta=0.0
    )
    assert sing_wet[0] == 0
    assert np.isclose(r_inv_wet[0], 0.5, rtol=1e-4)
    assert r_inv_wet[0] < ra_wet[0]

    # 4. Singularity cases: pure shale (1 - Vlam < 0.02) and unphysical Rt above laminated ceiling
    r_inv_s, sing_s = tb.invert_sand_resistivity(
        rt=np.array([1.5, 50.0]),
        vsh_lam=np.array([0.99, 0.50]),
        rh_shale=rh_sh,
        rv_shale=rv_sh,
        theta=0.0,
    )
    assert np.all(sing_s == 1)
    assert np.all(np.isnan(r_inv_s))


def test_thomas_stieber_directional_oob_flags():
    """Simplex projection must distinguish below-dispersed vs above-structural OOB samples."""
    tb = ThinBeds(dry_sand_poro=0.30, dry_shale_poro=0.10)
    phit = np.array([0.22, 0.03, 0.39])
    vsh = np.array([0.40, 0.50, 0.40])
    tb.litho_poro_fraction(phit, vsh)

    assert tb.last_lrlc_oob_flag is not None
    assert tb.last_oob_below_flag is not None
    assert tb.last_oob_above_flag is not None
    assert list(tb.last_lrlc_oob_flag) == [0, 1, 1]
    assert list(tb.last_oob_below_flag) == [0, 1, 0]
    assert list(tb.last_oob_above_flag) == [0, 0, 1]


def test_workspace_thomas_stieber_scoped_depths_cache_isolation_and_clear(
    ts_workspace_client,
):
    """Brushed-depth TS runs must scope computation, KPIs, backend cache, and saturation per-row, and clear cleanly."""
    client, pid, depths = ts_workspace_client
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-TS"
    brushed_depths = [float(d) for d in depths[5:10]]

    # 1. Run baseline bulk saturation before TS
    sat_payload = {
        "method": "waxman_smits",
        "lithology_model": "ssc",
        "use_thomas_stieber": False,
        "rw_mode": "pickett",
        "rw": 0.05,
        "save": False,
    }
    sat_bulk_res = client.post(f"{base}/saturation", json=sat_payload)
    assert sat_bulk_res.status_code == 200, sat_bulk_res.text
    swt_bulk = np.array(
        [np.nan if v is None else v for v in sat_bulk_res.json()["data"]["SWT"]],
        dtype=float,
    )

    # 2. Run Thomas-Stieber strictly scoped to brushed_depths (rows 5..9)
    ts_res = client.post(
        f"{base}/thomas_stieber",
        json={
            "use_existing_phit_vsh": True,
            "dry_sand_poro": 0.30,
            "dry_shale_poro": 0.10,
            "rsand": 20.0,
            "rv_shale": 4.0,
            "rh_shale": 1.5,
            "theta": 0.0,
            "depths": brushed_depths,
            "save": False,
        },
    )
    assert ts_res.status_code == 200, ts_res.text
    ts_body = ts_res.json()
    assert len(ts_body["data"]["DEPTH"]) == len(brushed_depths)
    assert ts_body["summary"]["scoped_to_selection"] is True
    assert ts_body["summary"]["valid_count"] == len(brushed_depths)

    # Backend in-memory cache must only have finite TS values inside brushed_depths
    cached_df = ws_service._get_merged_dataframe_sync(pid, "Well-TS")
    in_brush = cached_df["DEPTH"].round(4).isin([round(d, 4) for d in brushed_depths])
    assert cached_df.loc[in_brush, "VSH_LAM"].notna().all()
    assert cached_df.loc[~in_brush, "VSH_LAM"].isna().all()
    assert cached_df.loc[~in_brush, "PHIT_SAND"].isna().all()

    # 3. Saturation with use_thomas_stieber=True must leave non-brushed rows identical to bulk
    sat_ts_res = client.post(
        f"{base}/saturation", json={**sat_payload, "use_thomas_stieber": True}
    )
    assert sat_ts_res.status_code == 200, sat_ts_res.text
    swt_ts = np.array(
        [np.nan if v is None else v for v in sat_ts_res.json()["data"]["SWT"]],
        dtype=float,
    )
    outside_mask = ~in_brush.to_numpy(dtype=bool) & np.isfinite(swt_bulk)
    assert np.allclose(swt_ts[outside_mask], swt_bulk[outside_mask], atol=1e-9)

    # 4. Reset/Clear all TS curves must drop every TS mnemonic and reset thomas_stieber_enabled
    ts_curves = [
        "VSH_LAM",
        "VSH_DIS",
        "VSH_STR",
        "VSAND_DIS",
        "PHIT_SAND",
        "PHISAND_TS",
        "PHIT_TS",
        "PHIE_TS",
        "RSAND_TS",
        "RT_MOD",
        "VSH_TS",
        "TS_OOB_FLAG",
        "TS_SINGULARITY_FLAG",
    ]
    clr_res = client.post(
        f"{base}/clear_calculated",
        json={"scope": "full", "curves": ts_curves, "save": True},
    )
    assert clr_res.status_code == 200, clr_res.text
    cached_after = ws_service._get_merged_dataframe_sync(pid, "Well-TS")
    for col in ts_curves:
        assert col not in cached_after.columns


def test_workspace_thomas_stieber_excludes_coal_badhole_and_reports_oob(
    ts_workspace_client,
):
    """Coal and badhole rows must be excluded from TS calculations and OOB/singularity diagnostics surfaced."""
    client, pid, _ = ts_workspace_client
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-TS"

    res = client.post(
        f"{base}/thomas_stieber",
        json={
            "use_existing_phit_vsh": True,
            "dry_sand_poro": 0.30,
            "dry_shale_poro": 0.10,
            "exclude_coal_badhole": True,
            "save": False,
        },
    )
    assert res.status_code == 200, res.text
    body = res.json()
    summary = body["summary"]

    # Rows 0 (coal) and 1 (badhole) must be excluded and set to null
    assert summary["excluded_flag_count"] == 2
    assert summary["valid_count"] == 18
    assert body["data"]["VSH_LAM"][0] is None
    assert body["data"]["VSH_LAM"][1] is None
    assert body["data"]["PHIT_SAND"][0] is None

    # Rows 15 (below dispersed) and 16 (above structural) must trigger directional OOB metrics
    assert "TS_OOB_FLAG" in body["data"]
    assert "TS_SINGULARITY_FLAG" in body["data"]
    assert summary["oob_count"] >= 2
    assert summary["oob_below_pct"] > 0.0
    assert summary["oob_above_pct"] > 0.0
    assert summary["excluded_coal_count"] == 1
    assert summary["excluded_badhole_count"] == 1


def test_workspace_thomas_stieber_always_nullifies_coal_and_honors_client_overrides(
    ts_workspace_client,
):
    """Coal intervals must always be nullified even when exclude_coal_badhole=False, and live client flags must apply."""
    client, pid, depths = ts_workspace_client
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-TS"

    # Even with exclude_coal_badhole=False, coal row 0 must still be nullified,
    # while badhole row 1 is kept.
    res_coal_only = client.post(
        f"{base}/thomas_stieber",
        json={
            "use_existing_phit_vsh": True,
            "dry_sand_poro": 0.30,
            "dry_shale_poro": 0.10,
            "exclude_coal_badhole": False,
            "save": False,
        },
    )
    assert res_coal_only.status_code == 200, res_coal_only.text
    body_c = res_coal_only.json()
    assert body_c["summary"]["excluded_coal_count"] == 1
    assert body_c["summary"]["excluded_badhole_count"] == 0
    assert body_c["data"]["VSH_LAM"][0] is None
    assert body_c["data"]["PHIT_SAND"][0] is None
    assert body_c["data"]["RT_MOD"][0] is None
    assert body_c["data"]["VSH_LAM"][1] is not None

    # Unsaved client-side coal/tight/badhole flags must be honored immediately
    client_coal = [0.0] * len(depths)
    client_coal[4] = 1.0
    client_tight = [0.0] * len(depths)
    client_tight[5] = 1.0
    res_override = client.post(
        f"{base}/thomas_stieber",
        json={
            "use_existing_phit_vsh": True,
            "dry_sand_poro": 0.30,
            "dry_shale_poro": 0.10,
            "exclude_coal_badhole": True,
            "client_depths": [float(d) for d in depths],
            "coal_flag": client_coal,
            "tight_flag": client_tight,
            "save": False,
        },
    )
    assert res_override.status_code == 200, res_override.text
    body_o = res_override.json()
    assert body_o["data"]["VSH_LAM"][4] is None
    assert body_o["data"]["PHIT_SAND"][4] is None
    assert body_o["data"]["VSH_LAM"][5] is None
    assert body_o["summary"]["excluded_tight_count"] == 1


def test_clear_calculated_ts_preserves_unsaved_in_memory_flags(ts_workspace_client):
    """Clearing TS curves with save=True must not evict unsaved in-memory TIGHT_FLAG/COAL_FLAG curves."""
    client, pid, depths = ts_workspace_client
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-TS"

    # Inject an unsaved TIGHT_FLAG into backend cache (never persisted to DB)
    tight_df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TIGHT_FLAG": [1.0 if i == 6 else 0.0 for i in range(len(depths))],
        }
    )
    ws_service._update_in_memory_well_cache(pid, "Well-TS", tight_df)

    # Run TS, then Reset TS via clear_calculated(save=True)
    r1 = client.post(f"{base}/thomas_stieber", json={"save": False})
    assert r1.status_code == 200, r1.text
    r_clr = client.post(
        f"{base}/clear_calculated",
        json={
            "scope": "full",
            "curves": ["VSH_LAM", "PHIT_SAND", "RT_MOD"],
            "save": True,
        },
    )
    assert r_clr.status_code == 200, r_clr.text

    # Unsaved TIGHT_FLAG must still be in cache and excluded on subsequent TS run
    r2 = client.post(f"{base}/thomas_stieber", json={"save": False})
    assert r2.status_code == 200, r2.text
    assert r2.json()["data"]["VSH_LAM"][6] is None
    assert r2.json()["summary"]["excluded_tight_count"] == 1


def test_workspace_thomas_stieber_by_zone_params_and_disabled_zone_nullification(
    ts_workspace_client,
):
    """By-zone TS runs must apply per-zone endpoints, nullify disabled zones, and return by_zone KPIs."""
    client, pid, _ = ts_workspace_client
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-TS"

    # 1. Enable Zone-A, disable Zone-B -> Zone-B must be completely nullified
    r_partial = client.post(
        f"{base}/thomas_stieber",
        json={
            "use_existing_phit_vsh": True,
            "zone_params": {
                "Zone-A": {
                    "enabled": True,
                    "dry_sand_poro": 0.30,
                    "dry_shale_poro": 0.10,
                    "rsand": 20.0,
                    "rv_shale": 4.0,
                    "rh_shale": 1.5,
                    "theta": 0.0,
                },
                "Zone-B": {
                    "enabled": False,
                    "dry_sand_poro": 0.24,
                    "dry_shale_poro": 0.12,
                    "rsand": 15.0,
                    "rv_shale": 5.0,
                    "rh_shale": 2.0,
                    "theta": 10.0,
                },
            },
            "save": False,
        },
    )
    assert r_partial.status_code == 200, r_partial.text
    body = r_partial.json()
    assert body["summary"]["by_zone_mode"] is True
    assert body["summary"]["by_zone"]["Zone-A"]["enabled"] is True
    assert (
        body["summary"]["by_zone"]["Zone-A"]["valid_count"] == 8
    )  # 10 rows minus coal(0) & bh(1)
    assert body["summary"]["by_zone"]["Zone-B"]["enabled"] is False
    assert body["summary"]["by_zone"]["Zone-B"]["valid_count"] == 0
    # Zone-B rows (indices 10..19) must all be None
    assert all(v is None for v in body["data"]["VSH_LAM"][10:])
    assert all(v is None for v in body["data"]["PHIT_SAND"][10:])
    # Zone-A valid rows (indices 2..9) must be finite
    assert all(v is not None for v in body["data"]["VSH_LAM"][2:10])

    # 2. Enable both zones with distinct endpoints
    r_both = client.post(
        f"{base}/thomas_stieber",
        json={
            "use_existing_phit_vsh": True,
            "zone_params": {
                "Zone-A": {
                    "enabled": True,
                    "dry_sand_poro": 0.32,
                    "dry_shale_poro": 0.09,
                    "rsand": 22.0,
                    "rv_shale": 4.0,
                    "rh_shale": 1.5,
                    "theta": 0.0,
                },
                "Zone-B": {
                    "enabled": True,
                    "dry_sand_poro": 0.25,
                    "dry_shale_poro": 0.11,
                    "rsand": 12.0,
                    "rv_shale": 6.0,
                    "rh_shale": 2.5,
                    "theta": 15.0,
                },
            },
            "save": False,
        },
    )
    assert r_both.status_code == 200, r_both.text
    both_summary = r_both.json()["summary"]
    assert both_summary["by_zone"]["Zone-A"]["dry_sand_poro"] == pytest.approx(
        0.32, abs=1e-4
    )
    assert both_summary["by_zone"]["Zone-B"]["dry_sand_poro"] == pytest.approx(
        0.25, abs=1e-4
    )
    assert both_summary["by_zone"]["Zone-B"]["valid_count"] == 10
    assert both_summary["valid_count"] == 18


def test_workspace_thomas_stieber_triaxial_rv_rh_inversion(ts_workspace_client):
    """When triaxial RV/RH curves are present, RSAND_TS must use Hagiwara (1997) tensor inversion."""
    client, pid, depths = ts_workspace_client
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-TS"

    r0 = client.post(
        f"{base}/thomas_stieber",
        json={
            "use_existing_phit_vsh": True,
            "dry_sand_poro": 0.30,
            "dry_shale_poro": 0.10,
            "save": False,
        },
    )
    assert r0.status_code == 200, r0.text
    vlam_arr = np.array(
        [np.nan if v is None else v for v in r0.json()["data"]["VSH_LAM"]], dtype=float
    )
    rsand_true = 30.0
    rh_sh, rv_sh = 1.5, 4.0
    rh_syn = np.where(
        np.isfinite(vlam_arr),
        1.0 / (vlam_arr / rh_sh + (1.0 - vlam_arr) / rsand_true),
        np.nan,
    )
    rv_syn = np.where(
        np.isfinite(vlam_arr), vlam_arr * rv_sh + (1.0 - vlam_arr) * rsand_true, np.nan
    )
    ws_service._update_in_memory_well_cache(
        pid, "Well-TS", pd.DataFrame({"DEPTH": depths, "RV": rv_syn, "RH": rh_syn})
    )

    r1 = client.post(
        f"{base}/thomas_stieber",
        json={
            "use_existing_phit_vsh": True,
            "dry_sand_poro": 0.30,
            "dry_shale_poro": 0.10,
            "rsand": 10.0,
            "rv_shale": rv_sh,
            "rh_shale": rh_sh,
            "use_triaxial_rt": True,
            "save": False,
        },
    )
    assert r1.status_code == 200, r1.text
    body = r1.json()
    assert body["summary"]["triaxial_used"] is True
    assert body["summary"]["triaxial_rv_curve"] == "RV"
    assert body["summary"]["triaxial_rh_curve"] == "RH"
    rsand_out = np.array(
        [np.nan if v is None else v for v in body["data"]["RSAND_TS"]], dtype=float
    )
    aniso_laminated = np.isfinite(vlam_arr) & (vlam_arr > 0.10) & (vlam_arr < 0.85)
    assert aniso_laminated.any()
    assert np.allclose(rsand_out[aniso_laminated], rsand_true, rtol=1e-2)


def test_workspace_reservoir_summary_thin_bed_laminated_pay_and_hcpv(
    ts_workspace_client,
):
    """Reservoir summary must emit thin_bed_summary comparing laminated net pay & HCPV vs bulk cutoffs."""
    client, pid, _ = ts_workspace_client
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-TS"

    r_ts = client.post(
        f"{base}/thomas_stieber",
        json={
            "use_existing_phit_vsh": True,
            "dry_sand_poro": 0.30,
            "dry_shale_poro": 0.10,
            "save": False,
        },
    )
    assert r_ts.status_code == 200, r_ts.text

    r_sat = client.post(
        f"{base}/saturation",
        json={
            "method": "waxman_smits",
            "lithology_model": "ssc",
            "use_thomas_stieber": True,
            "rw_mode": "pickett",
            "rw": 0.05,
            "save": False,
        },
    )
    assert r_sat.status_code == 200, r_sat.text

    r_rs = client.post(
        f"{base}/reservoir_summary",
        json={
            "cut_offs": {"VSHALE": 0.35, "PHIT": 0.10, "SWT": 0.85},
            "include_upscaling": False,
            "include_uncertainty": False,
            "save": False,
        },
    )
    assert r_rs.status_code == 200, r_rs.text
    tb = r_rs.json().get("thin_bed_summary")
    assert tb is not None and tb["available"] is True
    assert len(tb["zones"]) >= 2
    assert tb["totals"]["ts_net_sand"] > 0.0
    assert tb["totals"]["ts_net_pay"] >= tb["totals"]["bulk_net_pay"] - 1e-6
    assert tb["totals"]["ts_hcpv"] >= tb["totals"]["bulk_hcpv"] - 1e-6


def test_vsh_phit_xplot_frontend_parity_and_zero_shale_poro():
    """vsh_phit_xplot must match frontend TS quadrilateral, Phi_s labels, and handle phi_sh=0."""
    from quick_pp.lithology.thin_beds import vsh_phit_xplot

    vsh = np.array([0.05, 0.25, 0.50, 0.85, np.nan])
    phit = np.array([0.28, 0.20, 0.16, 0.14, 0.22])
    gr = np.array([25.0, 55.0, 85.0, 120.0, 40.0])

    fig = vsh_phit_xplot(
        vsh,
        phit,
        dry_sand_poro=0.30,
        dry_shale_poro=0.10,
        color_by=gr,
        show_structural_grid=True,
    )
    ax = fig.axes[0]
    assert "Thomas-Stieber" in ax.get_title()
    assert "NPHI-RHOB" not in ax.get_title()

    texts = [t.get_text() for t in ax.texts]
    # Must contain vertex badges A, B, C, D and frontend-consistent Phi_s / Vlam labels
    for badge in ("A", "B", "C", "D"):
        assert badge in texts
    assert "Vlam 20%" in texts
    assert "Dispersed + Laminated" in texts
    assert "Structural + Laminated (or Gas/HC)" in texts
    # At t=0.2 along A(0, 0.30) -> C(0.30, 0.03), dis_y0 = 0.246 -> "Φs 25%"
    assert "Φs 25%" in texts

    legend_labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "Structural Envelope (D–B)" in legend_labels
    assert "Clay-Supported (C–B, Φe=0)" in legend_labels

    # Edge case: dry_shale_poro=0.0 must not raise ZeroDivisionError
    fig_zero = vsh_phit_xplot(
        vsh[:4],
        phit[:4],
        dry_sand_poro=0.30,
        dry_shale_poro=0.0,
        show_structural_grid=False,
    )
    assert fig_zero.axes[0].get_ylabel() == "Total Porosity PHIT (v/v)"


def test_workspace_thomas_stieber_explicit_vsh_source_selection(ts_workspace_client):
    """Explicit vsh_source must select VSH_GR, VSHALE, VCLAY, or shale-normalized VCLAY consistently."""
    client, pid, depths = ts_workspace_client
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-TS"
    n = len(depths)

    # Distinct synthetic curves on non-flagged rows (indices >= 2):
    # VCLAY = 0.30, VSHALE = 0.55 (e.g. Vclay + Vsilt), VSH_GR = 0.45
    client_depths = [float(d) for d in depths]
    vclay_vals = [0.30] * n
    vshale_vals = [0.55] * n
    vsh_gr_vals = [0.45] * n

    # 1. Missing VSH_GR when explicitly requested must fail with 400
    r_missing = client.post(
        f"{base}/thomas_stieber",
        json={"vsh_source": "vsh_gr", "save": False},
    )
    assert r_missing.status_code == 400
    assert "VSH_GR" in r_missing.json()["detail"]

    # 2. Explicit vsh_gr honors VSH_GR client override
    r_gr = client.post(
        f"{base}/thomas_stieber",
        json={
            "vsh_source": "vsh_gr",
            "client_depths": client_depths,
            "vclay": vclay_vals,
            "vshale": vshale_vals,
            "vsh_gr": vsh_gr_vals,
            "save": False,
        },
    )
    assert r_gr.status_code == 200, r_gr.text
    b_gr = r_gr.json()
    assert b_gr["summary"]["vsh_source_requested"] == "vsh_gr"
    assert b_gr["summary"]["vsh_source_used"] == "VSH_GR"
    assert np.isclose(b_gr["data"]["VSH_TS"][3], 0.45, atol=1e-4)

    # 3. Explicit vshale uses VSHALE (SSC Vclay + Vsilt)
    r_vsh = client.post(
        f"{base}/thomas_stieber",
        json={
            "vsh_source": "vshale",
            "client_depths": client_depths,
            "vclay": vclay_vals,
            "vshale": vshale_vals,
            "vsh_gr": vsh_gr_vals,
            "save": False,
        },
    )
    assert r_vsh.status_code == 200, r_vsh.text
    b_vsh = r_vsh.json()
    assert b_vsh["summary"]["vsh_source_used"] == "VSHALE"
    assert np.isclose(b_vsh["data"]["VSH_TS"][3], 0.55, atol=1e-4)

    # 4. Explicit vclay uses raw VCLAY
    r_vcl = client.post(
        f"{base}/thomas_stieber",
        json={
            "vsh_source": "vclay",
            "client_depths": client_depths,
            "vclay": vclay_vals,
            "vshale": vshale_vals,
            "vsh_gr": vsh_gr_vals,
            "save": False,
        },
    )
    assert r_vcl.status_code == 200, r_vcl.text
    b_vcl = r_vcl.json()
    assert b_vcl["summary"]["vsh_source_used"] == "VCLAY"
    assert np.isclose(b_vcl["data"]["VSH_TS"][3], 0.30, atol=1e-4)

    # 5. Explicit vclay_norm scales VCLAY / vclay_shale_endpoint (0.30 / 0.60 = 0.50)
    r_norm = client.post(
        f"{base}/thomas_stieber",
        json={
            "vsh_source": "vclay_norm",
            "vclay_shale_endpoint": 0.60,
            "client_depths": client_depths,
            "vclay": vclay_vals,
            "vshale": vshale_vals,
            "save": False,
        },
    )
    assert r_norm.status_code == 200, r_norm.text
    b_norm = r_norm.json()
    assert b_norm["summary"]["vsh_source_used"] == "VCLAY_NORM"
    assert np.isclose(b_norm["summary"]["vclay_shale_endpoint_used"], 0.60, atol=1e-4)
    assert np.isclose(b_norm["data"]["VSH_TS"][3], 0.50, atol=1e-4)

    # 6. Auto prioritizes VSH_GR -> VSHALE -> VCLAY
    r_auto = client.post(
        f"{base}/thomas_stieber",
        json={
            "vsh_source": "auto",
            "client_depths": client_depths,
            "vclay": vclay_vals,
            "vshale": vshale_vals,
            "vsh_gr": vsh_gr_vals,
            "save": False,
        },
    )
    assert r_auto.status_code == 200, r_auto.text
    b_auto = r_auto.json()
    assert b_auto["summary"]["vsh_source_used"] == "VSH_GR"
    assert np.isclose(b_auto["data"]["VSH_TS"][3], 0.45, atol=1e-4)
