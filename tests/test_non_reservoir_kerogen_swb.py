"""Tests for industry-standard non-reservoir treatment:
1. Kerogen volume (VKERO) & Peters-Cassa source rock flagging with clean-sand shale gate.
2. Exact kerogen matrix & stripped-log porosity closure.
3. Physical Dual-Water clay-bound water floor (SWT >= SWB) & HCPV conservation.
4. End-to-end workspace API flow (/source_rock -> /porosity -> /saturation).
5. Static geomodel handover curve conditioning (*_MOD) preserving raw CPI curves.
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quick_pp.app.backend.main import app
from quick_pp.deliverables.static_model import (
    condition_curves_for_geomodel,
    select_clean_cpi_columns,
)
from quick_pp.porosity import (
    density_porosity,
    kerogen_corrected_density_porosity,
    kerogen_strip_logs,
)
from quick_pp.saturation import enforce_swb_floor, swe_from_swt
from quick_pp.source_rock import estimate_kerogen_volume, flag_source_rock


def test_estimate_kerogen_volume_and_source_rock_flag_shale_gate():
    """VKERO matches Vernik-Landis mass balance and gates out clean HC sands and coal seams."""
    toc = np.array([5.0, 4.5, 5.0, 0.8])
    rhob = np.array([2.35, 2.25, 1.45, 2.55])
    vsh = np.array(
        [0.85, 0.08, 0.05, 0.90]
    )  # sample 0: organic shale; 1: clean HC sand; 2: coal; 3: lean shale
    coal = np.array([False, False, True, False])

    vkero = estimate_kerogen_volume(
        toc,
        rhob,
        rho_kerogen=1.20,
        k_oc=0.80,
        vshale=vsh,
        vsh_min=0.40,
        toc_min=1.0,
        coal_mask=coal,
    )
    expected_shale = ((5.0 / 100.0) / 0.80) * (2.35 / 1.20)
    assert vkero[0] == pytest.approx(expected_shale, rel=1e-6)
    assert vkero[1] == 0.0, (
        "Clean HC sand must not be assigned solid kerogen from Passey TOC"
    )
    assert vkero[2] == 0.0, "Coal seam must be excluded (tracked via VCOAL)"
    assert vkero[3] == 0.0, "Lean shale below toc_min must have VKERO = 0"

    sr_flag = flag_source_rock(
        toc, vshale=vsh, toc_cutoff=2.0, vsh_min=0.40, coal_mask=coal
    )
    assert sr_flag.tolist() == [1, 0, 0, 0]


def test_kerogen_corrected_density_porosity_and_strip_logs_exact_identity():
    """Bulk-volume kerogen density closure equals kerogen-stripped log porosity * (1 - VKERO)."""
    rhob = np.array([2.30, 2.40, 2.28])
    nphi = np.array([0.38, 0.32, 0.22])
    rho_ma_inorg = np.array([2.70, 2.70, 2.65])
    vkero = np.array([0.10, 0.05, 0.0])
    rho_fl = 1.0
    rho_ker = 1.20

    phid_corr, rho_ma_eff = kerogen_corrected_density_porosity(
        rhob, rho_ma_inorg, vkero, rho_fluid=rho_fl, rho_kerogen=rho_ker
    )
    phid_raw = density_porosity(rhob, rho_ma_inorg, rho_fl)

    # Exact mass balance: rhob == (1 - phid - vkero)*rho_ma_inorg + vkero*rho_ker + phid*rho_fl
    rhob_rebuilt = (
        (1.0 - phid_corr - vkero) * rho_ma_inorg + vkero * rho_ker + phid_corr * rho_fl
    )
    np.testing.assert_allclose(rhob_rebuilt, rhob, atol=1e-12)

    # Effective matrix density reproduces exact same density porosity
    phid_from_eff = density_porosity(rhob, rho_ma_eff, rho_fl)
    np.testing.assert_allclose(phid_from_eff, phid_corr, atol=1e-10)

    # Kerogen stripping identity: density_porosity(rhob_inorg, rho_ma_inorg) * (1 - vkero) == phid_corr
    rhob_inorg, _, scale = kerogen_strip_logs(rhob, nphi, vkero, rho_kerogen=rho_ker)
    phid_stripped = density_porosity(rhob_inorg, rho_ma_inorg, rho_fl) * scale
    np.testing.assert_allclose(phid_stripped, phid_corr, atol=1e-12)

    # Organic samples see lower PHID; zero-kerogen sand is strictly unchanged
    assert phid_corr[0] < phid_raw[0] - 0.05
    assert phid_corr[2] == pytest.approx(phid_raw[2], abs=1e-12)


def test_enforce_swb_floor_conserves_hcpv_across_total_and_effective_bases():
    """SWT >= SWB guarantees PHIT*(1-SWT) == PHIE*(1-SWE) and floors pure shales at SWT=1.0."""
    phit = np.array([0.24, 0.20, 0.16, 0.14])
    phie = np.array([0.24, 0.15, 0.04, 0.00])  # SWB = [0.0, 0.25, 0.75, 1.0]
    raw_swt = np.array([0.22, 0.40, 0.30, 0.35])  # samples 2 & 3 violate SWT < SWB!

    floored = enforce_swb_floor(raw_swt, phit, phie)
    assert floored[0] == pytest.approx(0.22, abs=1e-12)  # clean sand untouched
    assert floored[1] == pytest.approx(
        0.40, abs=1e-12
    )  # shaly pay (SWT > SWB) untouched
    assert floored[2] == pytest.approx(
        0.75, abs=1e-12
    )  # floored at SWB = 1 - 0.04/0.16
    assert floored[3] == pytest.approx(
        1.00, abs=1e-12
    )  # pure shale (PHIE=0) floored at 1.0

    swe = swe_from_swt(floored, phit, phie)
    hcpv_total = phit * (1.0 - floored)
    hcpv_eff = phie * (1.0 - swe)
    np.testing.assert_allclose(hcpv_total, hcpv_eff, atol=1e-12)

    # Sub-1-p.u. noise porosity in shales must not amplify tiny SWT noise into SWE = 0.0 spikes
    phit_sh = np.array([0.12, 0.12, 0.12])
    phie_sh = np.array([0.000, 0.002, 0.008])
    swt_noisy = np.array([0.96, 0.96, 0.96])
    floored_sh = enforce_swb_floor(swt_noisy, phit_sh, phie_sh)
    swe_sh = swe_from_swt(floored_sh, phit_sh, phie_sh)
    np.testing.assert_allclose(floored_sh, [1.0, 1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(swe_sh, [1.0, 1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(
        phit_sh * (1.0 - floored_sh), phie_sh * (1.0 - swe_sh), atol=1e-12
    )


def test_workspace_end_to_end_organic_shale_vs_oil_sand(monkeypatch):
    """End-to-end /source_rock -> /porosity -> /saturation mirrors well 2-5-13 behavior."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from quick_pp.app.backend.services import database as db_service
    from quick_pp.app.backend.services import workspace as ws_service
    from quick_pp.app.backend.utils import auth as auth_mod
    from quick_pp.app.backend.utils import db as utils_db
    from quick_pp.database.models import Base
    from quick_pp.database.objects import Project, Well

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()

    proj = Project(db_session=session, name="NonResBestPracticeProj")
    proj.save()
    pid = proj.project_id

    # 30 samples: 0..9 organic source shale (high VCLAY, high RT, slow DT, low RHOB),
    # 10..19 clean oil sand (low VCLAY, high RT), 20..29 lean water shale (baseline).
    n = 30
    depths = np.linspace(11800.0, 12100.0, n)
    vclay = np.concatenate([np.full(10, 0.85), np.full(10, 0.05), np.full(10, 0.90)])
    vsand = 1.0 - vclay
    rhob = np.concatenate([np.full(10, 2.30), np.full(10, 2.26), np.full(10, 2.52)])
    nphi = np.concatenate([np.full(10, 0.38), np.full(10, 0.24), np.full(10, 0.30)])
    dtc = np.concatenate([np.full(10, 110.0), np.full(10, 82.0), np.full(10, 80.0)])
    rt = np.concatenate([np.full(10, 18.0), np.full(10, 35.0), np.full(10, 2.0)])
    gr = np.concatenate([np.full(10, 130.0), np.full(10, 25.0), np.full(10, 125.0)])

    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "TVDSS": depths,
            "WELL_NAME": ["Well-2-5-13"] * n,
            "GR": gr,
            "RHOB": rhob,
            "NPHI": nphi,
            "DTC": dtc,
            "RT": rt,
            "VCLAY": vclay,
            "VSAND": vsand,
            "VSHALE": vclay,
        }
    )
    well = Well(db_session=session, project_id=pid, name="Well-2-5-13", uwi="2-5-13")
    well.save()
    proj.update_data(df)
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
    monkeypatch.setattr(ws_service, "get_db", lambda: DummyCtx(session))
    monkeypatch.setattr(auth_mod, "get_db", lambda: DummyCtx(session))
    monkeypatch.setattr(auth_mod, "bootstrap_default_admin", lambda: None)
    monkeypatch.setattr(utils_db, "get_db", lambda: DummyCtx(session))
    ws_service.invalidate_well_cache(project_id=pid)

    client = TestClient(app)

    # 1. Source Rock / TOC (Passey sonic)
    r_sr = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-2-5-13/source_rock",
        json={
            "porosity_type": "sonic",
            "r_baseline": 2.0,
            "poro_baseline": 80.0,
            "lom": 10.5,
            "save": True,
        },
    )
    assert r_sr.status_code == 200, r_sr.text
    sr_data = r_sr.json()["data"]
    vkero_sr = np.array(sr_data["VKERO"], dtype=float)
    sr_flag = np.array(sr_data["SOURCE_ROCK_FLAG"], dtype=float)
    # Organic shale flagged & positive VKERO; clean oil sand untouched (VKERO=0, flag=0)
    assert np.all(sr_flag[:10] == 1)
    assert np.all(vkero_sr[:10] > 0.05)
    assert np.all(sr_flag[10:20] == 0)
    assert np.all(vkero_sr[10:20] == 0.0)

    # 2. Porosity: compare with vs without kerogen correction
    r_poro_raw = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-2-5-13/porosity",
        json={
            "method": "den",
            "lithology_model": "sand_shale",
            "apply_kerogen_correction": False,
            "save": False,
        },
    )
    assert r_poro_raw.status_code == 200, r_poro_raw.text
    phit_no_ker = np.array(r_poro_raw.json()["data"]["PHIT"], dtype=float)

    r_poro_ker = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-2-5-13/porosity",
        json={
            "method": "den",
            "lithology_model": "sand_shale",
            "apply_kerogen_correction": True,
            "save": True,
        },
    )
    assert r_poro_ker.status_code == 200, r_poro_ker.text
    poro_payload = r_poro_ker.json()
    assert poro_payload["kerogen_correction"]["applied"] is True
    phit_ker = np.array(poro_payload["data"]["PHIT"], dtype=float)
    phie_ker = np.array(poro_payload["data"]["PHIE"], dtype=float)

    # Organic shale PHIT drops substantially; clean oil sand PHIT is identical
    assert np.all(phit_ker[:10] < phit_no_ker[:10] - 0.04)
    np.testing.assert_allclose(phit_ker[10:20], phit_no_ker[10:20], atol=1e-9)

    # 3. Saturation with SWB floor + source-rock pay exclusion
    r_sat = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-2-5-13/saturation",
        json={
            "method": "archie",
            "rw_mode": "pickett",
            "rw": 0.06,
            "a": 1.0,
            "m": 2.0,
            "n": 2.0,
            "enforce_swb_floor": True,
            "exclude_source_rock_pay": True,
            "save": False,
        },
    )
    assert r_sat.status_code == 200, r_sat.text
    sat_data = r_sat.json()["data"]
    swt_out = np.array(sat_data["SWT"], dtype=float)
    swe_out = np.array(sat_data["SWE"], dtype=float)
    swb_expected = np.where(
        phit_ker > 1e-6, np.clip(1.0 - phie_ker / phit_ker, 0.0, 1.0), 1.0
    )
    hc_flag = np.array(sat_data["HC_FLAG"], dtype=float)
    fluid_types = sat_data["FLUID_TYPE"]

    # Every sample honors SWT >= SWB and exact HCPV conservation
    assert np.all(swt_out >= swb_expected - 1e-6)
    np.testing.assert_allclose(
        phit_ker * (1.0 - swt_out), phie_ker * (1.0 - swe_out), atol=1e-6
    )
    # Organic shale is NON_RESERVOIR with HC_FLAG = 0
    assert np.all(hc_flag[:10] == 0)
    assert all(ft == "NON_RESERVOIR" for ft in fluid_types[:10])
    # Clean oil sand remains OIL pay with low SWT
    assert np.all(swt_out[10:20] < 0.35)
    assert np.all(hc_flag[10:20] == 1)


def test_condition_curves_for_geomodel_preserves_raw_and_conditions_mod():
    """Geomodel handover adds conditioned *_MOD curves while keeping raw CPI logs untouched."""
    df = pd.DataFrame(
        {
            "DEPTH": [1000.0, 1001.0, 1002.0, 1003.0],
            "VSHALE": [0.85, 0.10, 0.55, 0.05],
            "PHIT": [0.14, 0.24, 0.12, 0.00],
            "PHIE": [0.02, 0.22, 0.05, 0.00],
            "SWT": [0.55, 0.25, 0.45, 1.00],
            "SWE": [0.20, 0.18, 0.30, 1.00],
            "PERM": [0.5, 250.0, 2.0, 0.001],
            "SOURCE_ROCK_FLAG": [1, 0, 1, 0],
            "COAL_FLAG": [0, 0, 0, 1],
        }
    )

    # Clip mode
    cond = condition_curves_for_geomodel(
        df,
        cutoffs={"VSHALE": 0.50, "PHIT": 0.08},
        poro_sat_basis="TOTAL",
        non_res_mode="clip",
    )
    # Raw diagnostic curves are strictly untouched
    np.testing.assert_allclose(cond["SWT"].to_numpy(), df["SWT"].to_numpy())
    np.testing.assert_allclose(cond["PHIE"].to_numpy(), df["PHIE"].to_numpy())

    # Sample 1 is reservoir; samples 0 (shale+SR), 2 (SR), 3 (coal) are non-reservoir
    assert cond["NON_RES_FLAG"].tolist() == [1, 0, 1, 1]
    assert cond["SWT_MOD"].tolist() == pytest.approx([1.0, 0.25, 1.0, 1.0])
    assert cond["SWE_MOD"].tolist() == pytest.approx([1.0, 0.18, 1.0, 1.0])
    assert cond["PHIE_MOD"].tolist() == pytest.approx([0.0, 0.22, 0.0, 0.0])
    assert cond["PERM_MOD"].tolist() == pytest.approx([0.0, 250.0, 0.0, 0.0])
    # PHIT_MOD keeps shale total bound-water porosity (samples 0 & 2) and zeroes coal (sample 3)
    assert cond["PHIT_MOD"].tolist() == pytest.approx([0.14, 0.24, 0.12, 0.0])

    clean_cols = select_clean_cpi_columns(cond, poro_sat_basis="TOTAL")
    for expected in (
        "SWT",
        "SWT_MOD",
        "PHIE_MOD",
        "PERM_MOD",
        "NON_RES_FLAG",
        "SOURCE_ROCK_FLAG",
    ):
        assert expected in clean_cols

    # Null mode (facies-constrained upscaling)
    cond_null = condition_curves_for_geomodel(
        df,
        cutoffs={"VSHALE": 0.50, "PHIT": 0.08},
        poro_sat_basis="TOTAL",
        non_res_mode="null",
    )
    assert np.isnan(cond_null.loc[0, "SWT_MOD"])
    assert np.isnan(cond_null.loc[2, "PHIE_MOD"])
    assert cond_null.loc[1, "SWT_MOD"] == pytest.approx(0.25)
