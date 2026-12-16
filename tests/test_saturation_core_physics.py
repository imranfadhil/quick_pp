"""Unit and integration tests for core saturation & shale-porosity physics fixes."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quick_pp.app.backend.main import app
from quick_pp.porosity import estimate_shale_porosity, estimate_shale_porosity_trend
from quick_pp.saturation import (
    archie_saturation,
    calibrate_water_leg_m,
    dual_water_saturation,
    estimate_b_waxman_smits,
    estimate_m_star,
    estimate_qv,
    estimate_qv_from_swb,
    estimate_rwb,
    estimate_shale_resistivity,
    estimate_swb,
    halite_saturated_rw,
    normalized_waxman_smits_saturation,
)
from quick_pp.uncertainty import run_log_uncertainty


def test_estimate_shale_porosity_smooth_across_gas_sand_and_compaction_trend():
    """PHIT_SH tracks shale compaction smoothly and does not jump at NPHI <= PHID gas crossover."""
    n = 90
    # Upper shale (0..29, phit~0.14), clean gas sand (30..59, NPHI < PHID), lower shale (60..89, phit~0.10)
    vsh = np.concatenate([np.full(30, 0.85), np.full(30, 0.05), np.full(30, 0.90)])
    phid = np.concatenate([np.full(30, 0.14), np.full(30, 0.24), np.full(30, 0.10)])
    nphi = np.concatenate([np.full(30, 0.36), np.full(30, 0.12), np.full(30, 0.30)])

    phit_sh = estimate_shale_porosity(
        nphi, phid, vshale=vsh, rho_dry_clay=2.71, rho_wet_clay=2.45, rho_fluid=1.0
    )

    assert phit_sh.shape == (n,)
    # Upper and lower shales follow their actual total porosities
    assert np.allclose(phit_sh[:25], 0.14, atol=0.01)
    assert np.allclose(phit_sh[65:], 0.10, atol=0.01)
    # Across the gas sand (where NPHI < PHID), PHIT_SH smoothly interpolates between 0.14 and 0.10
    assert np.all((phit_sh[30:60] >= 0.095) & (phit_sh[30:60] <= 0.145))
    assert np.max(np.abs(np.diff(phit_sh))) < 0.02


def test_estimate_shale_porosity_wet_clay_endpoint_fallback_in_clean_zone():
    """When a filtered interval contains no shale beds, fall back to the wet-clay density endpoint."""
    n = 30
    vsh = np.full(n, 0.05)
    phid = np.full(n, 0.22)
    nphi = np.full(n, 0.18)

    rho_dry, rho_wet, rho_fl = 2.71, 2.42, 1.0
    expected = (rho_dry - rho_wet) / (rho_dry - rho_fl)
    phit_sh = estimate_shale_porosity(
        nphi,
        phid,
        vshale=vsh,
        rho_dry_clay=rho_dry,
        rho_wet_clay=rho_wet,
        rho_fluid=rho_fl,
    )
    assert np.allclose(phit_sh, expected, atol=1e-6)
    # Scalar support on estimate_shale_porosity_trend
    assert estimate_shale_porosity_trend(rho_wet, rho_dry, rho_fl) == pytest.approx(
        expected
    )


def test_estimate_b_waxman_smits_non_negative_at_cold_temperatures():
    """Juhasz B must never go negative or blow up at cold temperatures / fresh water."""
    b_cold = estimate_b_waxman_smits(
        np.array([2.0, 5.0, 5.5]), np.array([0.5, 5.0, 20.0])
    )
    assert np.all(np.isfinite(b_cold))
    assert np.all(b_cold >= 0.0)

    # Normal reservoir temperature matches Juhasz (1981) exactly
    t_res, rw_res = 75.0, 0.05
    expected = (-1.28 + 0.225 * t_res - 0.0004059 * t_res**2) / (
        1.0 + (0.045 * t_res - 0.27) * (rw_res**1.23)
    )
    assert estimate_b_waxman_smits(t_res, rw_res) == pytest.approx(expected, rel=1e-9)


def test_normalized_waxman_smits_limits_and_shaly_correction():
    """Normalized WS reduces to Archie in clean sand, Sw=1 in pure shale, and Sw < Archie in shaly pay."""
    rw = 0.05
    phit_sh = 0.15
    rsh = 1.5
    a, m, n = 0.81, 2.0, 2.0

    # 1. Clean sand (Vsh = 0) == Archie
    rt_clean = np.array([2.0, 10.0, 50.0])
    phi_clean = np.array([0.20, 0.22, 0.25])
    sw_nws = normalized_waxman_smits_saturation(
        rt_clean,
        rw,
        phi_clean,
        vshale=np.zeros(3),
        phit_shale=phit_sh,
        rt_shale=rsh,
        a=a,
        m=m,
        n=n,
    )
    sw_arch = archie_saturation(rt_clean, rw, phi_clean, a=a, m=m, n=n)
    assert np.allclose(sw_nws, sw_arch, atol=1e-4)

    # 2. Pure 100%-water shale (Vsh=1, phi=phit_sh, Rt=Rsh) -> Sw = 1.0
    sw_shale = normalized_waxman_smits_saturation(
        np.array([rsh]),
        rw,
        np.array([phit_sh]),
        vshale=np.array([1.0]),
        phit_shale=phit_sh,
        rt_shale=rsh,
        a=a,
        m=m,
        n=n,
    )
    assert sw_shale[0] == pytest.approx(1.0, abs=1e-4)

    # 3. Shaly hydrocarbon sand -> Normalized WS predicts lower Sw than Archie
    sw_nws_shaly = normalized_waxman_smits_saturation(
        np.array([8.0]),
        rw,
        np.array([0.20]),
        vshale=np.array([0.30]),
        phit_shale=phit_sh,
        rt_shale=rsh,
        a=1.0,
        m=2.0,
        n=2.0,
    )
    sw_arch_shaly = archie_saturation(
        np.array([8.0]), rw, np.array([0.20]), a=1.0, m=2.0, n=2.0
    )
    assert sw_nws_shaly[0] < sw_arch_shaly[0] - 0.03


def test_calibrate_water_leg_m_waxman_smits_recovers_true_m_star():
    """Inverting apparent Archie m in a shaly water leg via Waxman-Smits recovers intrinsic m*."""
    n = 50
    phit = np.linspace(0.14, 0.28, n)
    vclay_bulk = np.linspace(0.30, 0.05, n)
    rw = 0.06
    a = 0.81
    true_m_star = 2.05
    B = estimate_b_waxman_smits(65.0, rw)
    qv = estimate_qv(vclay_bulk, phit, rho_clay=2.71, cec_clay=0.15)

    # Forward Waxman-Smits at Sw = 1: Ro = a * Rw / (phi^m* * (1 + B * Qv * Rw))
    rt = a * rw / ((phit**true_m_star) * (1.0 + B * qv * rw))

    # Naive Archie inversion in shaly water leg underestimates m
    archie_cal = calibrate_water_leg_m(rt=rt, rw=rw, phit=phit, method="archie", a=a)
    assert archie_cal["mean_m"] < true_m_star - 0.05

    # Waxman-Smits water-leg inversion recovers true intrinsic m*
    ws_cal = calibrate_water_leg_m(
        rt=rt, rw=rw, phit=phit, method="waxman_smits", a=a, b_parameter=B, qv=qv
    )
    assert ws_cal["count"] == n
    assert ws_cal["mean_m"] == pytest.approx(true_m_star, abs=1e-4)
    # Direct estimate_m_star agrees
    m_app = np.log(a * rw / rt) / np.log(phit)
    assert np.allclose(estimate_m_star(m_app, B, qv, rw, phit), true_m_star, atol=1e-6)


def test_workspace_saturation_core_physics_end_to_end(monkeypatch):
    """Verify workspace saturation uses clean m as m*, bulk VCLAY for Qv, and Normalized WS for qvn."""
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

    proj = Project(db_session=session, name="CorePhysicsProj")
    proj.save()
    pid = proj.project_id

    # Create a synthetic well with upper shale, shaly hydrocarbon sand, and lower shale
    depths = np.linspace(1500.0, 1529.0, 30)
    nphi = np.concatenate([np.full(10, 0.36), np.full(10, 0.24), np.full(10, 0.34)])
    rhob = np.concatenate([np.full(10, 2.48), np.full(10, 2.30), np.full(10, 2.50)])
    gr = np.concatenate([np.full(10, 110.0), np.full(10, 45.0), np.full(10, 115.0)])
    rt = np.concatenate([np.full(10, 1.5), np.full(10, 12.0), np.full(10, 1.4)])
    # Matrix-normalized VCLAY (sum of minerals = 1.0)
    vclay_mat = np.concatenate(
        [np.full(10, 0.85), np.full(10, 0.35), np.full(10, 0.90)]
    )
    vsand_mat = 1.0 - vclay_mat
    phit = np.concatenate([np.full(10, 0.13), np.full(10, 0.22), np.full(10, 0.12)])
    phit_sh = np.full(30, 0.125)
    phie = np.clip(phit - vclay_mat * (1.0 - phit) * phit_sh, 0.0, phit)

    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "WELL_NAME": ["Well-Phys"] * 30,
            "NPHI": nphi,
            "RHOB": rhob,
            "GR": gr,
            "RT": rt,
            "VCLAY": vclay_mat,
            "VSAND": vsand_mat,
            "VSHALE": vclay_mat,
            "PHIT": phit,
            "PHIE": phie,
            "PHIT_SH": phit_sh,
        }
    )
    well = Well(db_session=session, project_id=pid, name="Well-Phys", uwi="PHYS-1")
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

    # 1. CEC mode with continuous Tixier m: m* == m_calc (no cancellation) and SWT_WAXMAN < SWT_ARCHIE
    r_cec = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-Phys/saturation",
        json={
            "method": "waxman_smits",
            "qv_method": "cec",
            "cec_clay": 0.20,
            "rho_dry_clay": 2.71,
            "water_salinity": 35000.0,
            "apply_continuous_m": True,
            "continuous_m_model": "tixier",
            "save": False,
        },
    )
    assert r_cec.status_code == 200, r_cec.text
    d_cec = r_cec.json()["data"]
    m_calc = np.array(d_cec["M_CALC"], dtype=float)
    m_star = np.array(d_cec["M_STAR"], dtype=float)
    qv_out = np.array(d_cec["QVN"], dtype=float)
    sw_arch = np.array(d_cec["SWT_ARCHIE"], dtype=float)
    sw_ws = np.array(d_cec["SWT_WAXMAN"], dtype=float)

    # m* equals clean m_calc (no artificial inflation)
    assert np.allclose(m_star, m_calc, atol=1e-6)
    # Qv uses bulk dry clay Vcld = Vclay_mat * (1 - PHIT)
    expected_qv = (vclay_mat * (1.0 - phit)) * 2.71 * 0.20 / phit
    assert np.allclose(qv_out, expected_qv, rtol=1e-5)
    # In shaly pay sand (rows 10..19), WS gives genuinely lower Sw than Archie
    assert np.all(sw_ws[10:20] < sw_arch[10:20] - 0.02)

    # 2. m_slope override still adjusts m* linearly with bulk Vclay/PHIT
    r_slope = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-Phys/saturation",
        json={
            "method": "waxman_smits",
            "qv_method": "cec",
            "m": 1.9,
            "m_slope": 0.15,
            "water_salinity": 35000.0,
            "save": False,
        },
    )
    assert r_slope.status_code == 200, r_slope.text
    m_star_slope = np.array(r_slope.json()["data"]["M_STAR"], dtype=float)
    expected_m_slope = np.clip(1.9 + 0.15 * (vclay_mat * (1.0 - phit) / phit), 1.0, 4.0)
    assert np.allclose(m_star_slope, expected_m_slope, atol=1e-5)

    # 3. Qvn mode uses Normalized Waxman-Smits (sensitive to rsh, Qvn in [0, 1])
    r_qvn_low_rsh = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-Phys/saturation",
        json={
            "method": "waxman_smits",
            "qv_method": "qvn",
            "rsh": 1.0,
            "water_salinity": 35000.0,
            "save": False,
        },
    )
    r_qvn_high_rsh = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-Phys/saturation",
        json={
            "method": "waxman_smits",
            "qv_method": "qvn",
            "rsh": 4.0,
            "water_salinity": 35000.0,
            "save": False,
        },
    )
    assert r_qvn_low_rsh.status_code == 200 and r_qvn_high_rsh.status_code == 200
    d_qvn_lo = r_qvn_low_rsh.json()["data"]
    d_qvn_hi = r_qvn_high_rsh.json()["data"]
    qvn_vals = np.array(d_qvn_lo["QVN"], dtype=float)
    assert np.all((qvn_vals >= 0.0) & (qvn_vals <= 1.0))
    # Lower Rsh -> stronger excess clay conductivity -> lower Sw in shaly pay sand
    sw_lo = np.array(d_qvn_lo["SWT_WAXMAN"], dtype=float)
    sw_hi = np.array(d_qvn_hi["SWT_WAXMAN"], dtype=float)
    assert np.all(sw_lo[10:20] < sw_hi[10:20] - 0.02)


def test_dual_water_saturation_physics_limits_and_general_n():
    """Dual Water matches Archie in clean sand, 1.0 in pure shale, handles Rwb < Rw, Rwb > Rw, n != 2, and scalars."""
    rw = 0.08
    phit_sh = 0.15
    rsh = 2.0
    a, m = 1.0, 1.9
    rwb_sh = estimate_rwb(method="shale", phit_sh=phit_sh, rsh=rsh, a=a, m=m)
    assert rwb_sh == pytest.approx((phit_sh**m) * rsh / a, rel=1e-9)

    # 1. Clean sand (Swb = 0) reduces identically to Archie for n=2 and n!=2
    rt_clean = np.array([2.0, 10.0, 40.0])
    phi_clean = np.array([0.20, 0.22, 0.25])
    for n_val in (1.7, 2.0, 2.3):
        sw_dw = dual_water_saturation(
            rt_clean, rw, phi_clean, a=a, m=m, n=n_val, swb=0.0, rwb=rwb_sh
        )
        sw_arch = archie_saturation(rt_clean, rw, phi_clean, a=a, m=m, n=n_val)
        assert np.allclose(sw_dw, sw_arch, atol=1e-6)

    # 2. Pure 100%-water shale (Swb=1, phit=phit_sh, Rt=Rsh) -> Swt = 1.0
    for n_val in (1.8, 2.0, 2.2):
        sw_shale = dual_water_saturation(
            rsh, rw, phit_sh, a=a, m=m, n=n_val, swb=1.0, rwb=rwb_sh
        )
        assert isinstance(sw_shale, float)
        assert sw_shale == pytest.approx(1.0, abs=1e-6)

    # 3. Shaly hydrocarbon sand (Rwb < Rw) -> Swt_DW < Swt_Archie and exact conductivity closure
    rt_shaly = np.array([3.5, 6.0, 12.0])
    phi_shaly = np.array([0.20, 0.22, 0.24])
    swb_shaly = np.array([0.35, 0.25, 0.15])
    for n_val in (1.8, 2.0, 2.2):
        sw_dw = dual_water_saturation(
            rt_shaly, rw, phi_shaly, a=a, m=m, n=n_val, swb=swb_shaly, rwb=rwb_sh
        )
        sw_arch = archie_saturation(rt_shaly, rw, phi_shaly, a=a, m=m, n=n_val)
        assert np.all(sw_dw < sw_arch - 0.01)
        assert np.all((sw_dw >= swb_shaly) & (sw_dw < 1.0))
        ct_recon = (phi_shaly**m / a) * (
            (sw_dw**n_val) / rw
            + swb_shaly * (1.0 / rwb_sh - 1.0 / rw) * (sw_dw ** (n_val - 1.0))
        )
        assert np.allclose(ct_recon, 1.0 / rt_shaly, rtol=1e-6)

    # 4. Salinity-reversal regime (Rwb > Rw): strictly monotonic, NOT pinned to 1.0!
    rwb_high = 0.15
    for n_val in (1.8, 2.0, 2.2):
        sw_rev = dual_water_saturation(
            np.array([15.0, 30.0, 80.0]),
            rw,
            np.array([0.22, 0.22, 0.22]),
            a=a,
            m=m,
            n=n_val,
            swb=0.25,
            rwb=rwb_high,
        )
        sw_arch_rev = archie_saturation(
            np.array([15.0, 30.0, 80.0]),
            rw,
            np.array([0.22, 0.22, 0.22]),
            a=a,
            m=m,
            n=n_val,
        )
        assert np.all(np.isfinite(sw_rev))
        assert np.all((sw_rev > sw_arch_rev) & (sw_rev < 1.0))
        # Monotonically decreasing with increasing Rt
        assert sw_rev[0] > sw_rev[1] > sw_rev[2]

    # 5. High-Rt sample below bound-water conductivity floor stays smooth & matches pure bound-water Archie
    rt_ultra = 1e4
    sw_ultra = dual_water_saturation(
        rt_ultra, rw, 0.20, a=1.0, m=2.0, n=2.0, swb=0.40, rwb=rwb_high
    )
    expected_bound = np.sqrt((1.0 * rwb_high) / (0.20**2 * rt_ultra))
    assert sw_ultra == pytest.approx(expected_bound, rel=1e-6)

    # 6. Invalid inputs return NaN (not a fabricated Sw = 1.0) without crashing on arrays or scalars
    assert np.isnan(dual_water_saturation(0.0, rw, 0.2, 1.0, 2.0, 2.0, 0.2, 0.05))
    assert np.isnan(dual_water_saturation(10.0, -0.1, 0.2, 1.0, 2.0, 2.0, 0.2, 0.05))
    sw_inv = dual_water_saturation(
        np.array([10.0, np.nan, -5.0]),
        rw,
        np.array([0.2, 0.2, 0.0]),
        1.0,
        2.0,
        2.0,
        0.2,
        0.05,
    )
    assert sw_inv[0] < 0.6 and np.isnan(sw_inv[1]) and np.isnan(sw_inv[2])

    # 7. Hardened estimate_swb and temperature-shifted estimate_rwb
    assert estimate_swb(0.0, 0.5, 0.2) == 1.0
    assert estimate_swb(0.20, 0.50, 0.20) == pytest.approx(0.50)
    assert estimate_swb(0.10, 1.0, 0.30) == 1.0
    rwb_25 = estimate_rwb(method="clavier_temp", temp_c=25.0)
    rwb_110 = estimate_rwb(method="clavier_temp", temp_c=110.0)
    assert rwb_25 == pytest.approx(0.146, rel=1e-6)
    assert 0.04 < rwb_110 < 0.06


def test_calibrate_water_leg_m_dual_water_recovers_true_m0():
    """Dual Water water-leg inversion recovers exact intrinsic m0 in a shaly water leg."""
    n = 40
    phit = np.linspace(0.12, 0.28, n)
    swb = np.linspace(0.45, 0.05, n)
    rw = 0.07
    rwb = 0.045
    a = 1.0
    true_m0 = 1.95

    # Forward Dual Water at Swt = 1: Ct = (phit^m0 / a) * [(1 - swb)/rw + swb/rwb]
    cw_eff = (1.0 - swb) / rw + swb / rwb
    rt = a / ((phit**true_m0) * cw_eff)

    dw_cal = calibrate_water_leg_m(
        rt=rt, rw=rw, phit=phit, method="dual_water", a=a, swb=swb, rwb=rwb
    )
    assert dw_cal["count"] == n
    assert dw_cal["mean_m"] == pytest.approx(true_m0, abs=1e-4)


def test_workspace_saturation_dual_water_depth_varying_modes(monkeypatch):
    """Workspace /saturation computes depth-varying SWB, RWB, and physical SWT_DUAL_WATER < 1 in pay."""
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

    proj = Project(db_session=session, name="DWPhysicsProj")
    proj.save()
    pid = proj.project_id

    n = 30
    depths = np.linspace(3000.0, 3015.0, n)
    vsh = np.concatenate([np.full(10, 0.0), np.full(10, 0.30), np.full(10, 1.0)])
    phit_sh = np.full(n, 0.15)
    phit = np.concatenate([np.full(10, 0.22), np.full(10, 0.20), np.full(10, 0.15)])
    phie = np.clip(phit - vsh * phit_sh, 0.0, phit)
    rt = np.concatenate([np.full(10, 20.0), np.full(10, 12.0), np.full(10, 2.0)])
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "WELL_NAME": ["Well-DW"] * n,
            "RT": rt,
            "PHIT": phit,
            "PHIE": phie,
            "PHIT_SH": phit_sh,
            "VCLAY": vsh,
            "VSHALE": vsh,
        }
    )
    well = Well(db_session=session, project_id=pid, name="Well-DW", uwi="DW-1")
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

    # 1. Default modes: swb_mode='phie_phit', rwb_mode='shale'
    r_dw = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-DW/saturation",
        json={
            "method": "dual_water",
            "rw_mode": "pickett",
            "rw": 0.08,
            "a": 1.0,
            "m": 2.0,
            "n": 2.0,
            "rsh": 2.0,
            "save": False,
        },
    )
    assert r_dw.status_code == 200, r_dw.text
    payload = r_dw.json()
    d = payload["data"]
    sw_arch = np.array(d["SWT_ARCHIE"], dtype=float)
    sw_dw = np.array(d["SWT_DUAL_WATER"], dtype=float)
    swb_out = np.array(d["SWB"], dtype=float)
    rwb_out = np.array(d["RWB"], dtype=float)

    # Depth-varying SWB = 0 in clean sand, 0.225 in shaly sand, 1.0 in shale
    assert np.allclose(swb_out[:10], 0.0, atol=1e-6)
    assert np.allclose(swb_out[10:20], 0.225, atol=1e-6)
    assert np.allclose(swb_out[20:], 1.0, atol=1e-6)
    # Shale-derived Rwb = 0.15^2 * 2.0 = 0.045 ohm.m
    assert np.allclose(rwb_out, 0.045, atol=1e-6)
    # Clean sand: Dual Water == Archie (< 0.4)
    assert np.allclose(sw_dw[:10], sw_arch[:10], atol=1e-5)
    assert np.all(sw_dw[:10] < 0.40)
    # Shaly pay: Dual Water < Archie and well below 1.0
    assert np.all(sw_dw[10:20] < sw_arch[10:20] - 0.02)
    assert np.all(sw_dw[10:20] < 0.50)
    # Pure shale: Dual Water == 1.0
    assert np.allclose(sw_dw[20:], 1.0, atol=1e-5)

    # 2. Constant Rwb > Rw emits salinity-reversal warning and still produces non-pinned Sw < 1 in pay
    r_rev = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-DW/saturation",
        json={
            "method": "dual_water",
            "rw_mode": "pickett",
            "rw": 0.07,
            "a": 1.0,
            "m": 2.0,
            "n": 2.0,
            "swb_mode": "phie_phit",
            "rwb_mode": "constant",
            "rwb": 0.15,
            "save": False,
        },
    )
    assert r_rev.status_code == 200, r_rev.text
    rev_json = r_rev.json()
    assert any("salinity-reversal" in w.lower() for w in rev_json["warnings"])
    sw_dw_rev = np.array(rev_json["data"]["SWT_DUAL_WATER"], dtype=float)
    assert np.all(sw_dw_rev[:20] < 0.80)


def test_run_log_uncertainty_dual_water():
    """Monte Carlo log uncertainty supports saturation_method='dual_water' cleanly."""
    n = 25
    df = pd.DataFrame(
        {
            "DEPTH": np.linspace(2500.0, 2512.0, n),
            "TVDSS": np.linspace(2500.0, 2512.0, n),
            "NPHI": np.full(n, 0.22),
            "RHOB": np.full(n, 2.32),
            "GR": np.full(n, 45.0),
            "RT": np.full(n, 18.0),
        }
    )
    res_df = run_log_uncertainty(
        df,
        model="ssc",
        saturation_method="dual_water",
        n_samples=20,
        seed=7,
    )
    assert "SWT_P50" in res_df.columns
    p10 = res_df["SWT_P10"].to_numpy(dtype=float)
    p50 = res_df["SWT_P50"].to_numpy(dtype=float)
    p90 = res_df["SWT_P90"].to_numpy(dtype=float)
    assert np.all(np.isfinite(p50))
    assert np.all((p10 <= p50 + 1e-9) & (p50 <= p90 + 1e-9))
    assert float(np.nanmedian(p50)) < 0.70


def test_estimate_shale_resistivity_and_qv_from_swb_physics():
    """Rsh(z) tracks compaction smoothly while excluding coal/source rock; Qv=Swb/vQ stays bounded."""
    n = 90
    # Upper shale (Rt=5), sand + coal spike (Rt=150), lower shale (Rt=8)
    vsh = np.concatenate([np.full(30, 0.85), np.full(30, 0.10), np.full(30, 0.90)])
    rt = np.concatenate([np.full(30, 5.0), np.full(30, 25.0), np.full(30, 8.0)])
    # Inject a coal/source-rock high-Rt spike inside upper shale that must be excluded
    rt[10:15] = 120.0
    excl = np.zeros(n, dtype=bool)
    excl[10:15] = True

    rsh_z = estimate_shale_resistivity(
        rt, vshale=vsh, exclude_mask=excl, fallback_rsh=2.0
    )
    assert rsh_z.shape == (n,)
    assert np.allclose(rsh_z[:25], 5.0, atol=0.3)
    assert np.allclose(rsh_z[65:], 8.0, atol=0.3)
    assert np.all((rsh_z[30:60] >= 4.9) & (rsh_z[30:60] <= 8.1))

    # Halite-saturated brine resistivity at 25 degC and 110 degC
    assert 0.030 < halite_saturated_rw(25.0) < 0.042
    assert 0.010 < halite_saturated_rw(110.0) < 0.016

    # Clavier Qv = Swb / (alpha * vQ_H): exact high-salinity value, fresh-water expansion, bounded
    assert estimate_qv_from_swb(0.0, salinity_ppm=35000.0) == pytest.approx(0.0)
    assert estimate_qv_from_swb(0.30, salinity_ppm=35000.0) == pytest.approx(
        1.0, rel=1e-6
    )
    assert estimate_qv_from_swb(1.0, salinity_ppm=35000.0) == pytest.approx(
        1.0 / 0.30, rel=1e-6
    )
    qv_fresh = estimate_qv_from_swb(0.30, salinity_ppm=5000.0)
    qv_saline = estimate_qv_from_swb(0.30, salinity_ppm=50000.0)
    assert 0.0 < qv_fresh < qv_saline  # alpha > 1 expands vQ in fresh water


def test_workspace_phie_wet_shale_cbw_rsh_trend_and_dw_qv(monkeypatch):
    """End-to-end verification of wet-shale CBW PHIE=0 in pure shale, Rsh(z) Dual Water,
    halite-saturation Rwb warning, and Dual-Water-derived Qv."""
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

    proj = Project(db_session=session, name="ShaleCompactionProj")
    proj.save()
    pid = proj.project_id

    # 30 samples: upper shale (PHIT~0.08, Rt=6), oil sand (PHIT~0.22, Rt=25),
    # deeply compacted lower shale (PHIT~0.05, Rt=9) — mirrors Heather Shetland/Brent/Drake!
    n = 30
    depths = np.linspace(3200.0, 3229.0, n)
    vclay = np.concatenate([np.full(10, 1.0), np.full(10, 0.10), np.full(10, 1.0)])
    vsand = 1.0 - vclay
    # Compute RHOB consistent with rho_ma (2.71 clay, 2.65 quartz), rho_fl=1.0
    rho_ma = vclay * 2.71 + vsand * 2.65
    phit_target = np.concatenate(
        [np.full(10, 0.08), np.full(10, 0.22), np.full(10, 0.05)]
    )
    rhob = rho_ma - phit_target * (rho_ma - 1.0)
    nphi = np.concatenate([np.full(10, 0.30), np.full(10, 0.20), np.full(10, 0.26)])
    rt = np.concatenate([np.full(10, 6.0), np.full(10, 25.0), np.full(10, 9.0)])
    gr = np.concatenate([np.full(10, 120.0), np.full(10, 30.0), np.full(10, 125.0)])

    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "TVDSS": depths,
            "WELL_NAME": ["Well-Comp"] * n,
            "GR": gr,
            "RHOB": rhob,
            "NPHI": nphi,
            "RT": rt,
            "VCLAY": vclay,
            "VSAND": vsand,
            "VSHALE": vclay,
        }
    )
    well = Well(db_session=session, project_id=pid, name="Well-Comp", uwi="COMP-1")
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

    # 1. Porosity: pure clay shales must yield PHIE == 0.0 (not PHIT_SH^2!)
    r_poro = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-Comp/porosity",
        json={"method": "den", "lithology_model": "sand_shale", "save": True},
    )
    assert r_poro.status_code == 200, r_poro.text
    poro_d = r_poro.json()["data"]
    phie_out = np.asarray(poro_d["PHIE"], dtype=float)
    assert np.allclose(phie_out[:8], 0.0, atol=1e-4)
    assert np.allclose(phie_out[22:], 0.0, atol=1e-4)
    assert np.all(phie_out[10:20] > 0.18)

    # 2. Fixed Rsh=2.0 in deeply compacted shale triggers halite-saturation lower-bound QC warning
    r_fixed = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-Comp/saturation",
        json={
            "method": "dual_water",
            "rwb_mode": "shale",
            "rsh": 2.0,
            "water_salinity": 25000.0,
            "m": 2.0,
            "n": 2.0,
            "save": False,
        },
    )
    assert r_fixed.status_code == 200, r_fixed.text
    assert any("halite-saturated" in w.lower() for w in r_fixed.json()["warnings"])

    # 3. rwb_mode='shale_trend' + qv_method='dual_water' keeps Rwb physical, shales at SWT=1.0,
    #    pay sand low SWT, and Qv bounded (Swb / vQ)
    r_trend = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-Comp/saturation",
        json={
            "method": "dual_water",
            "rwb_mode": "shale_trend",
            "qv_method": "dual_water",
            "rsh": 2.0,
            "water_salinity": 25000.0,
            "m": 2.0,
            "n": 2.0,
            "save": False,
        },
    )
    assert r_trend.status_code == 200, r_trend.text
    t_body = r_trend.json()
    t_d = t_body["data"]
    rsh_tr = np.asarray(t_d["RSH_TREND"], dtype=float)
    swt_dw = np.asarray(t_d["SWT_DUAL_WATER"], dtype=float)
    swt_ws = np.asarray(t_d["SWT_WAXMAN"], dtype=float)
    qv_dw = np.asarray(t_d["QVN"], dtype=float)

    # Rsh(z) tracks ~6 ohm.m upper and ~9 ohm.m lower
    assert np.allclose(rsh_tr[:8], 6.0, atol=0.5)
    assert np.allclose(rsh_tr[22:], 9.0, atol=0.5)
    # Shales stay at SWT == 1.0 and pay sand stays oil-bearing
    assert np.allclose(swt_dw[:8], 1.0, atol=1e-4)
    assert np.allclose(swt_dw[22:], 1.0, atol=1e-4)
    assert np.all(swt_dw[10:20] < 0.45)
    # Dual-Water-derived Qv matches excess clay conductivity B*Qv = Swb*(1/Rwb - 1/Rw),
    # yielding realistic sand/shale Qv and exact Waxman-Smits closure against Dual Water
    assert np.all(np.isfinite(qv_dw))
    assert np.all((qv_dw >= 0.0) & (qv_dw < 3.5))
    assert np.all(qv_dw[10:20] < 0.3)
    assert np.allclose(swt_ws[10:20], swt_dw[10:20], atol=1e-4)
    assert np.allclose(swt_ws[:8], 1.0, atol=1e-4)
    assert np.allclose(swt_ws[22:], 1.0, atol=1e-4)
