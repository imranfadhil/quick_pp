import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quick_pp.app.backend.main import app
from quick_pp.app.backend.services import workspace
from quick_pp.lithology.carbonate import Carbonate, sep_vug_poro


@pytest.fixture
def carb_client_and_state(monkeypatch):
    # Synthetic porous carbonate well:
    # row 0: clean 20% porosity limestone  -> NPHI=0.20, RHOB=0.8*2.71+0.2*1.0=2.368, PEF~4.67 (U=0.8*5.08*2.71+0.2*0.36*1.0=11.085)
    # row 1: clean 20% porosity dolostone  -> NPHI=0.208, RHOB=0.8*2.87+0.2*1.0=2.496, U=0.8*3.14*2.87+0.2*0.36*1.0=7.281
    # row 2: 50/50 calc/dolo 15% porosity  -> NPHI=0.85*0.005+0.15=0.15425, RHOB=0.85*2.79+0.15=2.5215
    # row 3: shaly limestone (Vcl=0.25)    -> NPHI=0.25*0.24+0.75*(0.8*0.0+0.2*1.0)=0.21, RHOB=0.25*2.78+0.75*2.368=2.471
    # row 4: barite-corrupted PEF row      -> PEF=18.5 (limestone logs)
    # row 5: badhole row                   -> BADHOLE=1
    u0 = 0.8 * (5.08 * 2.71) + 0.2 * (0.36 * 1.0)
    u1 = 0.8 * (3.14 * 2.87) + 0.2 * (0.36 * 1.0)
    u2 = 0.85 * (0.5 * 5.08 * 2.71 + 0.5 * 3.14 * 2.87) + 0.15 * (0.36 * 1.0)
    u3 = 0.25 * (2.2 * 2.78) + 0.75 * u0

    rhob = np.array([2.368, 2.496, 2.5215, 2.471, 2.368, 1.95])
    pef = np.array([u0 / rhob[0], u1 / rhob[1], u2 / rhob[2], u3 / rhob[3], 18.5, 4.5])
    nphi = np.array([0.20, 0.208, 0.15425, 0.21, 0.20, 0.38])
    gr = np.array([15.0, 15.0, 15.0, 40.0, 15.0, 35.0])
    cgr = np.array([10.0, 10.0, 10.0, 35.0, 10.0, 30.0])
    dtc = np.array([72.0, 68.0, 66.0, 82.0, 72.0, 95.0])
    badhole = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])

    state = {
        "df": pd.DataFrame(
            {
                "DEPTH": [2000.0, 2001.0, 2002.0, 2003.0, 2004.0, 2005.0],
                "GR": gr,
                "CGR": cgr,
                "NPHI": nphi,
                "RHOB": rhob,
                "PEF": pef,
                "DTC": dtc,
                "BADHOLE": badhole,
            }
        )
    }

    def update(_pid, _well, output):
        state["df"] = state["df"].copy()
        for col in output:
            if col != "DEPTH":
                state["df"][col] = output[col].to_numpy()

    monkeypatch.setattr(
        workspace, "_get_filtered_well_df", lambda *args, **kwargs: state["df"].copy()
    )
    monkeypatch.setattr(workspace, "_update_in_memory_well_cache", update)
    monkeypatch.setattr(
        workspace, "_record_well_model_config", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        workspace, "_load_well_hole_sections", lambda *args, **kwargs: []
    )
    return TestClient(app), state


def test_carbonate_double_neu_den_not_inverted():
    """Verify pure calcite -> VCALC=1, VDOLO=0 and pure dolomite -> VCALC=0, VDOLO=1."""
    carb = Carbonate()
    # 20% porous limestone and 20% porous dolostone
    nphi = np.array([0.20, 0.8 * 0.01 + 0.2 * 1.0, 0.8 * 0.005 + 0.2 * 1.0])
    rhob = np.array([0.8 * 2.71 + 0.2, 0.8 * 2.87 + 0.2, 0.8 * 2.79 + 0.2])

    vcl, vcalc, vdolo = carb.estimate_lithology(
        nphi, rhob, vsh_gr=np.zeros(3), model="double", method="neu_den"
    )
    np.testing.assert_allclose(vcl, [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(vcalc, [1.0, 0.0, 0.5], atol=1e-3)
    np.testing.assert_allclose(vdolo, [0.0, 1.0, 0.5], atol=1e-3)


def test_carbonate_double_den_pef_linearized_and_clay_corrected():
    """Linearized U = PEF * RHOB with clay correction recovers exact calcite/dolomite mix."""
    carb = Carbonate()
    # 20% porosity clean limestone, clean dolostone, and 25% shaly limestone
    u_calc_p = 0.8 * (5.08 * 2.71) + 0.2 * (0.36 * 1.0)
    u_dolo_p = 0.8 * (3.14 * 2.87) + 0.2 * (0.36 * 1.0)
    rhob_calc = 0.8 * 2.71 + 0.2 * 1.0
    rhob_dolo = 0.8 * 2.87 + 0.2 * 1.0

    # Shaly limestone: Vcl=0.25, remaining 0.75 is 20% porous limestone
    rhob_shaly = 0.25 * 2.78 + 0.75 * rhob_calc
    nphi_shaly = 0.25 * 0.24 + 0.75 * 0.20
    u_shaly = 0.25 * (2.2 * 2.78) + 0.75 * u_calc_p

    nphi = np.array([0.20, 0.208, nphi_shaly, 0.24])
    rhob = np.array([rhob_calc, rhob_dolo, rhob_shaly, 2.78])
    pef = np.array(
        [u_calc_p / rhob_calc, u_dolo_p / rhob_dolo, u_shaly / rhob_shaly, 2.2]
    )
    vsh = np.array([0.0, 0.0, 0.25, 1.0])

    vcl, vcalc, vdolo = carb.estimate_lithology(
        nphi,
        rhob,
        pef=pef,
        vsh_gr=vsh,
        model="double",
        method="den_pef",
        apply_clay_correction=True,
        linearize_pef=True,
    )
    np.testing.assert_allclose(vcl, [0.0, 0.0, 0.25, 1.0], atol=1e-6)
    np.testing.assert_allclose(vcalc, [1.0, 0.0, 0.75, 0.0], atol=1e-3)
    np.testing.assert_allclose(vdolo, [0.0, 1.0, 0.0, 0.0], atol=1e-3)
    assert np.all(np.isfinite(vcalc)) and np.all(np.isfinite(vdolo))


def test_carbonate_signed_projection_clamps_outside_wedge():
    """Gas-shifted limestone beyond calcite-fluid line clamps to VCALC=1, VDOLO=0 (no fold-back)."""
    carb = Carbonate()
    # Gas shifts NPHI lower and RHOB lower (to the left/above the calcite-fluid line)
    nphi = np.array([0.08, 0.02])
    rhob = np.array(
        [2.25, 2.95]
    )  # row 0: gas-shifted limestone; row 1: ultra-dense beyond dolomite

    vcl, vcalc, vdolo = carb.estimate_lithology(
        nphi, rhob, vsh_gr=np.zeros(2), model="double", method="neu_den"
    )
    np.testing.assert_allclose(vcalc, [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(vdolo, [0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(vcl + vcalc + vdolo, [1.0, 1.0], atol=1e-6)


def test_carbonate_single_modes_and_arrays():
    carb = Carbonate()
    nphi = np.array([0.20, 0.24, np.nan])
    rhob = np.array([2.368, 2.78, 2.50])
    vsh = np.array([0.1, 0.8, np.nan])

    vcl, vcalc, vdolo = carb.estimate_lithology(
        nphi,
        rhob,
        vsh_gr=vsh,
        model="single",
        carbonate_type="limestone",
        vclay_source="gamma",
    )
    assert isinstance(vdolo, np.ndarray) and vdolo.shape == nphi.shape
    np.testing.assert_allclose(vcalc[:2], [0.9, 0.2])
    np.testing.assert_allclose(vdolo[:2], [0.0, 0.0])
    assert np.isnan(vcalc[2]) and np.isnan(vdolo[2])

    # Single dolostone using NPHI-RHOB crossplot
    vcl_nd, vcalc_nd, vdolo_nd = carb.estimate_lithology(
        np.array([0.01, 0.24]),
        np.array([2.87, 2.78]),
        model="single",
        carbonate_type="dolostone",
        vclay_source="neu_den",
    )
    np.testing.assert_allclose(vcl_nd, [0.0, 1.0], atol=1e-4)
    np.testing.assert_allclose(vdolo_nd, [1.0, 0.0], atol=1e-4)
    np.testing.assert_allclose(vcalc_nd, [0.0, 0.0], atol=1e-4)


def test_sep_vug_poro_models_and_guards():
    phit = np.array([0.20, 0.15, 0.10, np.nan])
    phis = np.array([0.12, 0.18, 0.0, 0.10])
    dtc = np.array([68.0, 72.0, 50.0, 70.0])

    vug_power = sep_vug_poro(phit, phis, model="power", alpha=2.0)
    assert 0.0 < vug_power[0] <= phit[0]
    assert vug_power[1] == 0.0  # phis > phit clamped to 0
    assert np.isnan(vug_power[2])  # phis == 0 guarded
    assert np.isnan(vug_power[3])

    vug_quad = sep_vug_poro(phit, phis, model="quadratic", p=0.1)
    assert np.isclose(vug_quad[0], 0.08 + 0.1 * 0.08**2)
    assert vug_quad[1] == 0.0

    vug_base = sep_vug_poro(phit, phis, dtc=dtc, model="base")
    assert np.all((vug_base[:3] >= 0.0) & (vug_base[:3] <= phit[:3]))


def test_workspace_carbonate_double_pef_barite_fallback_and_porosity(
    carb_client_and_state,
):
    client, _ = carb_client_and_state
    root = "/quick_pp/workspace/projects/1/wells/W"

    lith = client.post(
        root + "/lithology",
        json={
            "model": "carbonate",
            "carbonate_model": "double",
            "carbonate_method": "den_pef",
            "carbonate_linearize_pef": True,
            "gamma_source": "cgr",
            "gamma_curve": "CGR",
            "gamma_clean": 10.0,
            "gamma_shale": 110.0,
            "dry_calc_point": [0.0, 2.71],
            "dry_dolo_point": [0.01, 2.87],
            "dry_clay_point": [0.24, 2.78],
            "fluid_point": [1.0, 1.0],
            "badhole_treatment": "vsh_gr",
        },
    )
    assert lith.status_code == 200, lith.text
    body = lith.json()
    data = body["data"]
    summary = body["carbonate_summary"]

    # Row 4 had PEF=18.5 (>10) -> auto-fell back to NPHI-RHOB
    assert summary["barite_fallback_count"] == 1
    assert summary["notice"] is not None

    # Clean limestone, clean dolostone, 50/50, 25% shaly limestone, barite fallback limestone
    np.testing.assert_allclose(data["VCALC"][:5], [1.0, 0.0, 0.5, 0.75, 1.0], atol=0.02)
    np.testing.assert_allclose(data["VDOLO"][:5], [0.0, 1.0, 0.5, 0.0, 0.0], atol=0.02)
    np.testing.assert_allclose(data["VCLAY"][:5], [0.0, 0.0, 0.0, 0.25, 0.0], atol=0.02)

    # Row 5 is badhole with vsh_gr fallback -> must stay carbonate (VSAND == 0, VCALC+VDOLO+VCLAY == 1)
    assert data["VSAND"][5] == 0.0
    assert np.isclose(
        data["VCALC"][5] + data["VDOLO"][5] + data["VCLAY"][5], 1.0, atol=1e-4
    )

    # Porosity: verify custom dry_dolo_point[1]=2.87 is respected in RHOM (not 2.85) and PHI_VUG emitted
    poro = client.post(
        root + "/porosity",
        json={
            "method": "den",
            "lithology_model": "carbonate",
            "carbonate_model": "double",
            "dry_calc_point": [0.0, 2.71],
            "dry_dolo_point": [0.01, 2.87],
            "dry_clay_point": [0.24, 2.78],
            "fluid_point": [1.0, 1.0],
            "compute_vug_porosity": True,
            "vug_poro_model": "power",
        },
    )
    assert poro.status_code == 200, poro.text
    pbody = poro.json()
    pdata = pbody["data"]
    np.testing.assert_allclose(pdata["RHOM"][0], 2.71, atol=0.005)
    np.testing.assert_allclose(pdata["RHOM"][1], 2.87, atol=0.005)
    np.testing.assert_allclose(pdata["PHIT"][0], 0.20, atol=0.005)
    np.testing.assert_allclose(pdata["PHIT"][1], 0.20, atol=0.005)
    assert "PHIS" in pdata and "PHI_VUG" in pdata
    assert pbody["vug_summary"] is not None
    assert pbody["vug_summary"]["sonic_curve"] == "DTC"

    # Also test NPHI-RHOB crossplot porosity on carbonate
    poro_nd = client.post(
        root + "/porosity",
        json={
            "method": "neu_den",
            "lithology_model": "carbonate",
            "carbonate_model": "double",
            "dry_calc_point": [0.0, 2.71],
            "dry_dolo_point": [0.01, 2.87],
            "dry_clay_point": [0.24, 2.78],
            "fluid_point": [1.0, 1.0],
        },
    )
    assert poro_nd.status_code == 200, poro_nd.text
    np.testing.assert_allclose(
        poro_nd.json()["data"]["PHIT"][:2], [0.20, 0.20], atol=0.01
    )


def test_stateless_carbonate_endpoint():
    client = TestClient(app)
    res = client.post(
        "/quick_pp/lithology/carbonate",
        json={
            "model": "double",
            "method": "neu_den",
            "data": [
                {"nphi": 0.20, "rhob": 2.368, "vsh_gr": 0.0},
                {"nphi": 0.208, "rhob": 2.496, "vsh_gr": 0.0},
            ],
        },
    )
    assert res.status_code == 200, res.text
    rows = res.json()
    assert len(rows) == 2
    assert rows[0]["VCALC"] == pytest.approx(1.0, abs=1e-2)
    assert rows[1]["VDOLO"] == pytest.approx(1.0, abs=1e-2)


def test_workspace_carbonate_cgr_missing_or_partial_in_zone_falls_back_to_gr(
    carb_client_and_state,
):
    """When CGR is missing or only partially present in the filtered zone, carbonate
    lithology must fall back per-row to GR instead of blanking out to NaN."""
    client, state = carb_client_and_state
    root = "/quick_pp/workspace/projects/1/wells/W"

    # Case 1: CGR is 100% NaN in the active zone (e.g. only exists in another zone)
    state["df"] = state["df"].copy()
    state["df"]["CGR"] = np.nan
    res_zero = client.post(
        root + "/lithology",
        json={
            "model": "carbonate",
            "carbonate_model": "double",
            "carbonate_method": "neu_den",
            "gamma_source": "cgr",
            "gamma_curve": "CGR",
            "gamma_clean": 10.0,
            "gamma_shale": 110.0,
            "gr_clean": 15.0,
            "gr_clay": 115.0,
        },
    )
    assert res_zero.status_code == 200, res_zero.text
    b0 = res_zero.json()
    assert b0["carbonate_summary"]["spectral_coverage_pct"] == 0.0
    assert "fell back to GR" in (b0["carbonate_summary"]["notice"] or "")
    # No valid row should be blanked to NaN
    assert all(v is not None for v in b0["data"]["VCALC"][:5])
    assert all(v is not None for v in b0["data"]["VDOLO"][:5])
    np.testing.assert_allclose(
        b0["data"]["VCLAY"][:4], [0.0, 0.0, 0.0, 0.25], atol=0.02
    )

    # Case 2: Partial CGR coverage (only row 0 and row 3 have CGR; others NaN)
    # Plus an extra shoulder row where CGR exists but NPHI/RHOB are NaN.
    df_partial = state["df"].copy()
    df_partial["CGR"] = [10.0, np.nan, np.nan, 35.0, np.nan, np.nan]
    shoulder = pd.DataFrame(
        {
            "DEPTH": [1999.0],
            "GR": [20.0],
            "CGR": [15.0],
            "NPHI": [np.nan],
            "RHOB": [np.nan],
            "PEF": [np.nan],
            "DTC": [np.nan],
            "BADHOLE": [0.0],
        }
    )
    state["df"] = pd.concat([shoulder, df_partial], ignore_index=True)

    res_partial = client.post(
        root + "/lithology",
        json={
            "model": "carbonate",
            "carbonate_model": "double",
            "carbonate_method": "neu_den",
            "gamma_source": "cgr",
            "gamma_curve": "CGR",
            "gamma_clean": 10.0,
            "gamma_shale": 110.0,
            "gr_clean": 15.0,
            "gr_clay": 115.0,
        },
    )
    assert res_partial.status_code == 200, res_partial.text
    bp = res_partial.json()
    # 2 of 6 valid NPHI/RHOB rows have CGR -> 33.3% coverage
    assert bp["carbonate_summary"]["spectral_coverage_pct"] == pytest.approx(
        33.3, abs=0.2
    )
    assert "filled gaps with GR" in (bp["carbonate_summary"]["notice"] or "")
    # All 6 valid NPHI/RHOB rows (indices 1..6) must compute cleanly with zero NaNs
    assert all(v is not None for v in bp["data"]["VCALC"][1:])
    assert all(v is not None for v in bp["data"]["VDOLO"][1:])
    np.testing.assert_allclose(
        bp["data"]["VCALC"][1:5], [1.0, 0.0, 0.5, 0.75], atol=0.02
    )
    np.testing.assert_allclose(
        bp["data"]["VDOLO"][1:5], [0.0, 1.0, 0.5, 0.0], atol=0.02
    )
    np.testing.assert_allclose(
        bp["data"]["VCLAY"][1:5], [0.0, 0.0, 0.0, 0.25], atol=0.02
    )
