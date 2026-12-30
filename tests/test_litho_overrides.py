import numpy as np
import pandas as pd
import pytest

from quick_pp.app.backend.services.workspace import (
    WorkspaceHCCorrectionRequest,
    WorkspaceLithologyRequest,
    WorkspacePorosityRequest,
    _isolated_evaluation,
    _IsolatedEvaluation,
    workspace_hc_correction,
    workspace_lithology,
    workspace_porosity,
)


@pytest.fixture
def isolated_override_well():
    """Provide an isolated in-memory evaluation context with clean sand-shale baseline logs."""
    depths = np.arange(2000.0, 2010.0, 0.5)
    n = len(depths)
    project_id = 9999
    well_name = "TEST_OVERRIDE_WELL"

    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "DEPT": depths,
            "NPHI": np.full(n, 0.20),
            "RHOB": np.full(n, 2.45),
            "GR": np.full(n, 60.0),
            "CALI": np.full(n, 8.5),
            "BS": np.full(n, 8.5),
            "BADHOLE": np.zeros(n),
            "COAL_FLAG": np.zeros(n),
        }
    )
    isolated = _IsolatedEvaluation(
        project_id=project_id,
        well_name=well_name,
        data=df.copy(),
    )
    token = _isolated_evaluation.set(isolated)
    try:
        yield project_id, well_name, df, isolated
    finally:
        _isolated_evaluation.reset(token)


def test_manual_override_flag_coal(isolated_override_well):
    """Test forcing coal across interval 2002.0 - 2004.0."""
    project_id, well_name, _, _ = isolated_override_well
    req = WorkspaceLithologyRequest(
        model="ssc",
        wet_clay_point=(0.45, 1.80),
        enable_coal_flagging=False,  # auto detection disabled
        manual_overrides=[
            {
                "id": "ov-1",
                "top": 2002.0,
                "bottom": 2004.0,
                "coalMode": "flag",
                "badholeMode": "keep",
                "enabled": True,
            }
        ],
        save=False,
    )
    res = workspace_lithology(project_id, well_name, req)
    df_res = pd.DataFrame(res["data"])

    mask = (df_res["DEPTH"] >= 2002.0) & (df_res["DEPTH"] <= 2004.0)
    outside = ~mask

    # Within override: COAL_FLAG == 1.0, VCOAL == 1.0, other minerals == 0.0
    assert (df_res.loc[mask, "COAL_FLAG"] == 1.0).all()
    assert (df_res.loc[mask, "VCOAL"] == 1.0).all()
    assert (df_res.loc[mask, "VSAND"] == 0.0).all()
    assert (df_res.loc[mask, "VCLAY"] == 0.0).all()

    # Outside override: COAL_FLAG == 0.0, VCOAL == 0.0, sum of regular minerals == 1.0
    assert (df_res.loc[outside, "COAL_FLAG"] == 0.0).all()
    assert (df_res.loc[outside, "VCOAL"] == 0.0).all()
    total_minerals = (
        df_res.loc[outside, "VSAND"]
        + df_res.loc[outside, "VSILT"]
        + df_res.loc[outside, "VCLAY"]
    )
    assert (total_minerals > 0.9).all()


def test_manual_override_clear_coal(isolated_override_well):
    """Test clearing auto-flagged coal across interval 2002.0 - 2004.0."""
    project_id, well_name, base_df, isolated = isolated_override_well
    df = base_df.copy()
    mask_seam = (df["DEPTH"] >= 2002.0) & (df["DEPTH"] <= 2006.0)
    df.loc[mask_seam, "RHOB"] = 1.4
    df.loc[mask_seam, "NPHI"] = 0.45
    isolated.data = df

    req = WorkspaceLithologyRequest(
        model="ssc",
        wet_clay_point=(0.45, 1.80),
        enable_coal_flagging=True,
        manual_overrides=[
            {
                "id": "ov-clear",
                "top": 2002.0,
                "bottom": 2004.0,
                "coalMode": "clear",
                "badholeMode": "keep",
                "enabled": True,
            }
        ],
        save=False,
    )
    res = workspace_lithology(project_id, well_name, req)
    df_res = pd.DataFrame(res["data"])

    cleared_mask = (df_res["DEPTH"] >= 2002.0) & (df_res["DEPTH"] <= 2004.0)
    uncleared_seam = (df_res["DEPTH"] > 2004.0) & (df_res["DEPTH"] <= 2006.0)

    assert (df_res.loc[cleared_mask, "COAL_FLAG"] == 0.0).all()
    assert (df_res.loc[uncleared_seam, "COAL_FLAG"] == 1.0).all()


def test_manual_override_flag_and_clear_badhole(isolated_override_well):
    """Test forcing and clearing badhole flag."""
    project_id, well_name, _, _ = isolated_override_well
    req = WorkspaceLithologyRequest(
        model="ssc",
        wet_clay_point=(0.45, 1.80),
        badhole_treatment="vsh_gr",
        manual_overrides=[
            {
                "id": "ov-bh",
                "top": 2005.0,
                "bottom": 2007.0,
                "coalMode": "keep",
                "badholeMode": "flag",
                "enabled": True,
            }
        ],
        save=False,
    )
    res = workspace_lithology(project_id, well_name, req)
    df_res = pd.DataFrame(res["data"])

    bh_mask = (df_res["DEPTH"] >= 2005.0) & (df_res["DEPTH"] <= 2007.0)
    outside = ~bh_mask

    assert (df_res.loc[bh_mask, "BADHOLE"] == 1.0).all()
    assert (df_res.loc[outside, "BADHOLE"] == 0.0).all()


def test_porosity_with_coal_and_badhole_overrides(isolated_override_well):
    """Test that porosity zeros out in flagged coal and applies badhole treatment."""
    project_id, well_name, _, _ = isolated_override_well
    req = WorkspacePorosityRequest(
        method="den",
        lithology_model="ssc",
        badhole_treatment="ignore",
        manual_overrides=[
            {
                "id": "ov-coal",
                "top": 2001.0,
                "bottom": 2002.5,
                "coalMode": "flag",
                "badholeMode": "keep",
                "enabled": True,
            },
            {
                "id": "ov-bh",
                "top": 2005.0,
                "bottom": 2006.5,
                "coalMode": "keep",
                "badholeMode": "flag",
                "enabled": True,
            },
        ],
        save=False,
    )
    res = workspace_porosity(project_id, well_name, req)
    df_res = pd.DataFrame(res["data"])

    coal_mask = (df_res["DEPTH"] >= 2001.0) & (df_res["DEPTH"] <= 2002.5)
    bh_mask = (df_res["DEPTH"] >= 2005.0) & (df_res["DEPTH"] <= 2006.5)

    assert (df_res.loc[coal_mask, "PHIT"] == 0.0).all()
    assert (df_res.loc[bh_mask, "PHIT"] == 0.0).all()
    assert (df_res.loc[bh_mask, "PHIE"] == 0.0).all()
    assert (df_res.loc[bh_mask, "PHID"] == 0.0).all()


def test_reversibility_when_overrides_removed_or_toggled_off(isolated_override_well):
    """Test that removing or disabling manual overrides completely restores baseline flags, volumes, and porosity."""
    project_id, well_name, _, isolated = isolated_override_well

    # 1. First run with active coal and badhole overrides
    req_active = WorkspaceLithologyRequest(
        model="ssc",
        wet_clay_point=(0.45, 1.80),
        enable_coal_flagging=False,
        badhole_treatment="vsh_gr",
        manual_overrides=[
            {
                "id": "ov-coal",
                "top": 2002.0,
                "bottom": 2004.0,
                "coalMode": "flag",
                "badholeMode": "keep",
                "enabled": True,
            },
            {
                "id": "ov-bh",
                "top": 2005.0,
                "bottom": 2007.0,
                "coalMode": "keep",
                "badholeMode": "flag",
                "enabled": True,
            },
        ],
        save=False,
    )
    res_active = workspace_lithology(project_id, well_name, req_active)
    df_act = pd.DataFrame(res_active["data"])
    coal_mask = (df_act["DEPTH"] >= 2002.0) & (df_act["DEPTH"] <= 2004.0)
    bh_mask = (df_act["DEPTH"] >= 2005.0) & (df_act["DEPTH"] <= 2007.0)

    assert (df_act.loc[coal_mask, "COAL_FLAG"] == 1.0).all()
    assert (df_act.loc[coal_mask, "VCOAL"] == 1.0).all()
    assert (df_act.loc[bh_mask, "BADHOLE"] == 1.0).all()

    # Update simulated well data with the previous output (simulating saved/cached curves)
    sim_df = isolated.data.copy()
    sim_df["BADHOLE"] = df_act["BADHOLE"]
    sim_df["COAL_FLAG"] = df_act["COAL_FLAG"]
    sim_df["VCOAL"] = df_act["VCOAL"]
    isolated.data = sim_df

    # 2. Subsequent run with overrides toggled off / deleted (empty list)
    req_reverted = WorkspaceLithologyRequest(
        model="ssc",
        wet_clay_point=(0.45, 1.80),
        enable_coal_flagging=False,
        badhole_treatment="vsh_gr",
        manual_overrides=[],
        save=False,
    )
    res_reverted = workspace_lithology(project_id, well_name, req_reverted)
    df_rev = pd.DataFrame(res_reverted["data"])

    assert (df_rev.loc[coal_mask, "COAL_FLAG"] == 0.0).all(), (
        "COAL_FLAG should revert to 0.0"
    )
    assert (df_rev.loc[coal_mask, "VCOAL"] == 0.0).all(), "VCOAL should revert to 0.0"
    assert (df_rev.loc[bh_mask, "BADHOLE"] == 0.0).all(), "BADHOLE should revert to 0.0"
    total_minerals = (
        df_rev.loc[coal_mask, "VSAND"]
        + df_rev.loc[coal_mask, "VSILT"]
        + df_rev.loc[coal_mask, "VCLAY"]
    )
    assert (total_minerals > 0.9).all(), (
        "Clean minerals should restore in former coal interval"
    )

    # 3. Verify porosity also reverts cleanly
    poro_req_reverted = WorkspacePorosityRequest(
        method="den",
        lithology_model="ssc",
        badhole_treatment="ignore",
        enable_coal_flagging=False,
        manual_overrides=[],
        save=False,
    )
    res_poro_rev = workspace_porosity(project_id, well_name, poro_req_reverted)
    df_poro_rev = pd.DataFrame(res_poro_rev["data"])

    assert (df_poro_rev.loc[coal_mask, "PHIT"] > 0.05).all(), (
        "PHIT should restore to normal porosity"
    )
    assert df_poro_rev.loc[bh_mask, "PHIT"].notna().all(), (
        "PHIT should restore in reverted badhole interval"
    )


def test_hc_correction_excludes_coal_and_badhole_preserves_original_across_all_methods(
    isolated_override_well,
):
    """HC correction must exclude coal and badhole intervals and retain original NPHI/RHOB values."""
    project_id, well_name, _, isolated = isolated_override_well
    depths = np.arange(2000.0, 2012.0, 0.5)
    n = len(depths)
    # Clean gas sand everywhere by default (strong gas crossover: NPHI=0.08, RHOB=2.05)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "DEPT": depths,
            "NPHI": np.full(n, 0.08),
            "RHOB": np.full(n, 2.05),
            "GR": np.full(n, 35.0),
            "CALI": np.full(n, 8.5),
            "BS": np.full(n, 8.5),
            "SXO_EST": np.full(n, 0.55),
            "BADHOLE": np.zeros(n),
            "BADHOLE_BASE": np.zeros(n),
        }
    )
    # Coal seam: 2003.0 - 2004.5 (low RHOB, high NPHI)
    coal_idx = (df["DEPTH"] >= 2003.0) & (df["DEPTH"] <= 2004.5)
    df.loc[coal_idx, "RHOB"] = 1.45
    df.loc[coal_idx, "NPHI"] = 0.42
    df.loc[coal_idx, "SXO_EST"] = 0.40

    # Badhole washout: 2007.0 - 2008.5 (severe washout causing fake gas crossover)
    bh_idx = (df["DEPTH"] >= 2007.0) & (df["DEPTH"] <= 2008.5)
    df.loc[bh_idx, "RHOB"] = 1.85
    df.loc[bh_idx, "NPHI"] = 0.10
    df.loc[bh_idx, "CALI"] = 13.5
    df.loc[bh_idx, "BADHOLE"] = 1.0
    df.loc[bh_idx, "BADHOLE_BASE"] = 1.0
    df.loc[bh_idx, "SXO_EST"] = 0.45

    gas_idx = (df["DEPTH"] <= 2001.5) | (df["DEPTH"] >= 2010.0)
    isolated.data = df

    for method in ("crossplot", "invaded_zone_standard", "sxo_flushed_zone"):
        for bh_treat in ("vsh_gr", "interpolate", "ignore", "none"):
            req = WorkspaceHCCorrectionRequest(
                correction_method=method,
                rho_hc=0.25,
                hi_hc=0.5,
                mud_filtrate_density=1.0,
                mud_filtrate_salinity=30000.0,
                gr_clean=30.0,
                gr_clay=110.0,
                enable_coal_flagging=True,
                coal_rhob_max=2.0,
                coal_nphi_min=0.30,
                coal_buffer_pts=0,
                coal_bridge_gap=0,
                coal_adaptive_shoulder=False,
                coal_trend_factor=0.0,
                badhole_treatment=bh_treat,
                save=False,
            )
            res = workspace_hc_correction(project_id, well_name, req)
            df_res = pd.DataFrame(res["data"])

            assert (df_res.loc[gas_idx, "HC_FLAG"] == 1.0).all(), (
                f"Gas sand should be flagged for {method}/{bh_treat}"
            )
            assert (df_res.loc[gas_idx, "RHOB_HC"] > df.loc[gas_idx, "RHOB"]).all(), (
                f"Gas sand RHOB_HC should increase for {method}/{bh_treat}"
            )

            # Coal seam must keep original NPHI & RHOB and HC_FLAG == 0
            np.testing.assert_allclose(
                df_res.loc[coal_idx, "NPHI_HC"],
                df.loc[coal_idx, "NPHI"],
                err_msg=f"Coal NPHI_HC altered for {method}/{bh_treat}",
            )
            np.testing.assert_allclose(
                df_res.loc[coal_idx, "RHOB_HC"],
                df.loc[coal_idx, "RHOB"],
                err_msg=f"Coal RHOB_HC altered for {method}/{bh_treat}",
            )
            assert (df_res.loc[coal_idx, "HC_FLAG"] == 0.0).all()
            if "SHC_INV" in df_res.columns:
                assert df_res.loc[coal_idx, "SHC_INV"].isna().all()

            # Badhole washout must keep original NPHI & RHOB (never HC-shifted or reconstructed)
            np.testing.assert_allclose(
                df_res.loc[bh_idx, "NPHI_HC"],
                df.loc[bh_idx, "NPHI"],
                err_msg=f"Badhole NPHI_HC altered for {method}/{bh_treat}",
            )
            np.testing.assert_allclose(
                df_res.loc[bh_idx, "RHOB_HC"],
                df.loc[bh_idx, "RHOB"],
                err_msg=f"Badhole RHOB_HC altered for {method}/{bh_treat}",
            )
            assert (df_res.loc[bh_idx, "HC_FLAG"] == 0.0).all()
            if "SHC_INV" in df_res.columns:
                assert df_res.loc[bh_idx, "SHC_INV"].isna().all()

            assertions = {
                a["id"]: a["status"] for a in res["hc_summary"]["qc_assertions"]
            }
            assert assertions.get("water_zone_null") == "pass", (
                f"water_zone_null should pass for {method}/{bh_treat}"
            )


def test_hc_correction_honors_manual_coal_and_badhole_overrides(isolated_override_well):
    """Manual coal and badhole overrides must exclude/include intervals in HC correction."""
    project_id, well_name, _, isolated = isolated_override_well
    depths = np.arange(2000.0, 2010.0, 0.5)
    n = len(depths)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "DEPT": depths,
            "NPHI": np.full(n, 0.08),
            "RHOB": np.full(n, 2.05),
            "GR": np.full(n, 35.0),
            "CALI": np.full(n, 8.5),
            "BS": np.full(n, 8.5),
            "BADHOLE": np.zeros(n),
            "BADHOLE_BASE": np.zeros(n),
        }
    )
    isolated.data = df

    req = WorkspaceHCCorrectionRequest(
        correction_method="crossplot",
        rho_hc=0.25,
        hi_hc=0.5,
        gr_clean=30.0,
        gr_clay=110.0,
        enable_coal_flagging=False,
        badhole_treatment="none",
        manual_overrides=[
            {
                "id": "ov-coal",
                "top": 2002.0,
                "bottom": 2003.5,
                "coalMode": "flag",
                "badholeMode": "keep",
                "enabled": True,
            },
            {
                "id": "ov-bh",
                "top": 2006.0,
                "bottom": 2007.5,
                "coalMode": "keep",
                "badholeMode": "flag",
                "enabled": True,
            },
        ],
        save=False,
    )
    res = workspace_hc_correction(project_id, well_name, req)
    df_res = pd.DataFrame(res["data"])

    coal_mask = (df_res["DEPTH"] >= 2002.0) & (df_res["DEPTH"] <= 2003.5)
    bh_mask = (df_res["DEPTH"] >= 2006.0) & (df_res["DEPTH"] <= 2007.5)
    clean_mask = ~(coal_mask | bh_mask)

    np.testing.assert_allclose(df_res.loc[coal_mask, "NPHI_HC"], df.loc[coal_mask, "NPHI"])
    np.testing.assert_allclose(df_res.loc[coal_mask, "RHOB_HC"], df.loc[coal_mask, "RHOB"])
    assert (df_res.loc[coal_mask, "HC_FLAG"] == 0.0).all()

    np.testing.assert_allclose(df_res.loc[bh_mask, "NPHI_HC"], df.loc[bh_mask, "NPHI"])
    np.testing.assert_allclose(df_res.loc[bh_mask, "RHOB_HC"], df.loc[bh_mask, "RHOB"])
    assert (df_res.loc[bh_mask, "HC_FLAG"] == 0.0).all()

    assert (df_res.loc[clean_mask, "HC_FLAG"] == 1.0).all()
    assert (df_res.loc[clean_mask, "RHOB_HC"] > df.loc[clean_mask, "RHOB"]).all()

    # Now verify clearing a pre-flagged badhole interval allows HC correction again
    df_pre = df.copy()
    df_pre.loc[bh_mask, "BADHOLE"] = 1.0
    df_pre.loc[bh_mask, "BADHOLE_BASE"] = 1.0
    isolated.data = df_pre
    req_clear = WorkspaceHCCorrectionRequest(
        correction_method="crossplot",
        rho_hc=0.25,
        hi_hc=0.5,
        gr_clean=30.0,
        gr_clay=110.0,
        enable_coal_flagging=False,
        badhole_treatment="vsh_gr",
        manual_overrides=[
            {
                "id": "ov-bh-clear",
                "top": 2006.0,
                "bottom": 2007.5,
                "coalMode": "keep",
                "badholeMode": "clear",
                "enabled": True,
            }
        ],
        save=False,
    )
    res_clear = workspace_hc_correction(project_id, well_name, req_clear)
    df_clear = pd.DataFrame(res_clear["data"])
    assert (df_clear.loc[bh_mask, "HC_FLAG"] == 1.0).all()
    assert (df_clear.loc[bh_mask, "RHOB_HC"] > df_pre.loc[bh_mask, "RHOB"]).all()


def test_hc_correction_excludes_preexisting_coal_flag_and_litho_poro_still_reconstruct_badhole(
    isolated_override_well,
):
    """Existing COAL_FLAG is honored when auto coal is off, and downstream vsh_gr still reconstructs badhole."""
    project_id, well_name, _, isolated = isolated_override_well
    depths = np.arange(2000.0, 2010.0, 0.5)
    n = len(depths)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "DEPT": depths,
            "NPHI": np.full(n, 0.08),
            "RHOB": np.full(n, 2.05),
            "GR": np.full(n, 60.0),
            "CALI": np.full(n, 8.5),
            "BS": np.full(n, 8.5),
            "COAL_FLAG": np.zeros(n),
            "BADHOLE": np.zeros(n),
            "BADHOLE_BASE": np.zeros(n),
        }
    )
    coal_idx = (df["DEPTH"] >= 2002.0) & (df["DEPTH"] <= 2003.0)
    bh_idx = (df["DEPTH"] >= 2006.0) & (df["DEPTH"] <= 2007.0)
    df.loc[coal_idx, "COAL_FLAG"] = 1.0
    df.loc[bh_idx, "BADHOLE"] = 1.0
    df.loc[bh_idx, "BADHOLE_BASE"] = 1.0
    df.loc[bh_idx, "RHOB"] = 1.70
    df.loc[bh_idx, "NPHI"] = 0.28
    isolated.data = df

    hc_req = WorkspaceHCCorrectionRequest(
        correction_method="crossplot",
        rho_hc=0.25,
        hi_hc=0.5,
        gr_clean=30.0,
        gr_clay=110.0,
        enable_coal_flagging=False,
        badhole_treatment="vsh_gr",
        save=False,
    )
    hc_res = workspace_hc_correction(project_id, well_name, hc_req)
    df_hc = pd.DataFrame(hc_res["data"])

    np.testing.assert_allclose(df_hc.loc[coal_idx, "NPHI_HC"], df.loc[coal_idx, "NPHI"])
    np.testing.assert_allclose(df_hc.loc[coal_idx, "RHOB_HC"], df.loc[coal_idx, "RHOB"])
    assert (df_hc.loc[coal_idx, "HC_FLAG"] == 0.0).all()

    np.testing.assert_allclose(df_hc.loc[bh_idx, "NPHI_HC"], df.loc[bh_idx, "NPHI"])
    np.testing.assert_allclose(df_hc.loc[bh_idx, "RHOB_HC"], df.loc[bh_idx, "RHOB"])
    assert (df_hc.loc[bh_idx, "HC_FLAG"] == 0.0).all()

    lith_res = workspace_lithology(
        project_id,
        well_name,
        WorkspaceLithologyRequest(
            model="ssc",
            use_hc_corrected=True,
            gr_clean=30.0,
            gr_clay=110.0,
            badhole_treatment="vsh_gr",
            save=False,
        ),
    )
    df_lith = pd.DataFrame(lith_res["data"])
    assert (df_lith.loc[bh_idx, "VSILT"] == 0.0).all()
    np.testing.assert_allclose(
        df_lith.loc[bh_idx, "VCLAY"], (60.0 - 30.0) / (110.0 - 30.0)
    )

    poro_res = workspace_porosity(
        project_id,
        well_name,
        WorkspacePorosityRequest(
            method="neu_den",
            use_hc_corrected=True,
            gr_clean=30.0,
            gr_clay=110.0,
            badhole_treatment="vsh_gr",
            save=False,
        ),
    )
    df_poro = pd.DataFrame(poro_res["data"])
    assert (
        (df_poro.loc[bh_idx, "PHIT"] > 0.0) & (df_poro.loc[bh_idx, "PHIT"] < 0.35)
    ).all()
