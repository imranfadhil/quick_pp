"""Tests for unified multi-well conditioning audit and section lens helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quick_pp.app.backend.api.v1.routers.conditioning_audit import (
    audit_well_dataframe,
    extract_well_section_qaqc_lens,
    resolve_overlay_curve_names,
)


def _sample_conditioned_df() -> pd.DataFrame:
    depths = np.arange(1000.0, 1020.0, 0.5)
    n = len(depths)
    gr_raw = np.full(n, 60.0)
    gr_env = gr_raw.copy()
    gr_env[10:16] = 74.0  # Washout corrected interval
    gr_env[26:30] = 90.0  # Severe washout -> unreliable
    gr_delta = gr_env - gr_raw
    gr_status = np.zeros(n, dtype=int)
    gr_status[10:16] = 1
    gr_status[26:30] = 2
    gr_conf = np.full(n, 0.95)
    gr_conf[10:16] = 0.72
    gr_conf[26:30] = 0.25
    gr_sigma = np.full(n, 2.0)
    gr_sigma[26:30] = 9.5

    reason_mask = np.zeros(n, dtype=int)
    reason_mask[10:16] = 1 | 8  # Washout + Invasion
    reason_mask[26:30] = 1 | 2 | 4  # Washout + High DRHO + Badhole

    badhole = np.zeros(n, dtype=int)
    badhole[26:30] = 1
    cali_flag = np.zeros(n, dtype=int)
    cali_flag[26:30] = 1
    drho_flag = np.zeros(n, dtype=int)
    drho_flag[28:30] = 1

    rhob = np.full(n, 2.40)
    rhob[26:30] = 2.05
    rhob_recon = rhob.copy()
    rhob_recon[26:30] = 2.38
    den_corr_flag = np.zeros(n, dtype=int)
    den_corr_flag[26:30] = 1

    nphi = np.full(n, 0.22)
    nphi[4:8] = np.nan
    nphi_imp = nphi.copy()
    nphi_imp[4:8] = 0.21
    nphi_imp_flag = np.zeros(n, dtype=int)
    nphi_imp_flag[4:8] = 1

    gr_norm = gr_raw + 5.0
    gr_ori = gr_raw.copy()
    gr_ori[0:2] = 62.0

    return pd.DataFrame(
        {
            "DEPTH": depths,
            "TVDSS": depths - 20.0,
            "ZONES": ["Ness" if i < 20 else "Etive" for i in range(n)],
            "GR": gr_raw,
            "GR_ORI": gr_ori,
            "GR_NORM": gr_norm,
            "GR_ENV_CORR": gr_env,
            "GR_CORR_DELTA": gr_delta,
            "GR_QC_STATUS": gr_status,
            "GR_QC_CONF": gr_conf,
            "GR_SIGMA": gr_sigma,
            "ENV_QC_REASON": reason_mask,
            "INVASION_FLAG": np.where((reason_mask & 8) != 0, 1, 0),
            "CALI": np.where(badhole == 1, 12.0, 8.6),
            "BS": np.full(n, 8.5),
            "DCALI": np.where(badhole == 1, 3.5, 0.1),
            "DRHO": np.where(drho_flag == 1, 0.22, 0.02),
            "BADHOLE": badhole,
            "CALI_FLAG": cali_flag,
            "DRHO_FLAG": drho_flag,
            "RHOB": rhob,
            "RHOB_DEN_CORR": rhob_recon,
            "DEN_CORR_FLAG": den_corr_flag,
            "NPHI": nphi,
            "NPHI_IMP": nphi_imp,
            "NPHI_IMP_FLAG": nphi_imp_flag,
            "DTC": np.full(n, 80.0),
            "DT_ENV_CORR": np.full(n, 78.0),
        }
    )


def test_resolve_overlay_curve_names_prefers_env_corr_and_maps_dtc() -> None:
    cols = [
        "GR",
        "GR_NORM",
        "GR_ENV_CORR",
        "GR_IMP",
        "RHOB",
        "RHOB_DEN_CORR",
        "DTC",
        "DT_ENV_CORR",
        "DTC_CORR",
    ]
    gr_map = resolve_overlay_curve_names("GR", cols)
    assert gr_map["norm_curve"] == "GR_NORM"
    assert gr_map["corr_curve"] == "GR_ENV_CORR"
    assert gr_map["imp_curve"] == "GR_IMP"
    assert gr_map["bh_recon_curve"] is None

    dtc_map = resolve_overlay_curve_names("DTC", cols)
    assert dtc_map["corr_curve"] == "DT_ENV_CORR"
    assert dtc_map["bh_recon_curve"] == "DTC_CORR"

    rhob_map = resolve_overlay_curve_names("RHOB", cols)
    assert rhob_map["bh_recon_curve"] == "RHOB_DEN_CORR"


def test_audit_well_dataframe_extracts_all_stages_and_contiguous_intervals() -> None:
    df = _sample_conditioned_df()
    summary, intervals = audit_well_dataframe("2-5-1", df, stage="all")

    assert summary["well_name"] == "2-5-1"
    stages = summary["stages"]
    assert stages["env_corr"]["present"] is True
    assert stages["env_corr"]["curves"]["GR"]["corrected_pct"] == 15.0
    assert stages["env_corr"]["curves"]["GR"]["unreliable_pct"] == 10.0
    assert stages["env_corr"]["dominant_reason"] == "Washout"

    assert stages["badhole"]["present"] is True
    assert stages["badhole"]["flagged_count"] == 4
    assert stages["badhole"]["reason_counts"]["CALI Washout"] == 4
    assert stages["badhole"]["reason_counts"]["High |DRHO|"] == 2

    assert stages["bh_recon"]["present"] is True
    assert stages["bh_recon"]["curves"]["RHOB"]["reconstructed_count"] == 4

    assert stages["imputation"]["present"] is True
    assert stages["imputation"]["curves"]["NPHI"]["filled_count"] == 4
    assert stages["imputation"]["curves"]["NPHI"]["gap_count"] == 1

    assert stages["norm"]["present"] is True
    assert stages["norm"]["curves"]["GR"]["median_delta"] == 5.0

    assert stages["edits"]["present"] is True
    assert stages["edits"]["curves"]["GR"]["edited_count"] == 2

    env_intervals = [
        it for it in intervals if it["stage"] == "env_corr" and it["curve"] == "GR"
    ]
    assert len(env_intervals) == 2
    severities = {it["severity"] for it in env_intervals}
    assert severities == {"corrected", "unreliable"}
    unrel_interval = next(it for it in env_intervals if it["severity"] == "unreliable")
    assert "Washout" in unrel_interval["reasons"]
    assert "High DRHO" in unrel_interval["reasons"]
    assert unrel_interval["zone"] == "Etive"


def test_extract_well_section_qaqc_lens_modes() -> None:
    df = _sample_conditioned_df()

    env_out = extract_well_section_qaqc_lens(df, "GR", lens="env_corr")
    assert env_out["qaqc_cond_curve"] == "GR_ENV_CORR"
    assert env_out["qaqc_status"][10] == 1
    assert env_out["qaqc_status"][26] == 2
    assert env_out["qaqc_reason_mask"][26] == (1 | 2 | 4)
    assert env_out["qaqc_delta"][10] == 14.0

    bh_out = extract_well_section_qaqc_lens(df, "RHOB", lens="badhole_causes")
    assert bh_out["qaqc_status"][26] == 1  # CALI only
    assert bh_out["qaqc_status"][28] == (1 | 2)  # CALI + DRHO

    recon_out = extract_well_section_qaqc_lens(df, "RHOB", lens="bh_recon")
    assert recon_out["qaqc_cond_curve"] == "RHOB_DEN_CORR"
    assert recon_out["qaqc_status"][26] == 1
    assert recon_out["qaqc_status"][0] == 0

    imp_out = extract_well_section_qaqc_lens(df, "NPHI", lens="imputation")
    assert imp_out["qaqc_cond_curve"] == "NPHI_IMP"
    assert imp_out["qaqc_status"][5] == 1
    assert imp_out["qaqc_raw"][5] is None
    assert imp_out["qaqc_cond"][5] == 0.21

    stack_out = extract_well_section_qaqc_lens(
        df,
        "GR",
        lens="net_stack",
        use_env_corrected=True,
        use_normalized=True,
    )
    assert "GR_NORM" in (stack_out["qaqc_cond_curve"] or "")
    assert stack_out["qaqc_status"][10] == 1


def test_audit_well_dataframe_surfaces_conditioning_provenance_origin_and_warnings() -> (
    None
):
    df = _sample_conditioned_df()
    hdr = {
        "conditioning_provenance": {
            "env_corr": {
                "origin_scope": "single-well",
                "assumptions": ["Used fallback bit size 8.5 in"],
                "vendor_detected": {"GR": ["GR_EDTC"]},
            },
            "bh_recon": {
                "origin_scope": "single-well",
                "method": "ridge",
            },
        }
    }
    summary, _ = audit_well_dataframe("2-5-1", df, stage="all", header_data=hdr)
    env_st = summary["stages"]["env_corr"]
    assert env_st["origin_scope"] == "single-well"
    assert env_st["assumptions"] == ["Used fallback bit size 8.5 in"]
    assert env_st["vendor_detected"] == {"GR": ["GR_EDTC"]}
    assert summary["stages"]["bh_recon"]["origin_scope"] == "single-well"
    assert summary["stages"]["bh_recon"]["method"] == "ridge"


def test_stamp_conditioning_provenance_records_ephemeral_timestamp() -> None:
    from quick_pp.app.backend.services.database import _ephemeral_well_headers
    from quick_pp.app.backend.services.workspace import _stamp_conditioning_provenance

    key = (999999, "TEST-STAMP-WELL")
    _ephemeral_well_headers.pop(key, None)
    try:
        _stamp_conditioning_provenance(
            999999,
            "TEST-STAMP-WELL",
            "env_corr",
            {"origin_scope": "multi-well", "assumptions": ["Fallback BS"]},
            persist=False,
        )
        stamped = _ephemeral_well_headers[key]["conditioning_provenance"]["env_corr"]
        assert stamped["origin_scope"] == "multi-well"
        assert stamped["assumptions"] == ["Fallback BS"]
        assert isinstance(stamped["updated_at"], str) and "T" in stamped["updated_at"]
    finally:
        _ephemeral_well_headers.pop(key, None)


def test_detect_sonic_cycle_skip_writable_under_pandas_copy_on_write() -> None:
    from quick_pp.borehole_corrections import detect_sonic_cycle_skip

    n = 60
    dt = np.full(n, 75.0)
    # Multi-sample elevated slowness run (>4 samples) where RHOB is missing (NaN)
    dt[20:28] = 115.0
    rhob = np.full(n, 2.45)
    rhob[20:28] = np.nan

    res = detect_sonic_cycle_skip(dt, rhob=rhob)
    assert res.shape == (n,)
    assert res.dtype == bool
    assert not np.any(res[20:28])
