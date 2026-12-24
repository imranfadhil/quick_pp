"""Cross-language golden test vectors & backend API contract verification (Python side).

Reads the shared deterministic JSON vectors from ``tests/golden/*.json`` (verified
identically by ``quick_pp/app/frontend/tests/goldenVectors.test.mjs`` in Node CI)
and asserts strict numerical parity plus API / serialization contracts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from quick_pp import constants as C
from quick_pp.app.backend.services.ancillary import (
    align_and_shift_core_depths,
    compute_survey_minimum_curvature,
)
from quick_pp.app.backend.services.meta import get_meta_constants, get_meta_constants_v1
from quick_pp.app.backend.services.workspace import (
    WorkspaceHCCorrectionRequest,
    _resolve_constant_hi_hc,
)
from quick_pp.app.backend.utils.json_sanitize import (
    dataframe_to_json_records,
    safe_float_or_none,
    sanitize_json_value,
)
from quick_pp.environment import arps_resistivity
from quick_pp.qaqc import estimate_hc_hydrogen_index
from quick_pp.saturation import (
    compute_continuous_m,
    estimate_b_waxman_smits,
    estimate_m_archie,
    estimate_qv_from_swb,
    estimate_rw_temperature_salinity,
    formation_temperature_c,
    halite_saturated_rw,
    salinity_from_rw,
)
from quick_pp.utils import interpolate_tvd_on_md

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


def _load_golden(name: str) -> dict:
    return json.loads((GOLDEN_DIR / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Rw(T, S) Bateman-Konen Gen-9, Arps, Halite Rw, Qv
# ---------------------------------------------------------------------------
def test_golden_rw_arps():
    data = _load_golden("rw_arps.json")
    rtol, atol = data["rtol"], data["atol"]

    for case in data["rw_gen9"]:
        rw = float(
            estimate_rw_temperature_salinity(case["temp_c"], case["salinity_ppm"])
        )
        assert np.isclose(rw, case["expected_rw"], rtol=rtol, atol=atol)
        sal_rt = float(salinity_from_rw(rw, case["temp_c"]))
        assert np.isclose(
            sal_rt, case["expected_salinity_roundtrip"], rtol=1e-4, atol=1e-2
        )

    for case in data["arps_shift"]:
        rw_t_c = float(
            arps_resistivity(case["rw_ref"], case["ref_temp_c"], case["target_temp_c"])
        )
        assert np.isclose(
            rw_t_c, case["expected_rw_celsius_form"], rtol=rtol, atol=atol
        )
        t1_f = case["ref_temp_c"] * 9.0 / 5.0 + 32.0
        t2_f = case["target_temp_c"] * 9.0 / 5.0 + 32.0
        rw_t_f = case["rw_ref"] * (t1_f + C.ARPS_OFFSET_F) / (t2_f + C.ARPS_OFFSET_F)
        assert np.isclose(
            rw_t_f, case["expected_rw_fahrenheit_form"], rtol=rtol, atol=atol
        )

    for case in data["halite_rw"]:
        rw_h = float(halite_saturated_rw(case["temp_c"]))
        assert np.isclose(rw_h, case["expected_rw"], rtol=rtol, atol=atol)

    for case in data["qv_from_swb"]:
        qv = float(estimate_qv_from_swb(case["swb"], case["salinity_ppm"]))
        assert np.isclose(qv, case["expected_qv"], rtol=rtol, atol=atol)

    for case in data["b_waxman_smits"]:
        b_val = float(estimate_b_waxman_smits(case["temp_c"], case["rw"]))
        assert np.isclose(b_val, case["expected_b"], rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# 2. Continuous Cementation Exponent m(phi)
# ---------------------------------------------------------------------------
def test_golden_continuous_m():
    data = _load_golden("continuous_m.json")
    rtol, atol = data["rtol"], data["atol"]

    for case in data["cases"]:
        phis = (
            np.array([case["phis"]], dtype=float)
            if case.get("phis") is not None
            else None
        )
        phi_vug = (
            np.array([case["phi_vug"]], dtype=float)
            if case.get("phi_vug") is not None
            else None
        )
        m_val = float(
            np.asarray(
                compute_continuous_m(
                    np.array([case["phi"]], dtype=float),
                    method=case["model"],
                    salinity_ppm=case["salinity_ppm"],
                    phis=phis,
                    phi_vug=phi_vug,
                )
            )[0]
        )
        assert np.isclose(m_val, case["expected_m"], rtol=rtol, atol=atol), (
            f"Model {case['model']} phi={case['phi']}: got {m_val}, expected {case['expected_m']}"
        )


# ---------------------------------------------------------------------------
# 3. Minimum Curvature Trajectory (standard, duplicate MD keep-last, extrapolation)
# ---------------------------------------------------------------------------
def test_golden_trajectory():
    data = _load_golden("trajectory.json")
    rtol, atol = data["rtol"], data["atol"]

    std = data["standard"]
    traj = compute_survey_minimum_curvature(
        std["surveys"], kb_elevation=std["kb_elevation_m"]
    )
    for row, exp in zip(
        traj.to_dict(orient="records"), std["expected_stations"], strict=False
    ):
        assert np.isclose(row["md"], exp["md"], rtol=rtol, atol=atol)
        assert np.isclose(row["tvd"], exp["tvd"], rtol=rtol, atol=atol)
        assert np.isclose(row["tvdss"], exp["tvdss"], rtol=rtol, atol=atol)

    grid_tvd = interpolate_tvd_on_md(
        np.array(std["md_grid"], dtype=float),
        traj["md"].to_numpy(),
        traj["tvd"].to_numpy(),
        traj["inc"].to_numpy(),
    )
    grid_tvdss = grid_tvd - std["kb_elevation_m"]
    np.testing.assert_allclose(grid_tvd, std["expected_grid_tvd"], rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        grid_tvdss, std["expected_grid_tvdss"], rtol=rtol, atol=atol
    )

    # Non-finite MD guard
    nan_out = interpolate_tvd_on_md(
        np.array([np.nan, 250.0]),
        traj["md"].to_numpy(),
        traj["tvd"].to_numpy(),
        traj["inc"].to_numpy(),
    )
    assert np.isnan(nan_out[0]) and np.isfinite(nan_out[1])

    # Duplicate MD keep-last
    dup = data["duplicate_md"]
    traj_dup = compute_survey_minimum_curvature(
        dup["surveys"], kb_elevation=dup["kb_elevation_m"]
    )
    for _, r in traj_dup.iterrows():
        exp = dup["expected_by_md"][str(float(r["md"]))]
        assert np.isclose(float(r["tvd"]), exp["tvd"], rtol=rtol, atol=atol)
        assert np.isclose(float(r["tvdss"]), exp["tvdss"], rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# 4. Hydrocarbon HI & Theoretical Correction Angle
# ---------------------------------------------------------------------------
def test_golden_hc_corr():
    data = _load_golden("hc_corr.json")
    rtol, atol = data["rtol"], data["atol"]

    for case in data["cases"]:
        hi = float(estimate_hc_hydrogen_index(case["rho_hc"], case["fluid_type"]))
        assert np.isclose(hi, case["expected_hi_hc"], rtol=rtol, atol=atol)
        d_rho = case["rho_water"] - case["rho_hc"]
        d_hi = case["hi_water"] - hi
        angle = math.degrees(math.atan2(d_rho, d_hi))
        assert np.isclose(angle, case["expected_angle_deg"], rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# 5. Unified Geothermal Model
# ---------------------------------------------------------------------------
def test_golden_geothermal():
    data = _load_golden("geothermal.json")
    rtol, atol = data["rtol"], data["atol"]

    defs = data["defaults"]
    assert np.isclose(C.DEFAULT_SURFACE_TEMP_C, defs["surface_temp_c"])
    assert np.isclose(C.DEFAULT_SURFACE_TEMP_F, defs["surface_temp_f"])
    assert np.isclose(C.DEFAULT_SEABED_TEMP_C, defs["seabed_temp_c"])
    assert np.isclose(C.DEFAULT_GEOTHERMAL_GRADIENT_C_PER_KM, defs["gradient_c_per_km"])
    assert np.isclose(
        C.DEFAULT_GEOTHERMAL_GRADIENT_F_PER_100FT, defs["gradient_f_per_100ft"]
    )

    for case in data["cases"]:
        t_m = float(
            formation_temperature_c(
                case["tvd_m"],
                surface_temp=case["surface_temp_c"],
                gradient=case["gradient_c_per_km"],
                meas_system="metric",
            )
        )
        t_i = float(
            formation_temperature_c(
                case["tvd_m"],
                surface_temp=case["surface_temp_f"],
                gradient=case["gradient_f_per_1000ft"],
                meas_system="imperial",
            )
        )
        assert np.isclose(t_m, case["expected_temp_c"], rtol=rtol, atol=atol)
        assert np.isclose(
            t_i, case["expected_temp_c_from_imperial"], rtol=rtol, atol=atol
        )
        assert np.isclose(t_m, t_i, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 6. Core Depth Shift (piecewise linear tie-points)
# ---------------------------------------------------------------------------
def test_golden_core_depth_shift():
    import pandas as pd

    data = _load_golden("core_depth_shift.json")
    rtol, atol = data["rtol"], data["atol"]
    pw = data["piecewise"]

    core_df = pd.DataFrame({"depth": pw["core_depths"]})
    shift_table = [(tp["coreDepth"], tp["logDepth"]) for tp in pw["tie_points"]]
    aligned = align_and_shift_core_depths(core_df, shift_table=shift_table)
    # Interior points match piecewise linear interpolation identically
    for idx in [1, 2, 3, 4, 5]:
        assert np.isclose(
            float(aligned["depth"].iloc[idx]),
            pw["expected_log_depths"][idx],
            rtol=rtol,
            atol=atol,
        )


# ---------------------------------------------------------------------------
# 7. Permeability Transform Evaluator
# ---------------------------------------------------------------------------
def test_golden_perm_transform():
    data = _load_golden("perm_transform.json")
    rtol, atol = data["rtol"], data["atol"]

    for case in data["cases"]:
        phi = case["phi"]
        a, b = case["a"], case["b"]
        if phi <= 0:
            assert case["expected_k"] is None
            continue
        log_k = math.log10(a) + (
            b * phi if case["eq_type"] == "semilog_exp" else b * math.log10(phi)
        )
        for pred in case["extra_predictors"]:
            coeff = case["extra_coeffs"][pred]
            val = case["extra_vals"][pred]
            if pred == "SWIRR":
                log_k += coeff * math.log10(max(1e-3, min(1.0, val)))
            else:
                log_k += coeff * val
        k = 10.0**log_k
        assert np.isclose(k, case["expected_k"], rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# 8. Water-Leg Calibration (100% water sand Archie m recovery)
# ---------------------------------------------------------------------------
def test_golden_water_leg_calibration():
    data = _load_golden("water_leg_calibration.json")
    rtol, atol = data["rtol"], data["atol"]

    m_arr = estimate_m_archie(
        np.array(data["rt"], dtype=float),
        data["true_rw"],
        np.array(data["phit"], dtype=float),
    )
    assert np.allclose(m_arr, data["true_m"], rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# 9. Bulk Volumes Mass Balance
# ---------------------------------------------------------------------------
def test_golden_bulk_volumes():
    data = _load_golden("bulk_volumes.json")
    rtol, atol = data["rtol"], data["atol"]

    wbm = data["wbm_case"]
    for i in range(len(wbm["phit"])):
        phit = wbm["phit"][i]
        phie = wbm["phie"][i]
        swt = wbm["swt"][i]
        sxot = wbm["sxot"][i]
        bvw = phit * swt
        cbw = max(0.0, phit - phie)
        bvwe = max(0.0, bvw - cbw)
        bvhc = max(0.0, phit - bvw)
        bv_res = phit * max(0.0, 1.0 - sxot)
        bv_mov = max(0.0, bvhc - bv_res)
        assert np.isclose(bvw, wbm["expected_bvw"][i], rtol=rtol, atol=atol)
        assert np.isclose(cbw, wbm["expected_cbw"][i], rtol=rtol, atol=atol)
        assert np.isclose(bvwe, wbm["expected_bvwe"][i], rtol=rtol, atol=atol)
        assert np.isclose(bvhc, wbm["expected_bvhc"][i], rtol=rtol, atol=atol)
        assert np.isclose(bv_res, wbm["expected_bv_res_hc"][i], rtol=rtol, atol=atol)
        assert np.isclose(bv_mov, wbm["expected_bv_mov_hc"][i], rtol=rtol, atol=atol)
        assert np.isclose(cbw + bvwe + bv_res + bv_mov, phit, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# Backend Contract Tests (Constants Registry, Strict Null JSON, HI_hc)
# ---------------------------------------------------------------------------
def test_meta_constants_endpoint_payload_is_strictly_json_compliant():
    payload = get_meta_constants()
    payload_v1 = get_meta_constants_v1()
    assert payload == payload_v1
    assert payload["schema_version"] == C.CONSTANTS_SCHEMA_VERSION
    assert payload["geothermal"]["default_surface_temp_c"] == 25.0
    assert payload["geothermal"]["default_surface_temp_f"] == 77.0
    assert payload["geothermal"]["default_gradient_c_per_km"] == 30.0
    # Strict RFC 8259 check: allow_nan=False must succeed
    serialized = json.dumps(payload, allow_nan=False)
    assert "NaN" not in serialized and "Infinity" not in serialized


def test_safe_float_or_none_never_coerces_invalid_to_zero():
    import pandas as pd

    assert safe_float_or_none(float("nan")) is None
    assert safe_float_or_none(float("inf")) is None
    assert safe_float_or_none(float("-inf")) is None
    assert safe_float_or_none(None) is None
    assert safe_float_or_none("not-a-number") is None
    assert safe_float_or_none(True) is None
    assert safe_float_or_none(complex(float("nan"), 1.0)) is None
    assert safe_float_or_none(complex(0.25, 0.0)) == pytest.approx(0.25)
    assert safe_float_or_none(0.0) == 0.0

    df = pd.DataFrame({"A": [1.5, np.nan, np.inf], "B": [-np.inf, 0.0, 2.0]})
    recs = dataframe_to_json_records(df)
    assert recs == [
        {"A": 1.5, "B": None},
        {"A": None, "B": 0.0},
        {"A": None, "B": 2.0},
    ]
    serialized = json.dumps(sanitize_json_value(recs), allow_nan=False)
    assert "null" in serialized


def test_hi_hc_authoritative_backend_resolution_and_override():
    # Auto mode: backend computes HI_hc authoritatively from rho_hc + hc_fluid_type
    req_gas = WorkspaceHCCorrectionRequest(rho_hc=0.18, hc_fluid_type="auto")
    assert _resolve_constant_hi_hc(req_gas) == pytest.approx(2.2 * 0.18)

    req_oil = WorkspaceHCCorrectionRequest(rho_hc=0.75, hc_fluid_type="auto")
    assert _resolve_constant_hi_hc(req_oil) == pytest.approx(1.0)

    # Explicit hi_hc_override wins over both backend estimate and legacy hi_hc
    req_override = WorkspaceHCCorrectionRequest(
        rho_hc=0.80, hc_fluid_type="auto", hi_hc=0.90, hi_hc_override=0.62
    )
    assert _resolve_constant_hi_hc(req_override) == pytest.approx(0.62)
