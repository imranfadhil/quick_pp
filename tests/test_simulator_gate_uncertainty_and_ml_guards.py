"""Tests for the post-formatting ASCII simulator deck compiler gate, OSDU
handover provenance manifest, Iman-Conover correlated Monte Carlo uncertainty
(oil STOIIP & gas GIIP), mandatory blind-well GroupKFold ML/conformal
calibration, and safe MLflow model artifact loading.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quick_pp.app.backend.fastapi_mlflow.safe_loader import (
    UnsafeModelArtifactError,
    inspect_mlflow_artifact_dir,
    validate_mlflow_model_uri,
)
from quick_pp.deliverables.validators import validate_simulator_deck_ascii
from quick_pp.handover import build_osdu_provenance_manifest
from quick_pp.machine_learning.train_pipeline import build_blind_well_groups, split_data
from quick_pp.machine_learning.utils import ConformalMultiOutputRegressor
from quick_pp.rock_type import train_and_validate_rock_type_classifier
from quick_pp.uncertainty import mc_volumetric_uncertainty, sample_lhs_parameters

# ---------------------------------------------------------------------------
# 1. Post-Formatting ASCII Simulator Deck Compiler Gate (SWOF / SGOF / JFUNC)
# ---------------------------------------------------------------------------


def test_simulator_deck_ascii_compiler_gate_valid_and_invalid_cases():
    valid_deck = """
-- Valid 3-phase SCAL tables
SWOF
  0.2000  0.0000  0.8500  12.5000
  0.4000  0.0800  0.4200   4.2000
  0.6000  0.2500  0.1200   1.5000
  0.8000  0.6000  0.0000   0.2000
/
SGOF
  0.0000  0.0000  0.8500   0.0000
  0.2000  0.0500  0.4500   1.2000
  0.5000  0.3200  0.1000   3.8000
  0.7500  0.7500  0.0000   8.5000
/
JFUNC
  BOTH  25.0  15.0  0.5  0.5  XY /
"""
    gate_ok = validate_simulator_deck_ascii(valid_deck)
    assert gate_ok.status == "PASS"
    assert gate_ok.metrics["swof_tables"] == 1
    assert gate_ok.metrics["sgof_tables"] == 1
    assert gate_ok.metrics["jfunc_checked"] is True

    # Rounded duplicate Sw collision + Stone I/II endpoint mismatch + bad JFUNC IFT
    bad_deck = """
SWOF
  0.2000  0.0000  0.8500  12.5000
  0.2000  0.0500  0.5000   5.0000
  0.8000  0.6000  0.0000   0.2000
/
SGOF
  0.0000  0.0000  0.7000   0.0000
  0.8500  0.7500  0.0000   5.0000
/
JFUNC
  OIL  -5.0  15.0  0.5  0.5  XY /
"""
    gate_fail = validate_simulator_deck_ascii(bad_deck)
    assert gate_fail.status == "FAIL"
    errs = " | ".join(gate_fail.metrics["errors"])
    assert "strictly increasing" in errs
    assert "Stone I/II" in errs
    assert "Swc" in errs and "Sg_max" in errs
    assert "interfacial tension" in errs


# ---------------------------------------------------------------------------
# 2. OSDU CalcRun Provenance Manifest
# ---------------------------------------------------------------------------


def test_osdu_provenance_manifest_hashes_and_calc_runs():
    manifest = {
        "project_name": "Alpha",
        "quick_pp_version": "0.3.10",
        "wells": {"W1": {}},
    }
    runs = [
        {
            "run_id": "run-abc",
            "module": "saturation",
            "method": "waxman_smits",
            "triggered_by": "ui",
            "ts_utc": "2026-01-01T00:00:00+00:00",
            "code_version": "0.3.10",
            "git_sha": "deadbeef1234",
            "input_curve_hashes": {"PHIT": "a" * 64},
            "output_curve_names": ["SWT"],
        }
    ]
    osdu_1 = build_osdu_provenance_manifest(
        manifest, calc_runs=runs, artifact_hashes={"W1.las": "b" * 64}
    )
    osdu_2 = build_osdu_provenance_manifest(
        manifest, calc_runs=runs, artifact_hashes={"W1.las": "b" * 64}
    )
    assert osdu_1["schema_kind"] == "osdu:wks:dataset--File.Generic:1.0.0"
    assert len(osdu_1["manifest_sha256"]) == 64
    assert osdu_1["manifest_sha256"] == osdu_2["manifest_sha256"]
    assert osdu_1["calc_run_count"] == 1
    assert osdu_1["calc_runs"][0]["run_id"] == "run-abc"


# ---------------------------------------------------------------------------
# 3. Correlated Uncertainty (Iman-Conover), GIIP, NTG, Lognormal & Triangular
# ---------------------------------------------------------------------------


def test_iman_conover_correlation_giip_and_distribution_types():
    # Marginal distributions: triangular, lognormal, truncated normal
    df_s = sample_lhs_parameters(
        {
            "porosity": {"dist": "triangular", "min": 0.12, "mode": 0.22, "max": 0.30},
            "water_saturation": {
                "dist": "normal",
                "min": 0.10,
                "max": 0.65,
                "mean": 0.30,
                "std": 0.08,
            },
            "area": {
                "dist": "lognormal",
                "mean": 1200.0,
                "std": 300.0,
                "min": 400.0,
                "max": 3000.0,
            },
        },
        n_samples=2000,
        seed=42,
        correlations={("porosity", "water_saturation"): -0.75},
    )
    assert df_s["porosity"].min() >= 0.12 and df_s["porosity"].max() <= 0.30
    assert df_s["area"].min() >= 400.0 and df_s["area"].max() <= 3000.0

    # Gas GIIP simulation with NTG, contact depth uncertainty, and negative phi-Sw correlation
    res_gas = mc_volumetric_uncertainty(
        area_bound={"dist": "lognormal", "mean": 1000.0, "std": 200.0},
        thickness_bound=(80.0, 100.0, 130.0),  # 3-tuple triangular
        porosity_bound=(0.14, 0.28, 0.21, 0.03),
        water_saturation_bound=(0.15, 0.55, 0.28, 0.07),
        volume_factor_bound=(0.0042, 0.0050),  # Bg in rcf/scf
        recovery_factor_bound=(0.65, 0.80),
        ntg_bound=(0.65, 0.85),
        contact_depth_bound=(8090.0, 8110.0),
        top_structure_depth_ft=8000.0,
        fluid_type="gas",
        correlations={("porosity", "water_saturation"): -0.75},
        n_try=2500,
        seed=42,
    )
    assert res_gas["fluid_type"] == "gas"
    assert res_gas["unit"] == "Bscf"
    assert (
        res_gas["percentiles"]["P10"]
        < res_gas["percentiles"]["P50"]
        < res_gas["percentiles"]["P90"]
    )
    rho_phi_sw = res_gas["achieved_correlations"]["porosity__water_saturation"]
    assert -0.82 <= rho_phi_sw <= -0.68


# ---------------------------------------------------------------------------
# 4. Mandatory Blind-Well GroupKFold ML & Conformal Calibration
# ---------------------------------------------------------------------------


def test_blind_well_group_kfold_split_conformal_and_rock_type_classifier():
    rng = np.random.default_rng(123)
    rows = []
    for w_idx in range(4):
        w_name = f"WELL-{w_idx + 1}"
        n_w = 40
        depth = np.linspace(2000.0, 2000.0 + 0.5 * (n_w - 1), n_w)
        gr = rng.uniform(20.0, 110.0, n_w)
        nphi = 0.10 + 0.002 * gr + rng.normal(0, 0.01, n_w)
        rhob = 2.65 - 0.003 * gr + rng.normal(0, 0.02, n_w)
        rt = np.where(gr < 60.0, 25.0, 2.5)
        phit = np.clip((2.65 - rhob) / 1.65, 0.02, 0.35)
        rock_flag = np.where(gr < 50.0, 1, np.where(gr < 80.0, 2, 3))
        for i in range(n_w):
            rows.append(
                {
                    "WELL_NAME": w_name,
                    "DEPTH": depth[i],
                    "GR": gr[i],
                    "NPHI": nphi[i],
                    "RHOB": rhob[i],
                    "RT": rt[i],
                    "PHIT": phit[i],
                    "ROCK_FLAG": rock_flag[i],
                }
            )
    df = pd.DataFrame(rows)

    # 1. split_data defaults to blind-well GroupKFold with zero well overlap
    X_tr, X_te, y_tr, y_te = split_data(df, ["PHIT"], ["GR", "NPHI", "RHOB"])
    tr_wells = set(df.loc[X_tr.index, "WELL_NAME"])
    te_wells = set(df.loc[X_te.index, "WELL_NAME"])
    assert len(te_wells) >= 1
    assert tr_wells.isdisjoint(te_wells)

    # 2. Single-well fallback uses contiguous spatial depth blocks (>= 15 m) with warning
    df_single = df[df["WELL_NAME"] == "WELL-1"].copy()
    df_single["DEPTH"] = np.linspace(2000.0, 2080.0, len(df_single))
    grp_s, strat_s, warn_s = build_blind_well_groups(df_single, min_block_span_m=15.0)
    assert strat_s == "single_well_spatial_blocks"
    assert warn_s is not None
    assert len(np.unique(grp_s)) >= 2

    # 3. ConformalMultiOutputRegressor computes blind-well GroupKFold OOF residuals
    conf = ConformalMultiOutputRegressor(cv=3, random_state=42, enforce_physics=False)
    conf.fit(
        df[["GR", "NPHI", "RHOB"]],
        df[["PHIT"]],
        groups=df["WELL_NAME"].to_numpy(),
    )
    assert conf.calibration_strategy_ == "group_kfold_blind_well"
    y_pred, y_lo, y_hi = conf.predict_interval(df[["GR", "NPHI", "RHOB"]])
    assert np.all(y_lo <= y_pred + 1e-9) and np.all(y_pred <= y_hi + 1e-9)

    # 4. Rock type classifier uses blind_well_group_kfold across multi-well dataset
    rt_out = train_and_validate_rock_type_classifier(
        df, model_type="random_forest", random_state=42
    )
    assert rt_out["metrics"]["validation_strategy"] == "blind_well_group_kfold"


# ---------------------------------------------------------------------------
# 5. Safe MLflow Model Artifact & URI Allowlist Loader
# ---------------------------------------------------------------------------


def test_safe_mlflow_loader_blocks_traversal_untrusted_schemes_and_pickle(tmp_path):
    allowed_root = tmp_path / "mlruns"
    safe_dir = allowed_root / "exp1" / "model_onnx"
    unsafe_dir = allowed_root / "exp1" / "model_pkl"
    outside_dir = tmp_path / "outside"
    safe_dir.mkdir(parents=True)
    unsafe_dir.mkdir(parents=True)
    outside_dir.mkdir(parents=True)

    (safe_dir / "model.onnx").write_bytes(b"ONNX_DUMMY")
    (safe_dir / "MLmodel").write_text("flavors:\n  onnx: {}\n", encoding="utf-8")
    (unsafe_dir / "model.pkl").write_bytes(b"PICKLE_DUMMY")

    # Trusted registry URI and allowlisted safe ONNX directory pass
    assert validate_mlflow_model_uri("models:/petro_poro/3") == "models:/petro_poro/3"
    resolved = validate_mlflow_model_uri(str(safe_dir), allowed_roots=[allowed_root])
    assert resolved == str(safe_dir.resolve())
    audit = inspect_mlflow_artifact_dir(safe_dir)
    assert audit["verified_safe"] is True
    assert "model.onnx" in audit["safe_files"]

    # Path traversal blocked
    with pytest.raises(UnsafeModelArtifactError, match="Path traversal"):
        validate_mlflow_model_uri(
            f"{safe_dir}/../../outside", allowed_roots=[allowed_root]
        )

    # Arbitrary remote HTTP/S3 URI blocked
    with pytest.raises(UnsafeModelArtifactError, match="Untrusted MLflow URI scheme"):
        validate_mlflow_model_uri(
            "https://evil.example.com/model.pkl", allowed_roots=[allowed_root]
        )

    # Local path outside allowlisted root blocked
    with pytest.raises(UnsafeModelArtifactError, match="outside allowlisted"):
        validate_mlflow_model_uri(str(outside_dir), allowed_roots=[allowed_root])

    # Pickle artifact blocked by default
    with pytest.raises(UnsafeModelArtifactError, match="Blocked unsafe serialized"):
        inspect_mlflow_artifact_dir(unsafe_dir)
