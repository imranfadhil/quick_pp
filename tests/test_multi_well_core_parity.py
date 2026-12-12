"""Tests for Multi-Well Core-to-Log Parity QC, Root-Cause Diagnostics, and Batch Core Shift."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quick_pp.core_parity import (
    compute_grain_density_parity_stats,
    compute_lag_correlogram,
    compute_perm_parity_stats,
    compute_porosity_parity_stats,
    compute_shoulder_bed_mask,
    detect_core_runs,
    evaluate_well_zone_core_parity,
    smooth_core_to_log_resolution,
)


def _make_synthetic_well(
    well_name: str,
    *,
    zone_configs: dict[str, dict],
    step_m: float = 0.15,
    start_depth: float = 2000.0,
) -> pd.DataFrame:
    """Build a synthetic well DataFrame with controlled porosity profiles and core plugs."""
    rows = []
    cur_d = start_depth
    rng = np.random.default_rng(42)

    for z_name, cfg in zone_configs.items():
        n_rows = int(cfg.get("n_rows", 160))
        depths = cur_d + np.arange(n_rows) * step_m
        # Multi-frequency smooth petrophysical porosity curve (0.08 to 0.28 v/v)
        t = np.linspace(0.0, 4.0 * np.pi, n_rows)
        phit_true = 0.18 + 0.06 * np.sin(t) + 0.03 * np.cos(2.3 * t)
        phit_true = np.clip(phit_true, 0.05, 0.34)

        bias = float(cfg.get("bias", 0.0))
        vclay = np.clip(0.15 + 0.35 * (0.5 - 0.5 * np.sin(t)), 0.02, 0.65)
        vclay_slope = float(cfg.get("vclay_error_slope", 0.0))
        noise = float(cfg.get("noise", 0.004))

        phit_log = np.clip(phit_true + bias + vclay_slope * vclay, 0.01, 0.45)
        phie_log = np.clip(phit_log - 0.18 * vclay, 0.005, 0.45)
        rhob_log = 2.65 * (1.0 - phit_log) + 1.0 * phit_log
        perm_log = 10.0 ** (12.0 * phit_log - 0.8)

        # Core plugs sampled every plug_stride rows
        plug_stride = int(cfg.get("plug_stride", 4))
        core_shift_error_m = float(cfg.get("core_shift_error_m", 0.0))
        cpore = np.full(n_rows, np.nan)
        cperm = np.full(n_rows, np.nan)
        cgd = np.full(n_rows, np.nan)

        cgd_val = float(cfg.get("cgd", 2.65))
        for i in range(12, n_rows - 12, plug_stride):
            # If core was recorded too shallow by core_shift_error_m, plug at depths[i]
            # actually corresponds to log at depths[i] + core_shift_error_m.
            true_d = depths[i] + core_shift_error_m
            true_phi = float(np.interp(true_d, depths, phit_true))
            cpore[i] = np.clip(true_phi + rng.normal(0.0, noise), 0.02, 0.40)
            cperm[i] = max(0.01, 10.0 ** (12.0 * cpore[i] - 0.8 + rng.normal(0.0, 0.1)))
            cgd[i] = cgd_val + rng.normal(0.0, 0.005)

        badhole = np.zeros(n_rows, dtype=float)
        if cfg.get("badhole_frac", 0.0) > 0.0:
            n_bh = int(n_rows * float(cfg["badhole_frac"]))
            badhole[:n_bh] = 1.0
            phit_log[:n_bh] = np.clip(phit_log[:n_bh] + 0.09, 0.01, 0.45)

        zdf = pd.DataFrame(
            {
                "WELL_NAME": well_name,
                "DEPTH": depths,
                "ZONES": z_name,
                "PHIT": phit_log,
                "PHIE": phie_log,
                "RHOB": rhob_log,
                "RHO_MA": np.full(n_rows, float(cfg.get("rho_ma", 2.65))),
                "VCLAY": vclay,
                "SWT": np.full(n_rows, 0.35),
                "PERM": perm_log,
                "CPORE": cpore,
                "CPERM": cperm,
                "CGD": cgd,
                "BADHOLE": badhole,
                "COAL_FLAG": np.zeros(n_rows, dtype=float),
            }
        )
        rows.append(zdf)
        cur_d = float(depths[-1]) + 10.0

    return pd.concat(rows, ignore_index=True)


def test_porosity_and_perm_parity_math_ssot():
    core = np.array([0.10, 0.15, 0.20, 0.25, 0.30])
    pred = core + 0.02  # exact +2 p.u. uniform bias
    st = compute_porosity_parity_stats(core, pred, curve="PHIT")
    assert st["count"] == 5
    assert st["bias"] == pytest.approx(0.02, abs=1e-4)
    assert st["rmse"] == pytest.approx(0.02, abs=1e-4)
    assert st["unbiased_rmse"] == pytest.approx(0.0, abs=1e-4)
    assert st["bias_mse_pct"] == 100
    assert st["within_2pu_pct"] == 100.0
    assert st["pearson_r"] == pytest.approx(1.0, abs=1e-3)
    assert st["rma_slope"] == pytest.approx(1.0, abs=1e-3)

    # Permeability parity in log10 space
    ck = np.array([1.0, 10.0, 100.0, 1000.0])
    pk = ck * 2.0  # +0.301 dec bias
    kp = compute_perm_parity_stats(ck, pk, curve="PERM_TRANS")
    assert kp["count"] == 4
    assert kp["log10_bias"] == pytest.approx(np.log10(2.0), abs=1e-2)
    assert kp["bias_factor"] == pytest.approx(2.0, abs=0.05)
    assert kp["within_half_dec_pct"] == 100.0

    # Grain density implied porosity bias
    gd = compute_grain_density_parity_stats(
        np.array([2.65, 2.66, 2.64, 2.65]),
        np.array([2.71, 2.71, 2.71, 2.71]),
    )
    assert gd["bias_gcc"] == pytest.approx(0.06, abs=1e-3)
    assert gd["implied_phi_bias_pu"] == pytest.approx(3.51, abs=0.2)


def test_multi_well_root_cause_triage_identifies_aligned_shift_bias_and_badhole():
    w_clean = _make_synthetic_well(
        "W-CLEAN",
        zone_configs={
            "ZoneA": {"bias": 0.0, "noise": 0.004},
        },
    )
    w_shifted = _make_synthetic_well(
        "W-SHIFT",
        zone_configs={
            "ZoneA": {"core_shift_error_m": 1.2, "noise": 0.004},
        },
    )
    w_bias = _make_synthetic_well(
        "W-BIAS",
        zone_configs={
            "ZoneA": {"bias": 0.038, "cgd": 2.65, "rho_ma": 2.71, "noise": 0.004},
            "ZoneB": {"badhole_frac": 0.55, "bias": 0.0, "noise": 0.004},
        },
    )

    res = evaluate_well_zone_core_parity(
        [w_clean, w_shifted, w_bias],
        poro_curve="PHIT",
        exclude_badhole=True,
        run_lag_scan=True,
        max_shift_m=4.0,
        lag_step_m=0.1,
    )

    by_key = {(c["well_name"], c["zone"]): c for c in res["cells"]}

    # 1. Clean well -> ALIGNED
    c_clean = by_key[("W-CLEAN", "ZoneA")]
    assert c_clean["diagnosis"]["status"] == "ALIGNED"
    assert c_clean["diagnosis"]["primary_diagnosis"] == "ALIGNED"

    # 2. Shifted well -> DEPTH_MISMATCH with recovered lag ≈ +1.2m
    c_shift = by_key[("W-SHIFT", "ZoneA")]
    assert c_shift["diagnosis"]["primary_diagnosis"] == "DEPTH_MISMATCH"
    assert c_shift["diagnosis"]["recommended_action"] == "core_shift"
    assert c_shift["lag"]["evaluated"] is True
    assert abs(c_shift["lag"]["best_lag_m"] - 1.2) <= 0.2
    assert c_shift["lag"]["confidence"] in ("high", "medium")

    # 3. Overestimated well -> OVERESTIMATE + grain density sub-hint
    c_bias = by_key[("W-BIAS", "ZoneA")]
    assert c_bias["diagnosis"]["primary_diagnosis"] == "OVERESTIMATE"
    assert c_bias["poro"]["bias"] == pytest.approx(0.038, abs=0.006)
    assert any("Grain density mismatch" in h for h in c_bias["diagnosis"]["sub_hints"])

    # 4. Badhole-dominated zone -> BADHOLE_CONTAMINATED
    c_bh = by_key[("W-BIAS", "ZoneB")]
    assert c_bh["diagnosis"]["primary_diagnosis"] == "BADHOLE_CONTAMINATED"
    assert c_bh["poro"]["excluded_count"] > 0


def test_core_run_detection_shoulder_beds_and_resolution_smoothing():
    # Two barrels separated by 8 m gap
    depths = np.concatenate(
        [np.linspace(2000.0, 2006.0, 12), np.linspace(2014.0, 2020.0, 10)]
    )
    runs = detect_core_runs(depths, gap_threshold_m=3.0)
    assert len(runs) == 2
    assert runs[0]["plug_count"] == 12
    assert runs[1]["plug_count"] == 10

    # Shoulder-bed gradient detection on sharp step
    d = np.arange(0.0, 10.0, 0.15)
    phi = np.where(d < 5.0, 0.06, 0.26)
    sh = compute_shoulder_bed_mask(d, phi, poro_grad_threshold=0.08)
    assert sh.any()
    assert not sh[0] and not sh[-1]

    # Resolution smoothing dampens single-plug spike
    cd = np.array([100.0, 100.2, 100.4, 100.6, 100.8])
    cv = np.array([0.15, 0.15, 0.30, 0.15, 0.15])
    sm = smooth_core_to_log_resolution(cd, cv, window_m=0.5)
    assert sm[2] < cv[2] and sm[2] > 0.15


def test_lag_correlogram_recovers_negative_shift():
    d = np.arange(2000.0, 2030.0, 0.15)
    log_phi = (
        0.18 + 0.07 * np.sin((d - 2000.0) * 0.6) + 0.03 * np.cos((d - 2000.0) * 1.4)
    )
    plug_d = np.arange(2004.0, 2026.0, 0.6)
    # Core recorded too deep by 0.9 m -> needs -0.9 m shift
    plug_phi = np.interp(plug_d - 0.9, d, log_phi)
    lag = compute_lag_correlogram(
        plug_d, plug_phi, d, log_phi, max_shift_m=3.0, step_m=0.1
    )
    assert lag["evaluated"] is True
    assert abs(lag["best_lag_m"] - (-0.9)) <= 0.15
    assert lag["confidence"] == "high"


def test_workspace_core_parity_and_batch_shift_endpoints(monkeypatch):
    from fastapi.testclient import TestClient

    from quick_pp.app.backend.main import app
    from quick_pp.app.backend.services import workspace as ws

    w_clean = _make_synthetic_well("W-A", zone_configs={"Z1": {"bias": 0.0}})
    w_shift = _make_synthetic_well(
        "W-B", zone_configs={"Z1": {"core_shift_error_m": 1.05}}
    )
    store = {"W-A": w_clean.copy(), "W-B": w_shift.copy()}

    monkeypatch.setattr(
        ws,
        "_load_multi_well_dfs",
        lambda project_id, well_names=None, **kw: [
            store[w].copy() for w in (well_names or list(store.keys())) if w in store
        ],
    )
    monkeypatch.setattr(ws, "is_demo_mode", lambda: True)

    def _fake_save(project_id, well_name, curves_df, clear_nulls=False):
        df = store[well_name].copy()
        idx_map = {round(float(d), 4): i for i, d in enumerate(df["DEPTH"])}
        for col in curves_df.columns:
            if col == "DEPTH":
                continue
            if col not in df.columns:
                df[col] = np.nan
            arr = df[col].to_numpy(dtype=float, copy=True)
            for d_val, c_val in zip(curves_df["DEPTH"], curves_df[col], strict=False):
                ix = idx_map.get(round(float(d_val), 4))
                if ix is not None:
                    arr[ix] = c_val
            df[col] = arr
        store[well_name] = df
        return len(curves_df)

    monkeypatch.setattr(ws, "_save_curves_to_well", _fake_save)
    monkeypatch.setattr(ws, "_update_in_memory_well_cache", lambda *a, **kw: None)

    client = TestClient(app)

    # 1. Run core parity QC endpoint
    r1 = client.post(
        "/quick_pp/workspace/projects/999/multi_well_qaqc/core_parity",
        json={"poro_curve": "PHIT", "run_lag_scan": True, "max_shift_m": 4.0},
    )
    assert r1.status_code == 200, r1.text
    body = r1.json()
    assert body["field_summary"]["cored_wells"] == 2
    by_w = {c["well_name"]: c for c in body["cells"]}
    assert by_w["W-A"]["diagnosis"]["status"] == "ALIGNED"
    assert by_w["W-B"]["diagnosis"]["primary_diagnosis"] == "DEPTH_MISMATCH"
    best_lag = by_w["W-B"]["lag"]["best_lag_m"]
    assert abs(best_lag - 1.05) <= 0.2

    # 2. Apply batch affine core shift on W-B and verify CPORE_UNSHIFTED preserved + RMSE drops
    r2 = client.post(
        "/quick_pp/workspace/projects/999/multi_well_qaqc/batch_core_shift",
        json={
            "shifts": [{"well_name": "W-B", "zone": "Z1", "delta_m": best_lag}],
            "poro_curve": "PHIT",
            "save": True,
        },
    )
    assert r2.status_code == 200, r2.text
    shift_res = r2.json()["results"][0]
    assert shift_res["after_rmse"] < shift_res["before_rmse"] * 0.5
    assert "CPORE_UNSHIFTED" in store["W-B"].columns
    assert store["W-B"]["CPORE_UNSHIFTED"].notna().any()
