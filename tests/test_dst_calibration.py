"""Unit and API tests for single-interval and commingled selective-perf DST calibration."""

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from quick_pp.app.backend.services import workspace as ws
from quick_pp.dst_calibration import (
    build_net_mask,
    compare_test,
    compare_tests,
    group_perf_tests,
    intervals_kh_log,
)


def _synthetic_well_df():
    """Depth 1000..1040 m (step 0.5 m) with permeable sand in perfs AND in the unperforated gap."""
    depth = np.arange(1000.0, 1040.5, 0.5)
    perm = np.full_like(depth, 10.0)
    # Perf 1: 1002..1006 -> perm = 100 mD (net)
    perm[(depth >= 1002.0) & (depth <= 1006.0)] = 100.0
    # Unperforated gap: 1006.5..1014.5 -> high-perm net sand (500 mD!) that must NOT be counted
    perm[(depth > 1006.0) & (depth < 1015.0)] = 500.0
    # Perf 2: 1015..1019 -> perm = 200 mD (net)
    perm[(depth >= 1015.0) & (depth <= 1019.0)] = 200.0
    # Perf 3: 1025..1027 -> perm = 50 mD (shale/non-net)
    perm[(depth >= 1025.0) & (depth <= 1027.0)] = 50.0

    phie = np.full_like(depth, 0.20)
    vsh = np.full_like(depth, 0.10)
    # Make Perf 3 non-net
    vsh[(depth >= 1025.0) & (depth <= 1027.0)] = 0.80

    return pd.DataFrame({"DEPTH": depth, "PERM": perm, "PHIE": phie, "VSHALE": vsh})


def test_single_interval_compare_test_backwards_compatible():
    df = _synthetic_well_df()
    depth = df["DEPTH"].to_numpy()
    perm = df["PERM"].to_numpy()
    net = build_net_mask(df, 0.05, 0.5, None)

    res = compare_test(
        {"name": "DST_SINGLE", "top": 1002.0, "bottom": 1006.0, "kh_reported": 900.0},
        depth,
        perm,
        net,
        use_net=True,
    )
    # 9 samples (1002.0 .. 1006.0 step 0.5) * 100 mD * 0.5 m = 450 mD.m
    assert res["name"] == "DST_SINGLE"
    assert res["interval_count"] == 1
    assert res["is_commingled"] is False
    assert res["kh_log"] == pytest.approx(450.0)
    assert res["ratio"] == pytest.approx(2.0)
    assert res["multiplier"] == pytest.approx(2.0)
    assert res["usable"] is True
    assert len(res["intervals"]) == 1
    assert res["intervals"][0]["kh_share"] == pytest.approx(1.0)


def test_commingled_selective_perfs_exclude_unperforated_net_gap():
    df = _synthetic_well_df()
    depth = df["DEPTH"].to_numpy()
    perm = df["PERM"].to_numpy()
    net = build_net_mask(df, 0.05, 0.5, None)

    # Enter kh_reported ONLY on the first row; leave sibling rows blank
    perfs = [
        {
            "name": "DST_1",
            "top": 1002.0,
            "bottom": 1006.0,
            "test_type": "DST",
            "fluid_type": "OIL",
            "kh_reported": 2700.0,
        },
        {"name": "DST_1", "top": 1015.0, "bottom": 1019.0},
        {"name": "DST_1", "top": 1025.0, "bottom": 1027.0},
        # Plain completion perf with no DST data anywhere in its group -> omitted
        {"name": "PERF_ONLY", "top": 1030.0, "bottom": 1035.0},
    ]

    results = compare_tests(perfs, depth, perm, net, use_net=True)
    assert len(results) == 1
    r = results[0]

    # Perf 1 net kh = 9 * 100 * 0.5 = 450 mD.m
    # Perf 2 net kh = 9 * 200 * 0.5 = 900 mD.m
    # Perf 3 net kh = 0 (non-net)
    # Unperforated gap (500 mD sand) MUST NOT be included!
    assert r["name"] == "DST_1"
    assert r["is_commingled"] is True
    assert r["interval_count"] == 3
    assert r["top"] == 1002.0
    assert r["bottom"] == 1027.0
    assert r["gross_thickness"] == pytest.approx(4.0 + 4.0 + 2.0)
    assert r["envelope_thickness"] == pytest.approx(25.0)
    assert r["kh_dst"] == pytest.approx(2700.0)
    assert r["kh_log"] == pytest.approx(1350.0)
    assert r["ratio"] == pytest.approx(2.0)
    assert r["usable"] is True
    assert r["warnings"] == []

    shares = [iv["kh_share"] for iv in r["intervals"]]
    assert shares[0] == pytest.approx(450.0 / 1350.0)
    assert shares[1] == pytest.approx(900.0 / 1350.0)
    assert shares[2] == pytest.approx(0.0)
    assert sum(shares) == pytest.approx(1.0)


def test_commingled_identical_excel_paste_repeats_do_not_double_count():
    df = _synthetic_well_df()
    depth = df["DEPTH"].to_numpy()
    perm = df["PERM"].to_numpy()
    net = build_net_mask(df, 0.05, 0.5, None)

    perfs = [
        {"name": "DST_1", "top": 1002.0, "bottom": 1006.0, "kh_reported": 1350.0},
        {"name": "DST_1", "top": 1015.0, "bottom": 1019.0, "kh_reported": 1350.0},
    ]
    results = compare_tests(perfs, depth, perm, net, use_net=True)
    assert len(results) == 1
    assert results[0]["kh_dst"] == pytest.approx(1350.0)
    assert results[0]["ratio"] == pytest.approx(1.0)
    assert results[0]["warnings"] == []


def test_commingled_conflicting_inputs_and_excluded_quality_warn():
    df = _synthetic_well_df()
    depth = df["DEPTH"].to_numpy()
    perm = df["PERM"].to_numpy()
    net = build_net_mask(df, 0.05, 0.5, None)

    perfs = [
        {
            "name": "DST_1",
            "top": 1002.0,
            "bottom": 1006.0,
            "kh_reported": 1350.0,
            "test_quality": "VALID",
        },
        {
            "name": "DST_1",
            "top": 1015.0,
            "bottom": 1019.0,
            "kh_reported": 2700.0,
            "test_quality": "FAILED",
        },
    ]
    results = compare_tests(perfs, depth, perm, net, use_net=True)
    assert len(results) == 1
    r = results[0]
    assert r["kh_dst"] == pytest.approx(1350.0)
    assert r["test_quality"] == "FAILED"
    assert r["usable"] is False
    assert any("Conflicting DST inputs" in w for w in r["warnings"])
    assert any("FAILED" in w for w in r["warnings"])


def test_overlapping_intervals_deduplicated_in_union_kh():
    depth = np.arange(1000.0, 1020.5, 1.0)
    perm = np.full_like(depth, 100.0)
    log = intervals_kh_log(depth, perm, [(1002.0, 1008.0), (1006.0, 1012.0)])
    assert log["had_overlap"] is True
    # Union is 1002..1012 -> 11 samples * 100 * 1.0 = 1100 (NOT 700 + 700 = 1400)
    assert log["gross_samples"] == 11
    assert log["perforated_thickness"] == pytest.approx(10.0)
    assert log["kh_log_gross"] == pytest.approx(1100.0)


def test_unnamed_perfs_are_not_merged_together():
    perfs = [
        {"name": "", "top": 1002.0, "bottom": 1006.0, "kh_reported": 100.0},
        {"name": "", "top": 1015.0, "bottom": 1019.0, "kh_reported": 200.0},
    ]
    groups = group_perf_tests(perfs, require_dst_data=True)
    assert len(groups) == 2


def test_workspace_dst_kh_comparison_saves_perm_dst_only_in_perforated_intervals(
    monkeypatch,
):
    df = _synthetic_well_df()
    saved_frames = []

    monkeypatch.setattr(
        ws, "_get_filtered_well_df", lambda project_id, well_name: df.copy()
    )

    def fake_save(project_id, well_name, out_df):
        saved_frames.append(out_df.copy())
        return len(out_df)

    monkeypatch.setattr(ws, "_save_curves_to_well", fake_save)

    app = FastAPI()
    app.include_router(ws.router)
    client = TestClient(app)

    payload = {
        "use_net": True,
        "phie_min": 0.05,
        "vsh_max": 0.5,
        "perforations": [
            # Test inputs provided on second interval (out of depth order) to verify grouping
            {"name": "DST_1", "top": 1015.0, "bottom": 1019.0, "kh_reported": 2700.0},
            {"name": "DST_1", "top": 1002.0, "bottom": 1006.0},
        ],
        "apply_names": ["DST_1"],
        "save": True,
    }
    resp = client.post(
        "/workspace/projects/1/wells/W1/dst_kh_comparison",
        json=payload,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["results"]) == 1
    r = body["results"][0]
    assert r["is_commingled"] is True
    assert r["interval_count"] == 2
    assert r["multiplier"] == pytest.approx(2.0)
    assert body["applied"] == ["DST_1"]
    assert len(saved_frames) == 1

    saved = saved_frames[0].set_index("DEPTH")["PERM_DST"]
    # Perf 1 scaled by 2x (100 -> 200)
    assert saved.loc[1004.0] == pytest.approx(200.0)
    # Perf 2 scaled by 2x (200 -> 400)
    assert saved.loc[1017.0] == pytest.approx(400.0)
    # Unperforated gap MUST remain untouched (500 -> 500, NOT 1000!)
    assert saved.loc[1010.0] == pytest.approx(500.0)
    # Outside envelope remains untouched (10 -> 10)
    assert saved.loc[1000.0] == pytest.approx(10.0)


def test_workspace_dst_kh_comparison_uses_unsaved_perm_values(monkeypatch):
    df = _synthetic_well_df().drop(columns="PERM")
    monkeypatch.setattr(
        ws, "_get_filtered_well_df", lambda project_id, well_name: df.copy()
    )

    app = FastAPI()
    app.include_router(ws.router)
    client = TestClient(app)

    resp = client.post(
        "/workspace/projects/1/wells/W1/dst_kh_comparison",
        json={
            "use_net": True,
            "perforations": [
                {
                    "name": "DST_1",
                    "top": 1002.0,
                    "bottom": 1006.0,
                    "kh_reported": 180.0,
                }
            ],
            "perm_values": [20.0] * len(df),
            "perm_depths": df["DEPTH"].tolist(),
        },
    )

    assert resp.status_code == 200
    result = resp.json()["results"][0]
    assert result["kh_log"] == pytest.approx(90.0)
    assert result["ratio"] == pytest.approx(2.0)


def test_deviated_well_tvd_integration_scales_kh_by_cos_inclination():
    df = _synthetic_well_df()
    depth = df["DEPTH"].to_numpy()
    perm = df["PERM"].to_numpy()
    net = build_net_mask(df, 0.05, 0.5, None)
    cos30 = float(np.cos(np.deg2rad(30.0)))
    tvd = depth * cos30

    perfs = [
        {"name": "DST_1", "top": 1002.0, "bottom": 1006.0, "kh_reported": 1350.0},
        {"name": "DST_1", "top": 1015.0, "bottom": 1019.0},
    ]

    res_md = compare_tests(perfs, depth, perm, net, use_net=True, tvd=None)[0]
    res_tvd = compare_tests(perfs, depth, perm, net, use_net=True, tvd=tvd)[0]

    assert res_md["thickness_basis"] == "MD"
    assert res_tvd["thickness_basis"] == "TVD"
    assert res_tvd["tvd_md_ratio"] == pytest.approx(cos30, rel=1e-4)
    assert res_tvd["gross_thickness_md"] == pytest.approx(8.0)
    assert res_tvd["gross_thickness"] == pytest.approx(8.0 * cos30, rel=1e-4)
    assert res_tvd["kh_log"] == pytest.approx(res_md["kh_log"] * cos30, rel=1e-4)
    # NTG must be invariant under borehole inclination
    assert res_tvd["ntg"] == pytest.approx(res_md["ntg"], rel=1e-4)


def test_horizontal_well_falls_back_to_md_thickness():
    df = _synthetic_well_df()
    depth = df["DEPTH"].to_numpy()
    perm = df["PERM"].to_numpy()
    # Constant TVD (90 deg horizontal well)
    tvd = np.full_like(depth, 2500.0)

    res = compare_test(
        {"name": "DST_HZ", "top": 1002.0, "bottom": 1006.0, "kh_reported": 450.0},
        depth,
        perm,
        None,
        use_net=False,
        tvd=tvd,
    )
    assert res["thickness_basis"] == "MD"
    assert res["kh_log"] == pytest.approx(450.0)
    assert any("Horizontal interval" in w for w in res["warnings"])


def test_workspace_dst_kh_comparison_uses_tvd_and_sw_max_cutoff(monkeypatch):
    df = _synthetic_well_df()
    cos30 = float(np.cos(np.deg2rad(30.0)))
    df["TVD"] = df["DEPTH"] * cos30
    # Perf 1 (1002..1006): oil-bearing (SWT=0.20), Perf 2 (1015..1019): wet (SWT=0.80)
    df["SWT"] = 0.20
    df.loc[(df["DEPTH"] >= 1015.0) & (df["DEPTH"] <= 1019.0), "SWT"] = 0.80

    monkeypatch.setattr(
        ws, "_get_filtered_well_df", lambda project_id, well_name: df.copy()
    )
    monkeypatch.setattr(
        ws,
        "_resolve_project_basis_contract",
        lambda project_id, explicit=None: ws.get_basis_contract("total"),
    )

    app = FastAPI()
    app.include_router(ws.router)
    client = TestClient(app)

    perfs = [
        {"name": "DST_1", "top": 1002.0, "bottom": 1006.0, "kh_reported": 450.0},
        {"name": "DST_1", "top": 1015.0, "bottom": 1019.0},
    ]
    # Without sw_max: both perfs included, integrated along TVD
    r_res = client.post(
        "/workspace/projects/1/wells/W1/dst_kh_comparison",
        json={
            "use_net": True,
            "use_tvd": True,
            "phie_min": 0.05,
            "vsh_max": 0.5,
            "perforations": perfs,
        },
    ).json()
    assert r_res["thickness_basis"] == "TVD"
    assert r_res["results"][0]["kh_log"] == pytest.approx(1350.0 * cos30, rel=1e-4)

    # With sw_max=0.5: wet Perf 2 excluded, only oil Perf 1 (450 * cos30) contributes
    r_pay = client.post(
        "/workspace/projects/1/wells/W1/dst_kh_comparison",
        json={
            "use_net": True,
            "use_tvd": True,
            "phie_min": 0.05,
            "vsh_max": 0.5,
            "sw_max": 0.5,
            "sat_basis": "total",
            "perforations": perfs,
        },
    ).json()
    assert r_pay["thickness_basis"] == "TVD"
    assert r_pay["results"][0]["kh_log"] == pytest.approx(450.0 * cos30, rel=1e-4)
    assert r_pay["results"][0]["intervals"][0]["kh_share"] == pytest.approx(1.0)
    assert r_pay["results"][0]["intervals"][1]["kh_share"] == pytest.approx(0.0)
