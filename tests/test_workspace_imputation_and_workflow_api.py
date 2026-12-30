import numpy as np
import pandas as pd
import pytest

from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services import rock_typing as rt_service
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.database.objects import Project
from tests._workspace_api_fixtures import build_workspace_client_and_project


@pytest.fixture
def client_and_project(monkeypatch):
    yield from build_workspace_client_and_project(monkeypatch)


def test_imputation_persists_new_curve_and_matrix(client_and_project, monkeypatch):
    client, pid = client_and_project
    monkeypatch.setattr(ws_service, "is_demo_mode", lambda: False)
    endpoint = f"/quick_pp/workspace/projects/{pid}/qaqc"
    matrix = client.post(f"{endpoint}/missing_matrix", json={"well_name": "Well-A"})
    assert matrix.status_code == 200, matrix.text
    matrix_data = matrix.json()
    assert matrix_data["matrix"][matrix_data["curves"].index("CPORE")] == [1, 0] * 5
    response = client.post(
        f"{endpoint}/impute",
        json={"well_names": ["Well-A"], "curves": ["CPORE"], "method": "mean"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["summaries"][0]["filled"] == 5
    db_service.invalidate_well_cache()
    merged = db_service._get_merged_dataframe_sync(pid, "Well-A")
    assert merged["CPORE"].isna().sum() == 5
    assert merged["CPORE_IMP"].notna().sum() == 10
    assert merged.loc[merged["CPORE"].isna(), "CPORE_IMP"].tolist() == pytest.approx(
        [0.172] * 5
    )



def test_imputation_persists_only_filtered_depths(client_and_project, monkeypatch):
    client, pid = client_and_project
    monkeypatch.setattr(ws_service, "is_demo_mode", lambda: False)
    endpoint = f"/quick_pp/workspace/projects/{pid}/qaqc/impute"
    response = client.post(
        endpoint,
        json={
            "well_names": ["Well-A"],
            "curves": ["CPORE"],
            "method": "mean",
            "min_depth": 1002,
            "max_depth": 1006,
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["summaries"][0]["filled"] == 2
    db_service.invalidate_well_cache()
    merged = db_service._get_merged_dataframe_sync(pid, "Well-A")
    assert merged.loc[~merged["DEPTH"].between(1002, 1006), "CPORE_IMP"].isna().all()
    assert merged.loc[merged["DEPTH"].between(1002, 1006), "CPORE_IMP"].notna().all()



def test_imputation_replacement_preserves_full_original_backup(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    monkeypatch.setattr(ws_service, "is_demo_mode", lambda: False)
    endpoint = f"/quick_pp/workspace/projects/{pid}/qaqc/impute"
    original = db_service._get_merged_dataframe_sync(pid, "Well-A")["CPORE"].copy()
    request = {
        "well_names": ["Well-A"],
        "curves": ["CPORE"],
        "method": "linear",
        "min_depth": 1002,
        "max_depth": 1006,
        "replace_original": True,
    }
    response = client.post(endpoint, json=request)
    assert response.status_code == 200, response.text
    assert response.json()["summaries"][0]["target_curve"] == "CPORE"
    db_service.invalidate_well_cache()
    merged = db_service._get_merged_dataframe_sync(pid, "Well-A")
    np.testing.assert_allclose(merged["CPORE_ORI"], original, equal_nan=True)
    np.testing.assert_allclose(
        merged.loc[merged["DEPTH"].between(1002, 1006), "CPORE"],
        [0.19, 0.18, 0.17, 0.16, 0.15],
    )
    np.testing.assert_allclose(
        merged.loc[~merged["DEPTH"].between(1002, 1006), "CPORE"],
        original.loc[~merged["DEPTH"].between(1002, 1006)],
        equal_nan=True,
    )
    request.update(method="mean", min_depth=1000, max_depth=1009)
    response = client.post(endpoint, json=request)
    assert response.status_code == 200, response.text
    db_service.invalidate_well_cache()
    merged = db_service._get_merged_dataframe_sync(pid, "Well-A")
    np.testing.assert_allclose(merged["CPORE_ORI"], original, equal_nan=True)



def test_merged_well_data_columnar_and_cache(client_and_project):
    client, pid = client_and_project
    # Columnar request
    r = client.get(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/merged?format=columnar&min_depth=1002&max_depth=1006"
    )
    assert r.status_code == 200
    body = r.json()
    assert body["row_count"] == 5
    assert "DEPTH" in body["columns"]
    assert len(body["data"]["DEPTH"]) == 5

    # Verify cache was populated
    stats = client.get("/quick_pp/database/cache/stats").json()
    assert stats["cache_size"] == 1

    # Verify /merged/generate returns synchronously by default
    r_gen = client.post(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/merged/generate"
    )
    assert r_gen.status_code == 200
    gen_body = r_gen.json()
    assert gen_body["task_id"] == "sync"
    assert gen_body["status"] == "success"
    assert len(gen_body["result"]) == 10

    # Verify /workspace/projects/{pid}/wells/Well-A/bundle single-request bundle endpoint
    r_bundle = client.get(f"/quick_pp/workspace/projects/{pid}/wells/Well-A/bundle")
    assert r_bundle.status_code == 200
    bundle = r_bundle.json()
    assert bundle["row_count"] == 10
    assert "DEPT" in bundle["curves"]
    assert "GR" in bundle["curves"]
    assert "GR" in bundle["stats"]
    assert len(bundle["tops"]) == 2



def test_bundle_surfaces_rca_grain_density(client_and_project, monkeypatch):
    """RCA grain density (CGRAIN_DENSITY) must be flattened onto bundle core_samples."""
    client, pid = client_and_project
    from quick_pp.app.backend.services import ancillary as anc_service

    monkeypatch.setattr(anc_service, "get_db", ws_service.get_db)
    r = client.post(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/core_samples",
        json={
            "samples": [
                {
                    "sample_name": "PLUG-GD-1",
                    "depth": 1002.0,
                    "porosity": 0.21,
                    "permeability": 120.0,
                    "grain_density": 2.71,
                },
                {
                    "sample_name": "PLUG-GD-2",
                    "depth": 1006.0,
                    "porosity": 0.18,
                    "permeability": 45.0,
                    "grain_density": 2.68,
                },
            ]
        },
    )
    assert r.status_code == 200, r.text
    db_service.invalidate_well_cache()

    r_bundle = client.get(f"/quick_pp/workspace/projects/{pid}/wells/Well-A/bundle")
    assert r_bundle.status_code == 200, r_bundle.text
    core = r_bundle.json()["core_samples"]
    by_name = {s["sample_name"]: s for s in core}
    assert "PLUG-GD-1" in by_name and "PLUG-GD-2" in by_name
    assert by_name["PLUG-GD-1"]["grain_density"] == pytest.approx(2.71)
    assert by_name["PLUG-GD-2"]["grain_density"] == pytest.approx(2.68)
    # Porosity/permeability flattening must keep working alongside grain density
    assert by_name["PLUG-GD-1"]["porosity"] == pytest.approx(0.21)
    assert by_name["PLUG-GD-1"]["permeability"] == pytest.approx(120.0)



def test_bundle_surfaces_and_updates_rca_facies(client_and_project, monkeypatch):
    """Geological facies saved via Data Ancillary RCA batch endpoint must persist and surface on the well bundle."""
    client, pid = client_and_project
    from quick_pp.app.backend.services import ancillary as anc_service

    monkeypatch.setattr(anc_service, "get_db", ws_service.get_db)
    r = client.post(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/core_samples",
        json={
            "samples": [
                {
                    "sample_name": "PLUG-F-1",
                    "depth": 1002.0,
                    "porosity": 0.21,
                    "permeability": 120.0,
                    "facies": "Channel Sand",
                },
                {
                    "sample_name": "PLUG-F-2",
                    "depth": 1006.0,
                    "porosity": 0.14,
                    "permeability": 8.0,
                    "facies": "Muddy Heterolithics",
                },
            ]
        },
    )
    assert r.status_code == 200, r.text
    db_service.invalidate_well_cache()

    r_bundle = client.get(f"/quick_pp/workspace/projects/{pid}/wells/Well-A/bundle")
    assert r_bundle.status_code == 200, r_bundle.text
    by_name = {s["sample_name"]: s for s in r_bundle.json()["core_samples"]}
    assert by_name["PLUG-F-1"]["facies"] == "Channel Sand"
    assert by_name["PLUG-F-2"]["facies"] == "Muddy Heterolithics"

    # Editing and clearing facies from Data Ancillary must persist
    r_upd = client.post(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/core_samples",
        json={
            "samples": [
                {
                    "sample_name": "PLUG-F-1",
                    "depth": 1002.0,
                    "porosity": 0.21,
                    "permeability": 120.0,
                    "facies": "Upper Shoreface",
                },
                {
                    "sample_name": "PLUG-F-2",
                    "depth": 1006.0,
                    "porosity": 0.14,
                    "permeability": 8.0,
                    "facies": "",
                },
            ]
        },
    )
    assert r_upd.status_code == 200, r_upd.text
    db_service.invalidate_well_cache()

    r_bundle2 = client.get(f"/quick_pp/workspace/projects/{pid}/wells/Well-A/bundle")
    assert r_bundle2.status_code == 200, r_bundle2.text
    by_name2 = {s["sample_name"]: s for s in r_bundle2.json()["core_samples"]}
    assert by_name2["PLUG-F-1"]["facies"] == "Upper Shoreface"
    assert by_name2["PLUG-F-2"]["facies"] is None



def test_rock_typing_facies_ordinal_comparison_and_curve_save(
    client_and_project, monkeypatch
):
    """Multi-well rock typing must rank string facies 1..N (lower=better), compute Facies vs DRT metrics, and optionally save CORE_FACIES_CODE."""
    client, pid = client_and_project
    from quick_pp.app.backend.services import ancillary as anc_service
    from quick_pp.rock_type import compute_facies_drt_comparison

    # 1. Unit check: many-to-one grouping + DRT 0 non-reservoir monotonic handling
    unit_res = compute_facies_drt_comparison(
        facies_list=["sf", "sf", "mss", "ms", "sc", "sc"],
        rock_flags=[1, 1, 1, 2, 0, 0],
        phit=[0.26, 0.25, 0.22, 0.16, 0.06, 0.05],
        perm=[400.0, 320.0, 150.0, 25.0, 0.05, 0.02],
        fzi=[6.0, 5.5, 4.0, 1.8, 0.2, 0.15],
        facies_rank_map={"sf": 1, "mss": 1, "ms": 2, "sc": 3},
    )
    assert unit_res["has_facies"] is True
    assert unit_res["rank_map"] == {"sf": 1, "mss": 1, "ms": 2, "sc": 3}
    assert unit_res["facies_codes"] == [1, 1, 1, 2, 3, 3]
    # DRT 0 is placed at worst ordinal rank (3) so Spearman rho is +1.0 and exact match is 100%
    assert unit_res["metrics"]["spearman_rho"] == pytest.approx(1.0)
    assert unit_res["metrics"]["exact_agreement_pct"] == pytest.approx(100.0)
    assert unit_res["contingency"]["drt_labels"] == [1, 2, 0]

    # 2. End-to-end API check via /rock_typing/compute
    monkeypatch.setattr(anc_service, "get_db", ws_service.get_db)
    monkeypatch.setattr(rt_service, "get_db", ws_service.get_db)
    r_core = client.post(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/core_samples",
        json={
            "samples": [
                {
                    "sample_name": "P1",
                    "depth": 1000.0,
                    "porosity": 0.25,
                    "permeability": 500.0,
                    "facies": "sf",
                },
                {
                    "sample_name": "P2",
                    "depth": 1002.0,
                    "porosity": 0.22,
                    "permeability": 160.0,
                    "facies": "sf",
                },
                {
                    "sample_name": "P3",
                    "depth": 1004.0,
                    "porosity": 0.18,
                    "permeability": 40.0,
                    "facies": "mss",
                },
                {
                    "sample_name": "P4",
                    "depth": 1006.0,
                    "porosity": 0.14,
                    "permeability": 8.0,
                    "facies": "ms",
                },
                {
                    "sample_name": "P5",
                    "depth": 1008.0,
                    "porosity": 0.08,
                    "permeability": 0.4,
                    "facies": "sc",
                },
            ]
        },
    )
    assert r_core.status_code == 200, r_core.text
    db_service.invalidate_well_cache()

    r_rt = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "data_source": "core",
            "method": "fzi",
            "cutoffs": [0.5, 1.5, 3.0],
            "auto_find_cutoffs": False,
            "facies_auto_rank_by": "fzi",
            "save": True,
            "save_core_facies_code": True,
        },
    )
    assert r_rt.status_code == 200, r_rt.text
    body = r_rt.json()
    fc = body["diagnostics"]["facies_comparison"]
    assert fc["has_facies"] is True
    assert fc["n_unique_facies"] == 4
    assert fc["n_overlap"] == 5
    # Auto-rank by FZI: sf (best=1) < mss (2) < ms (3) < sc (worst=4)
    assert fc["rank_map"]["sf"] == 1
    assert fc["rank_map"]["sc"] == 4
    assert fc["metrics"]["spearman_rho"] is not None
    assert fc["metrics"]["spearman_rho"] > 0.8
    assert body["data"]["facies_codes"][0] == 1
    assert body["data"]["facies_codes"][-1] == 4

    # Manual rank override should be respected
    r_rt_override = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "data_source": "core",
            "method": "fzi",
            "cutoffs": [0.5, 1.5, 3.0],
            "auto_find_cutoffs": False,
            "facies_rank_map": {"sf": 1, "mss": 1, "ms": 2, "sc": 3},
            "save": False,
        },
    )
    assert r_rt_override.status_code == 200, r_rt_override.text
    fc_ovr = r_rt_override.json()["diagnostics"]["facies_comparison"]
    assert fc_ovr["rank_map"] == {"sf": 1, "mss": 1, "ms": 2, "sc": 3}

    # Verify CORE_FACIES_CODE was saved to the well bundle
    db_service.invalidate_well_cache()
    r_bundle = client.get(f"/quick_pp/workspace/projects/{pid}/wells/Well-A/bundle")
    assert r_bundle.status_code == 200, r_bundle.text
    curves = r_bundle.json()["curves"]
    assert "CORE_FACIES_CODE" in curves
    non_null_fc = [v for v in curves["CORE_FACIES_CODE"] if v is not None]
    assert len(non_null_fc) >= 5
    assert min(non_null_fc) == pytest.approx(1.0)
    assert max(non_null_fc) == pytest.approx(4.0)



def test_end_to_end_workspace_compute_workflow(client_and_project):
    client, pid = client_and_project

    # 1. HC Correction (save=True)
    r_hc = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction",
        json={"rho_water": 1.0, "rho_hc": 0.8, "hi_hc": 0.9, "save": True},
    )
    assert r_hc.status_code == 200
    hc_body = r_hc.json()
    assert hc_body["saved"] is True
    assert hc_body["saved_rows"] == 10
    assert len(hc_body["data"]["NPHI_HC"]) == 10

    # 2. Lithology SSC (save=True, using HC corrected logs)
    r_lith = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={
            "model": "ssc",
            "use_hc_corrected": True,
            "dry_silt_point": [0.151, 2.74],
            "silt_line_angle": 116.0,
            "save": True,
        },
    )
    assert r_lith.status_code == 200
    lith_body = r_lith.json()
    assert lith_body["saved_rows"] == 10
    assert "VSAND" in lith_body["data"]
    assert "VCLAY" in lith_body["data"]
    assert "VSHALE" in lith_body["data"]
    for vclay, vsilt, vshale in zip(
        lith_body["data"]["VCLAY"],
        lith_body["data"]["VSILT"],
        lith_body["data"]["VSHALE"],
        strict=True,
    ):
        assert np.isclose(vshale, vclay + vsilt)

    assert lith_body["crossplot"]["dry_silt_point"][1] == 2.68
    expected_silt_nphi = 1.0 + ((2.68 - 1.0) / np.tan(np.deg2rad(116.0)))
    assert np.isclose(lith_body["crossplot"]["dry_silt_point"][0], expected_silt_nphi)

    # 3. Porosity (save=True)
    r_poro = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "neu_den", "use_hc_corrected": True, "save": True},
    )
    assert r_poro.status_code == 200
    poro_body = r_poro.json()
    assert poro_body["saved_rows"] == 10
    assert poro_body["core_metrics"]["curve"] == "PHIE"
    assert poro_body["core_metrics"]["count"] == 5
    assert poro_body["core_metrics"]["rmse"] is not None
    assert poro_body["core_metrics"]["bias"] is not None
    assert poro_body["core_metrics"]["phie"]["count"] == 5
    assert poro_body["core_metrics"]["phit"]["count"] == 5
    assert (
        poro_body["core_metrics"]["rmse"] == poro_body["core_metrics"]["phie"]["rmse"]
    )

    # 4. Permeability Choo (save=True)
    r_perm = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/permeability",
        json={"method": "choo", "save": True},
    )
    assert r_perm.status_code == 200
    perm_body = r_perm.json()
    assert perm_body["saved_rows"] == 10
    assert perm_body["core_metrics"]["count"] == 5

    # 5. Saturation (single-pass Archie and alternative models, save=True)
    r_sat = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation",
        json={"method": "waxman_smits", "water_salinity": 35000.0, "save": True},
    )
    assert r_sat.status_code == 200
    sat_body = r_sat.json()
    assert sat_body["saved_rows"] == 10
    assert len(sat_body["data"]["SWT"]) == 10
    assert len(sat_body["data"]["SWT_ARCHIE"]) == 10
    assert len(sat_body["data"]["SWT_WAXMAN"]) == 10

    r_sat_crossplot = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation",
        json={
            "method": "waxman_smits",
            "qv_method": "crossplot",
            "cec_clay": 0.2,
            "rho_dry_clay": 2.71,
            "water_salinity": 35000.0,
            "save": False,
        },
    )
    assert r_sat_crossplot.status_code == 200
    assert len(r_sat_crossplot.json()["data"]["SWT_WAXMAN"]) == 10

    # 6. Rock Typing across project (including empty well) & Perm Transform
    r_rt_winland = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={"method": "winland", "cutoffs": [0.5, 2.0, 5.0], "save": False},
    )
    assert r_rt_winland.status_code == 200
    assert r_rt_winland.json()["method"] == "winland"
    assert "r35" in r_rt_winland.json()["data"]

    r_rt_lucia = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={"method": "lucia", "cutoffs": [1.5, 2.5, 3.5], "save": False},
    )
    assert r_rt_lucia.status_code == 200
    assert r_rt_lucia.json()["method"] == "lucia"
    assert r_rt_lucia.json()["higher_is_better"] is False
    assert "rfn" in r_rt_lucia.json()["data"]

    r_rt_vsh_gmm = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "vshale",
            "vsh_curve": "auto",
            "auto_find_cutoffs": True,
            "cutoff_method": "gmm",
            "auto_k": True,
            "include_non_reservoir": True,
            "non_res_vsh_cutoff": 0.65,
            "propagate_vsh_cutoff_to_logs": True,
            "save": False,
        },
    )
    assert r_rt_vsh_gmm.status_code == 200
    vsh_gmm_body = r_rt_vsh_gmm.json()
    assert vsh_gmm_body["method"] == "vshale"
    assert vsh_gmm_body["higher_is_better"] is False
    assert "vsh" in vsh_gmm_body["data"]
    assert "nphi" in vsh_gmm_body["data"]
    assert "rhob" in vsh_gmm_body["data"]
    assert "phi_k_separation" in vsh_gmm_body["diagnostics"]
    assert vsh_gmm_body["diagnostics"]["direct_vsh_log_propagated"] is True
    assert all(0.0 <= c <= 0.65 for c in vsh_gmm_body["cutoffs"])

    r_rt_vsh_lorenz = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "vshale",
            "data_source": "log",
            "vsh_curve": "VCLAY",
            "auto_find_cutoffs": True,
            "cutoff_method": "lorenz",
            "auto_k": True,
            "propagate_vsh_cutoff_to_logs": False,
            "save": False,
        },
    )
    assert r_rt_vsh_lorenz.status_code == 200
    vsh_lor_body = r_rt_vsh_lorenz.json()
    assert vsh_lor_body["method"] == "vshale"
    assert vsh_lor_body["vsh_label"] == "VCLAY"
    assert vsh_lor_body["diagnostics"]["direct_vsh_log_propagated"] is False
    assert (
        vsh_lor_body["diagnostics"]["lorenz"]["lorenz_curve"].get("indicator_is_log")
        is False
    )
    assert len(vsh_lor_body["diagnostics"]["lorenz"]["lorenz_curve"]["storage_cdf"]) > 2

    # Verify DRT 1 is cleanest rock (lowest Vshale) and out-of-range cutoffs (>1) are sanitized
    r_rt_vsh_order = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "vshale",
            "data_source": "log",
            "cutoffs": [0.204, 1.413],
            "higher_is_better": True,  # Even if True is passed, Vshale must enforce DRT 1 = lowest Vsh
            "include_non_reservoir": False,
            "save": False,
        },
    )
    assert r_rt_vsh_order.status_code == 200
    ord_body = r_rt_vsh_order.json()
    assert ord_body["higher_is_better"] is False
    assert ord_body["cutoffs"] == [0.204]
    drt1_vsh = [
        v
        for v, rf in zip(
            ord_body["data"]["vsh"], ord_body["data"]["rock_flags"], strict=True
        )
        if rf == 1 and v is not None
    ]
    drt2_vsh = [
        v
        for v, rf in zip(
            ord_body["data"]["vsh"], ord_body["data"]["rock_flags"], strict=True
        )
        if rf == 2 and v is not None
    ]
    if drt1_vsh and drt2_vsh:
        assert max(drt1_vsh) < min(drt2_vsh)

    r_rt_gmm = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "fzi",
            "auto_find_cutoffs": True,
            "cutoff_method": "gmm",
            "auto_k": True,
            "lucia_vuggy_override": True,
            "phi_sec_cutoff": 0.01,
            "save": False,
        },
    )
    assert r_rt_gmm.status_code == 200
    assert "diagnostics" in r_rt_gmm.json()
    assert r_rt_gmm.json()["diagnostics"]["carbonate"]["has_sonic_data"] is True

    r_rt_lorenz = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "fzi",
            "auto_find_cutoffs": True,
            "cutoff_method": "lorenz",
            "auto_k": True,
            "save": False,
        },
    )
    assert r_rt_lorenz.status_code == 200
    assert "lorenz" in r_rt_lorenz.json()["diagnostics"]

    r_rt = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={"method": "fzi", "cutoffs": [0.5, 1.5, 3.0], "save": True},
    )
    assert r_rt.status_code == 200
    assert r_rt.json()["saved_wells"] == 1

    r_pt = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={"save": True},
    )
    assert r_pt.status_code == 200
    assert r_pt.json()["saved_wells"] == 1

    # 7. Reservoir Summary + Upscaling + Uncertainty
    r_res = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/reservoir_summary",
        json={
            "sat_basis": "total",
            "cut_offs": {"VSHALE": 0.6, "PHIT": 0.01, "SWT": 0.99},
            "include_upscaling": True,
            "cell_size": 2.0,
            "include_uncertainty": True,
            "n_samples": 40,
        },
    )
    assert r_res.status_code == 200
    res_body = r_res.json()
    assert len(res_body["summary"]) >= 1
    assert "upscaling" in res_body
    assert res_body["upscaling"]["n_cells"] >= 1
    assert "uncertainty" in res_body
    assert len(res_body["uncertainty"]["zone_summary"]) >= 1
    z0 = res_body["uncertainty"]["zone_summary"][0]
    assert z0.get("ZONE") is not None
    assert z0.get("STOIIP_MMBBL_P50") is not None

    # 7b. Multi-well Volumetric Assessment (Area mode & GRV mode)
    r_vol_area = client.post(
        f"/quick_pp/workspace/projects/{pid}/multi_well_volumetrics",
        json={"mode": "area", "n_samples": 200, "seed": 42, "save_to_project": True},
    )
    assert r_vol_area.status_code == 200
    vol_area_body = r_vol_area.json()
    assert vol_area_body["mode"] == "area"
    assert len(vol_area_body["well_summary"]) >= 1
    assert len(vol_area_body["zonal_summary"]) >= 1
    assert "field_totals" in vol_area_body
    assert vol_area_body["field_totals"]["stoiip"]["p50"] > 0
    assert len(vol_area_body["field_totals"]["exceedance_curve"]) == 100
    assert len(vol_area_body["zonal_summary"][0]["tornado"]) >= 1

    r_vol_grv = client.post(
        f"/quick_pp/workspace/projects/{pid}/multi_well_volumetrics",
        json={"mode": "grv", "n_samples": 200, "seed": 42},
    )
    assert r_vol_grv.status_code == 200
    assert r_vol_grv.json()["mode"] == "grv"
    assert r_vol_grv.json()["field_totals"]["stoiip"]["p50"] > 0

    # 8. Saturation Height Function (Leverett-J / Skelt-Harrison / Cuddy)
    r_shf = client.post(
        f"/quick_pp/workspace/projects/{pid}/shf/compute",
        json={
            "fwl": 1020.0,
            "model": "leverett_j",
            "leverett_a": 0.2,
            "leverett_b": -0.5,
            "save": True,
        },
    )
    assert r_shf.status_code == 200
    shf_body = r_shf.json()
    assert shf_body["saved_wells"] == 1
    assert len(shf_body["data"]["shf"]) == 10
    assert "scal_data" in shf_body
    assert len(shf_body["scal_data"]["pc"]) > 0

    for shf_model in ("skelt_harrison", "cuddy"):
        r_m = client.post(
            f"/quick_pp/workspace/projects/{pid}/shf/compute",
            json={
                "fwl": 1020.0,
                "fwl_by_zone": {"Unknown": 1015.0},
                "model": shf_model,
                "save": False,
            },
        )
        assert r_m.status_code == 200
        m_body = r_m.json()
        assert m_body["model"] == shf_model
        assert m_body["fwl_by_zone"].get("Unknown") == 1015.0
        assert len(m_body["fits"]) >= 1
        assert len(m_body["data"]["shf"]) == 10

    # 8b. Global SCAL Fit Scope (all RTs share identical fitted parameters) & Swirr plug overrides
    r_shf_global = client.post(
        f"/quick_pp/workspace/projects/{pid}/shf/compute",
        json={
            "fwl": 1020.0,
            "model": "leverett_j",
            "fit_scope": "global",
            "cutoffs": [0.5, 1.5, 3.0],
            "swirr_config": {
                "pointRtOverrides": {"Well-A::SYN_RT1_1::0": 2},
            },
            "save": False,
        },
    )
    assert r_shf_global.status_code == 200
    g_body = r_shf_global.json()
    assert g_body["fit_scope"] == "global"
    g_fits = g_body["fits"]
    assert len(g_fits) >= 2
    first_fit = next(iter(g_fits.values()))
    for fit_val in g_fits.values():
        assert fit_val["a"] == first_fit["a"]
        assert fit_val["b"] == first_fit["b"]

    r_swirr_init = client.post(
        f"/quick_pp/workspace/projects/{pid}/swirr/fit",
        json={"pc_domain": "lab"},
    )
    assert r_swirr_init.status_code == 200
    init_plugs = r_swirr_init.json()["plugs"]
    assert len(init_plugs) >= 1
    target_pid = init_plugs[0]["plug_id"]
    orig_auto_rt = init_plugs[0]["auto_rt"]
    new_target_rt = orig_auto_rt + 1

    r_swirr_ov = client.post(
        f"/quick_pp/workspace/projects/{pid}/swirr/fit",
        json={
            "pc_domain": "lab",
            "plug_rt_overrides": {target_pid: new_target_rt},
        },
    )
    assert r_swirr_ov.status_code == 200
    swirr_ov_body = r_swirr_ov.json()
    reassigned_plugs = [p for p in swirr_ov_body["plugs"] if p["plug_id"] == target_pid]
    assert len(reassigned_plugs) == 1
    assert reassigned_plugs[0]["rt"] == new_target_rt
    assert reassigned_plugs[0]["auto_rt"] == orig_auto_rt
    assert "pc_lab_curve" in reassigned_plugs[0]
    assert "pc_res_curve" in reassigned_plugs[0]

    # 9. Columnar PUT well data
    r_put = client.put(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/data",
        json={"data": {"DEPTH": [1000.0, 1001.0], "CUSTOM_CURVE": [1.5, 2.5]}},
    )
    assert r_put.status_code == 200
    assert r_put.json()["rows"] == 2



def test_petrophysical_mcp_server_and_agent_assistant(client_and_project):
    client, pid = client_and_project

    # 1. Provider catalog & MCP tools listing
    r_prov = client.get("/quick_pp/assistant/providers")
    assert r_prov.status_code == 200
    prov_body = r_prov.json()
    provider_ids = [p["id"] for p in prov_body["providers"]]
    assert "native_mcp" in provider_ids
    assert "openrouter" in provider_ids
    assert "ollama" in provider_ids
    tool_names = [t["name"] for t in prov_body["mcp_tools"]]
    assert "inspect_well" in tool_names
    assert "run_well_qaqc" in tool_names
    assert "run_multi_mineral" in tool_names
    assert "run_shf_evaluation" in tool_names
    assert "evaluate_with_conformal_bounds" in tool_names
    assert "control_workbench_ui" in tool_names

    # 2. Standard MCP JSON-RPC 2.0 protocol (initialize + tools/list + tools/call)
    r_init = client.post(
        "/quick_pp/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
    )
    assert r_init.status_code == 200
    assert r_init.json()["result"]["serverInfo"]["name"] == "quick_pp-petrophysics-mcp"

    r_list = client.post(
        "/quick_pp/mcp",
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    )
    assert r_list.status_code == 200
    assert len(r_list.json()["result"]["tools"]) >= 6

    r_call = client.post(
        "/quick_pp/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "inspect_well",
                "arguments": {"project_id": pid, "well_name": "Well-A"},
            },
        },
    )
    assert r_call.status_code == 200
    structured = r_call.json()["result"]["structuredContent"]
    assert structured["well_name"] == "Well-A"
    assert structured["row_count"] == 10
    assert len(structured["zonal_breakdown"]) == 2

    # 3. Agentic Assistant end-to-end evaluation (QAQC + Multi-Mineral + SHF + On-the-fly Conformal Bounds)
    r_chat = client.post(
        "/quick_pp/assistant/chat",
        json={
            "message": "Run a full evaluation (qaqc, multi-mineral, shf, and conformal prediction bounds) and explain.",
            "project_id": pid,
            "well_name": "Well-A",
            "alpha": 0.20,
            "provider": "native_mcp",
        },
    )
    assert r_chat.status_code == 200
    chat_body = r_chat.json()
    executed_names = [tc["name"] for tc in chat_body["tool_calls"]]
    assert "inspect_well" in executed_names
    assert "run_well_qaqc" in executed_names
    assert "run_multi_mineral" in executed_names
    assert "run_shf_evaluation" in executed_names
    assert "evaluate_with_conformal_bounds" in executed_names

    # Verify live computed curves include P10/P90 conformal bounds and QAQC / SHF curves
    curves = chat_body["computed_curves"]
    for expected_col in (
        "NPHI_HC",
        "RHOB_HC",
        "PHIT",
        "PHIT_P10",
        "PHIT_P90",
        "SWT",
        "SW_P10",
        "SW_P90",
        "PERM",
        "PERM_P10",
        "PERM_P90",
        "SHF",
    ):
        assert expected_col in curves
        assert len(curves[expected_col]) == 10

    # Verify P10 <= Prediction <= P90 monotonicity across all samples
    for p10, pred, p90 in zip(
        curves["PHIT_P10"], curves["PHIT"], curves["PHIT_P90"], strict=False
    ):
        assert p10 <= pred + 1e-6
        assert pred <= p90 + 1e-6

    assert "Conformal Prediction Bounds" in chat_body["reply"]



def test_workspace_stick_plot(client_and_project):
    client, pid = client_and_project
    res = client.post(
        f"/quick_pp/workspace/projects/{pid}/stick_plot",
        json={"max_points_per_well": 500},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["project_id"] == pid
    assert "wells" in payload
    assert len(payload["wells"]) == 1
    w = payload["wells"][0]
    assert w["well_name"] == "Well-A"
    assert "tvd" in w and len(w["tvd"]) == 10
    assert "bvo" in w and len(w["bvo"]) == 10
    assert "top_reservoir_tvd" in w
    assert "cum_hcpv" in w
    assert len(w["tops"]) == 2



def test_stick_plot_batches_ancillary_depths_using_full_well(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    get_ancillary = Project.get_well_ancillary_data
    get_merged = ws_service._get_merged_dataframe_sync
    resolve_tvd = ws_service._resolve_well_tvd_array
    resolved_depths = []

    def nonlinear_tvd(project_id, well_name):
        df = get_merged(project_id, well_name)
        if not df.empty:
            tvd = 1000 + (df["DEPTH"] - 1000) ** 2 * 0.1
            df["TVD"] = tvd
            df["TVDSS"] = tvd
        return df

    def ancillary_with_contacts_and_perfs(project, well_name):
        anc = get_ancillary(project, well_name)
        anc["fluid_contacts"] = [{"name": "OWC", "depth": 1003.5}]
        anc["perforations"] = [
            {"name": "P1", "top": 1008.0, "bottom": 1007.0},
            {"name": "P2", "top": 999.0},
        ]
        return anc

    def track_resolutions(md_values, well_df, surveys_df, df_elev=0.0):
        resolved_depths.append(md_values.copy())
        return resolve_tvd(md_values, well_df, surveys_df, df_elev)

    monkeypatch.setattr(
        Project, "get_well_ancillary_data", ancillary_with_contacts_and_perfs
    )
    monkeypatch.setattr(ws_service, "_get_merged_dataframe_sync", nonlinear_tvd)
    monkeypatch.setattr(ws_service, "_resolve_well_tvd_array", track_resolutions)

    res = client.post(
        f"/quick_pp/workspace/projects/{pid}/stick_plot",
        json={"min_depth": 1003, "max_depth": 1006},
    )
    assert res.status_code == 200, res.text
    well = res.json()["wells"][0]
    assert well["contacts"] == [
        {"name": "OWC", "type": "OWC", "depth": 1003.5, "tvd": 1001.25}
    ]
    assert well["tops"] == [
        {"name": "Zone-1", "depth": 1000.0, "tvd": 1000.0},
        {"name": "Zone-2", "depth": 1005.0, "tvd": 1002.5},
    ]
    assert well["perforations"] == [
        {
            "name": "P2",
            "top": 999.0,
            "bottom": 999.0,
            "top_tvd": 999.5,
            "bottom_tvd": 999.5,
            "description": "",
        },
        {
            "name": "P1",
            "top": 1007.0,
            "bottom": 1008.0,
            "top_tvd": 1004.9,
            "bottom_tvd": 1006.4,
            "description": "",
        },
    ]
    assert well["fluid_flag"] == [-1, 0, 0, 0]
    assert len(resolved_depths) == 2
    np.testing.assert_array_equal(
        resolved_depths[1], [1003.5, 1000, 1005, 1007, 1008, 999, 999]
    )



@pytest.mark.parametrize(
    ("well_df", "surveys"),
    [
        (pd.DataFrame({"DEPTH": [100, 200, 300], "TVDSS": [-90, -180, -260]}), None),
        (
            pd.DataFrame({"DEPTH": [100, 200, 300]}),
            pd.DataFrame({"md": [100, 200, 300], "tvd": [90, 180, 260]}),
        ),
        (
            pd.DataFrame({"DEPTH": [100, 200, 300]}),
            pd.DataFrame(
                {"md": [0, 200, 300], "inc": [5, 15, 30], "azim": [0, 10, 20]}
            ),
        ),
    ],
)
def test_batched_tvd_resolution_matches_individual_depths(well_df, surveys):
    depths = np.array([50.0, 150.0, 300.0, 350.0])
    expected = np.concatenate(
        [
            ws_service._resolve_well_tvd_array(np.array([depth]), well_df, surveys)
            for depth in depths
        ]
    )
    actual = ws_service._resolve_well_tvd_array(depths, well_df, surveys)
    np.testing.assert_allclose(actual, expected)



def test_workspace_source_rock_endpoint(client_and_project):
    client, proj_id = client_and_project
    well_name = "Well-A"
    base = f"/quick_pp/workspace/projects/{proj_id}/wells/{well_name}"

    payload = {
        "porosity_type": "sonic",
        "r_baseline": 2.0,
        "poro_baseline": 80.0,
        "maturity_mode": "lom",
        "lom": 10.5,
        "toc_baseline": 0.8,
        "clamp_negative": True,
        "save": False,
    }
    r = client.post(f"{base}/source_rock", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["well_name"] == well_name
    assert body["porosity_type"] == "sonic"
    assert "DELTA_LOG_R" in body["data"]
    assert "TOC" in body["data"]
    assert "stats" in body
    assert "TOC" in body["stats"]



def test_workspace_save_computed_curves_with_fluid_type(client_and_project):
    """Verify /save_computed endpoint accepts FLUID_TYPE strings without 422 validation errors."""
    client, proj_id = client_and_project
    well_name = "Well-A"
    endpoint = f"/quick_pp/workspace/projects/{proj_id}/wells/{well_name}/save_computed"

    depths = [1000.0, 1001.0, 1002.0]
    payload = {
        "module": "saturation",
        "depths": depths,
        "curves": {
            "SWT": [0.25, 0.35, 1.0],
            "BVW": [0.05, 0.07, 0.20],
            "FLUID_TYPE": ["GAS", "OIL", "NON_RESERVOIR"],
        },
    }
    r = client.post(endpoint, json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["saved"] is True
    assert "FLUID_TYPE" in body["saved_curves"]
    assert "SWT" in body["saved_curves"]



def test_standalone_rest_api_alignment(client_and_project):
    """Standalone /lithology/hc_corr, /qaqc/hc_correction, and /qaqc/environmental_corrections accept Phase 1-3 fields."""
    client, _ = client_and_project
    # 1. /lithology/hc_corr preserves vsh_gr and SSC fluid/silt endpoints
    r_litho = client.post(
        "/quick_pp/lithology/hc_corr",
        json={
            "dry_sand_point": [-0.02, 2.65],
            "dry_silt_point": [0.06, 2.68],
            "dry_clay_point": [0.33, 2.70],
            "fluid_point": [1.0, 1.02],
            "wet_clay_point": [0.30, 2.40],
            "method": "ssc",
            "corr_angle": 50.0,
            "data": [
                {"nphi": 0.10, "rhob": 2.08, "vsh_gr": 0.10},
                {"nphi": 0.32, "rhob": 2.48, "vsh_gr": 0.85},
            ],
        },
    )
    assert r_litho.status_code == 200, r_litho.text
    rows_litho = r_litho.json()
    assert len(rows_litho) == 2
    assert all("VSAND" in r and "VCLAY" in r for r in rows_litho)

    # 2. /qaqc/hc_correction supports sxo_flushed_zone mode with exact water-zone null
    r_hc = client.post(
        "/quick_pp/qaqc/hc_correction",
        json={
            "correction_method": "sxo_flushed_zone",
            "mud_type": "WBM",
            "mud_filtrate_density": 1.0,
            "rho_hc": 0.20,
            "shale_cutoff": 0.50,
            "data": [
                {"nphi": 0.22, "rhob": 2.30, "sxo": 1.0, "vsh_gr": 0.05},
                {"nphi": 0.10, "rhob": 2.05, "sxo": 0.5, "vsh_gr": 0.05},
            ],
        },
    )
    assert r_hc.status_code == 200, r_hc.text
    rows_hc = r_hc.json()
    assert rows_hc[0]["rhob"] == pytest.approx(2.30, abs=1e-6)
    assert rows_hc[0]["nphi"] == pytest.approx(0.22, abs=1e-6)
    assert rows_hc[1]["rhob"] > 2.05
    assert rows_hc[1]["shc_inv"] == pytest.approx(0.5, abs=1e-6)

    # 3. /qaqc/environmental_corrections supports kcl_pct, barite, matrix conversion & skip_curves
    r_env = client.post(
        "/quick_pp/qaqc/environmental_corrections",
        json={
            "bitsize_default": 8.5,
            "mud_weight": 10.5,
            "kcl_pct": 5.0,
            "barite": True,
            "skip_curves": ["NPHI"],
            "data": [
                {
                    "DEPTH": 2000.0,
                    "CALI": 10.0,
                    "BS": 8.5,
                    "GR": 80.0,
                    "NPHI": 0.24,
                    "RHOB": 2.32,
                    "PEF": 2.5,
                }
            ],
        },
    )
    assert r_env.status_code == 200, r_env.text
    body_env = r_env.json()
    row0 = body_env["data"][0]
    assert row0["NPHI_ENV_CORR"] == pytest.approx(0.24, abs=1e-6)
    assert row0["PEF_ENV_CORR"] is None
    assert row0["PEF_QC_STATUS"] == 2

