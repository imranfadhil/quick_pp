import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from quick_pp.app.backend.services import workspace


@pytest.fixture
def wells(monkeypatch):
    frames = [
        pd.DataFrame(
            {
                "WELL_NAME": ["A"] * 3,
                "DEPTH": [3.0, 1.0, 2.0],
                "GR": [30.0, 10.0, np.nan],
                "RHOB": [3.0, 1.0, 2.0],
            }
        ),
        pd.DataFrame(
            {
                "WELL_NAME": ["B"] * 3,
                "DEPTH": [1.0, 2.0, 3.0],
                "GR": [100.0, np.nan, np.nan],
                "RHOB": [1.0, 2.0, 3.0],
            }
        ),
    ]
    saved = {}

    def load(_project, well_names, min_depth, max_depth, zones):
        assert min_depth is None and max_depth is None and zones is None
        return [
            df.copy()
            for df in frames
            if not well_names or df["WELL_NAME"].iloc[0] in well_names
        ]

    monkeypatch.setattr(workspace, "_load_multi_well_dfs", load)
    monkeypatch.setattr(
        workspace,
        "_save_curves_to_well",
        lambda _project, name, df: saved.update({name: df.copy()}) or len(df),
    )
    return frames, saved


def test_pooled_mean_saves_separate_curves_and_preserves_observations(wells):
    frames, saved = wells
    result = workspace.workspace_impute(
        1,
        workspace.WorkspaceImputationRequest(
            curves=["GR"], method="mean", well_names=["A", "B"]
        ),
    )
    assert saved["A"]["GR_IMP"].tolist() == pytest.approx([30, 10, 140 / 3])
    assert saved["B"]["GR_IMP"].tolist() == pytest.approx([100, 140 / 3, 140 / 3])
    assert list(frames[0].columns) == ["WELL_NAME", "DEPTH", "GR", "RHOB"]
    assert result["summaries"][0]["filled"] == 1
    assert result["summaries"][1]["filled"] == 2


@pytest.mark.parametrize(
    ("method", "expected_a", "expected_b"),
    [
        ("ffill", [30, 10, 10], [100, 100, 100]),
        ("bfill", [30, 10, 30], [100, np.nan, np.nan]),
    ],
)
def test_directional_fill_uses_depth_order_and_does_not_cross_wells(
    wells, method, expected_a, expected_b
):
    _, saved = wells
    workspace.workspace_impute(
        1, workspace.WorkspaceImputationRequest(curves=["GR"], method=method)
    )
    np.testing.assert_allclose(saved["A"]["GR_IMP"], expected_a, equal_nan=True)
    np.testing.assert_allclose(saved["B"]["GR_IMP"], expected_b, equal_nan=True)


@pytest.mark.parametrize("method", ["median", "most_frequent", "knn", "iterative"])
def test_methods_preserve_observed_values(wells, method):
    _, saved = wells
    workspace.workspace_impute(
        1,
        workspace.WorkspaceImputationRequest(
            curves=["GR", "RHOB"], method=method, well_names=["A"]
        ),
    )
    assert saved["A"]["GR_IMP"].iloc[0] == 30
    assert saved["A"]["GR_IMP"].iloc[1] == 10
    assert np.isfinite(saved["A"]["GR_IMP"].iloc[2])
    np.testing.assert_array_equal(saved["A"]["RHOB_IMP"], [3, 1, 2])
    assert "B" not in saved


def test_rejects_all_missing_and_existing_output_before_saving(wells):
    frames, saved = wells
    frames[0]["EMPTY"] = np.nan
    frames[1]["EMPTY"] = np.nan
    with pytest.raises(HTTPException, match="No observed values"):
        workspace.workspace_impute(
            1, workspace.WorkspaceImputationRequest(curves=["EMPTY"], method="mean")
        )
    frames[1]["GR_IMP"] = 1.0
    with pytest.raises(HTTPException, match="already exists"):
        workspace.workspace_impute(
            1, workspace.WorkspaceImputationRequest(curves=["GR"], method="mean")
        )
    assert not saved


def test_matrix_depth_bins_put_deeper_values_first(wells):
    result = workspace.workspace_missing_matrix(
        1, workspace.WorkspaceMissingMatrixRequest(well_name="A")
    )
    index = result["curves"].index("GR")
    assert result["min_depth"] == 1
    assert result["max_depth"] == 3
    assert result["matrix"][index] == [0, 1, 0]
    assert result["samples"] == [1, 1, 1]


def test_pooled_model_can_fill_curve_absent_in_one_well(wells):
    frames, saved = wells
    frames[1] = frames[1].drop(columns="GR")
    workspace.workspace_impute(
        1, workspace.WorkspaceImputationRequest(curves=["GR"], method="median")
    )
    np.testing.assert_array_equal(saved["B"]["GR_IMP"], [20, 20, 20])


def test_matrix_distinguishes_empty_bins_and_fully_missing_curves(wells):
    frames, _ = wells
    frames[0]["DEPTH"] = [3.0, 1.0, 1.0]
    frames[0]["EMPTY"] = [None, None, None]
    result = workspace.workspace_missing_matrix(
        1, workspace.WorkspaceMissingMatrixRequest(well_name="A")
    )
    assert result["samples"] == [1, 0, 2]
    assert result["matrix"][result["curves"].index("EMPTY")] == [1, None, 1]


def test_linear_interpolation_uses_depth_and_does_not_extrapolate_or_cross_wells(wells):
    frames, saved = wells
    frames[0] = pd.DataFrame(
        {
            "WELL_NAME": ["A"] * 5,
            "DEPTH": [10.0, 2.0, 0.0, 1.0, 12.0],
            "GR": [100.0, np.nan, np.nan, 10.0, np.nan],
        }
    )
    result = workspace.workspace_impute(
        1, workspace.WorkspaceImputationRequest(curves=["GR"], method="linear")
    )
    np.testing.assert_allclose(
        saved["A"]["GR_IMP"], [100, 20, np.nan, 10, np.nan], equal_nan=True
    )
    np.testing.assert_allclose(
        saved["B"]["GR_IMP"], [100, np.nan, np.nan], equal_nan=True
    )
    assert result["summaries"][0]["remaining"] == 2
    assert result["summaries"][1]["remaining"] == 2


def test_linear_rejects_duplicate_depths_before_any_write(wells):
    frames, saved = wells
    frames[1]["DEPTH"] = [1.0, 1.0, 3.0]
    with pytest.raises(HTTPException, match="Duplicate depths"):
        workspace.workspace_impute(
            1, workspace.WorkspaceImputationRequest(curves=["GR"], method="linear")
        )
    assert not saved


def test_replacement_checks_all_wells_before_saving(wells, monkeypatch):
    frames, saved = wells
    frames[1] = frames[1].drop(columns="GR")
    monkeypatch.setattr(
        workspace, "_get_merged_dataframe_sync", lambda _pid, name: frames[0]
    )
    with pytest.raises(HTTPException, match="GR does not exist in B"):
        workspace.workspace_impute(
            1,
            workspace.WorkspaceImputationRequest(
                curves=["GR"], method="mean", replace_original=True
            ),
        )
    assert not saved


def test_replacement_rejects_backup_curve_as_input(wells):
    with pytest.raises(HTTPException, match="Backup curves"):
        workspace.workspace_impute(
            1,
            workspace.WorkspaceImputationRequest(
                curves=["GR_ORI"], method="mean", replace_original=True
            ),
        )


def _make_petro_well_df(well_name: str = "W1", n: int = 80) -> pd.DataFrame:
    depths = np.linspace(3000.0, 3000.0 + (n - 1) * 0.5, n)
    zones = np.where(depths < 3020.0, "Tarbert", "Ness")
    gr = 30.0 + 70.0 * (0.5 + 0.5 * np.sin((depths - 3000.0) / 5.0))
    dtc = 62.0 + 0.35 * gr
    rhob = 2.68 - 0.0028 * gr
    nphi = 0.08 + 0.0024 * gr
    rt = np.where(depths < 3015.0, 35.0, 2.5)
    # Introduce a 3-pt internal gap in RHOB & NPHI, plus an unlogged top tail on RHOB
    rhob_obs = rhob.copy()
    rhob_obs[0:4] = np.nan  # unlogged top tail
    rhob_obs[30:33] = np.nan  # 1.5 m internal gap
    nphi_obs = nphi.copy()
    nphi_obs[30:33] = np.nan
    return pd.DataFrame(
        {
            "WELL_NAME": [well_name] * n,
            "DEPTH": depths,
            "ZONES": zones,
            "GR": gr,
            "DTC": dtc,
            "RHOB": rhob_obs,
            "NPHI": nphi_obs,
            "RT": rt,
            "CALI": np.full(n, 8.5),
            "DRHO": np.zeros(n),
            "POTA": np.full(n, 2.0),
            "URAN": np.full(n, 1.5),
            "HC_FLAG": np.where(depths < 3015.0, 1.0, 0.0),
            "BADHOLE": np.zeros(n),
        }
    )


def test_petro_imputation_separates_targets_predictors_and_previews_without_saving(
    monkeypatch,
):
    df = _make_petro_well_df("W1")
    saved = {}
    monkeypatch.setattr(
        workspace, "_load_multi_well_dfs", lambda *_args, **_kwargs: [df.copy()]
    )
    monkeypatch.setattr(
        workspace,
        "_save_curves_to_well",
        lambda _pid, wn, out: saved.update({wn: out.copy()}) or len(out),
    )

    preview = workspace.workspace_impute(
        1,
        workspace.WorkspaceImputationRequest(
            well_names=["W1"],
            target_curves=["RHOB", "NPHI"],
            predictor_curves=["GR", "DTC", "RT"],
            method="extra_trees",
            gap_scope="internal_only",
            max_gap_m=10.0,
            fit_scope="by_zone",
            exclude_rt_in_hc="auto",
            save=False,
            return_preview_data=True,
        ),
    )
    assert preview["saved"] is False
    assert not saved, "Preview mode must not write to the database"
    assert "data" in preview and "RHOB_IMP" in preview["data"]
    assert "RHOB_IMP_SYN" in preview["data"]
    # Predictors GR and DTC must NOT produce GR_IMP or DTC_IMP
    assert "GR_IMP" not in preview["data"]
    assert "DTC_IMP" not in preview["data"]

    rhob_sum = next(s for s in preview["summaries"] if s["curve"] == "RHOB")
    assert rhob_sum["filled"] == 3
    assert rhob_sum["skipped_tail"] == 4
    assert rhob_sum["remaining"] == 4
    assert rhob_sum["rt_auto_dropped"] is True
    assert "RT" not in rhob_sum["predictors_used"]
    assert rhob_sum["cv_metrics"]["r2"] is not None
    assert rhob_sum["cv_metrics"]["r2"] > 0.85

    # Now save with overwrite_existing=True
    saved_res = workspace.workspace_impute(
        1,
        workspace.WorkspaceImputationRequest(
            well_names=["W1"],
            target_curves=["RHOB"],
            predictor_curves=["GR", "DTC"],
            method="extra_trees",
            gap_scope="internal_only",
            save=True,
            overwrite_existing=True,
        ),
    )
    assert saved_res["saved"] is True
    assert "RHOB_IMP" in saved["W1"].columns
    assert "RHOB_IMP_FLAG" in saved["W1"].columns
    assert "RHOB_IMP_SYN" not in saved["W1"].columns
    assert "GR_IMP" not in saved["W1"].columns


def test_pchip_micro_gap_respects_max_gap_limit(monkeypatch):
    df = _make_petro_well_df("W1")
    saved = {}
    monkeypatch.setattr(
        workspace, "_load_multi_well_dfs", lambda *_args, **_kwargs: [df.copy()]
    )
    monkeypatch.setattr(
        workspace,
        "_save_curves_to_well",
        lambda _pid, wn, out: saved.update({wn: out.copy()}) or len(out),
    )

    # Gap is ~1.5 m (3 pts at 0.5 m spacing) -> max_gap_m=0.8 should skip it
    res_skip = workspace.workspace_impute(
        1,
        workspace.WorkspaceImputationRequest(
            well_names=["W1"],
            target_curves=["NPHI"],
            method="pchip",
            gap_scope="internal_only",
            max_gap_m=0.8,
            save=False,
        ),
    )
    assert res_skip["summaries"][0]["filled"] == 0
    assert res_skip["summaries"][0]["skipped_max_gap"] == 3

    # With max_gap_m=2.5, PCHIP fills all 3 internal samples smoothly
    res_fill = workspace.workspace_impute(
        1,
        workspace.WorkspaceImputationRequest(
            well_names=["W1"],
            target_curves=["NPHI"],
            method="pchip",
            gap_scope="internal_only",
            max_gap_m=2.5,
            save=False,
            return_preview_data=True,
        ),
    )
    assert res_fill["summaries"][0]["filled"] == 3
    assert res_fill["summaries"][0]["remaining"] == 0


def test_missing_summary_excludes_qc_and_spectral_curves_and_matrix_ascending(
    monkeypatch,
):
    df = _make_petro_well_df("W1")
    monkeypatch.setattr(
        workspace, "_load_multi_well_dfs", lambda *_args, **_kwargs: [df.copy()]
    )

    summary = workspace.workspace_missing_summary(
        1,
        workspace.WorkspaceMissingSummaryRequest(
            well_names=["W1"], gap_scope="internal_only"
        ),
    )
    target_names = [t["curve"] for t in summary["targets"]]
    assert "RHOB" in target_names and "NPHI" in target_names
    for forbidden in ("CALI", "DRHO", "POTA", "URAN"):
        assert forbidden not in target_names

    rhob_stat = next(t for t in summary["targets"] if t["curve"] == "RHOB")
    assert rhob_stat["internal_missing"] == 3
    assert rhob_stat["tail_missing"] == 4
    assert rhob_stat["fillable_missing"] == 3

    mat = workspace.workspace_missing_matrix(
        1,
        workspace.WorkspaceMissingMatrixRequest(
            well_name="W1", depth_order="ascending", raw_only=True
        ),
    )
    assert mat["depth_order"] == "ascending"
    # In ascending depth order, top tail (indices 0..3) appears in bin 0
    rhob_idx = mat["curves"].index("RHOB")
    assert mat["matrix"][rhob_idx][0] == 1.0
    assert mat["tail_matrix"][rhob_idx][0] == 1.0


def test_petro_imputation_handles_readonly_cow_buffers_and_nonfinite_without_mutation(
    monkeypatch,
):
    df = _make_petro_well_df("W1")
    df.loc[50, "RHOB"] = np.inf
    df.loc[51, "NPHI"] = -np.inf
    monkeypatch.setattr(
        workspace, "_load_multi_well_dfs", lambda *_args, **_kwargs: [df]
    )

    preview = workspace.workspace_impute(
        1,
        workspace.WorkspaceImputationRequest(
            well_names=["W1"],
            target_curves=["NPHI", "RHOB"],
            predictor_curves=["GR", "RHOB", "NPHI", "DTC", "RT"],
            method="extra_trees",
            gap_scope="internal_only",
            max_gap_m=25.0,
            fit_scope="by_zone",
            exclude_badhole_coal=True,
            exclude_rt_in_hc="auto",
            log_transform_resistivity=True,
            tie_boundaries=True,
            taper_depth_ft=3.0,
            save=False,
            return_preview_data=True,
        ),
    )

    assert preview["saved"] is False
    assert np.isinf(df.loc[50, "RHOB"]) and np.isinf(df.loc[51, "NPHI"])
    by_curve = {s["curve"]: s for s in preview["summaries"]}
    assert by_curve["RHOB"]["filled"] == 4  # 3 NaNs + 1 inf internal point
    assert by_curve["NPHI"]["filled"] == 4  # 3 NaNs + 1 -inf internal point
    assert "RHOB" not in by_curve["RHOB"]["predictors_used"]
    assert "NPHI" not in by_curve["NPHI"]["predictors_used"]


def _make_downstream_imputed_df(n: int = 40) -> pd.DataFrame:
    depths = np.linspace(3000.0, 3000.0 + (n - 1) * 0.5, n)
    gr = np.linspace(30.0, 95.0, n)
    rhob = np.full(n, 2.34)
    nphi = np.full(n, 0.21)
    dtc = np.full(n, 82.0)
    rt = np.full(n, 18.0)
    pef = np.full(n, 2.4)

    gr_imp = gr.copy()
    rhob_imp = rhob.copy()
    nphi_imp = nphi.copy()
    dtc_imp = dtc.copy()
    rt_imp = rt.copy()
    pef_imp = pef.copy()

    gap = slice(15, 22)
    gr_obs = gr.copy()
    rhob_obs = rhob.copy()
    nphi_obs = nphi.copy()
    dtc_obs = dtc.copy()
    rt_obs = rt.copy()
    pef_obs = pef.copy()

    gr_obs[gap] = np.nan
    rhob_obs[gap] = np.nan
    nphi_obs[gap] = np.nan
    dtc_obs[gap] = np.nan
    rt_obs[gap] = np.nan
    pef_obs[gap] = np.nan

    flag = np.zeros(n)
    flag[gap] = 1.0

    # Stale pre-imputation HC & ENV curves that still have NaNs in the gap
    rhob_hc_stale = rhob_obs.copy()
    nphi_hc_stale = nphi_obs.copy()
    rhob_env = np.where(np.isfinite(rhob_obs), rhob_obs + 0.02, np.nan)
    nphi_env = np.where(np.isfinite(nphi_obs), nphi_obs - 0.01, np.nan)
    dtc_env = np.where(np.isfinite(dtc_obs), dtc_obs - 1.0, np.nan)
    dt_status = np.where(np.isfinite(dtc_obs), 0.0, 2.0)

    return pd.DataFrame(
        {
            "WELL_NAME": ["W-IMP"] * n,
            "DEPTH": depths,
            "GR": gr_obs,
            "GR_IMP": gr_imp,
            "GR_IMP_FLAG": flag,
            "RHOB": rhob_obs,
            "RHOB_IMP": rhob_imp,
            "RHOB_IMP_FLAG": flag,
            "RHOB_HC": rhob_hc_stale,
            "RHOB_ENV_CORR": rhob_env,
            "NPHI": nphi_obs,
            "NPHI_IMP": nphi_imp,
            "NPHI_IMP_FLAG": flag,
            "NPHI_HC": nphi_hc_stale,
            "NPHI_ENV_CORR": nphi_env,
            "DTC": dtc_obs,
            "DTC_IMP": dtc_imp,
            "DTC_IMP_FLAG": flag,
            "DT_ENV_CORR": dtc_env,
            "DT_QC_STATUS": dt_status,
            "RT": rt_obs,
            "RT_IMP": rt_imp,
            "RT_IMP_FLAG": flag,
            "PEF": pef_obs,
            "PEF_IMP": pef_imp,
            "PEF_IMP_FLAG": flag,
            "CALI": np.full(n, 8.5),
            "DRHO": np.zeros(n),
            "BADHOLE": np.zeros(n),
        }
    )


def test_apply_qc_weighted_inputs_composes_imputed_and_env_corrected():
    df = _make_downstream_imputed_df()
    req = workspace.WorkspaceLithologyRequest(
        use_imputed_logs=True,
        use_env_corrected=True,
        confidence_weighting=False,
    )
    out = workspace._apply_qc_weighted_inputs(df, req)

    # Observed depths keep *_ENV_CORR; imputed gap preserves *_IMP (including masking log DTC)
    assert out.loc[0, "RHOB"] == pytest.approx(2.36)
    assert out.loc[17, "RHOB"] == pytest.approx(2.34)
    assert out.loc[0, "NPHI"] == pytest.approx(0.20)
    assert out.loc[17, "NPHI"] == pytest.approx(0.21)
    assert out.loc[0, "DTC"] == pytest.approx(81.0)
    assert out.loc[17, "DTC"] == pytest.approx(82.0)
    assert out.loc[17, "GR"] == pytest.approx(np.linspace(30.0, 95.0, 40)[17])
    assert out.loc[17, "RT"] == pytest.approx(18.0)
    assert "RHOB" in out.attrs.get("imputed_inputs", [])

    # Stale RHOB_HC/NPHI_HC with NaN holes must still get filled from imputed RHOB/NPHI
    nphi_s, rhob_s = workspace._select_nphi_rhob(
        out, use_hc_corrected=True, use_imputed=True
    )
    assert nphi_s.iloc[15:22].notna().all()
    assert rhob_s.iloc[15:22].notna().all()
    assert rhob_s.iloc[17] == pytest.approx(2.34)


def test_downstream_tasks_consume_imputed_logs_across_litho_poro_ts_sat_and_toc(
    monkeypatch,
):
    base_df = _make_downstream_imputed_df()
    store = base_df.copy()

    def get_df(_pid, _wn, _min=None, _max=None, _zones=None, tolerance=0.16):
        return store.copy()

    def upd_cache(_pid, _wn, cdf):
        for c in cdf.columns:
            if c != "DEPTH":
                store[c] = cdf[c].to_numpy()

    monkeypatch.setattr(workspace, "_get_filtered_well_df", get_df)
    monkeypatch.setattr(workspace, "_update_in_memory_well_cache", upd_cache)
    monkeypatch.setattr(workspace, "_load_well_hole_sections", lambda *_a, **_k: [])
    monkeypatch.setattr(workspace, "_record_well_model_config", lambda *_a, **_k: None)

    gap_slice = slice(15, 22)

    # 1. Lithology (SSC) with stale RHOB_HC/NPHI_HC: without use_imputed_logs -> gap is None
    lith_off = workspace.workspace_lithology(
        1,
        "W-IMP",
        workspace.WorkspaceLithologyRequest(
            model="ssc",
            use_hc_corrected=True,
            use_imputed_logs=False,
            use_env_corrected=False,
            confidence_weighting=False,
            save=False,
        ),
    )
    assert all(v is None for v in lith_off["data"]["VSAND"][gap_slice])

    # With use_imputed_logs=True -> gap is filled even before re-running HC correction
    lith_on = workspace.workspace_lithology(
        1,
        "W-IMP",
        workspace.WorkspaceLithologyRequest(
            model="ssc",
            use_hc_corrected=True,
            use_imputed_logs=True,
            use_env_corrected=False,
            confidence_weighting=False,
            save=False,
        ),
    )
    assert all(
        v is not None and np.isfinite(v) for v in lith_on["data"]["VSAND"][gap_slice]
    )
    assert all(
        v is not None and np.isfinite(v) for v in lith_on["data"]["VSH_GR"][gap_slice]
    )

    # 2. Lithology (VSH_GR model) consumes GR_IMP
    vsh_on = workspace.workspace_lithology(
        1,
        "W-IMP",
        workspace.WorkspaceLithologyRequest(
            model="vsh_gr",
            gr_clean=20.0,
            gr_clay=120.0,
            use_imputed_logs=True,
            use_env_corrected=False,
            confidence_weighting=False,
            save=False,
        ),
    )
    assert all(
        v is not None and np.isfinite(v) for v in vsh_on["data"]["VCLAY"][gap_slice]
    )

    # 3. Lithology (Multi-mineral) consumes *_IMP and records 'imputed' conditioning
    mm_on = workspace.workspace_lithology(
        1,
        "W-IMP",
        workspace.WorkspaceLithologyRequest(
            model="multi_mineral",
            minerals=["QUARTZ", "CALCITE", "SHALE"],
            input_logs=["GR", "NPHI", "RHOB", "DTC", "PEF"],
            use_hc_corrected=True,
            use_imputed_logs=True,
            use_env_corrected=False,
            confidence_weighting=False,
            save=False,
        ),
    )
    assert all(
        v is not None and np.isfinite(v) for v in mm_on["data"]["VSAND"][gap_slice]
    )
    prov = mm_on["multi_mineral_summary"]["input_provenance"]
    assert all("imputed" in p["conditioning"] for p in prov)

    # 4. Porosity (Density + Sonic with DTC_IMP)
    poro_den = workspace.workspace_porosity(
        1,
        "W-IMP",
        workspace.WorkspacePorosityRequest(
            method="den",
            lithology_model="ssc",
            use_hc_corrected=True,
            use_imputed_logs=True,
            use_env_corrected=False,
            confidence_weighting=False,
            save=False,
        ),
    )
    assert all(
        v is not None and np.isfinite(v) for v in poro_den["data"]["PHIT"][gap_slice]
    )

    poro_sonic = workspace.workspace_porosity(
        1,
        "W-IMP",
        workspace.WorkspacePorosityRequest(
            method="sonic_wyllie",
            lithology_model="ssc",
            use_hc_corrected=True,
            use_imputed_logs=True,
            use_env_corrected=False,
            confidence_weighting=False,
            save=False,
        ),
    )
    assert all(
        v is not None and np.isfinite(v) for v in poro_sonic["data"]["PHIT"][gap_slice]
    )

    # 5. Thomas-Stieber accepts use_imputed_logs and fills gap
    ts_on = workspace.workspace_thomas_stieber(
        1,
        "W-IMP",
        workspace.WorkspaceThomasStieberRequest(
            use_hc_corrected=True,
            use_existing_phit_vsh=False,
            use_imputed_logs=True,
            use_env_corrected=False,
            confidence_weighting=False,
            save=False,
        ),
    )
    assert all(
        v is not None and np.isfinite(v) for v in ts_on["data"]["VSH_LAM"][gap_slice]
    )

    # 6. Saturation consumes RT_IMP + NPHI_IMP + RHOB_IMP
    sat_on = workspace.workspace_saturation(
        1,
        "W-IMP",
        workspace.WorkspaceSaturationRequest(
            method="archie",
            lithology_model="ssc",
            use_fluid_systems=False,
            use_fpt_temp=False,
            use_imputed_logs=True,
            use_env_corrected=False,
            confidence_weighting=False,
            save=False,
        ),
    )
    assert all(
        v is not None and np.isfinite(v) for v in sat_on["data"]["SWT"][gap_slice]
    )

    # 7. Source Rock (TOC) consumes RT_IMP + DTC_IMP
    toc_on = workspace.workspace_source_rock(
        1,
        "W-IMP",
        workspace.WorkspaceSourceRockRequest(
            porosity_type="sonic",
            use_imputed_logs=True,
            use_env_corrected=False,
            confidence_weighting=False,
            save=False,
        ),
    )
    assert all(
        v is not None and np.isfinite(v) for v in toc_on["data"]["TOC"][gap_slice]
    )


def test_qc_weighted_inputs_canonical_precedence_env_before_norm_then_conf():
    df = pd.DataFrame(
        {
            "DEPTH": [1000.0, 1000.5, 1001.0, 1001.5, 1002.0],
            "GR": [40.0, 40.0, 40.0, 40.0, 40.0],
            "RHOB_ORI": [2.20, 2.21, np.nan, 2.23, 2.24],
            "RHOB": [2.30, 2.31, np.nan, 2.33, 2.34],
            "RHOB_IMP": [2.30, 2.31, 2.32, 2.33, 2.34],
            "RHOB_IMP_FLAG": [0.0, 0.0, 1.0, 0.0, 0.0],
            "RHOB_ENV_CORR": [2.40, 2.41, np.nan, 2.43, 2.44],
            "RHOB_NORM": [2.50, np.nan, np.nan, 2.53, 2.54],
            "RHOB_QC_CONF": [0.95, 0.95, 0.95, 0.10, 0.95],
        }
    )

    # Canonical order without confidence weighting: NORM > ENV_CORR > IMP > raw
    req = workspace.QcWeightedInputsMixin(
        use_raw_ori_logs=False,
        use_imputed_logs=True,
        use_env_corrected=True,
        use_normalized_logs=True,
        confidence_weighting=False,
    )
    out = workspace._apply_qc_weighted_inputs(df, req)
    np.testing.assert_allclose(
        out["RHOB"].to_numpy(),
        [2.50, 2.41, 2.32, 2.53, 2.54],
        atol=1e-9,
    )

    # Confidence weighting blends on top of the NORM > ENV_CORR > IMP baseline
    req_conf = workspace.QcWeightedInputsMixin(
        use_raw_ori_logs=False,
        use_imputed_logs=True,
        use_env_corrected=True,
        use_normalized_logs=True,
        confidence_weighting=True,
    )
    out_conf = workspace._apply_qc_weighted_inputs(df, req_conf)
    assert out_conf["RHOB"].iloc[0] == pytest.approx(2.50)
    # Row 3 has conf=0.10 (< min_conf=0.20) so it pulls toward local median trend (~2.50)
    assert out_conf["RHOB"].iloc[3] != pytest.approx(2.53)
    assert 2.40 <= out_conf["RHOB"].iloc[3] <= 2.53

    # Raw/ORI bypass skips ENV_CORR, NORM, and QC_CONF while still optionally filling gaps from IMP
    req_ori = workspace.QcWeightedInputsMixin(
        use_raw_ori_logs=True,
        use_imputed_logs=True,
        use_env_corrected=True,
        use_normalized_logs=True,
        confidence_weighting=True,
    )
    out_ori = workspace._apply_qc_weighted_inputs(df, req_ori)
    np.testing.assert_allclose(
        out_ori["RHOB"].to_numpy(),
        [2.20, 2.21, 2.32, 2.23, 2.24],
        atol=1e-9,
    )


def test_resolution_enhancement_consumes_full_qc_conditioned_inputs(monkeypatch):
    df = pd.DataFrame(
        {
            "DEPTH": np.linspace(3000.0, 3004.5, 10),
            "GR": np.full(10, 45.0),
            "RHOB": [2.30, np.nan, 2.32, 2.33, 2.34, 2.35, 2.36, 2.37, 2.38, 2.39],
            "RHOB_IMP": [2.30, 2.31, 2.32, 2.33, 2.34, 2.35, 2.36, 2.37, 2.38, 2.39],
            "RHOB_IMP_FLAG": [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            "RHOB_ENV_CORR": [
                2.40,
                np.nan,
                2.42,
                2.43,
                2.44,
                2.45,
                2.46,
                2.47,
                2.48,
                2.49,
            ],
            "RHOB_NORM": [
                2.50,
                np.nan,
                np.nan,
                2.53,
                2.54,
                2.55,
                2.56,
                2.57,
                2.58,
                2.59,
            ],
        }
    )
    captured = {}

    class _DummyRes:
        def __init__(self, in_df):
            out = in_df.copy()
            out["RHOB_ENH"] = in_df["RHOB"]
            self.df = out
            self.target_fwhm_m = 0.5
            self.depth_step_m = 0.5
            self.depth_uom = "m"
            self.enhanced_curves = ["RHOB_ENH"]
            self.diagnostics = {}
            self.alignment_lags_samples = {}
            self.warnings = []

    monkeypatch.setattr(workspace, "_get_filtered_well_df", lambda *_a, **_k: df.copy())
    monkeypatch.setattr(
        workspace, "_update_in_memory_well_cache", lambda *_a, **_k: None
    )

    def _spy_harmonize(in_df, **_kwargs):
        captured["RHOB"] = in_df["RHOB"].to_numpy().copy()
        return _DummyRes(in_df)

    monkeypatch.setattr(workspace, "harmonize_nuclear_logs", _spy_harmonize)

    workspace.workspace_resolution_enhancement(
        1,
        "W-ENH",
        workspace.WorkspaceResolutionEnhancementRequest(
            curves=["RHOB"],
            use_imputed_logs=True,
            use_env_corrected=True,
            use_normalized_logs=True,
            confidence_weighting=False,
            save=False,
        ),
    )
    # Index 0 -> NORM (2.50), Index 1 -> IMP gap (2.31), Index 2 -> ENV_CORR fallback (2.42)
    assert captured["RHOB"][0] == pytest.approx(2.50)
    assert captured["RHOB"][1] == pytest.approx(2.31)
    assert captured["RHOB"][2] == pytest.approx(2.42)
    assert captured["RHOB"][3] == pytest.approx(2.53)


def test_stratigraphic_normalization_consumes_imp_and_env_corrected_inputs(monkeypatch):
    w1 = pd.DataFrame(
        {
            "WELL_NAME": ["W1"] * 4,
            "DEPTH": [1000.0, 1000.5, 1001.0, 1001.5],
            "ZONES": ["Z1"] * 4,
            "GR": [20.0, np.nan, 60.0, 80.0],
            "GR_IMP": [20.0, 40.0, 60.0, 80.0],
            "GR_IMP_FLAG": [0.0, 1.0, 0.0, 0.0],
            "GR_ENV_CORR": [25.0, np.nan, 65.0, 85.0],
        }
    )
    w2 = pd.DataFrame(
        {
            "WELL_NAME": ["W2"] * 4,
            "DEPTH": [1000.0, 1000.5, 1001.0, 1001.5],
            "ZONES": ["Z1"] * 4,
            "GR": [30.0, 50.0, 70.0, 90.0],
            "GR_ENV_CORR": [35.0, 55.0, 75.0, 95.0],
        }
    )
    captured = {}

    monkeypatch.setattr(
        workspace, "_load_multi_well_dfs", lambda *_a, **_k: [w1.copy(), w2.copy()]
    )
    monkeypatch.setattr(
        workspace, "_update_in_memory_well_cache", lambda *_a, **_k: None
    )

    def _spy_norm(combined, **kwargs):
        captured["W1_GR"] = (
            combined.loc[combined["WELL_NAME"] == "W1", "GR"].to_numpy().copy()
        )
        captured["W2_GR"] = (
            combined.loc[combined["WELL_NAME"] == "W2", "GR"].to_numpy().copy()
        )
        out = combined.copy()
        out["GR_NORM"] = out["GR"]
        return out, pd.DataFrame({"well": ["W1", "W2"], "zone": ["Z1", "Z1"]})

    monkeypatch.setattr(workspace, "stratigraphic_normalization", _spy_norm)

    workspace.workspace_stratigraphic_normalization(
        1,
        workspace.WorkspaceStratNormalizationRequest(
            logs=["GR"],
            use_imputed_logs=True,
            use_env_corrected=True,
            save=False,
        ),
    )
    # W1 gets ENV_CORR on observed rows and IMP on the gap row (index 1)
    np.testing.assert_allclose(captured["W1_GR"], [25.0, 40.0, 65.0, 85.0])
    np.testing.assert_allclose(captured["W2_GR"], [35.0, 55.0, 75.0, 95.0])
