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
