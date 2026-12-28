"""Workspace compute submodule: ml_models."""

from typing import (
    Any,
    Dict,
)

import numpy as np
import pandas as pd
from fastapi import (
    APIRouter,
    HTTPException,
)

from quick_pp.app.backend.services.database import (
    dataframe_to_columnar,
    get_project_summary,
)
from quick_pp.app.backend.services.provenance import record_project_calc_provenance

from ._common import (
    _apply_qc_weighted_inputs,
    _curve_summary_stats,
    _get_filtered_well_df,
    _load_multi_well_dfs,
    _save_curves_to_well,
    _update_in_memory_well_cache,
)
from ._schemas import (
    WorkspaceMlInferenceRequest,
    WorkspaceMlSaveRequest,
    WorkspaceMlTrainRequest,
)

router = APIRouter()


@router.get(
    "/ml_models",
    summary="Get available Pre-Trained PIML & Conformal Prediction model suites and file status",
)
def workspace_ml_models_status(project_id: int) -> Dict[str, Any]:
    """Return available pre-trained `.joblib` model suites or fallback notification if the file is missing."""
    from quick_pp.machine_learning.predict_pipeline import get_pretrained_models_status

    return get_pretrained_models_status()


@router.post(
    "/ml_models/train",
    summary="Train and evaluate a multi-well Conformal PIML model and optionally save to global bundle",
)
def workspace_ml_train(project_id: int, req: WorkspaceMlTrainRequest) -> Dict[str, Any]:
    """Train a multi-well Conformal PIML model with well/zone/flag filtering and return evaluation metrics."""
    try:
        from quick_pp.machine_learning.predict_pipeline import (
            get_pretrained_models_status,
        )
        from quick_pp.machine_learning.train_pipeline import (
            train_multi_well_conformal_model,
        )

        proj_summary = get_project_summary(project_id)
        proj_name = str(proj_summary.get("name") or f"Project_{project_id}")
        well_names = [w["name"] for w in proj_summary.get("wells", [])]
        if req.well_names:
            allowed = {str(w).strip() for w in req.well_names if str(w).strip()}
            if allowed:
                well_names = [w for w in well_names if w in allowed]
        if not well_names:
            raise ValueError("No wells selected or available in project.")

        dfs = _load_multi_well_dfs(project_id, well_names=well_names)

        if not dfs:
            raise ValueError("No log data found for the selected wells.")

        combined_df = pd.concat(dfs, ignore_index=True)
        res = train_multi_well_conformal_model(
            df=combined_df,
            architecture=req.architecture,
            suite_key=req.suite_key,
            suite_label=req.suite_label,
            zones=req.zones,
            exclude_coal=req.exclude_coal,
            exclude_tight=req.exclude_tight,
            exclude_bad_hole=req.exclude_bad_hole,
            rock_flags=req.rock_flags,
            test_size=req.test_size,
            alpha=req.alpha,
            n_estimators=req.n_estimators,
            max_depth=req.max_depth,
            save_model=req.save,
            source_project=proj_name,
        )
        res["models_status"] = get_pretrained_models_status()
        target_metrics = res.get("target_metrics") or []
        mean_cov = (
            round(
                float(
                    np.mean(
                        [
                            float(m.get("CoveragePct"))
                            for m in target_metrics
                            if m.get("CoveragePct") is not None
                        ]
                    )
                ),
                1,
            )
            if target_metrics
            else None
        )
        res["provenance"] = record_project_calc_provenance(
            project_id=project_id,
            module="ml_training",
            method=f"conformal_piml_{req.architecture}",
            persist=bool(req.save),
            ssot_anchor="mw-standalone-ml-training",
            ssot_anchors=["mw-standalone-ml-training", "method-conformal-piml"],
            params_used={
                "architecture": {"value": req.architecture, "origin": "user"},
                "suite_key": {"value": req.suite_key, "origin": "user"},
                "cv_scheme": {"value": "Blind-Well GroupKFold", "origin": "calibrated"},
                "alpha": {"value": float(req.alpha), "origin": "user"},
                "n_estimators": {"value": int(req.n_estimators), "origin": "user"},
                "wells_count": {"value": len(well_names), "origin": "project"},
                **(
                    {
                        "mean_conformal_coverage_pct": {
                            "value": mean_cov,
                            "origin": "calibrated",
                        }
                    }
                    if mean_cov is not None
                    else {}
                ),
            },
            units={"mean_conformal_coverage_pct": "%"},
            qc={
                "n_total": len(combined_df),
                "n_valid": len(combined_df),
                "n_nan": 0,
                "n_clipped": 0,
            },
            warnings=[],
            scope={
                "mode": "zones" if req.zones else "full_well",
                "zones": list(req.zones or []),
                "n_rows": len(combined_df),
            },
        )
        return res
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Multi-well ML training failed: {e}"
        ) from e


@router.post(
    "/ml_models/save",
    summary="Save the already-evaluated multi-well Conformal PIML model directly to the global `.joblib` bundle",
)
def workspace_ml_save_model(
    project_id: int, req: WorkspaceMlSaveRequest
) -> Dict[str, Any]:
    """Save the cached trained model suite directly to disk without re-running training."""
    try:
        from quick_pp.machine_learning.predict_pipeline import (
            get_pretrained_models_status,
        )
        from quick_pp.machine_learning.train_pipeline import save_cached_trained_model

        proj_summary = get_project_summary(project_id)
        proj_name = str(proj_summary.get("name") or f"Project_{project_id}")
        res = save_cached_trained_model(
            suite_key=req.suite_key,
            suite_label=req.suite_label,
            source_project=proj_name,
        )
        res["models_status"] = get_pretrained_models_status()
        res["provenance"] = record_project_calc_provenance(
            project_id=project_id,
            module="ml_training",
            method=f"conformal_piml_save_{req.suite_key}",
            persist=True,
            ssot_anchor="mw-standalone-ml-training",
            ssot_anchors=["mw-standalone-ml-training", "method-conformal-piml"],
            params_used={
                "suite_key": {"value": req.suite_key, "origin": "user"},
                "suite_label": {
                    "value": req.suite_label or req.suite_key,
                    "origin": "user",
                },
                "source_project": {"value": proj_name, "origin": "project"},
            },
        )
        return res
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save trained model: {e}"
        ) from e


@router.delete(
    "/ml_models/{suite_key}",
    summary="Delete a saved model suite from the global `.joblib` bundle",
)
def workspace_ml_delete_model(project_id: int, suite_key: str) -> Dict[str, Any]:
    """Remove a saved model suite from the global `.joblib` bundle and return updated status."""
    from quick_pp.machine_learning.predict_pipeline import (
        delete_pretrained_model_suite,
        get_pretrained_models_status,
    )
    from quick_pp.machine_learning.train_pipeline import is_training_disabled

    if is_training_disabled():
        raise HTTPException(
            status_code=403,
            detail="Modifying pre-trained models is disabled in read-only demo mode.",
        )
    deleted = delete_pretrained_model_suite(suite_key)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Model suite '{suite_key}' not found in pre-trained bundle.",
        )
    return {
        "deleted": True,
        "suite_key": suite_key,
        "models_status": get_pretrained_models_status(),
    }


@router.post(
    "/wells/{well_name}/ml_inference",
    summary="Run Pre-Trained PIML & Conformal Prediction inference (Read-Only Training)",
)
def workspace_ml_inference(
    project_id: int, well_name: str, req: WorkspaceMlInferenceRequest
) -> Dict[str, Any]:
    """Trigger pre-trained PIML & Conformal Prediction inference with P10â€“P90 uncertainty bands."""
    try:
        from quick_pp.machine_learning.predict_pipeline import (
            get_pretrained_models_status,
            predict_well_dataframe,
        )

        status_info = get_pretrained_models_status()
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        df = _apply_qc_weighted_inputs(df, req)
        pred_df = predict_well_dataframe(
            df,
            model_config=req.model_config_key,
            alpha=float(req.alpha),
        )
        pretrained_used = bool(
            pred_df.attrs.get("pretrained_used", status_info["pretrained_available"])
        )
        model_path_used = pred_df.attrs.get("model_path", status_info["model_path"])
        expected_path = pred_df.attrs.get("expected_path", status_info["expected_path"])

        out_cols = [
            c
            for c in [
                "DEPTH",
                "PHIT",
                "PHIT_P10",
                "PHIT_P90",
                "PHIE",
                "PHIE_P10",
                "PHIE_P90",
                "SW",
                "SW_P10",
                "SW_P90",
                "SWT",
                "SWT_P10",
                "SWT_P90",
                "PERM",
                "PERM_P10",
                "PERM_P90",
                "LOG_PERM",
                "LOG_PERM_P10",
                "LOG_PERM_P90",
                "BVW",
                "BVHC",
                "BVHC_P10",
                "BVHC_P90",
                "VCLAY",
                "VSAND",
                "VSILT",
                "VCALC",
                "VDOLO",
                "OIL_FLAG",
                "GAS_FLAG",
            ]
            if c in pred_df.columns
        ]
        out_df = pred_df[out_cols].copy()

        saved_rows = 0
        if req.save:
            saved_rows = _save_curves_to_well(project_id, well_name, out_df)
        else:
            _update_in_memory_well_cache(project_id, well_name, out_df)

        phit_mean_width = 0.0
        if "PHIT_P10" in out_df.columns and "PHIT_P90" in out_df.columns:
            w = (
                pd.to_numeric(out_df["PHIT_P90"], errors="coerce")
                - pd.to_numeric(out_df["PHIT_P10"], errors="coerce")
            ).dropna()
            if not w.empty:
                phit_mean_width = round(float(w.mean()), 4)

        sw_mean_width = 0.0
        if "SW_P10" in out_df.columns and "SW_P90" in out_df.columns:
            w = (
                pd.to_numeric(out_df["SW_P90"], errors="coerce")
                - pd.to_numeric(out_df["SW_P10"], errors="coerce")
            ).dropna()
            if not w.empty:
                sw_mean_width = round(float(w.mean()), 4)

        perm_factor = 1.0
        if "PERM_P10" in out_df.columns and "PERM_P90" in out_df.columns:
            p10_s = pd.to_numeric(out_df["PERM_P10"], errors="coerce").clip(lower=1e-3)
            p90_s = pd.to_numeric(out_df["PERM_P90"], errors="coerce").clip(lower=1e-3)
            ratio = (p90_s / p10_s).replace([np.inf, -np.inf], np.nan).dropna()
            if not ratio.empty:
                perm_factor = round(float(np.median(ratio)), 2)

        stats = {
            col: _curve_summary_stats(out_df[col]) for col in out_cols if col != "DEPTH"
        }
        model_source = (
            f"Pre-Trained PIML ({req.model_config_key.title()})"
            if pretrained_used
            else f"On-the-Fly Synthetic Conformal Fallback ({req.model_config_key.title()})"
        )
        notice = (
            f"Inference executed using pre-trained bundle '{model_path_used}'."
            if pretrained_used
            else (
                f"Pre-trained model file not found at '{expected_path}'. "
                "Used on-the-fly physics-guided synthetic conformal fallback on current well logs."
            )
        )
        return {
            "well_name": well_name,
            "model_config": req.model_config_key,
            "alpha": float(req.alpha),
            "confidence_level_pct": round((1.0 - float(req.alpha)) * 100.0, 1),
            "model_source": model_source,
            "pretrained_used": pretrained_used,
            "fallback_used": not pretrained_used,
            "model_path": model_path_used,
            "expected_path": expected_path,
            "notice": notice,
            "interval_width_summary": {
                "phit_mean_width_vv": phit_mean_width,
                "sw_mean_width_vv": sw_mean_width,
                "perm_median_p90_p10_factor": perm_factor,
            },
            "read_only_training": True,
            "saved": req.save,
            "saved_rows": saved_rows,
            "stats": stats,
            **dataframe_to_columnar(out_df),
        }
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Pre-trained ML inference failed: {e}"
        ) from e
