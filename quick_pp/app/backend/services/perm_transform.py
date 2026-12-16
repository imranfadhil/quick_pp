"""Core-to-log poro-perm curve fitting and permeability transformation API endpoints."""

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from quick_pp.app.backend.services.database import (
    _get_merged_dataframe_sync,
    invalidate_well_cache,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.core_analysis import (
    MixedCoreBasisError,
    fit_poroperm_curve,
    validate_core_calibration_basis,
)
from quick_pp.database import objects as db_objects

router = APIRouter(prefix="/database/projects/{project_id}", tags=["Perm Transform"])


@router.get("/poroperm_fits", summary="Get poro-perm fits per rock flag or global")
async def get_poroperm_fits(
    project_id: int,
    fit_scope: str = "per_rt",
    equation_type: str = "power_law",
    allow_mixed_core_basis: bool = False,
):
    """Return fitted a and b parameters for poro-perm curves per ROCK_FLAG or globally.

    Args:
        project_id: Project ID
        fit_scope: 'per_rt' or 'global'
        equation_type: 'power_law' or 'semilog_exp'

    Returns:
        JSON with fits per rock_flag and global_fit
    """
    try:
        well_basis_records = []
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            all_well_names = proj.get_well_names()
            for wn in all_well_names:
                try:
                    w = proj.get_well(wn)
                    cfg = getattr(getattr(w, "_orm_well", None), "config_data", None)
                    cb = cfg.get("core_basis") if isinstance(cfg, dict) else None
                    if isinstance(cb, dict):
                        well_basis_records.append(
                            {
                                "well_name": wn,
                                "stress_state": cb.get("stress_state"),
                                "perm_basis": cb.get("perm_basis"),
                            }
                        )
                except Exception:
                    continue

        if well_basis_records:
            try:
                validate_core_calibration_basis(
                    well_basis_records,
                    allow_mixed_basis=allow_mixed_core_basis,
                )
            except MixedCoreBasisError as exc:
                raise HTTPException(status_code=422, detail=exc.to_dict()) from exc

        if not all_well_names:
            raise HTTPException(
                status_code=404, detail=f"No wells found for project {project_id}"
            )

        # Collect all data with rock_flags
        all_phit = []
        all_perm = []
        all_rock_flags = []

        for well_name in all_well_names:
            df = _get_merged_dataframe_sync(project_id, well_name)

            if df.empty:
                continue

            # Extract columns
            phit_col = None
            perm_col = None
            rock_flag_col = None
            for col in ("PHIT", "PHIE", "CPORE", "POROSITY", "POR", "CORE_POR"):
                if col in df.columns and df[col].notna().any():
                    phit_col = col
                    break
            for col in (
                "CPERM",
                "CORE_PERM",
                "PERM",
                "KLOGH",
                "PERMEABILITY",
                "K",
            ):
                if col in df.columns and df[col].notna().any():
                    perm_col = col
                    break
            for col in ("ROCK_FLAG", "ROCK_FLAG_ML"):
                if col in df.columns and df[col].notna().any():
                    rock_flag_col = col
                    break

            if not phit_col or not perm_col or not rock_flag_col:
                continue

            cpore = df[phit_col].dropna()
            cperm = df[perm_col].dropna()
            crock = df[rock_flag_col].dropna()

            # Align
            common_index = cpore.index.intersection(cperm.index).intersection(
                crock.index
            )
            cpore = cpore.loc[common_index]
            cperm = cperm.loc[common_index]
            crock = crock.loc[common_index]

            if len(cpore) == 0:
                continue

            all_phit.extend(cpore.tolist())
            all_perm.extend(cperm.tolist())
            all_rock_flags.extend(crock.tolist())

        if not all_phit:
            raise HTTPException(status_code=404, detail="No data with ROCK_FLAG found")

        eq_clean = (
            "semilog_exp"
            if str(equation_type or "power_law").strip().lower()
            in ("semilog_exp", "semilog", "exponential")
            else "power_law"
        )
        scope_clean = (
            "global"
            if str(fit_scope or "per_rt").strip().lower() == "global"
            else "per_rt"
        )
        default_ab = (
            {"a": 0.05, "b": 14.0} if eq_clean == "semilog_exp" else {"a": 1, "b": 1}
        )

        # Global fit across reservoir samples (exclude ROCK_FLAG == 0 if present)
        res_pairs = [
            (phit, perm)
            for phit, perm, rf in zip(all_phit, all_perm, all_rock_flags, strict=True)
            if (rf != 0) and phit > 0 and perm > 0
        ]
        if not res_pairs:
            res_pairs = [
                (phit, perm)
                for phit, perm in zip(all_phit, all_perm, strict=True)
                if phit > 0 and perm > 0
            ]

        def _fit_stats(
            poro_vals: list, perm_vals: list, a_v: float, b_v: float
        ) -> dict:
            p_arr = np.asarray(poro_vals, dtype=float)
            k_arr = np.asarray(perm_vals, dtype=float)
            valid = np.isfinite(p_arr) & np.isfinite(k_arr) & (p_arr > 0) & (k_arr > 0)
            n_pts = int(np.sum(valid))
            if n_pts < 2:
                return {
                    "a": a_v,
                    "b": b_v,
                    "r2": None,
                    "rmse_log10": None,
                    "n_samples": n_pts,
                }
            p_v = p_arr[valid]
            log_k = np.log10(k_arr[valid])
            if eq_clean == "semilog_exp":
                k_pred = np.maximum(float(a_v) * np.power(10.0, float(b_v) * p_v), 1e-9)
            else:
                k_pred = np.maximum(float(a_v) * np.power(p_v, float(b_v)), 1e-9)
            log_pred = np.log10(k_pred)
            ss_res = float(np.sum((log_k - log_pred) ** 2))
            ss_tot = float(np.sum((log_k - np.mean(log_k)) ** 2))
            r2 = round(float(1.0 - ss_res / ss_tot), 4) if ss_tot > 1e-12 else None
            rmse = round(float(np.sqrt(np.mean((log_k - log_pred) ** 2))), 4)
            return {
                "a": a_v,
                "b": b_v,
                "r2": r2,
                "rmse_log10": rmse,
                "n_samples": n_pts,
            }

        try:
            g_poro = [d[0] for d in res_pairs]
            g_perm = [d[1] for d in res_pairs]
            g_a, g_b = fit_poroperm_curve(
                np.array(g_poro),
                np.array(g_perm),
                equation_type=eq_clean,
            )
            global_fit = _fit_stats(g_poro, g_perm, g_a, g_b)
        except Exception:
            global_fit = {
                **default_ab,
                "r2": None,
                "rmse_log10": None,
                "n_samples": len(res_pairs),
            }

        # Group by rock_flag
        from collections import defaultdict

        groups = defaultdict(list)
        for phit, perm, rf in zip(all_phit, all_perm, all_rock_flags, strict=True):
            groups[rf].append((phit, perm))

        # Fit for each group
        fits = {}
        for rf, data in groups.items():
            if scope_clean == "global":
                fits[str(rf)] = dict(global_fit)
                continue
            poro = [d[0] for d in data]
            perm = [d[1] for d in data]
            try:
                a, b = fit_poroperm_curve(
                    np.array(poro), np.array(perm), equation_type=eq_clean
                )
                fits[str(rf)] = _fit_stats(poro, perm, a, b)
            except Exception as e:
                print(f"Failed to fit for ROCK_FLAG {rf}: {e}")
                fits[str(rf)] = {
                    **default_ab,
                    "r2": None,
                    "rmse_log10": None,
                    "n_samples": len(data),
                }

        return {
            "fit_scope": scope_clean,
            "equation_type": eq_clean,
            "global_fit": global_fit,
            "fits": fits,
        }

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to get poroperm fits: {e}"
        ) from e


@router.post("/save_perm_trans", summary="Save perm transform for project wells")
async def save_perm_trans(project_id: int, payload: dict):
    """Save PERM_TRANS column to wells based on poro-perm fits per ROCK_FLAG.

    Expected payload: { "perm_trans_pairs": [{"well_name": "...", "depth": 123.4, "perm_trans": 1.23}, ...] }

    Each pair contains the well name, depth, and calculated perm_trans.
    """
    if not isinstance(payload, dict) or "perm_trans_pairs" not in payload:
        raise HTTPException(
            status_code=400, detail="Payload must include 'perm_trans_pairs' array"
        )

    perm_trans_pairs = payload.get("perm_trans_pairs")
    if not isinstance(perm_trans_pairs, list):
        raise HTTPException(status_code=400, detail="'perm_trans_pairs' must be a list")

    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)

            # Group by well
            well_data = {}
            for pair in perm_trans_pairs:
                if not isinstance(pair, dict) or not all(
                    k in pair for k in ["well_name", "depth", "perm_trans"]
                ):
                    raise HTTPException(
                        status_code=400,
                        detail="Each perm_trans_pair must be a dict with 'well_name', 'depth', and 'perm_trans' keys",
                    )

                well_name = pair["well_name"]
                depth = pair["depth"]
                perm_trans = pair["perm_trans"]

                if well_name not in well_data:
                    well_data[well_name] = []
                well_data[well_name].append({"DEPTH": depth, "PERM_TRANS": perm_trans})

            # Save to each well
            for well_name, data in well_data.items():
                df = pd.DataFrame(data)
                well_obj = proj.get_well(well_name)
                well_obj.update_data(df)
                well_obj.save()
                invalidate_well_cache(project_id=project_id, well_name=well_name)

            proj.save()

        return {
            "message": f"Perm transforms saved for {len(well_data)} wells",
        }

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save perm transforms: {e}"
        ) from e
