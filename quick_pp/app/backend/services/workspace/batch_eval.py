"""Workspace compute submodule: batch_eval."""

import hashlib
import json
import logging
import secrets
import threading
import time
from dataclasses import dataclass
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    TypeVar,
)

import numpy as np
import pandas as pd
from fastapi import (
    APIRouter,
    HTTPException,
)
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from quick_pp.app.backend.services.database import (
    _get_merged_dataframe_sync,
    _sanitize_for_json,
    dataframe_to_columnar,
    dataframe_to_records,
    invalidate_well_cache,
    resolve_db_well_name,
)
from quick_pp.app.backend.utils.auth import is_demo_mode
from quick_pp.app.backend.utils.db import get_db
from quick_pp.database import models as db_models
from quick_pp.database import objects as db_objects

from ._common import (
    MODULE_PARAMS_CONFIG_KEY,
    _ephemeral_well_configs,
    _get_filtered_well_df,
    _isolated_evaluation,
    _IsolatedEvaluation,
    _merge_module_params,
    _save_curves_to_well,
    _update_in_memory_well_cache,
)
from ._litho_helpers import ALL_LITHOLOGY_VOL_COLS
from ._schemas import (
    BatchEvaluationApplyRequest,
    BatchEvaluationRequest,
    WorkspaceFilterBase,
    WorkspaceModuleParamsEntry,
    WorkspaceModuleParamsRequest,
)
from .conditioning import (
    workspace_den_correction,
    workspace_hc_correction,
)
from .lithology import (
    workspace_lithology,
    workspace_thomas_stieber,
)
from .params_config import workspace_save_module_params
from .permeability import workspace_permeability
from .porosity import workspace_porosity
from .saturation import workspace_saturation

router = APIRouter()
logger = logging.getLogger(__name__)


def _resolve_batch_zone_request(
    req: BatchEvaluationRequest, zone: str
) -> BatchEvaluationRequest:
    """Apply optional per-zone parameter overrides onto the base batch request."""
    override = req.zone_overrides.get(zone)
    if not override or not isinstance(override, dict):
        return req
    updates: Dict[str, Any] = {}
    for section_name in ("lithology", "porosity", "permeability", "saturation"):
        section_override = override.get(section_name)
        if not isinstance(section_override, dict) or not section_override:
            continue
        base_model = getattr(req, section_name)
        merged = {**base_model.model_dump(), **section_override}
        updates[section_name] = type(base_model).model_validate(merged)
    if not updates:
        return req
    return req.model_copy(update=updates)


_FilterRequest = TypeVar("_FilterRequest", bound=WorkspaceFilterBase)


_BATCH_PREVIEW_TTL_SECONDS = 1800


_BATCH_PREVIEW_MAX_BYTES = 256 * 1024 * 1024


_BATCH_PREVIEW_MAX_COUNT = 16


_batch_preview_lock = threading.RLock()


@dataclass
class _BatchPreviewItem:
    """Computed curves, baseline profile, and save state for one well/zone."""

    fingerprint: str
    computed: pd.DataFrame
    baseline: pd.DataFrame
    saved: bool = False


@dataclass
class _BatchPreview:
    """Process-local batch preview retained until expiry or explicit release."""

    project_id: int
    request: BatchEvaluationRequest
    items: Dict[Tuple[str, str], _BatchPreviewItem]
    expires_at: float
    size: int


_batch_previews: Dict[str, _BatchPreview] = {}


def _batch_preview_get(project_id: int, preview_id: str) -> _BatchPreview:
    """Return a live preview for its owning project, removing expired entries."""
    now = time.monotonic()
    for key in list(_batch_previews):
        if _batch_previews[key].expires_at <= now:
            del _batch_previews[key]
    preview = _batch_previews.get(preview_id)
    if preview is None or preview.project_id != project_id:
        raise HTTPException(
            status_code=404, detail="Preview expired or is unavailable; preview again"
        )
    return preview


def _batch_fingerprint(
    project_id: int,
    well_name: str,
    zone: str,
    req: BatchEvaluationRequest,
    baseline: pd.DataFrame,
) -> str:
    """Hash the request and current zone inputs so apply can reject stale previews."""
    populated = baseline.dropna(axis=1, how="all")
    digest_data = {
        "project_id": project_id,
        "well_name": well_name,
        "zone": zone,
        "request": req.model_dump(mode="json", exclude={"well_names", "zones"}),
        "baseline": dataframe_to_columnar(
            populated.reindex(sorted(populated.columns), axis=1)
        ),
    }
    return hashlib.sha256(
        json.dumps(
            digest_data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _auto_pick_ts_endpoints(
    df: pd.DataFrame,
    *,
    exclude_tight_badhole: bool = True,
    current_rv_shale: float = 4.0,
    fallback: Optional[Dict[str, Optional[float]]] = None,
    min_samples: int = 5,
) -> Dict[str, Any]:
    """Auto-pick Thomas-Stieber porosity & Hagiwara resistivity endpoints for a DataFrame.

    Mirrors ``autoPickThomasStieberForIndices`` in ``thomasStieberZones.ts``:
    - Clean sand porosity: P92 at Vsh <= 0.12 (relaxed Vsh <= 0.25 guarded against
      cemented subsets via Vsh <= 0.50 P95), clamped [0.12, 0.45].
    - Pure shale porosity: P50 at Vsh >= 0.85 (relaxed Vsh >= 0.70), clamped
      [0.02, min(0.30, dry_sand_poro - 0.04)].
    - Horizontal shale resistivity Rh_sh: P50 RT at Vsh >= 0.85 (relaxed Vsh >= 0.70),
      clamped [0.2, 50.0].
    - Vertical shale resistivity Rv_sh: coupled anisotropy >= 2.0 * Rh_sh when below
      1.05 * Rh_sh.
    - Relative dip/inclination theta: median |INC| or |DEVI| when present in df.
    """
    if df is None or df.empty:
        return {
            "dry_sand_poro": None,
            "dry_shale_poro": None,
            "rh_shale": None,
            "rv_shale": None,
            "theta": None,
            "sand_inherited": False,
            "shale_inherited": False,
            "rh_inherited": False,
            "valid_count": 0,
            "clean_sand_count": 0,
            "pure_shale_count": 0,
        }

    mask = pd.Series(True, index=df.index)
    for col in ("COAL_FLAG", "VCOAL"):
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            mask &= ~(vals.notna() & (vals >= 0.5))
    if exclude_tight_badhole:
        for col in ("BADHOLE", "BAD_HOLE", "BAD_HOLE_FLAG", "TIGHT_FLAG"):
            if col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce")
                mask &= ~(vals.notna() & (vals >= 0.5))

    sub = df.loc[mask]
    phit = (
        pd.to_numeric(sub["PHIT"], errors="coerce")
        if "PHIT" in sub.columns
        else pd.Series(np.nan, index=sub.index)
    )
    vsh_col = (
        "VCLAY"
        if "VCLAY" in sub.columns
        else ("VSHALE" if "VSHALE" in sub.columns else None)
    )
    vsh = (
        pd.to_numeric(sub[vsh_col], errors="coerce")
        if vsh_col is not None
        else pd.Series(np.nan, index=sub.index)
    )
    rt_col = next(
        (c for c in ("RT", "RD", "RDEP", "RDEEP", "LLD") if c in sub.columns), None
    )
    rt = (
        pd.to_numeric(sub[rt_col], errors="coerce")
        if rt_col is not None
        else pd.Series(np.nan, index=sub.index)
    )

    valid_phi = phit.notna() & np.isfinite(phit) & (phit > 0.0) & (phit < 0.6)
    valid_vsh = vsh.notna() & np.isfinite(vsh)
    valid_rt = rt.notna() & np.isfinite(rt) & (rt > 0.05)

    clean_sand_phi = phit[valid_phi & valid_vsh & (vsh <= 0.12)].to_numpy(dtype=float)
    relaxed_sand_phi = phit[valid_phi & valid_vsh & (vsh <= 0.25)].to_numpy(dtype=float)
    mod_sand_phi = phit[valid_phi & valid_vsh & (vsh <= 0.50)].to_numpy(dtype=float)
    all_phi = phit[valid_phi].to_numpy(dtype=float)

    pure_shale_phi = phit[valid_phi & valid_vsh & (vsh >= 0.85)].to_numpy(dtype=float)
    relaxed_shale_phi = phit[valid_phi & valid_vsh & (vsh >= 0.70)].to_numpy(
        dtype=float
    )

    pure_shale_rt = rt[valid_rt & valid_vsh & (vsh >= 0.85)].to_numpy(dtype=float)
    relaxed_shale_rt = rt[valid_rt & valid_vsh & (vsh >= 0.70)].to_numpy(dtype=float)

    def _pct(arr: np.ndarray, q: float) -> Optional[float]:
        if arr.size == 0:
            return None
        return float(np.nanpercentile(arr, q))

    fb = fallback or {}
    sand_inherited = False
    raw_sand: Optional[float]
    if clean_sand_phi.size >= min_samples:
        raw_sand = _pct(clean_sand_phi, 92.0)
    elif relaxed_sand_phi.size >= min_samples:
        p_relax = _pct(relaxed_sand_phi, 92.0)
        p_mod = _pct(mod_sand_phi, 95.0) if mod_sand_phi.size >= min_samples else None
        if p_relax is not None and p_mod is not None:
            raw_sand = max(p_relax, p_mod)
        else:
            raw_sand = p_relax if p_relax is not None else p_mod
    elif fb.get("dry_sand_poro") is not None:
        raw_sand = float(fb["dry_sand_poro"])
        sand_inherited = True
    else:
        raw_sand = (
            _pct(clean_sand_phi, 92.0)
            or _pct(relaxed_sand_phi, 92.0)
            or _pct(mod_sand_phi, 95.0)
            or _pct(all_phi, 95.0)
        )

    shale_inherited = False
    raw_shale: Optional[float]
    if pure_shale_phi.size >= min_samples:
        raw_shale = _pct(pure_shale_phi, 50.0)
    elif relaxed_shale_phi.size >= min_samples:
        raw_shale = _pct(relaxed_shale_phi, 50.0)
    elif fb.get("dry_shale_poro") is not None:
        raw_shale = float(fb["dry_shale_poro"])
        shale_inherited = True
    else:
        raw_shale = _pct(pure_shale_phi, 50.0) or _pct(relaxed_shale_phi, 50.0)

    rh_inherited = False
    raw_rh: Optional[float]
    if pure_shale_rt.size >= min_samples:
        raw_rh = _pct(pure_shale_rt, 50.0)
    elif relaxed_shale_rt.size >= min_samples:
        raw_rh = _pct(relaxed_shale_rt, 50.0)
    elif fb.get("rh_shale") is not None:
        raw_rh = float(fb["rh_shale"])
        rh_inherited = True
    else:
        raw_rh = _pct(pure_shale_rt, 50.0) or _pct(relaxed_shale_rt, 50.0)

    dry_sand_poro = (
        round(max(0.12, min(0.45, raw_sand)), 3) if raw_sand is not None else None
    )
    dry_shale_poro: Optional[float] = None
    if raw_shale is not None:
        max_sh = max(0.02, dry_sand_poro - 0.04) if dry_sand_poro is not None else 0.30
        dry_shale_poro = round(max(0.02, min(min(0.30, max_sh), raw_shale)), 3)
    rh_shale = round(max(0.2, min(50.0, raw_rh)), 2) if raw_rh is not None else None
    rv_shale: Optional[float] = None
    if rh_shale is not None:
        if (
            np.isfinite(current_rv_shale)
            and rh_shale * 1.05 <= current_rv_shale <= 50.0
        ):
            rv_shale = round(float(current_rv_shale), 2)
        else:
            rv_shale = round(max(rh_shale, min(50.0, rh_shale * 2.0)), 2)

    theta: Optional[float] = None
    inc_col = next((c for c in ("INC", "INCL", "DEVI") if c in sub.columns), None)
    if inc_col is not None:
        incs = np.abs(
            pd.to_numeric(sub[inc_col], errors="coerce").dropna().to_numpy(dtype=float)
        )
        incs = incs[np.isfinite(incs)]
        if incs.size > 0:
            theta = round(max(0.0, min(85.0, float(np.nanmedian(incs)))), 1)
    if theta is None and fb.get("theta") is not None:
        theta = round(float(fb["theta"]), 1)

    return {
        "dry_sand_poro": dry_sand_poro,
        "dry_shale_poro": dry_shale_poro,
        "rh_shale": rh_shale,
        "rv_shale": rv_shale,
        "theta": theta,
        "sand_inherited": sand_inherited,
        "shale_inherited": shale_inherited,
        "rh_inherited": rh_inherited,
        "valid_count": int(valid_phi.sum()),
        "clean_sand_count": int(clean_sand_phi.size),
        "pure_shale_count": int(pure_shale_phi.size),
    }


def _compute_batch_physics_qc(
    computed: pd.DataFrame,
    baseline: pd.DataFrame,
    active_curves: List[str],
    *,
    perm_min: Optional[float] = None,
    perm_max: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute Tier 1 physics & domain QC metrics independent of prior interpretations.

    Checks physical bounds, clamping saturation, cross-curve ordering (PHIE <= PHIT,
    SWE >= SWT), valid row coverage, and excluded/flagged sample counts.
    """
    n_rows = max(1, int(len(baseline)))
    comp_idx = computed.set_index("DEPTH") if "DEPTH" in computed.columns else computed
    base_idx = baseline.set_index("DEPTH") if "DEPTH" in baseline.columns else baseline

    issues: List[str] = []
    severity = "pass"

    def _bump(level: str, msg: str) -> None:
        nonlocal severity
        issues.append(msg)
        if level == "fail":
            severity = "fail"
        elif level == "warn" and severity == "pass":
            severity = "warn"

    curve_qc: Dict[str, Any] = {}
    for curve in active_curves:
        if curve not in comp_idx.columns:
            continue
        vals = pd.to_numeric(comp_idx[curve], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        valid = vals.dropna()
        n_valid = int(valid.size)
        valid_pct = round(100.0 * n_valid / n_rows, 1)
        oob_count = 0
        clamped_count = 0

        if n_valid > 0:
            if curve == "VCLAY":
                oob_count = int(((valid < -1e-4) | (valid > 1.0 + 1e-4)).sum())
                clamped_count = int(((valid <= 1e-5) | (valid >= 1.0 - 1e-5)).sum())
            elif curve == "PHIT":
                oob_count = int(((valid < -1e-4) | (valid > 0.45)).sum())
            elif curve == "SWT":
                oob_count = int(((valid <= 0.0) | (valid > 1.0 + 1e-4)).sum())
                clamped_count = int((valid >= 0.999).sum())
            elif curve == "PERM":
                oob_count = int((valid <= 0.0).sum())
                if perm_min is not None:
                    clamped_count += int((valid <= float(perm_min) * 1.001).sum())
                if perm_max is not None:
                    clamped_count += int((valid >= float(perm_max) * 0.999).sum())

        oob_pct = round(100.0 * oob_count / n_valid, 1) if n_valid > 0 else 0.0
        clamped_pct = round(100.0 * clamped_count / n_valid, 1) if n_valid > 0 else 0.0
        curve_qc[curve] = {
            "valid_pct": valid_pct,
            "oob_pct": oob_pct,
            "clamped_pct": clamped_pct,
        }

        if oob_pct >= 10.0:
            _bump("fail", f"{curve} out of physical bounds ({oob_pct:.1f}%)")
        elif oob_pct > 0.0:
            _bump("warn", f"{curve} out of physical bounds ({oob_pct:.1f}%)")
        if curve == "PERM" and clamped_pct >= 15.0:
            _bump("warn", f"PERM clamped at bounds ({clamped_pct:.1f}%)")
        if valid_pct < 50.0:
            _bump("warn", f"Low {curve} coverage ({valid_pct:.1f}%)")

    phie_gt_phit = 0
    if "PHIE" in comp_idx.columns and "PHIT" in comp_idx.columns:
        phie = pd.to_numeric(comp_idx["PHIE"], errors="coerce")
        phit = pd.to_numeric(comp_idx["PHIT"], errors="coerce")
        phie_gt_phit = int((phie.notna() & phit.notna() & (phie > phit + 1e-4)).sum())
        if phie_gt_phit > 0:
            _bump("fail", f"PHIE > PHIT in {phie_gt_phit} rows")

    swe_lt_swt = 0
    if "SWE" in comp_idx.columns and "SWT" in comp_idx.columns:
        swe = pd.to_numeric(comp_idx["SWE"], errors="coerce")
        swt = pd.to_numeric(comp_idx["SWT"], errors="coerce")
        swe_lt_swt = int((swe.notna() & swt.notna() & (swe < swt - 1e-4)).sum())
        if swe_lt_swt > 0:
            _bump("warn", f"SWE < SWT in {swe_lt_swt} rows")

    def _count_flag(cols: Tuple[str, ...]) -> int:
        mask = pd.Series(False, index=base_idx.index, dtype=bool)
        for col in cols:
            if col in base_idx.columns:
                s = pd.to_numeric(base_idx[col], errors="coerce").fillna(0.0)
                mask |= s >= 0.5
        return int(mask.sum())

    flags = {
        "coal_rows": _count_flag(("COAL_FLAG", "COAL", "VCOAL")),
        "badhole_rows": _count_flag(
            ("BADHOLE", "BADHOLE_BASE", "BAD_HOLE", "BAD_HOLE_FLAG")
        ),
        "tight_rows": _count_flag(("TIGHT_FLAG",)),
    }

    return {
        "status": severity,
        "issues": issues,
        "curves": curve_qc,
        "phie_gt_phit": phie_gt_phit,
        "swe_lt_swt": swe_lt_swt,
        "flags": flags,
    }


def _batch_evaluate_zone(
    project_id: int, well_name: str, zone: str, req: BatchEvaluationRequest
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compute one zone without persistence and return metrics, curves, and baseline.

    Raises ValueError for unsupported settings, missing zone data, duplicate depths,
    or evaluations that do not produce valid comparison curves.
    """
    effective_req = _resolve_batch_zone_request(req, zone)
    stages = effective_req.stages
    if not (stages.litho_poro or stages.saturation or stages.permeability):
        raise ValueError("Enable at least one evaluation stage before previewing")

    baseline = _get_filtered_well_df(project_id, well_name, zones=[zone])
    if baseline["DEPTH"].duplicated().any():
        raise ValueError("Duplicate depths prevent reliable batch evaluation")
    if (
        effective_req.hc_correction is not None
        and effective_req.den_correction is not None
    ):
        raise ValueError("Choose only one log correction")
    if (
        stages.litho_poro
        and effective_req.hc_correction is not None
        and effective_req.hc_correction.correction_method == "invaded_zone_standard"
    ):
        raise ValueError(
            "Invaded-zone correction requires per-well mud-filtrate metadata "
            "and is not supported in batch evaluation"
        )
    if stages.saturation and effective_req.saturation.qv_method == "crossplot":
        raise ValueError(
            "Crossplot Qv calibration must be validated per well "
            "and is not supported in batch evaluation"
        )
    if stages.litho_poro and effective_req.porosity.method not in ("den", "neu_den"):
        raise ValueError(
            "Sonic and averaging porosity methods are supported only in single-well evaluation"
        )
    use_corrected = (
        effective_req.hc_correction is not None
        or effective_req.den_correction is not None
    )
    if stages.litho_poro and (
        effective_req.lithology.use_hc_corrected != use_corrected
        or effective_req.porosity.use_hc_corrected != use_corrected
    ):
        raise ValueError("Correction and lithology/porosity settings do not match")
    if (
        (stages.permeability and effective_req.permeability.use_thomas_stieber)
        or (stages.saturation and effective_req.saturation.use_thomas_stieber)
    ) and effective_req.thomas_stieber is None:
        raise ValueError("Thomas-Stieber inputs require Thomas-Stieber evaluation")

    isolated = _IsolatedEvaluation(project_id, well_name, baseline.copy())
    # Only drop previously computed outputs for stages being re-evaluated so disabled
    # stages preserve existing curves cleanly as inputs to downstream stages.
    stale_cols: List[str] = []
    if stages.litho_poro:
        stale_cols.extend(list(ALL_LITHOLOGY_VOL_COLS))
        stale_cols.extend(
            [
                "PHIT",
                "PHIE",
                "PHID",
                "PHIT_SH",
                "RHOM",
                "PHIT_SAND",
                "VSH_LAM",
                "VSH_DIS",
                "VSH_STR",
                "RSAND_TS",
                "NPHI_HC",
                "RHOB_HC",
                "GR_ENH",
                "NPHI_ENH",
                "RHOB_ENH",
                "GR_RECON",
                "NPHI_RECON",
                "RHOB_RECON",
                "DECONV_WEIGHT",
            ]
        )
    if stages.saturation:
        stale_cols.extend(
            [
                "SWT",
                "SWE",
                "SWT_ARCHIE",
                "SWT_WAXMAN",
                "SWT_SIMANDOUX",
                "SWT_INDONESIAN",
                "SWT_DUAL_WATER",
                "SWE_ARCHIE",
                "SWE_WAXMAN",
                "SWE_SIMANDOUX",
                "SWE_INDONESIAN",
                "SWE_DUAL_WATER",
            ]
        )
    if stages.permeability:
        stale_cols.append("PERM")
    if stale_cols:
        isolated.data = isolated.data.drop(columns=stale_cols, errors="ignore")
    token = _isolated_evaluation.set(isolated)
    stage = "preflight"
    ts_auto_picked: Optional[Dict[str, Any]] = None
    try:

        def scoped(model: _FilterRequest) -> _FilterRequest:
            updates: Dict[str, Any] = {
                "save": False,
                "zones": [zone],
                "min_depth": None,
                "max_depth": None,
            }
            if hasattr(model, "manual_overrides"):
                updates["manual_overrides"] = None
            return model.model_copy(update=updates)

        if stages.litho_poro:
            if effective_req.hc_correction is not None:
                stage = "hydrocarbon correction"
                workspace_hc_correction(
                    project_id, well_name, scoped(effective_req.hc_correction)
                )
            if effective_req.den_correction is not None:
                stage = "density correction"
                workspace_den_correction(
                    project_id, well_name, scoped(effective_req.den_correction)
                )
            stage = "lithology"
            lithology_result = workspace_lithology(
                project_id, well_name, scoped(effective_req.lithology)
            )
            lithology_data = lithology_result["data"]
            extra_lithology = {
                col: lithology_data[col]
                for col in (
                    "PROJ_NPHI",
                    "PROJ_RHOB",
                    "PHIT_CONSTRUCTED",
                    "RHOB_DEN_CORR",
                    "RHOB_SYN",
                    "DEN_CORR_FLAG",
                    "NPHI_NEU_CORR",
                    "NPHI_SYN",
                    "NEU_CORR_FLAG",
                )
                if col in lithology_data
            }
            if extra_lithology:
                _update_in_memory_well_cache(
                    project_id,
                    well_name,
                    pd.DataFrame({"DEPTH": lithology_data["DEPTH"], **extra_lithology}),
                )
            stage = "porosity"
            porosity_result = workspace_porosity(
                project_id, well_name, scoped(effective_req.porosity)
            )
            porosity_data = porosity_result["data"]
            if "PHIT_SH" in porosity_data:
                _update_in_memory_well_cache(
                    project_id,
                    well_name,
                    pd.DataFrame(
                        {
                            "DEPTH": porosity_data["DEPTH"],
                            "PHIT_SH": porosity_data["PHIT_SH"],
                        }
                    ),
                )
            if effective_req.thomas_stieber is not None:
                stage = "Thomas-Stieber"
                ts_req = scoped(effective_req.thomas_stieber)
                if getattr(ts_req, "auto_pick_zonal", False) and not (
                    ts_req.zone_params and zone in ts_req.zone_params
                ):
                    try:
                        full_well_df = _get_merged_dataframe_sync(project_id, well_name)
                    except Exception as exc:
                        logger.warning(
                            "Could not load full well DataFrame for TS fallback (%s): %s",
                            well_name,
                            exc,
                        )
                        full_well_df = pd.DataFrame()
                    well_fb = _auto_pick_ts_endpoints(
                        full_well_df,
                        exclude_tight_badhole=bool(ts_req.exclude_coal_badhole),
                        current_rv_shale=float(ts_req.rv_shale),
                    )
                    picked = _auto_pick_ts_endpoints(
                        isolated.data,
                        exclude_tight_badhole=bool(ts_req.exclude_coal_badhole),
                        current_rv_shale=float(ts_req.rv_shale),
                        fallback=well_fb,
                    )
                    ts_updates: Dict[str, Any] = {}
                    if picked["dry_sand_poro"] is not None:
                        ts_updates["dry_sand_poro"] = picked["dry_sand_poro"]
                    if picked["dry_shale_poro"] is not None:
                        ts_updates["dry_shale_poro"] = picked["dry_shale_poro"]
                    if picked["rh_shale"] is not None:
                        ts_updates["rh_shale"] = picked["rh_shale"]
                    if picked["rv_shale"] is not None:
                        ts_updates["rv_shale"] = picked["rv_shale"]
                    if picked["theta"] is not None:
                        ts_updates["theta"] = picked["theta"]
                    if ts_updates:
                        ts_req = ts_req.model_copy(update=ts_updates)
                        ts_auto_picked = {**picked, **ts_updates}
                workspace_thomas_stieber(project_id, well_name, ts_req)
        if stages.saturation:
            stage = "saturation"
            saturation_result = workspace_saturation(
                project_id,
                well_name,
                scoped(effective_req.saturation).model_copy(
                    update={
                        "depths": None,
                        "phit": None,
                        "phie": None,
                        "vclay": None,
                        "phit_sand": None,
                        "vsh_lam": None,
                        "vsh_dis": None,
                        "rsand_ts": None,
                    }
                ),
            )
            saturation_data = saturation_result["data"]
            saturation_columns = (
                "TEMP_GRAD",
                "RW",
                "B",
                "QVN",
                "M_STAR",
                "M_CALC",
                "N_CALC",
                "A_CALC",
                "SWT",
                "SWE",
                "GAS_FLAG",
                "OIL_FLAG",
                "FLUID_TYPE",
                "SWT_ARCHIE",
                "SWT_WAXMAN",
                "SWT_SIMANDOUX",
                "SWT_INDONESIAN",
                "SWT_DUAL_WATER",
                "SWE_ARCHIE",
                "SWE_WAXMAN",
                "SWE_SIMANDOUX",
                "SWE_INDONESIAN",
                "SWE_DUAL_WATER",
                "VCL_OVER_PHI",
                "CWA",
            )
            _update_in_memory_well_cache(
                project_id,
                well_name,
                pd.DataFrame(
                    {
                        "DEPTH": saturation_data["DEPTH"],
                        **{
                            col: saturation_data[col]
                            for col in saturation_columns
                            if col in saturation_data
                        },
                    }
                ),
            )
        if stages.permeability:
            stage = "permeability"
            workspace_permeability(
                project_id,
                well_name,
                scoped(effective_req.permeability).model_copy(
                    update={
                        "depths": None,
                        "phit": None,
                        "phie": None,
                        "vclay": None,
                        "vshale": None,
                        "vsilt": None,
                        "phit_sand": None,
                        "vsh_lam": None,
                        "vsh_dis": None,
                        "vsh_str": None,
                        "swirr_values": None,
                    }
                ),
            )
    except HTTPException as exc:
        raise ValueError(f"{stage}: {exc.detail}") from exc
    finally:
        _isolated_evaluation.reset(token)

    computed = pd.DataFrame(isolated.updates)
    computed.index.name = "DEPTH"
    computed = computed.reset_index()
    if computed.empty:
        raise ValueError("No computed rows were produced")

    active_curves: List[str] = []
    if stages.litho_poro:
        active_curves.extend(["VCLAY", "PHIT"])
    if stages.permeability:
        active_curves.append("PERM")
    if stages.saturation:
        active_curves.append("SWT")

    metrics: Dict[str, Any] = {}
    base = baseline.set_index("DEPTH")
    for curve in active_curves:
        if curve not in computed:
            raise ValueError(f"{stage}: missing computed {curve}")
        values = pd.to_numeric(
            computed.set_index("DEPTH")[curve], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)
        previous = (
            pd.to_numeric(base[curve], errors="coerce").reindex(values.index)
            if curve in base
            else pd.Series(np.nan, index=values.index)
        ).replace([np.inf, -np.inf], np.nan)
        paired = values.notna() & previous.notna()
        ratios = (
            (values[paired & (previous > 0)] / previous[paired & (previous > 0)])
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        metrics[curve] = {
            "valid": int(values.notna().sum()),
            "paired": int(paired.sum()),
            "before": float(previous[paired].median()) if paired.any() else None,
            "after": float(values[paired].median()) if paired.any() else None,
            "after_all": float(values.median()) if values.notna().any() else None,
            "delta": float((values[paired] - previous[paired]).median())
            if paired.any()
            else None,
            "ratio": float(ratios.median()) if not ratios.empty else None,
        }
        if not values.notna().any():
            raise ValueError(f"No valid {curve} values produced")
    # Compute Before vs After Core Parity when core plugs (CPORE / CPERM) overlap this zone
    core_parity: Optional[Dict[str, Any]] = None
    core_parity_warning: Optional[str] = None
    try:
        from quick_pp.core_parity import (
            compute_perm_parity_stats,
            compute_porosity_parity_stats,
            normalize_porosity_fraction,
        )

        comp_idx = computed.set_index("DEPTH")
        excl_s = pd.Series(False, index=comp_idx.index, dtype=bool)
        for fcol in ("BADHOLE", "BADHOLE_BASE", "BAD_HOLE", "COAL_FLAG", "COAL"):
            if fcol in base.columns:
                fs = (
                    pd.to_numeric(base[fcol], errors="coerce")
                    .reindex(comp_idx.index)
                    .fillna(0.0)
                )
                excl_s = excl_s | (fs >= 0.5)
        excl_arr = excl_s.to_numpy(dtype=bool)

        cp_summary: Dict[str, Any] = {}
        if "CPORE" in base.columns:
            cp_s = (
                pd.to_numeric(base["CPORE"], errors="coerce")
                .reindex(comp_idx.index)
                .replace([np.inf, -np.inf], np.nan)
            )
            cp_arr = normalize_porosity_fraction(cp_s.to_numpy(dtype=float))
            if np.isfinite(cp_arr).any():
                for pcurve in ("PHIT", "PHIE"):
                    after_s = (
                        pd.to_numeric(comp_idx[pcurve], errors="coerce").to_numpy(
                            dtype=float
                        )
                        if pcurve in comp_idx.columns
                        else np.full(len(comp_idx), np.nan)
                    )
                    before_s = (
                        pd.to_numeric(base[pcurve], errors="coerce")
                        .reindex(comp_idx.index)
                        .to_numpy(dtype=float)
                        if pcurve in base.columns
                        else np.full(len(comp_idx), np.nan)
                    )
                    st_after = compute_porosity_parity_stats(
                        cp_arr, after_s, excluded_mask=excl_arr, curve=pcurve
                    )
                    st_before = compute_porosity_parity_stats(
                        cp_arr, before_s, excluded_mask=excl_arr, curve=pcurve
                    )
                    if st_after["count"] > 0 or st_before["count"] > 0:
                        rmse_delta = (
                            round(float(st_after["rmse"]) - float(st_before["rmse"]), 4)
                            if (
                                st_after["rmse"] is not None
                                and st_before["rmse"] is not None
                            )
                            else None
                        )
                        bias_delta = (
                            round(float(st_after["bias"]) - float(st_before["bias"]), 4)
                            if (
                                st_after["bias"] is not None
                                and st_before["bias"] is not None
                            )
                            else None
                        )
                        cp_summary[pcurve.lower()] = {
                            "count": st_after["count"] or st_before["count"],
                            "before": st_before,
                            "after": st_after,
                            "rmse_delta": rmse_delta,
                            "bias_delta": bias_delta,
                        }

        if "CPERM" in base.columns:
            ck_arr = (
                pd.to_numeric(base["CPERM"], errors="coerce")
                .reindex(comp_idx.index)
                .replace([np.inf, -np.inf], np.nan)
                .to_numpy(dtype=float)
            )
            if np.isfinite(ck_arr).any():
                after_k = (
                    pd.to_numeric(comp_idx["PERM"], errors="coerce").to_numpy(
                        dtype=float
                    )
                    if "PERM" in comp_idx.columns
                    else np.full(len(comp_idx), np.nan)
                )
                before_k = (
                    pd.to_numeric(base["PERM"], errors="coerce")
                    .reindex(comp_idx.index)
                    .to_numpy(dtype=float)
                    if "PERM" in base.columns
                    else np.full(len(comp_idx), np.nan)
                )
                sk_after = compute_perm_parity_stats(
                    ck_arr, after_k, excluded_mask=excl_arr, curve="PERM"
                )
                sk_before = compute_perm_parity_stats(
                    ck_arr, before_k, excluded_mask=excl_arr, curve="PERM"
                )
                if sk_after["count"] > 0 or sk_before["count"] > 0:
                    cp_summary["perm"] = {
                        "count": sk_after["count"] or sk_before["count"],
                        "before": sk_before,
                        "after": sk_after,
                    }
        if cp_summary:
            core_parity = cp_summary
    except Exception as exc:
        logger.warning(
            "Core parity calculation failed for well %s zone %s: %s",
            well_name,
            zone,
            exc,
        )
        core_parity = None
        core_parity_warning = f"Core parity unavailable: {exc}"

    qc_summary = _compute_batch_physics_qc(
        computed,
        baseline,
        active_curves,
        perm_min=effective_req.permeability.perm_min,
        perm_max=effective_req.permeability.perm_max,
    )

    fingerprint = _batch_fingerprint(
        project_id, well_name, zone, effective_req, baseline
    )
    result_payload: Dict[str, Any] = {
        "well_name": well_name,
        "zone": zone,
        "status": "ready",
        "rows": len(baseline),
        "metrics": metrics,
        "qc": qc_summary,
        "core_parity": core_parity,
        "fingerprint": fingerprint,
        "stages": stages.model_dump(),
        "has_zone_override": zone in req.zone_overrides,
    }
    if core_parity_warning:
        result_payload["warning"] = core_parity_warning
    if ts_auto_picked is not None:
        result_payload["ts_auto_picked"] = ts_auto_picked
    return (
        result_payload,
        computed,
        baseline,
    )


@router.post(
    "/batch_evaluation/preview",
    summary="Preview isolated single-well evaluations by zone",
)
def workspace_batch_evaluation_preview(
    project_id: int, req: BatchEvaluationRequest
) -> Dict[str, Any]:
    """Evaluate every unique requested well/zone pair and retain successful previews.

    Individual evaluation failures are returned with their well/zone result. Successful
    previews are process-local, size-limited, and expire after the configured TTL.
    """
    if req.lithology.model.lower() == "vsh_bulk":
        raise HTTPException(
            status_code=400,
            detail="Bulk-shale evaluation is currently single-well only",
        )
    results = []
    items: Dict[Tuple[str, str], _BatchPreviewItem] = {}
    size = 0
    for well_name in dict.fromkeys(req.well_names):
        for zone in dict.fromkeys(req.zones):
            try:
                result, computed, baseline = _batch_evaluate_zone(
                    project_id, well_name, zone, req
                )
                profile_baseline = baseline.reindex(
                    columns=[
                        c
                        for c in (
                            "DEPTH",
                            "VCLAY",
                            "PHIT",
                            "PHIE",
                            "PERM",
                            "SWT",
                            "SWE",
                            "CPORE",
                            "CPERM",
                        )
                        if c in baseline.columns
                        or c in ("DEPTH", "VCLAY", "PHIT", "PERM", "SWT")
                    ]
                ).copy()
                size += int(computed.memory_usage(index=True, deep=True).sum())
                size += int(profile_baseline.memory_usage(index=True, deep=True).sum())
                if size > _BATCH_PREVIEW_MAX_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Preview is too large to retain; select fewer wells or zones",
                    )
                items[(well_name, zone)] = _BatchPreviewItem(
                    fingerprint=result["fingerprint"],
                    computed=computed,
                    baseline=profile_baseline,
                )
                results.append(result)
            except HTTPException as exc:
                if exc.status_code == 413:
                    raise
                results.append(
                    {
                        "well_name": well_name,
                        "zone": zone,
                        "status": "error",
                        "error": str(exc.detail),
                    }
                )
            except ValueError as exc:
                results.append(
                    {
                        "well_name": well_name,
                        "zone": zone,
                        "status": "error",
                        "error": str(exc),
                    }
                )
            except Exception:
                logger.exception(
                    "Batch evaluation failed for well %s zone %s", well_name, zone
                )
                results.append(
                    {
                        "well_name": well_name,
                        "zone": zone,
                        "status": "error",
                        "error": "Unexpected evaluation error; see server logs",
                    }
                )
    preview_id = secrets.token_urlsafe(32)
    with _batch_preview_lock:
        now = time.monotonic()
        for key in list(_batch_previews):
            if _batch_previews[key].expires_at <= now:
                del _batch_previews[key]
        if len(_batch_previews) >= _BATCH_PREVIEW_MAX_COUNT or (
            sum(p.size for p in _batch_previews.values()) + size
            > _BATCH_PREVIEW_MAX_BYTES
        ):
            raise HTTPException(
                status_code=503,
                detail="Preview storage is full; try again after existing previews expire",
            )
        _batch_previews[preview_id] = _BatchPreview(
            project_id,
            req.model_copy(deep=True),
            items,
            now + _BATCH_PREVIEW_TTL_SECONDS,
            size,
        )
    return {"preview_id": preview_id, "results": results}


@router.get("/batch_evaluation/{preview_id}/profile")
def workspace_batch_evaluation_profile(
    project_id: int,
    preview_id: str,
    well_name: str,
    zone: str,
) -> Dict[str, Any]:
    """Return on-demand full-resolution before/after profiles for one previewed zone."""
    with _batch_preview_lock:
        preview = _batch_preview_get(project_id, preview_id)
        item = preview.items.get((well_name, zone))
        if item is None:
            raise HTTPException(status_code=404, detail="Well/zone not in this preview")
        base = item.baseline.set_index("DEPTH")
        computed = item.computed.set_index("DEPTH")
        profiles = {}
        for curve in ("VCLAY", "PHIT", "PHIE", "PERM", "SWT", "SWE"):
            if curve not in computed.columns:
                continue
            values = pd.to_numeric(computed[curve], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            previous = (
                pd.to_numeric(base[curve], errors="coerce")
                .reindex(values.index)
                .replace([np.inf, -np.inf], np.nan)
                if curve in base.columns
                else pd.Series(np.nan, index=values.index)
            )
            profiles[curve] = dataframe_to_records(
                pd.DataFrame(
                    {
                        "DEPTH": values.index,
                        "before": previous.to_numpy(),
                        "after": values.to_numpy(),
                    }
                )
            )
        if "CPORE" in base.columns:
            cp_s = (
                pd.to_numeric(base["CPORE"], errors="coerce")
                .reindex(computed.index)
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            if not cp_s.empty:
                cp_vals = cp_s.to_numpy(dtype=float)
                cp_vals = np.where(cp_vals > 1.0, cp_vals / 100.0, cp_vals)
                profiles["CPORE"] = dataframe_to_records(
                    pd.DataFrame({"DEPTH": cp_s.index, "value": cp_vals})
                )
        return {"profiles": profiles}


def _save_batch_evaluation(
    project_id: int,
    well_name: str,
    computed: pd.DataFrame,
    entries: List["WorkspaceModuleParamsEntry"],
) -> None:
    """Persist computed curves and associated zone-scoped model parameter snapshots."""
    if is_demo_mode():
        _save_curves_to_well(project_id, well_name, computed)
        if entries:
            try:
                workspace_save_module_params(
                    project_id, well_name, WorkspaceModuleParamsRequest(entries=entries)
                )
            except HTTPException as exc:
                raise ValueError(
                    f"Curves were saved, but parameter snapshots failed: {exc.detail}"
                ) from exc
        return

    db_name = resolve_db_well_name(project_id, well_name)
    cached_before = _get_merged_dataframe_sync(project_id, well_name)
    with get_db() as session:
        well = session.scalar(
            select(db_models.Well).filter_by(project_id=project_id, name=db_name)
        )
        if well is None:
            raise ValueError(f"Well '{well_name}' could not be found for saving")
        proj = db_objects.Project.load(session, project_id=project_id)
        curves = computed.copy()
        curves["WELL_NAME"] = db_name
        proj.update_data(curves, group_by="WELL_NAME")
        if entries:
            config = (
                dict(well.config_data) if isinstance(well.config_data, dict) else {}
            )
            config[MODULE_PARAMS_CONFIG_KEY] = _merge_module_params(
                config.get(MODULE_PARAMS_CONFIG_KEY), entries
            )
            well.config_data = _sanitize_for_json(config)
            flag_modified(well, "config_data")
        proj.save()

    for key in {well_name, db_name}:
        ephemeral = _ephemeral_well_configs.get((project_id, key))
        if ephemeral and MODULE_PARAMS_CONFIG_KEY in ephemeral:
            ephemeral = dict(ephemeral)
            ephemeral.pop(MODULE_PARAMS_CONFIG_KEY)
            _ephemeral_well_configs[(project_id, key)] = ephemeral
    invalidate_well_cache(project_id=project_id, well_name=well_name)
    _update_in_memory_well_cache(project_id, well_name, cached_before)
    _update_in_memory_well_cache(project_id, well_name, computed)


@router.post(
    "/batch_evaluation/apply", summary="Apply reviewed batch evaluation results"
)
def workspace_batch_evaluation_apply(
    project_id: int, req: BatchEvaluationApplyRequest
) -> Dict[str, Any]:
    """Save selected preview results only after verifying their inputs remain current.

    Results are applied independently per well/zone; already-saved or stale results
    return an error entry and must be previewed again.
    """
    results = []
    with _batch_preview_lock:
        preview = _batch_preview_get(project_id, req.preview_id)
        for well_name, zones in req.fingerprints.items():
            for zone, fingerprint in zones.items():
                try:
                    item = preview.items.get((well_name, zone))
                    if item is None:
                        raise ValueError("Well/zone was not in this preview")
                    if item.saved:
                        raise ValueError("This result was already saved; preview again")
                    baseline = _get_filtered_well_df(
                        project_id, well_name, zones=[zone]
                    )
                    if (
                        fingerprint != item.fingerprint
                        or _batch_fingerprint(
                            project_id, well_name, zone, preview.request, baseline
                        )
                        != item.fingerprint
                    ):
                        raise ValueError("Input data changed; preview again")
                    selection = {"zones": [zone], "min_depth": None, "max_depth": None}
                    entries = []
                    for module, params in preview.request.parameter_snapshots.items():
                        if module not in ("litho-poro", "perm", "saturation"):
                            continue
                        clean_params = dict(params)
                        if module in ("saturation", "litho-poro"):
                            clean_params.pop("manualOverrides", None)
                            clean_params.pop("manual_overrides", None)
                            if "litho" in clean_params and isinstance(
                                clean_params["litho"], dict
                            ):
                                clean_params["litho"] = dict(clean_params["litho"])
                                clean_params["litho"].pop("manualOverrides", None)
                                clean_params["litho"].pop("manual_overrides", None)
                        entries.append(
                            WorkspaceModuleParamsEntry(
                                module=module,
                                key=f"zone:{zone}",
                                selection=selection,
                                label=f"Zone {zone}",
                                params=clean_params,
                            )
                        )
                    _save_batch_evaluation(
                        project_id, well_name, item.computed, entries
                    )
                    item.saved = True
                    results.append(
                        {"well_name": well_name, "zone": zone, "status": "saved"}
                    )
                except (ValueError, HTTPException) as exc:
                    results.append(
                        {
                            "well_name": well_name,
                            "zone": zone,
                            "status": "error",
                            "error": str(
                                exc.detail if isinstance(exc, HTTPException) else exc
                            ),
                        }
                    )
                except Exception:
                    logger.exception(
                        "Batch apply failed for well %s zone %s", well_name, zone
                    )
                    results.append(
                        {
                            "well_name": well_name,
                            "zone": zone,
                            "status": "error",
                            "error": "Unexpected apply error; check saved data and server logs",
                        }
                    )
    return {"results": results}


@router.delete("/batch_evaluation/{preview_id}", summary="Release batch preview")
def workspace_batch_evaluation_delete(
    project_id: int, preview_id: str
) -> Dict[str, str]:
    """Release a live batch preview and its retained computed curves."""
    with _batch_preview_lock:
        _batch_preview_get(project_id, preview_id)
        del _batch_previews[preview_id]
    return {"status": "released"}
