"""Provenance, Calculation Envelope, Append-Only ParameterSet, Manual Override Audit,
and Curve Dependency DAG Stale-Detection Service.

Implements:
- Standardized self-describing calculation response envelope (`build_calculation_envelope`)
- Immutable `CalcRun` + append-only `ParameterSet` persistence (`record_calc_run`)
- Automatic downstream DAG staleness flagging (`get_well_staleness_report`)
- Audited manual depth-interval curve overrides (`record_manual_override`)
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Literal, Optional

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from quick_pp import __version__, logger
from quick_pp.app.backend.utils.db import get_db
from quick_pp.app.backend.utils.json_sanitize import sanitize_json_value
from quick_pp.core.lineage_dag import (
    compute_staleness_from_runs,
    get_downstream_curves,
    get_stage_for_curve,
    resolve_run_stages_and_curves,
)
from quick_pp.database import objects as db_objects
from quick_pp.database.models import CalcRun, Curve, ParameterSet

TriggeredBy = Literal["ui", "api", "cli", "mcp_agent"]
ParamOrigin = Literal["user", "zone", "calibrated", "project", "default", "mcp_agent"]

_CACHED_GIT_SHA: Optional[str] = None


def get_git_sha() -> Optional[str]:
    """Resolve current repository commit SHA once (cached per process)."""
    global _CACHED_GIT_SHA
    if _CACHED_GIT_SHA is not None:
        return _CACHED_GIT_SHA or None
    env_sha = os.environ.get("QPP_GIT_SHA") or os.environ.get("GITHUB_SHA")
    if env_sha:
        _CACHED_GIT_SHA = env_sha.strip()[:40]
        return _CACHED_GIT_SHA
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=1.0,
        )
        _CACHED_GIT_SHA = out.decode("utf-8").strip()
        return _CACHED_GIT_SHA or None
    except Exception:
        _CACHED_GIT_SHA = ""
        return None


def hash_curve_array(values: Iterable[Any]) -> str:
    """Compute a deterministic SHA-256 hex digest over a numeric/nullable curve array.

    Non-finite floats (NaN / ±Inf) and None are encoded canonically as ``"null"``
    and finite floats as 8-decimal formatted strings so Python and TypeScript
    produce identical digests on identical curves.
    """
    h = hashlib.sha256()
    for v in values:
        if v is None or isinstance(v, bool):
            token = "null"
        else:
            try:
                f = float(v)
                token = f"{f:.8f}" if np.isfinite(f) else "null"
            except (TypeError, ValueError):
                token = str(v)
        h.update(token.encode("utf-8"))
        h.update(b",")
    return h.hexdigest()


def classify_curve_conditioning_tier(curve_name: str) -> str:
    """Classify a curve mnemonic into its petrophysical conditioning tier."""
    up = str(curve_name or "").strip().upper()
    if not up:
        return "unknown"
    if up.endswith("_ENH"):
        return "enhanced"
    if up.endswith("_HC"):
        return "hc_corrected"
    if up.endswith(("_RECON", "_DEN_CORR")):
        return "reconstructed"
    if up.endswith("_ENV_CORR"):
        return "env_corrected"
    if up.endswith("_NORM"):
        return "normalized"
    if up.endswith(("_IMP", "_SPLICE")):
        return "imputed"
    if up.endswith("_ORI"):
        return "original_unshifted"
    if up in ("CPORE", "CPERM", "CGD", "CORE_TOC", "TOC_CORE"):
        return "core"
    if up in (
        "PHIT",
        "PHIE",
        "PHID",
        "PHIN",
        "PHIS",
        "PHIT_SAND",
        "PHI_VUG",
        "PHI_MATRIX",
        "VSHALE",
        "VSH_GR",
        "VSH_ND",
        "VCLAY",
        "VSAND",
        "VSILT",
        "VCALC",
        "VDOLO",
        "VSH_LAM",
        "VSH_DIS",
        "SWT",
        "SWE",
        "SWIRR",
        "SXOT",
        "SXOE",
        "PERM",
        "PERM_TRANS",
        "RSAND_TS",
        "RHO_FL",
        "TOC",
        "VKERO",
        "M_CALC",
        "RW",
        "RWB",
    ):
        return "computed"
    return "raw"


def build_inputs_used(
    input_series: Optional[Dict[str, tuple[str, Any]]] = None,
) -> tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Build standardized ``inputs_used`` rows and ``input_curve_hashes`` from role -> (mnemonic, array)."""
    rows: List[Dict[str, Any]] = []
    hashes: Dict[str, str] = {}
    for role, pair in (input_series or {}).items():
        if not pair or not pair[0]:
            continue
        mnem = str(pair[0]).strip().upper()
        vals = pair[1]
        digest: Optional[str] = None
        if vals is not None:
            try:
                digest = hash_curve_array(vals)
                hashes[mnem] = digest
            except Exception:
                digest = None
        rows.append(
            {
                "role": str(role),
                "curve": mnem,
                "tier": classify_curve_conditioning_tier(mnem),
                "sha256": digest[:12] if digest else None,
            }
        )
    return rows, hashes


def build_scope_metadata(
    *,
    min_depth: Optional[float] = None,
    max_depth: Optional[float] = None,
    zones: Optional[List[str]] = None,
    n_rows: Optional[int] = None,
) -> Dict[str, Any]:
    """Build normalized depth/zone scope provenance metadata."""
    clean_zones = [str(z).strip() for z in (zones or []) if str(z).strip()]
    has_depth = min_depth is not None or max_depth is not None
    if clean_zones and has_depth:
        mode = "zones_and_depth"
    elif clean_zones:
        mode = "zones"
    elif has_depth:
        mode = "depth_range"
    else:
        mode = "full_well"
    return {
        "mode": mode,
        "zones": clean_zones,
        "min_depth": float(min_depth) if min_depth is not None else None,
        "max_depth": float(max_depth) if max_depth is not None else None,
        "n_rows": int(n_rows) if n_rows is not None else None,
    }


_DEFAULT_EXCLUDED_REQ_KEYS = frozenset(
    {
        "save",
        "persist",
        "min_depth",
        "max_depth",
        "zones",
        "project_id",
        "well_name",
        "depths",
        "curves",
        "curve_mapping",
        "row_indices",
        "selected_indices",
    }
)


def extract_provenance_params_from_request(
    req: Any,
    *,
    origin: str = "user",
    exclude: Optional[Iterable[str]] = None,
    skip_none: bool = True,
    max_list_len: int = 8,
) -> Dict[str, Dict[str, Any]]:
    """Serialize scalar and small-struct request fields into provenance ``params_used``.

    Skips control keys (e.g. ``save``, ``persist``, depth filters), large arrays/curve
    payloads, and nested blobs so every physical endpoint, threshold, and calibration
    input on a Pydantic request model is captured automatically for reproducibility.
    """
    if req is None:
        return {}
    if hasattr(req, "model_dump"):
        raw = req.model_dump()
    elif hasattr(req, "dict"):
        raw = req.dict()
    elif isinstance(req, dict):
        raw = req
    else:
        return {}

    excluded = set(_DEFAULT_EXCLUDED_REQ_KEYS)
    if exclude:
        excluded.update(str(k) for k in exclude)

    out: Dict[str, Dict[str, Any]] = {}
    for key, val in raw.items():
        if key in excluded:
            continue
        if val is None and skip_none:
            continue
        if isinstance(val, (bool, int, str)):
            out[key] = {"value": val, "origin": origin}
        elif isinstance(val, float):
            if np.isfinite(val):
                out[key] = {"value": round(val, 6), "origin": origin}
        elif isinstance(val, (list, tuple)):
            if 0 < len(val) <= max_list_len and all(
                isinstance(x, (bool, int, float, str)) or x is None for x in val
            ):
                compact = [
                    round(x, 6) if isinstance(x, float) and np.isfinite(x) else x
                    for x in val
                ]
                out[key] = {
                    "value": ", ".join(str(x) for x in compact),
                    "origin": origin,
                }
    return out


def compute_qc_counts(
    values: Any,
    *,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute standardized QC counts (``n_valid``, ``n_nan``, ``n_clipped``).

    When ``clip_min`` or ``clip_max`` is provided, also reports ``n_clipped_low``,
    ``n_clipped_high``, and ``clipped_pct`` for domain clipping diagnostics.
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    finite_mask = np.isfinite(arr)
    n_valid = int(finite_mask.sum())
    n_nan = int(arr.size - n_valid)
    has_bounds = clip_min is not None or clip_max is not None
    n_clipped = 0
    n_clipped_low = 0
    n_clipped_high = 0
    if n_valid > 0 and has_bounds:
        fin = arr[finite_mask]
        low_mask = (
            fin <= float(clip_min) + 1e-12
            if clip_min is not None
            else np.zeros(fin.size, dtype=bool)
        )
        high_mask = (
            fin >= float(clip_max) - 1e-12
            if clip_max is not None
            else np.zeros(fin.size, dtype=bool)
        )
        n_clipped_low = int(low_mask.sum())
        n_clipped_high = int(high_mask.sum())
        n_clipped = int((low_mask | high_mask).sum())
    out: Dict[str, Any] = {
        "n_total": int(arr.size),
        "n_valid": n_valid,
        "n_nan": n_nan,
        "n_clipped": n_clipped,
    }
    if has_bounds:
        out["n_clipped_low"] = n_clipped_low
        out["n_clipped_high"] = n_clipped_high
        out["clipped_pct"] = (
            round(100.0 * n_clipped / n_valid, 1) if n_valid > 0 else 0.0
        )
    return out


def build_calculation_envelope(
    *,
    values: Dict[str, Any],
    method: str,
    ssot_anchor: Optional[str] = None,
    ssot_anchors: Optional[List[str]] = None,
    module: Optional[str] = None,
    params_used: Optional[Dict[str, Dict[str, Any]]] = None,
    inputs: Optional[Dict[str, Any]] = None,
    inputs_used: Optional[List[Dict[str, Any]]] = None,
    units: Optional[Dict[str, str]] = None,
    diagnostic_curves: Optional[Dict[str, Any]] = None,
    qc: Optional[Dict[str, Any]] = None,
    warnings: Optional[List[str]] = None,
    run_id: Optional[str] = None,
    triggered_by: TriggeredBy = "api",
    stale_downstream: Optional[List[str]] = None,
    saved: Optional[bool] = None,
    basis: Optional[str] = None,
    scope: Optional[Dict[str, Any]] = None,
    closure_checks: Optional[List[Dict[str, Any]]] = None,
    core_parity: Optional[Dict[str, Any]] = None,
    datum: Optional[Dict[str, Any]] = None,
    output_curves: Optional[List[str]] = None,
    parameter_set_version: Optional[int] = None,
    ts_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct the standardized self-describing calculation JSON envelope."""
    rid = (
        run_id
        if run_id is not None
        else (str(uuid.uuid4()) if saved is not False else None)
    )
    computed_qc = dict(qc or {})
    if not computed_qc and values:
        first_curve = next(iter(values.values()))
        if isinstance(first_curve, (list, tuple, np.ndarray)):
            computed_qc = compute_qc_counts(first_curve)
    anchors_clean = [str(a).strip() for a in (ssot_anchors or []) if str(a).strip()]
    primary_anchor = ssot_anchor or (anchors_clean[0] if anchors_clean else None)
    if primary_anchor and primary_anchor not in anchors_clean:
        anchors_clean.insert(0, primary_anchor)
    payload: Dict[str, Any] = {
        "run_id": rid,
        "module": module,
        "method": method,
        "ssot_anchor": primary_anchor,
        "ssot_anchors": anchors_clean,
        "code_version": __version__,
        "git_sha": get_git_sha(),
        "triggered_by": triggered_by,
        "ts_utc": ts_utc or datetime.now(timezone.utc).isoformat(),
        "saved": saved,
        "parameter_set_version": parameter_set_version,
        "basis": basis,
        "scope": scope,
        "values": values,
        "diagnostic_curves": diagnostic_curves or {},
        "params_used": params_used or {},
        "inputs": inputs or {},
        "inputs_used": list(inputs_used or []),
        "output_curves": list(output_curves or []),
        "units": units or {},
        "qc": computed_qc,
        "closure_checks": list(closure_checks or []),
        "core_parity": core_parity,
        "datum": datum,
        "warnings": list(warnings or []),
        "stale_downstream": list(stale_downstream or []),
    }
    return sanitize_json_value(payload)


def record_workspace_calc_provenance(
    *,
    project_id: int,
    well_name: str,
    module: str,
    method: str,
    persist: bool,
    ssot_anchor: Optional[str] = None,
    ssot_anchors: Optional[List[str]] = None,
    params_used: Optional[Dict[str, Any]] = None,
    input_series: Optional[Dict[str, tuple[str, Any]]] = None,
    output_series: Optional[Dict[str, Any]] = None,
    output_curve_names: Optional[List[str]] = None,
    units: Optional[Dict[str, str]] = None,
    qc: Optional[Dict[str, Any]] = None,
    warnings: Optional[List[str]] = None,
    basis: Optional[str] = None,
    scope: Optional[Dict[str, Any]] = None,
    closure_checks: Optional[List[Dict[str, Any]]] = None,
    core_parity: Optional[Dict[str, Any]] = None,
    datum: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
    triggered_by: TriggeredBy = "ui",
    param_origin: ParamOrigin = "user",
) -> Dict[str, Any]:
    """Build a calculation provenance envelope and persist a ``CalcRun`` when ``persist=True``.

    Preview calls (``persist=False``) NEVER mutate the database, preserving the
    preview-first guarantee while still giving the UI a complete self-describing envelope.
    """
    inputs_used, input_hashes = build_inputs_used(input_series)
    out_hashes: Dict[str, str] = {}
    out_names: List[str] = [
        str(c).strip().upper() for c in (output_curve_names or []) if str(c).strip()
    ]
    for cname, series in (output_series or {}).items():
        up = str(cname).strip().upper()
        if not up:
            continue
        if up not in out_names:
            out_names.append(up)
        if series is not None:
            try:
                out_hashes[up] = hash_curve_array(series)
            except Exception:
                pass

    anchors_clean = [str(a).strip() for a in (ssot_anchors or []) if str(a).strip()]
    primary_anchor = ssot_anchor or (anchors_clean[0] if anchors_clean else None)
    if primary_anchor and primary_anchor not in anchors_clean:
        anchors_clean.insert(0, primary_anchor)

    run_id: Optional[str] = None
    ts_utc: Optional[str] = None
    stale_downstream: List[str] = []
    param_set_version: Optional[int] = None
    saved_flag = False

    if persist:
        qc_with_meta: Dict[str, Any] = dict(qc or {})
        qc_with_meta["_meta"] = sanitize_json_value(
            {
                "ssot_anchors": anchors_clean,
                "basis": basis,
                "scope": scope,
                "inputs_used": inputs_used,
                "units": units or {},
                "closure_checks": list(closure_checks or []),
                "core_parity": core_parity,
                "datum": datum,
            }
        )
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                well = proj.get_well(well_name)
                wid = int(well.well_id)
                rec = record_calc_run(
                    session,
                    project_id=int(project_id),
                    well_id=wid,
                    module=module,
                    method=method,
                    params_resolved=params_used or {},
                    output_curve_names=out_names,
                    input_curve_hashes=input_hashes,
                    output_curve_hashes=out_hashes,
                    ssot_anchor=primary_anchor,
                    triggered_by=triggered_by,
                    seed=seed,
                    qc_summary=qc_with_meta,
                    warnings=warnings or [],
                    param_origin=param_origin,
                )
                run_id = rec.get("run_id")
                ts_utc = rec.get("ts_utc")
                stale_downstream = list(rec.get("stale_downstream") or [])
                param_set_version = rec.get("parameter_set_version")
                saved_flag = True
        except Exception as exc:
            logger.debug(
                "Non-fatal CalcRun provenance persistence skipped for %s/%s (%s): %s",
                project_id,
                well_name,
                module,
                exc,
            )

    return build_calculation_envelope(
        values={},
        module=module,
        method=method,
        ssot_anchor=primary_anchor,
        ssot_anchors=anchors_clean,
        params_used=params_used or {},
        inputs=input_hashes,
        inputs_used=inputs_used,
        output_curves=out_names,
        units=units or {},
        qc=qc or {},
        warnings=warnings or [],
        run_id=run_id,
        triggered_by=triggered_by,
        stale_downstream=stale_downstream,
        saved=saved_flag,
        basis=basis,
        scope=scope,
        closure_checks=closure_checks or [],
        core_parity=core_parity,
        datum=datum,
        parameter_set_version=param_set_version,
        ts_utc=ts_utc,
    )


def record_project_calc_provenance(
    *,
    project_id: int,
    module: str,
    method: str,
    persist: bool,
    ssot_anchor: Optional[str] = None,
    ssot_anchors: Optional[List[str]] = None,
    params_used: Optional[Dict[str, Any]] = None,
    inputs_used: Optional[List[Dict[str, Any]]] = None,
    output_curve_names: Optional[List[str]] = None,
    units: Optional[Dict[str, str]] = None,
    qc: Optional[Dict[str, Any]] = None,
    warnings: Optional[List[str]] = None,
    basis: Optional[str] = None,
    scope: Optional[Dict[str, Any]] = None,
    closure_checks: Optional[List[Dict[str, Any]]] = None,
    core_parity: Optional[Dict[str, Any]] = None,
    datum: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
    triggered_by: TriggeredBy = "ui",
    param_origin: ParamOrigin = "project",
) -> Dict[str, Any]:
    """Build a project-scoped multi-well provenance envelope and persist a ``CalcRun`` when ``persist=True``."""
    anchors_clean = [str(a).strip() for a in (ssot_anchors or []) if str(a).strip()]
    primary_anchor = ssot_anchor or (anchors_clean[0] if anchors_clean else None)
    if primary_anchor and primary_anchor not in anchors_clean:
        anchors_clean.insert(0, primary_anchor)

    out_names = [
        str(c).strip().upper() for c in (output_curve_names or []) if str(c).strip()
    ]
    run_id: Optional[str] = None
    ts_utc: Optional[str] = None
    param_set_version: Optional[int] = None
    saved_flag = False

    if persist:
        qc_with_meta: Dict[str, Any] = dict(qc or {})
        qc_with_meta["_meta"] = sanitize_json_value(
            {
                "ssot_anchors": anchors_clean,
                "basis": basis,
                "scope": scope,
                "inputs_used": list(inputs_used or []),
                "units": units or {},
                "closure_checks": list(closure_checks or []),
                "core_parity": core_parity,
                "datum": datum,
            }
        )
        try:
            with get_db() as session:
                rec = record_calc_run(
                    session,
                    project_id=int(project_id),
                    well_id=None,
                    module=module,
                    method=method,
                    params_resolved=params_used or {},
                    output_curve_names=out_names,
                    ssot_anchor=primary_anchor,
                    triggered_by=triggered_by,
                    seed=seed,
                    qc_summary=qc_with_meta,
                    warnings=warnings or [],
                    param_origin=param_origin,
                )
                run_id = rec.get("run_id")
                ts_utc = rec.get("ts_utc")
                param_set_version = rec.get("parameter_set_version")
                saved_flag = True
        except Exception as exc:
            logger.debug(
                "Non-fatal project CalcRun provenance persistence skipped for project %s (%s): %s",
                project_id,
                module,
                exc,
            )

    return build_calculation_envelope(
        values={},
        module=module,
        method=method,
        ssot_anchor=primary_anchor,
        ssot_anchors=anchors_clean,
        params_used=params_used or {},
        inputs={},
        inputs_used=list(inputs_used or []),
        output_curves=out_names,
        units=units or {},
        qc=qc or {},
        warnings=warnings or [],
        run_id=run_id,
        triggered_by=triggered_by,
        stale_downstream=[],
        saved=saved_flag,
        basis=basis,
        scope=scope,
        closure_checks=closure_checks or [],
        core_parity=core_parity,
        datum=datum,
        parameter_set_version=param_set_version,
        ts_utc=ts_utc,
    )


def record_calc_run(
    session: Any,
    *,
    project_id: Optional[int],
    well_id: Optional[int],
    module: str,
    method: str,
    params_resolved: Optional[Dict[str, Any]] = None,
    output_curve_names: Optional[List[str]] = None,
    input_curve_hashes: Optional[Dict[str, str]] = None,
    output_curve_hashes: Optional[Dict[str, str]] = None,
    ssot_anchor: Optional[str] = None,
    user_id: Optional[int] = None,
    triggered_by: TriggeredBy = "api",
    agent_tool_call_id: Optional[str] = None,
    seed: Optional[int] = None,
    qc_summary: Optional[Dict[str, Any]] = None,
    warnings: Optional[List[str]] = None,
    override_metadata: Optional[Dict[str, Any]] = None,
    param_origin: ParamOrigin = "user",
    param_comment: Optional[str] = None,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist an immutable ``CalcRun``, append-only ``ParameterSet``, and DAG staleness flags."""
    rid = run_id or str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    out_names = [
        str(c).strip().upper() for c in (output_curve_names or []) if str(c).strip()
    ]
    out_hashes = {
        str(k).strip().upper(): str(v) for k, v in (output_curve_hashes or {}).items()
    }

    output_curve_ids: List[int] = []
    stale_downstream_names: List[str] = []

    if well_id is not None:
        well_curves = session.query(Curve).filter(Curve.well_id == well_id).all()
        by_mnem = {str(c.mnemonic).strip().upper(): c for c in well_curves}

        # Increment version & clear stale flag on curves produced by this run
        for mnem in out_names:
            c_obj = by_mnem.get(mnem)
            if c_obj is not None:
                c_obj.version = int(c_obj.version or 0) + 1
                c_obj.last_calc_run_id = rid
                c_obj.is_stale = False
                c_obj.updated_at_utc = now
                if mnem in out_hashes:
                    c_obj.content_sha256 = out_hashes[mnem]
                output_curve_ids.append(int(c_obj.curve_id))

        # Mark all transitive downstream curves stale via lineage DAG
        # Only propagate from curves owned by this module (exclude pass-through upstream inputs)
        _, owned_out_names = resolve_run_stages_and_curves(str(module), out_names)
        if owned_out_names and by_mnem:
            downstream_map = get_downstream_curves(owned_out_names, by_mnem.keys())
            for d_mnem in downstream_map:
                c_down = by_mnem.get(d_mnem)
                if c_down is not None:
                    c_down.is_stale = True
                    stale_downstream_names.append(d_mnem)

    run_row = CalcRun(
        run_id=rid,
        project_id=project_id,
        well_id=well_id,
        user_id=user_id,
        triggered_by=triggered_by,
        agent_tool_call_id=agent_tool_call_id,
        ts_utc=now,
        module=str(module),
        method=str(method),
        ssot_anchor=ssot_anchor,
        params_resolved=sanitize_json_value(params_resolved or {}),
        input_curve_hashes=dict(input_curve_hashes or {}),
        output_curve_names=out_names,
        output_curve_ids=output_curve_ids,
        seed=seed,
        code_version=__version__,
        git_sha=get_git_sha(),
        qc_summary=sanitize_json_value(qc_summary or {}),
        warnings=list(warnings or []),
        override_metadata=sanitize_json_value(override_metadata)
        if override_metadata is not None
        else None,
    )
    session.add(run_row)

    param_set_version: Optional[int] = None
    if params_resolved:
        prev_q = session.query(ParameterSet).filter(ParameterSet.module == str(module))
        if well_id is not None:
            prev_q = prev_q.filter(ParameterSet.well_id == well_id)
        elif project_id is not None:
            prev_q = prev_q.filter(ParameterSet.project_id == project_id)
        latest = prev_q.order_by(ParameterSet.version.desc()).first()
        param_set_version = int(latest.version) + 1 if latest is not None else 1

        ps_row = ParameterSet(
            project_id=project_id,
            well_id=well_id,
            module=str(module),
            version=param_set_version,
            params_json=sanitize_json_value(params_resolved),
            origin=param_origin,
            user_id=user_id,
            triggered_by=triggered_by,
            calc_run_id=rid,
            ts_utc=now,
            comment=param_comment,
        )
        session.add(ps_row)

    session.commit()
    return {
        "run_id": rid,
        "ts_utc": now.isoformat(),
        "module": str(module),
        "method": str(method),
        "triggered_by": triggered_by,
        "agent_tool_call_id": agent_tool_call_id,
        "parameter_set_version": param_set_version,
        "output_curve_names": out_names,
        "stale_downstream": sorted(stale_downstream_names),
        "code_version": __version__,
        "git_sha": get_git_sha(),
    }


def _serialize_calc_run(r: CalcRun) -> Dict[str, Any]:
    raw_qc = dict(r.qc_summary or {})
    meta = raw_qc.pop("_meta", None)
    meta_dict = meta if isinstance(meta, dict) else {}
    ssot_anchors = list(meta_dict.get("ssot_anchors") or [])
    if r.ssot_anchor and r.ssot_anchor not in ssot_anchors:
        ssot_anchors.insert(0, r.ssot_anchor)
    return {
        "run_id": r.run_id,
        "project_id": r.project_id,
        "well_id": r.well_id,
        "user_id": r.user_id,
        "triggered_by": r.triggered_by,
        "agent_tool_call_id": r.agent_tool_call_id,
        "ts_utc": r.ts_utc.isoformat()
        if hasattr(r.ts_utc, "isoformat")
        else str(r.ts_utc),
        "saved": True,
        "module": r.module,
        "method": r.method,
        "ssot_anchor": r.ssot_anchor,
        "ssot_anchors": ssot_anchors,
        "params_resolved": r.params_resolved or {},
        "params_used": r.params_resolved or {},
        "input_curve_hashes": r.input_curve_hashes or {},
        "inputs_used": meta_dict.get("inputs_used") or [],
        "output_curve_names": r.output_curve_names or [],
        "output_curves": r.output_curve_names or [],
        "output_curve_ids": r.output_curve_ids or [],
        "seed": r.seed,
        "code_version": r.code_version,
        "git_sha": r.git_sha,
        "qc_summary": raw_qc,
        "qc": raw_qc,
        "units": meta_dict.get("units") or {},
        "basis": meta_dict.get("basis"),
        "scope": meta_dict.get("scope"),
        "closure_checks": meta_dict.get("closure_checks") or [],
        "core_parity": meta_dict.get("core_parity"),
        "datum": meta_dict.get("datum"),
        "warnings": r.warnings or [],
        "override_metadata": r.override_metadata,
    }


class RecordCalcRunRequest(BaseModel):
    module: str = Field(..., min_length=1, description="Workflow module key")
    method: str = Field(..., min_length=1, description="Active method or model name")
    ssot_anchor: Optional[str] = Field(None, description="Primary SSOT equation anchor")
    ssot_anchors: List[str] = Field(
        default_factory=list, description="All relevant SSOT equation anchors"
    )
    params_used: Dict[str, Any] = Field(
        default_factory=dict, description="Structured parameter provenance dictionary"
    )
    output_curves: List[str] = Field(
        default_factory=list, description="Output curve mnemonics persisted by this run"
    )
    input_curve_hashes: Dict[str, str] = Field(
        default_factory=dict, description="SHA-256 digests of input curves"
    )
    inputs_used: List[Dict[str, Any]] = Field(
        default_factory=list, description="Role/curve/tier/hash rows of input curves"
    )
    units: Dict[str, str] = Field(default_factory=dict)
    qc: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)
    basis: Optional[str] = None
    scope: Optional[Dict[str, Any]] = None
    closure_checks: List[Dict[str, Any]] = Field(default_factory=list)
    core_parity: Optional[Dict[str, Any]] = None
    datum: Optional[Dict[str, Any]] = None
    seed: Optional[int] = None
    triggered_by: TriggeredBy = "ui"
    param_origin: ParamOrigin = "user"
    param_comment: Optional[str] = None


# ---------------------------------------------------------------------------
# Pydantic Schemas & REST Endpoints
# ---------------------------------------------------------------------------
class ManualIntervalOverrideRequest(BaseModel):
    curve_name: str = Field(..., min_length=1, description="Target curve mnemonic")
    md_top: float = Field(
        ..., description="Top measured depth of override interval (m)"
    )
    md_bottom: float = Field(
        ..., description="Bottom measured depth of override interval (m)"
    )
    operation: Literal[
        "constant", "multiplier", "offset", "splice", "flag_override"
    ] = Field("constant", description="Type of interval override applied")
    value: Optional[float] = Field(
        None, description="Scalar value / multiplier / offset applied"
    )
    reason_comment: str = Field(
        ...,
        min_length=3,
        description="Mandatory analyst rationale explaining the manual interval override",
    )
    prior_curve_hash: str = Field(
        ...,
        min_length=8,
        description="SHA-256 hash of the curve prior to applying the manual override",
    )
    post_curve_hash: Optional[str] = Field(
        None, description="Optional SHA-256 hash of the curve after the manual override"
    )
    user_id: Optional[int] = Field(None, description="Optional authenticated user ID")


def _build_provenance_router(*, operation_suffix: str = "") -> APIRouter:
    r = APIRouter(prefix="/provenance", tags=["Provenance"])

    @r.get(
        "/projects/{project_id}/runs",
        summary="List immutable project-level (multi-well) CalcRun provenance history",
        operation_id=f"list_project_calc_runs{operation_suffix}",
    )
    def list_project_calc_runs(
        project_id: int,
        module: Optional[str] = None,
        include_wells: bool = False,
        limit: int = 100,
    ) -> Dict[str, Any]:
        try:
            with get_db() as session:
                db_objects.Project.load(session, project_id=project_id)
                q = session.query(CalcRun).filter(CalcRun.project_id == int(project_id))
                if not include_wells:
                    q = q.filter(CalcRun.well_id.is_(None))
                if module:
                    q = q.filter(CalcRun.module == module)
                rows = (
                    q.order_by(CalcRun.ts_utc.desc())
                    .limit(max(1, min(limit, 500)))
                    .all()
                )
                return {
                    "project_id": project_id,
                    "runs": [_serialize_calc_run(row) for row in rows],
                }
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    @r.post(
        "/projects/{project_id}/runs",
        summary="Persist an immutable project-level CalcRun provenance envelope",
        operation_id=f"record_project_calc_run{operation_suffix}",
    )
    def post_project_calc_run(
        project_id: int,
        req: RecordCalcRunRequest,
    ) -> Dict[str, Any]:
        try:
            anchors_clean = [
                str(a).strip() for a in (req.ssot_anchors or []) if str(a).strip()
            ]
            primary_anchor = req.ssot_anchor or (
                anchors_clean[0] if anchors_clean else None
            )
            if primary_anchor and primary_anchor not in anchors_clean:
                anchors_clean.insert(0, primary_anchor)
            qc_with_meta: Dict[str, Any] = dict(req.qc or {})
            qc_with_meta["_meta"] = sanitize_json_value(
                {
                    "ssot_anchors": anchors_clean,
                    "basis": req.basis,
                    "scope": req.scope,
                    "inputs_used": req.inputs_used,
                    "units": req.units,
                    "closure_checks": req.closure_checks,
                    "core_parity": req.core_parity,
                    "datum": req.datum,
                }
            )
            with get_db() as session:
                db_objects.Project.load(session, project_id=project_id)
                rec = record_calc_run(
                    session,
                    project_id=int(project_id),
                    well_id=None,
                    module=req.module,
                    method=req.method,
                    params_resolved=req.params_used,
                    output_curve_names=req.output_curves,
                    input_curve_hashes=req.input_curve_hashes,
                    ssot_anchor=primary_anchor,
                    triggered_by=req.triggered_by,
                    seed=req.seed,
                    qc_summary=qc_with_meta,
                    warnings=req.warnings,
                    param_origin=req.param_origin,
                    param_comment=req.param_comment,
                )
                return build_calculation_envelope(
                    values={},
                    module=req.module,
                    method=req.method,
                    ssot_anchor=primary_anchor,
                    ssot_anchors=anchors_clean,
                    params_used=req.params_used,
                    inputs=req.input_curve_hashes,
                    inputs_used=req.inputs_used,
                    output_curves=rec.get("output_curve_names") or req.output_curves,
                    units=req.units,
                    qc=req.qc,
                    warnings=req.warnings,
                    run_id=rec.get("run_id"),
                    triggered_by=req.triggered_by,
                    stale_downstream=[],
                    saved=True,
                    basis=req.basis,
                    scope=req.scope,
                    closure_checks=req.closure_checks,
                    core_parity=req.core_parity,
                    datum=req.datum,
                    parameter_set_version=rec.get("parameter_set_version"),
                    ts_utc=rec.get("ts_utc"),
                )
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    @r.get(
        "/projects/{project_id}/wells/{well_name}/runs",
        summary="List immutable CalcRun provenance history for a well",
        operation_id=f"list_well_calc_runs{operation_suffix}",
    )
    def list_well_calc_runs(
        project_id: int,
        well_name: str,
        module: Optional[str] = None,
        limit: int = 50,
    ) -> Dict[str, Any]:
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                well = proj.get_well(well_name)
                wid = int(well.well_id)
                q = session.query(CalcRun).filter(CalcRun.well_id == wid)
                if module:
                    q = q.filter(CalcRun.module == module)
                rows = (
                    q.order_by(CalcRun.ts_utc.desc())
                    .limit(max(1, min(limit, 500)))
                    .all()
                )
                return {
                    "project_id": project_id,
                    "well_name": well_name,
                    "well_id": wid,
                    "runs": [_serialize_calc_run(row) for row in rows],
                }
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    @r.get(
        "/projects/{project_id}/wells/{well_name}/parameter_sets",
        summary="List append-only ParameterSet history for a well",
        operation_id=f"list_well_parameter_sets{operation_suffix}",
    )
    def list_well_parameter_sets(
        project_id: int,
        well_name: str,
        module: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                well = proj.get_well(well_name)
                wid = int(well.well_id)
                q = session.query(ParameterSet).filter(ParameterSet.well_id == wid)
                if module:
                    q = q.filter(ParameterSet.module == module)
                rows = q.order_by(ParameterSet.version.desc()).all()
                return {
                    "project_id": project_id,
                    "well_name": well_name,
                    "parameter_sets": [
                        {
                            "param_set_id": ps.param_set_id,
                            "module": ps.module,
                            "version": ps.version,
                            "origin": ps.origin,
                            "triggered_by": ps.triggered_by,
                            "calc_run_id": ps.calc_run_id,
                            "ts_utc": ps.ts_utc.isoformat()
                            if hasattr(ps.ts_utc, "isoformat")
                            else str(ps.ts_utc),
                            "params": ps.params_json,
                            "comment": ps.comment,
                        }
                        for ps in rows
                    ],
                }
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    @r.get(
        "/projects/{project_id}/wells/{well_name}/stale",
        summary="Get curve dependency DAG staleness report for a well",
        operation_id=f"get_well_stale_curves{operation_suffix}",
    )
    def get_well_stale_curves(project_id: int, well_name: str) -> Dict[str, Any]:
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                well = proj.get_well(well_name)
                wid = int(well.well_id)
                curves = session.query(Curve).filter(Curve.well_id == wid).all()
                avail = [str(c.mnemonic).strip().upper() for c in curves]
                runs = (
                    session.query(CalcRun)
                    .filter(CalcRun.well_id == wid)
                    .order_by(CalcRun.ts_utc.asc())
                    .all()
                )
                dag_report = compute_staleness_from_runs(
                    [_serialize_calc_run(r_row) for r_row in runs], avail
                )
                # Merge explicit DB `Curve.is_stale` flags so both sources agree
                for c in curves:
                    c_up = str(c.mnemonic).strip().upper()
                    if c.is_stale and c_up not in dag_report["stale_curves"]:
                        dag_report["stale_curves"][c_up] = {
                            "curve": c_up,
                            "stage": get_stage_for_curve(c_up),
                            "is_stale": True,
                            "last_run_id": c.last_calc_run_id,
                            "stale_reasons": [],
                        }
                dag_report["stale_curve_names"] = sorted(
                    dag_report["stale_curves"].keys()
                )
                dag_report["stale_count"] = len(dag_report["stale_curve_names"])
                dag_report["project_id"] = project_id
                dag_report["well_name"] = well_name
                return dag_report
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    @r.post(
        "/projects/{project_id}/wells/{well_name}/runs",
        summary="Persist an immutable CalcRun provenance envelope for a well",
        operation_id=f"record_well_calc_run{operation_suffix}",
    )
    def post_well_calc_run(
        project_id: int,
        well_name: str,
        req: RecordCalcRunRequest,
    ) -> Dict[str, Any]:
        try:
            anchors_clean = [
                str(a).strip() for a in (req.ssot_anchors or []) if str(a).strip()
            ]
            primary_anchor = req.ssot_anchor or (
                anchors_clean[0] if anchors_clean else None
            )
            if primary_anchor and primary_anchor not in anchors_clean:
                anchors_clean.insert(0, primary_anchor)
            qc_with_meta: Dict[str, Any] = dict(req.qc or {})
            qc_with_meta["_meta"] = sanitize_json_value(
                {
                    "ssot_anchors": anchors_clean,
                    "basis": req.basis,
                    "scope": req.scope,
                    "inputs_used": req.inputs_used,
                    "units": req.units,
                    "closure_checks": req.closure_checks,
                    "core_parity": req.core_parity,
                    "datum": req.datum,
                }
            )
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                well = proj.get_well(well_name)
                wid = int(well.well_id)
                rec = record_calc_run(
                    session,
                    project_id=project_id,
                    well_id=wid,
                    module=req.module,
                    method=req.method,
                    params_resolved=req.params_used,
                    output_curve_names=req.output_curves,
                    input_curve_hashes=req.input_curve_hashes,
                    ssot_anchor=primary_anchor,
                    triggered_by=req.triggered_by,
                    seed=req.seed,
                    qc_summary=qc_with_meta,
                    warnings=req.warnings,
                    param_origin=req.param_origin,
                    param_comment=req.param_comment,
                )
                return build_calculation_envelope(
                    values={},
                    module=req.module,
                    method=req.method,
                    ssot_anchor=primary_anchor,
                    ssot_anchors=anchors_clean,
                    params_used=req.params_used,
                    inputs=req.input_curve_hashes,
                    inputs_used=req.inputs_used,
                    output_curves=rec.get("output_curve_names") or req.output_curves,
                    units=req.units,
                    qc=req.qc,
                    warnings=req.warnings,
                    run_id=rec.get("run_id"),
                    triggered_by=req.triggered_by,
                    stale_downstream=rec.get("stale_downstream") or [],
                    saved=True,
                    basis=req.basis,
                    scope=req.scope,
                    closure_checks=req.closure_checks,
                    core_parity=req.core_parity,
                    datum=req.datum,
                    parameter_set_version=rec.get("parameter_set_version"),
                    ts_utc=rec.get("ts_utc"),
                )
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    @r.post(
        "/projects/{project_id}/wells/{well_name}/manual_override",
        summary="Record an audited manual depth-interval override as a CalcRun",
        operation_id=f"record_manual_interval_override{operation_suffix}",
    )
    def post_manual_interval_override(
        project_id: int,
        well_name: str,
        req: ManualIntervalOverrideRequest,
    ) -> Dict[str, Any]:
        top = min(float(req.md_top), float(req.md_bottom))
        bot = max(float(req.md_top), float(req.md_bottom))
        curve_up = req.curve_name.strip().upper()
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                well = proj.get_well(well_name)
                wid = int(well.well_id)
                out_hashes = (
                    {curve_up: req.post_curve_hash} if req.post_curve_hash else {}
                )
                rec = record_calc_run(
                    session,
                    project_id=project_id,
                    well_id=wid,
                    module="manual_override",
                    method="manual_interval_override",
                    params_resolved={
                        "curve_name": curve_up,
                        "md_top": top,
                        "md_bottom": bot,
                        "operation": req.operation,
                        "value": req.value,
                    },
                    output_curve_names=[curve_up],
                    input_curve_hashes={curve_up: req.prior_curve_hash},
                    output_curve_hashes=out_hashes,
                    user_id=req.user_id,
                    triggered_by="ui",
                    override_metadata={
                        "source_type": "manual_override",
                        "md_top": top,
                        "md_bottom": bot,
                        "operation": req.operation,
                        "value": req.value,
                        "reason_comment": req.reason_comment.strip(),
                        "prior_curve_hash": req.prior_curve_hash,
                        "post_curve_hash": req.post_curve_hash,
                    },
                    param_origin="user",
                    param_comment=req.reason_comment.strip(),
                )
                return rec
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    return r


router = _build_provenance_router()
v1_router = _build_provenance_router(operation_suffix="_v1")

__all__ = [
    "router",
    "v1_router",
    "build_calculation_envelope",
    "build_inputs_used",
    "build_scope_metadata",
    "classify_curve_conditioning_tier",
    "compute_qc_counts",
    "extract_provenance_params_from_request",
    "get_git_sha",
    "hash_curve_array",
    "record_calc_run",
    "record_project_calc_provenance",
    "record_workspace_calc_provenance",
    "ManualIntervalOverrideRequest",
    "RecordCalcRunRequest",
]
