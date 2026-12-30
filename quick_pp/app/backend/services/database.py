import concurrent.futures
import io
import logging
import os
import pickle
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from sqlalchemy import bindparam, select, text

from quick_pp.app.backend.utils.auth import (
    check_project_permission,
    get_current_user_optional,
    is_demo_mode,
    user_can_create_project,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.app.backend.utils.utils import natural_sort_key, sanitize_filename
from quick_pp.basis import (
    DEFAULT_PORO_SAT_BASIS,
    extract_project_basis,
    get_basis_contract,
    normalize_basis,
    parse_explicit_basis,
)
from quick_pp.config import Config
from quick_pp.database import models as db_models
from quick_pp.database import objects as db_objects
from quick_pp.utils import interpolate_tvd_on_md, survey_tvd_stations

logger = logging.getLogger(__name__)


class ZipStreamingResponse(Response):
    """Chunked streaming response that keeps `.body` accessible for direct callers & test suites."""

    def __init__(
        self,
        content: Any = b"",
        status_code: int = 200,
        headers: Optional[Dict[str, str]] = None,
        media_type: Optional[str] = None,
        background: Any = None,
    ) -> None:
        raw_bytes = (
            content.getvalue()
            if isinstance(content, io.BytesIO)
            else bytes(content or b"")
        )
        super().__init__(
            content=raw_bytes,
            status_code=status_code,
            headers=headers,
            media_type=media_type,
            background=background,
        )


router = APIRouter(prefix="/database", tags=["Database"])


# Thread-safe LRU in-memory cache for merged data (~30 minutes TTL)
# Maps key "{project_id}_{well_name}_{tolerance}" -> (timestamp, pd.DataFrame)
_merged_data_cache: "OrderedDict[str, tuple[float, pd.DataFrame]]" = OrderedDict()
_merged_cache_lock = threading.RLock()
_cache_ttl = 1800  # 30 minutes
_cache_max_entries = (
    12
    if os.environ.get("QPP_DEMO_MODE", "").lower() in ("1", "true", "yes")
    else max(4, int(os.environ.get("QPP_MERGED_CACHE_MAX_WELLS", "16") or "16"))
)
_merge_locks: Dict[str, threading.Lock] = {}
_merge_locks_guard = threading.Lock()
_CACHE_REDIS_CLIENT: Any = None
_CACHE_REDIS_INIT_DONE = False
_CACHE_REDIS_LOCK = threading.Lock()
_CACHE_LOG = logging.getLogger(__name__)


def _get_cache_redis_client() -> Any:
    """Return a shared Redis client for cross-container well cache invalidation (or None)."""
    global _CACHE_REDIS_CLIENT, _CACHE_REDIS_INIT_DONE
    if _CACHE_REDIS_INIT_DONE:
        return _CACHE_REDIS_CLIENT
    with _CACHE_REDIS_LOCK:
        if _CACHE_REDIS_INIT_DONE:
            return _CACHE_REDIS_CLIENT
        redis_url = os.environ.get("QPP_REDIS_URL", "").strip()
        if redis_url:
            try:
                import redis as _redis_mod

                _CACHE_REDIS_CLIENT = _redis_mod.Redis.from_url(
                    redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1.0,
                    socket_timeout=1.0,
                )
            except Exception as exc:
                _CACHE_LOG.debug("Redis well-cache invalidation unavailable: %s", exc)
                _CACHE_REDIS_CLIENT = None
        _CACHE_REDIS_INIT_DONE = True
        return _CACHE_REDIS_CLIENT


def _redis_record_invalidation(
    project_id: Optional[int], well_name: Optional[str], ts: float
) -> None:
    rcli = _get_cache_redis_client()
    if rcli is None:
        return
    ts_str = f"{ts:.6f}"
    try:
        if project_id is not None and well_name is not None:
            w_tok = _safe_cache_token(well_name)
            rcli.set(f"quick_pp:well_inv:{project_id}:{w_tok}", ts_str, ex=86400)
        elif project_id is not None:
            rcli.set(f"quick_pp:well_inv:{project_id}:__all__", ts_str, ex=86400)
        else:
            rcli.set("quick_pp:well_inv:__global__", ts_str, ex=86400)
    except Exception as exc:
        _CACHE_LOG.debug("Redis invalidation publish failed: %s", exc)


def _redis_get_invalidation_ts(project_id: int, w_tok: str) -> float:
    rcli = _get_cache_redis_client()
    if rcli is None:
        return 0.0
    try:
        vals = rcli.mget(
            f"quick_pp:well_inv:{project_id}:{w_tok}",
            f"quick_pp:well_inv:{project_id}:__all__",
            "quick_pp:well_inv:__global__",
        )
        max_ts = 0.0
        for v in vals or ():
            if v is not None:
                try:
                    max_ts = max(max_ts, float(v))
                except (TypeError, ValueError):
                    continue
        return max_ts
    except Exception as exc:
        _CACHE_LOG.debug("Redis invalidation read failed: %s", exc)
        return 0.0


def _merged_cache_get(cache_key: str) -> Optional[tuple[float, pd.DataFrame]]:
    with _merged_cache_lock:
        entry = _merged_data_cache.get(cache_key)
        if entry is not None:
            _merged_data_cache.move_to_end(cache_key)
        return entry


def _merged_cache_put(cache_key: str, ts: float, df: pd.DataFrame) -> None:
    with _merged_cache_lock:
        _merged_data_cache[cache_key] = (ts, df)
        _merged_data_cache.move_to_end(cache_key)
        while len(_merged_data_cache) > _cache_max_entries:
            _merged_data_cache.popitem(last=False)
    # Periodically trim idle per-well lock entries to prevent unbounded dict growth.
    if len(_merge_locks) > max(256, _cache_max_entries * 4):
        with _merge_locks_guard:
            for k in list(_merge_locks.keys()):
                if k not in _merged_data_cache and not _merge_locks[k].locked():
                    _merge_locks.pop(k, None)


MAX_DEMO_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB cap per file in demo mode
_ephemeral_wells: Dict[int, Dict[str, pd.DataFrame]] = {}
_ephemeral_well_headers: Dict[tuple[int, str], Dict[str, Any]] = {}
_demo_project_overrides: Dict[int, Dict[str, Any]] = {}
_demo_deleted_projects: set[int] = set()
_demo_well_renames: Dict[int, Dict[str, str]] = {}
_demo_deleted_wells: Dict[int, set[str]] = {}


def resolve_db_well_name(project_id: int, well_name: str) -> str:
    """Resolve the underlying database well name if the well was renamed in an ephemeral demo session."""
    if well_name in _demo_deleted_wells.get(project_id, set()):
        raise ValueError(f"Well '{well_name}' was deleted from project {project_id}")
    renames = _demo_well_renames.get(project_id, {})
    for orig_name, curr_name in renames.items():
        if curr_name == well_name:
            return orig_name
    return well_name


def reset_demo_project_state(project_id: Optional[int] = None) -> None:
    """Reset in-memory demo project/well renames and deletions."""
    if project_id is not None:
        _demo_project_overrides.pop(project_id, None)
        _demo_deleted_projects.discard(project_id)
        _demo_well_renames.pop(project_id, None)
        _demo_deleted_wells.pop(project_id, None)
        for k in [k for k in _ephemeral_well_headers if k[0] == project_id]:
            _ephemeral_well_headers.pop(k, None)
    else:
        _demo_project_overrides.clear()
        _demo_deleted_projects.clear()
        _demo_well_renames.clear()
        _demo_deleted_wells.clear()
        _ephemeral_well_headers.clear()


_SHARED_CACHE_DIR = Path(tempfile.gettempdir()) / "qpp_well_cache_sync"


def _safe_cache_token(val: Any) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(val))


def write_shared_well_cache(project_id: int, well_name: str, df: pd.DataFrame) -> None:
    """Persist an updated in-memory merged well DataFrame to shared temp storage so all worker processes see it."""
    if is_demo_mode():
        # Demo container runs a single Uvicorn worker (--workers 1); skip /tmp pickle disk writes
        try:
            from quick_pp.app.backend.services.demo_guard import mark_demo_state_dirty

            mark_demo_state_dirty()
        except Exception:
            pass
        return
    try:
        _SHARED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        w_tok = _safe_cache_token(well_name)
        target = _SHARED_CACHE_DIR / f"mem_{project_id}_{w_tok}.pkl"
        tmp = (
            _SHARED_CACHE_DIR
            / f"mem_{project_id}_{w_tok}.{os.getpid()}.{threading.get_ident()}.{uuid4().hex[:6]}.tmp"
        )
        with open(tmp, "wb") as fh:
            pickle.dump(df, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, target)
    except Exception:
        pass


def invalidate_well_cache(
    project_id: Optional[int] = None, well_name: Optional[str] = None
) -> int:
    """Invalidate cached merged well data for a specific well, project, or globally across all workers."""
    now_ts = time.time()
    _redis_record_invalidation(project_id, well_name, now_ts)
    try:
        _SHARED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        now_s = str(now_ts).encode("utf-8")
        if project_id is not None and well_name is not None:
            w_tok = _safe_cache_token(well_name)
            (_SHARED_CACHE_DIR / f"inv_{project_id}_{w_tok}.stamp").write_bytes(now_s)
            mem_p = _SHARED_CACHE_DIR / f"mem_{project_id}_{w_tok}.pkl"
            if mem_p.exists():
                mem_p.unlink(missing_ok=True)
        elif project_id is not None:
            (_SHARED_CACHE_DIR / f"inv_{project_id}__all.stamp").write_bytes(now_s)
            for p in _SHARED_CACHE_DIR.glob(f"mem_{project_id}_*.pkl"):
                p.unlink(missing_ok=True)
        else:
            (_SHARED_CACHE_DIR / "inv_global.stamp").write_bytes(now_s)
            for p in _SHARED_CACHE_DIR.glob("mem_*.pkl"):
                p.unlink(missing_ok=True)
    except Exception as exc:
        _CACHE_LOG.debug("Shared cache stamp invalidation skipped: %s", exc)

    with _merged_cache_lock:
        if project_id is not None and well_name is not None:
            prefix = f"{project_id}_{well_name}_"
            keys_to_remove = [k for k in _merged_data_cache if k.startswith(prefix)]
        elif project_id is not None:
            prefix = f"{project_id}_"
            keys_to_remove = [k for k in _merged_data_cache if k.startswith(prefix)]
        else:
            count = len(_merged_data_cache)
            _merged_data_cache.clear()
            return count

        for key in keys_to_remove:
            _merged_data_cache.pop(key, None)
        return len(keys_to_remove)


@router.get("/health", summary="Database health check")
def health_check():
    """Simple health endpoint that checks DB connectivity by running `SELECT 1`."""
    try:
        with get_db() as session:
            session.execute(text("SELECT 1")).all()
        return {"status": "ok"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DB connection failed: {e}") from e


def get_project_poro_sat_basis(
    project_id: int,
    session=None,
    project_config: Optional[Dict[str, Any]] = None,
) -> str:
    """Resolve the canonical project-level ``poro_sat_basis`` (``'total'`` or ``'effective'``).

    Checks ephemeral demo/session overrides first, then ``projects.config_data['poro_sat_basis']``
    (falling back to legacy ``deliverables.poro_sat_basis``), defaulting to ``'total'`` (PHIT/SWT).
    """
    from quick_pp.app.backend.services.workspace import _ephemeral_well_configs

    eph = _ephemeral_well_configs.get((project_id, "__PROJECT__"))
    if isinstance(eph, dict):
        eph_basis = parse_explicit_basis(eph.get("poro_sat_basis"))
        if eph_basis is not None:
            return eph_basis
        eph_deliv = eph.get("deliverables")
        if isinstance(eph_deliv, dict):
            eph_d_basis = parse_explicit_basis(eph_deliv.get("poro_sat_basis"))
            if eph_d_basis is not None:
                return eph_d_basis

    if isinstance(project_config, dict):
        return extract_project_basis(project_config, default=DEFAULT_PORO_SAT_BASIS)

    def _read_from_session(sess) -> str:
        try:
            orm_proj = sess.get(db_models.Project, project_id)
            if orm_proj is None:
                return DEFAULT_PORO_SAT_BASIS
            cfg = getattr(orm_proj, "config_data", None)
            return extract_project_basis(
                cfg if isinstance(cfg, dict) else None, default=DEFAULT_PORO_SAT_BASIS
            )
        except Exception:
            return DEFAULT_PORO_SAT_BASIS

    if session is not None:
        return _read_from_session(session)

    try:
        with get_db() as sess:
            return _read_from_session(sess)
    except Exception:
        return DEFAULT_PORO_SAT_BASIS


def set_project_poro_sat_basis(project_id: int, basis_value: str) -> Dict[str, Any]:
    """Persist the project-level SSOT ``poro_sat_basis`` (``'total'`` or ``'effective'``)."""
    from sqlalchemy.orm.attributes import flag_modified

    from quick_pp.app.backend.services.workspace import _ephemeral_well_configs

    norm_basis = normalize_basis(basis_value, strict=True)
    contract = get_basis_contract(norm_basis)

    persisted = False
    if not is_demo_mode():
        try:
            with get_db() as session:
                proj = session.get(db_models.Project, project_id)
                if proj is None:
                    raise HTTPException(status_code=404, detail="Project not found")
                cfg = (
                    dict(proj.config_data) if isinstance(proj.config_data, dict) else {}
                )
                cfg["poro_sat_basis"] = norm_basis
                deliv = (
                    dict(cfg.get("deliverables"))
                    if isinstance(cfg.get("deliverables"), dict)
                    else {}
                )
                deliv["poro_sat_basis"] = norm_basis
                cfg["deliverables"] = _sanitize_for_json(deliv)
                proj.config_data = _sanitize_for_json(cfg)
                flag_modified(proj, "config_data")
                session.add(proj)
                persisted = True
        except HTTPException:
            raise
        except Exception as exc:
            logger.debug(f"Could not persist project poro_sat_basis to DB: {exc}")
            persisted = False

    if not persisted:
        eph_key = (project_id, "__PROJECT__")
        cur_eph = dict(_ephemeral_well_configs.get(eph_key) or {})
        cur_eph["poro_sat_basis"] = norm_basis
        deliv = (
            dict(cur_eph.get("deliverables"))
            if isinstance(cur_eph.get("deliverables"), dict)
            else {}
        )
        deliv["poro_sat_basis"] = norm_basis
        cur_eph["deliverables"] = deliv
        _ephemeral_well_configs[eph_key] = cur_eph

    return {
        "project_id": project_id,
        **contract.to_dict(),
        "persisted": persisted,
    }


@router.post("/projects", summary="Create or get project")
def create_project(payload: dict, request: Request):
    """Create a new project (or return existing by name).

    Payload: {"name": "Project A", "description": "...", "poro_sat_basis": "total", "created_by_user_id": 1}
    """
    name = payload.get("name") if isinstance(payload, dict) else None
    if not name:
        raise HTTPException(status_code=400, detail="Project name is required")

    if is_demo_mode():
        raise HTTPException(
            status_code=403,
            detail=(
                "Creating new database projects is disabled in the read-only live demo. "
                "Select one of the pre-seeded showcase projects to import or evaluate logs."
            ),
        )

    description = payload.get("description") if isinstance(payload, dict) else ""
    raw_basis = payload.get("poro_sat_basis") if isinstance(payload, dict) else None
    try:
        proj_basis = (
            normalize_basis(raw_basis, strict=True)
            if raw_basis is not None and str(raw_basis).strip() != ""
            else DEFAULT_PORO_SAT_BASIS
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve

    current_user = get_current_user_optional(request)
    if current_user is not None and current_user.get("role") != "admin":
        # Non-admin callers cannot spoof created_by_user_id
        created_by = int(current_user["user_id"])
    else:
        created_by = (
            payload.get("created_by_user_id") if isinstance(payload, dict) else None
        ) or (int(current_user["user_id"]) if current_user else None)

    try:
        from sqlalchemy.orm.attributes import flag_modified

        with get_db() as session:
            if current_user is None and os.environ.get(
                "QPP_STRICT_API_AUTH", ""
            ).lower() in ("1", "true", "yes"):
                raise HTTPException(
                    status_code=401,
                    detail="Authentication required to create a project.",
                )
            allowed_create, deny_reason = user_can_create_project(session, current_user)
            if not allowed_create:
                raise HTTPException(
                    status_code=403,
                    detail=deny_reason or "Project creation is not permitted.",
                )
            proj = db_objects.Project(
                db_session=session,
                name=name,
                description=description,
                created_by_user_id=created_by,
            )
            cfg = (
                dict(proj._orm_project.config_data)
                if isinstance(getattr(proj._orm_project, "config_data", None), dict)
                else {}
            )
            if "poro_sat_basis" not in cfg or raw_basis is not None:
                cfg["poro_sat_basis"] = proj_basis
                deliv = (
                    dict(cfg.get("deliverables"))
                    if isinstance(cfg.get("deliverables"), dict)
                    else {}
                )
                deliv["poro_sat_basis"] = proj_basis
                cfg["deliverables"] = deliv
                proj._orm_project.config_data = cfg
                flag_modified(proj._orm_project, "config_data")
            proj.save()
            if created_by is not None:
                if not session.get(
                    db_models.ProjectMember, (proj.project_id, int(created_by))
                ):
                    session.add(
                        db_models.ProjectMember(
                            project_id=proj.project_id,
                            user_id=int(created_by),
                            role="admin",
                        )
                    )
                    session.flush()
            resolved_b = extract_project_basis(cfg, default=DEFAULT_PORO_SAT_BASIS)
            return {
                "project_id": proj.project_id,
                "name": proj.name,
                "poro_sat_basis": resolved_b,
            }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to create project: {e}"
        ) from e


@router.get("/projects", summary="List projects")
def list_projects(request: Request, response: Response = None):
    if response is not None:
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    try:
        with get_db() as session:
            stmt = select(db_models.Project)
            raw_rows = session.execute(stmt).scalars().all()
            rows = []
            for r in raw_rows:
                if r.project_id in _demo_deleted_projects:
                    continue
                if r.project_id in _demo_project_overrides:
                    session.expunge(r)
                    ovr = _demo_project_overrides[r.project_id]
                    if "name" in ovr:
                        r.name = ovr["name"]
                    if "description" in ovr:
                        r.description = ovr["description"]
                rows.append(r)
            current_user = get_current_user_optional(request)
            if current_user and current_user.get("role") != "admin":
                uid = int(current_user["user_id"])
                pms = {
                    pm.project_id: pm.role
                    for pm in session.execute(
                        select(db_models.ProjectMember).where(
                            db_models.ProjectMember.user_id == uid
                        )
                    )
                    .scalars()
                    .all()
                }
                staff_cohort_ids = set(
                    session.execute(
                        select(db_models.CohortMember.cohort_id).where(
                            db_models.CohortMember.user_id == uid,
                            db_models.CohortMember.role.in_(("instructor", "ta")),
                        )
                    )
                    .scalars()
                    .all()
                )
                project_list = []
                for r in rows:
                    if r.project_id in pms:
                        u_role = pms[r.project_id]
                    elif r.created_by == uid or (
                        r.cohort_id is not None and r.cohort_id in staff_cohort_ids
                    ):
                        u_role = "admin"
                    else:
                        continue
                    project_list.append(
                        {
                            "project_id": r.project_id,
                            "name": r.name,
                            "description": r.description,
                            "poro_sat_basis": get_project_poro_sat_basis(
                                r.project_id, session=session
                            ),
                            "user_role": u_role,
                            "is_locked": bool(getattr(r, "is_locked", 0)),
                            "is_template": bool(getattr(r, "is_template", 0)),
                            "cohort_id": getattr(r, "cohort_id", None),
                        }
                    )
                project_list.sort(key=lambda p: natural_sort_key(p["name"]))
                return project_list
            project_list = [
                {
                    "project_id": r.project_id,
                    "name": r.name,
                    "description": r.description,
                    "poro_sat_basis": get_project_poro_sat_basis(
                        r.project_id, session=session
                    ),
                    "user_role": "admin",
                    "is_locked": bool(getattr(r, "is_locked", 0)),
                    "is_template": bool(getattr(r, "is_template", 0)),
                    "cohort_id": getattr(r, "cohort_id", None),
                }
                for r in rows
            ]
            project_list.sort(key=lambda p: natural_sort_key(p["name"]))
            return project_list
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to list projects: {e}"
        ) from e


@router.get(
    "/projects/{project_id}/basis",
    summary="Get the project-level porosity-saturation basis contract (SSOT)",
)
def get_project_basis_endpoint(project_id: int):
    """Return the active project-level SSOT basis contract ('total' PHIT/SWT or 'effective' PHIE/SWE)."""
    if project_id in _demo_deleted_projects:
        raise HTTPException(status_code=404, detail="Project not found")
    with get_db() as session:
        orm_proj = session.get(db_models.Project, project_id)
        if not orm_proj:
            raise HTTPException(status_code=404, detail="Project not found")
        basis_key = get_project_poro_sat_basis(project_id, session=session)
    return {"project_id": project_id, **get_basis_contract(basis_key).to_dict()}


@router.patch(
    "/projects/{project_id}/basis",
    summary="Update the project-level porosity-saturation basis contract (SSOT)",
)
def update_project_basis_endpoint(project_id: int, payload: dict, request: Request):
    """Set the project-level SSOT basis contract ('total' for PHIT/SWT or 'effective' for PHIE/SWE)."""
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Invalid payload")
    raw_basis = (
        payload.get("poro_sat_basis")
        or payload.get("sat_basis")
        or payload.get("basis")
    )
    if not raw_basis:
        raise HTTPException(
            status_code=400,
            detail="poro_sat_basis ('total' or 'effective') is required",
        )
    if project_id in _demo_deleted_projects:
        raise HTTPException(status_code=404, detail="Project not found")
    if not is_demo_mode():
        current_user = get_current_user_optional(request)
        with get_db() as session:
            check_project_permission(
                session, current_user, project_id, min_role="admin"
            )
    try:
        return set_project_poro_sat_basis(project_id, str(raw_basis))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve


@router.patch("/projects/{project_id}", summary="Rename or update a project")
def update_project(project_id: int, payload: dict, request: Request):
    """Rename a project, update its description, and/or update its SSOT poro_sat_basis.

    Payload example: {"name": "Volve Field Phase 2", "description": "Updated description", "poro_sat_basis": "total"}
    """
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Invalid payload")

    new_name = (payload.get("name") or "").strip()
    new_desc = payload.get("description")
    raw_basis = payload.get("poro_sat_basis")

    if is_demo_mode() and (new_name or new_desc is not None):
        raise HTTPException(
            status_code=403,
            detail="Renaming pre-seeded showcase projects is disabled in the shared live demo.",
        )

    if not new_name and new_desc is None and raw_basis is None:
        raise HTTPException(
            status_code=400,
            detail="Project name, description, or poro_sat_basis is required",
        )

    parsed_basis: Optional[str] = None
    if raw_basis is not None and str(raw_basis).strip() != "":
        try:
            parsed_basis = normalize_basis(str(raw_basis), strict=True)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve)) from ve

    try:
        from sqlalchemy.orm.attributes import flag_modified

        current_user = get_current_user_optional(request)
        with get_db() as session:
            if project_id in _demo_deleted_projects:
                raise HTTPException(status_code=404, detail="Project not found")
            if not is_demo_mode():
                check_project_permission(
                    session, current_user, project_id, min_role="admin"
                )
            orm_proj = session.get(db_models.Project, project_id)
            if not orm_proj:
                raise HTTPException(status_code=404, detail="Project not found")

            effective_name = new_name or _demo_project_overrides.get(
                project_id, {}
            ).get("name", orm_proj.name)
            effective_desc = (
                str(new_desc)
                if new_desc is not None
                else _demo_project_overrides.get(project_id, {}).get(
                    "description", orm_proj.description or ""
                )
            )

            if new_name:
                all_projs = session.execute(select(db_models.Project)).scalars().all()
                for p in all_projs:
                    if (
                        p.project_id == project_id
                        or p.project_id in _demo_deleted_projects
                    ):
                        continue
                    p_name = _demo_project_overrides.get(p.project_id, {}).get(
                        "name", p.name
                    )
                    if p_name.strip().lower() == new_name.lower():
                        raise HTTPException(
                            status_code=400,
                            detail=f"A project named '{new_name}' already exists",
                        )

            if is_demo_mode():
                if parsed_basis is not None:
                    set_project_poro_sat_basis(project_id, parsed_basis)
            else:
                orm_proj.name = effective_name
                if new_desc is not None:
                    orm_proj.description = effective_desc
                if parsed_basis is not None:
                    cfg = (
                        dict(orm_proj.config_data)
                        if isinstance(orm_proj.config_data, dict)
                        else {}
                    )
                    cfg["poro_sat_basis"] = parsed_basis
                    deliv = (
                        dict(cfg.get("deliverables"))
                        if isinstance(cfg.get("deliverables"), dict)
                        else {}
                    )
                    deliv["poro_sat_basis"] = parsed_basis
                    cfg["deliverables"] = _sanitize_for_json(deliv)
                    orm_proj.config_data = _sanitize_for_json(cfg)
                    flag_modified(orm_proj, "config_data")
                session.add(orm_proj)
                session.flush()

            resolved_basis = parsed_basis or get_project_poro_sat_basis(
                project_id, session=session
            )
            return {
                "project_id": project_id,
                "name": effective_name,
                "description": effective_desc,
                "poro_sat_basis": resolved_basis,
                "updated": True,
            }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to update project: {e}"
        ) from e


@router.delete("/projects/{project_id}", summary="Delete a project and all its wells")
def delete_project(project_id: int, request: Request):
    """Delete a project and all associated wells, curves, and cache entries."""
    if is_demo_mode():
        raise HTTPException(
            status_code=403,
            detail="Deleting pre-seeded showcase projects is disabled in the shared live demo.",
        )
    try:
        current_user = get_current_user_optional(request)
        with get_db() as session:
            check_project_permission(
                session, current_user, project_id, min_role="admin"
            )
            orm_proj = session.get(db_models.Project, project_id)
            if not orm_proj or project_id in _demo_deleted_projects:
                raise HTTPException(status_code=404, detail="Project not found")

            proj_name = _demo_project_overrides.get(project_id, {}).get(
                "name", orm_proj.name
            )
            if is_demo_mode():
                _demo_deleted_projects.add(project_id)
                _demo_project_overrides.pop(project_id, None)
                _demo_well_renames.pop(project_id, None)
                _demo_deleted_wells.pop(project_id, None)
            else:
                session.expunge(orm_proj)
                session.execute(
                    text(
                        "DELETE FROM curve_data WHERE curve_id IN ("
                        "SELECT c.curve_id FROM curves c "
                        "JOIN wells w ON c.well_id = w.well_id "
                        "WHERE w.project_id = :pid)"
                    ),
                    {"pid": project_id},
                )
                session.execute(
                    text("DELETE FROM projects WHERE project_id = :pid"),
                    {"pid": project_id},
                )
                session.flush()

            _ephemeral_wells.pop(project_id, None)
            invalidate_well_cache(project_id=project_id)
            if not is_demo_mode():
                try:
                    from quick_pp.database.parquet_store import (
                        get_parquet_curve_store,
                    )

                    get_parquet_curve_store().delete_project_snapshots(project_id)
                except Exception as exc:
                    logger.debug(
                        f"Could not clean Parquet cache for deleted project {project_id}: {exc}"
                    )

            return {
                "project_id": project_id,
                "name": proj_name,
                "deleted": True,
                "message": f"Project '{proj_name}' deleted",
            }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to delete project: {e}"
        ) from e


@router.patch(
    "/projects/{project_id}/wells/{well_name}",
    summary="Rename a well within a project",
)
def rename_well(project_id: int, well_name: str, payload: dict, request: Request):
    """Rename a well in the project and update cached data references.

    Payload example: {"name": "15_9-F-11B", "uwi": "15_9-F-11B"}
    """
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Invalid payload")

    new_name = (payload.get("name") or payload.get("new_name") or "").strip()
    if not new_name:
        raise HTTPException(status_code=400, detail="New well name is required")
    if new_name == well_name:
        return {
            "project_id": project_id,
            "old_name": well_name,
            "well_name": new_name,
            "name": new_name,
            "updated": False,
        }

    try:
        current_user = get_current_user_optional(request)
        with get_db() as session:
            if project_id in _demo_deleted_projects:
                raise HTTPException(status_code=404, detail="Project not found")
            if not is_demo_mode():
                check_project_permission(
                    session, current_user, project_id, min_role="editor"
                )
            proj = db_objects.Project.load(session, project_id=project_id)
            deleted_set = _demo_deleted_wells.get(project_id, set())
            renames_map = _demo_well_renames.setdefault(project_id, {})

            # Gather current active well names to prevent collisions
            active_names = set()
            target_orm_well = None
            orig_db_name = None
            for w in proj._orm_project.wells:
                curr_w_name = renames_map.get(w.name, w.name)
                if w.name in deleted_set or curr_w_name in deleted_set:
                    continue
                active_names.add(curr_w_name)
                if curr_w_name == well_name or w.name == well_name:
                    target_orm_well = w
                    orig_db_name = w.name

            eph_proj = _ephemeral_wells.get(project_id, {})
            for eph_n in eph_proj:
                if eph_n not in deleted_set:
                    active_names.add(eph_n)

            if (
                well_name not in active_names
                and target_orm_well is None
                and well_name not in eph_proj
            ):
                raise HTTPException(
                    status_code=404,
                    detail=f"Well '{well_name}' not found in project {project_id}",
                )

            if is_demo_mode() and target_orm_well is not None:
                raise HTTPException(
                    status_code=403,
                    detail=(
                        "Renaming pre-seeded showcase wells is disabled in the shared live demo. "
                        "Only ephemerally uploaded wells can be renamed."
                    ),
                )

            if any(
                n.lower() == new_name.lower() and n != well_name for n in active_names
            ):
                raise HTTPException(
                    status_code=400,
                    detail=f"A well named '{new_name}' already exists in this project",
                )

            # Update in-memory merged cache keys and WELL_NAME column
            old_prefix = f"{project_id}_{well_name}_"
            for key, (_, cdf) in list(_merged_data_cache.items()):
                if key.startswith(old_prefix):
                    suffix = key[len(old_prefix) :]
                    updated_df = cdf.copy()
                    if "WELL_NAME" in updated_df.columns:
                        updated_df["WELL_NAME"] = new_name
                    _merged_data_cache.pop(key, None)
                    _merged_data_cache[f"{project_id}_{new_name}_{suffix}"] = (
                        time.time(),
                        updated_df,
                    )

            # Update ephemeral wells if present
            if well_name in eph_proj:
                eph_df = eph_proj.pop(well_name).copy()
                if "WELL_NAME" in eph_df.columns:
                    eph_df["WELL_NAME"] = new_name
                eph_proj[new_name] = eph_df

            if is_demo_mode():
                if orig_db_name:
                    renames_map[orig_db_name] = new_name
                deleted_set.discard(new_name)
            else:
                if target_orm_well is not None:
                    new_uwi = payload.get("uwi")
                    if new_uwi is not None:
                        target_orm_well.uwi = str(new_uwi).strip()
                    elif (
                        not target_orm_well.uwi
                        or target_orm_well.uwi == target_orm_well.name
                    ):
                        target_orm_well.uwi = new_name
                    target_orm_well.name = new_name
                    session.add(target_orm_well)
                    session.flush()

            return {
                "project_id": project_id,
                "old_name": well_name,
                "well_name": new_name,
                "name": new_name,
                "updated": True,
            }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to rename well: {e}"
        ) from e


@router.delete(
    "/projects/{project_id}/wells/{well_name}",
    summary="Delete a well from a project",
)
def delete_well(project_id: int, well_name: str, request: Request):
    """Delete a well and all its curve/ancillary data from a project."""
    try:
        current_user = get_current_user_optional(request)
        with get_db() as session:
            if project_id in _demo_deleted_projects:
                raise HTTPException(status_code=404, detail="Project not found")
            if not is_demo_mode():
                check_project_permission(
                    session, current_user, project_id, min_role="editor"
                )
            proj = db_objects.Project.load(session, project_id=project_id)
            deleted_set = _demo_deleted_wells.setdefault(project_id, set())
            renames_map = _demo_well_renames.get(project_id, {})

            target_orm_well = None
            orig_db_name = None
            for w in proj._orm_project.wells:
                curr_w_name = renames_map.get(w.name, w.name)
                if curr_w_name == well_name or w.name == well_name:
                    target_orm_well = w
                    orig_db_name = w.name
                    break

            eph_proj = _ephemeral_wells.get(project_id, {})
            in_eph = well_name in eph_proj

            if target_orm_well is None and not in_eph:
                raise HTTPException(
                    status_code=404,
                    detail=f"Well '{well_name}' not found in project {project_id}",
                )

            if is_demo_mode() and target_orm_well is not None:
                raise HTTPException(
                    status_code=403,
                    detail=(
                        "Deleting pre-seeded showcase wells is disabled in the shared live demo. "
                        "Use 'Reset Demo' to restore curve edits."
                    ),
                )

            if in_eph:
                eph_proj.pop(well_name, None)

            if is_demo_mode():
                deleted_set.add(well_name)
                if orig_db_name:
                    deleted_set.add(orig_db_name)
            else:
                if target_orm_well is not None:
                    wid = target_orm_well.well_id
                    session.expunge_all()
                    for statement in (
                        "DELETE FROM curve_data WHERE curve_id IN "
                        "(SELECT curve_id FROM curves WHERE well_id = :wid)",
                        "DELETE FROM core_measurements WHERE sample_id IN "
                        "(SELECT sample_id FROM core_samples WHERE well_id = :wid)",
                        "DELETE FROM relative_permeability WHERE sample_id IN "
                        "(SELECT sample_id FROM core_samples WHERE well_id = :wid)",
                        "DELETE FROM relperm_conditions WHERE sample_id IN "
                        "(SELECT sample_id FROM core_samples WHERE well_id = :wid)",
                        "DELETE FROM capillary_pressure WHERE sample_id IN "
                        "(SELECT sample_id FROM core_samples WHERE well_id = :wid)",
                        "DELETE FROM formation_tops WHERE well_id = :wid",
                        "DELETE FROM fluid_contacts WHERE well_id = :wid",
                        "DELETE FROM pressure_tests WHERE well_id = :wid",
                        "DELETE FROM perforations WHERE well_id = :wid",
                        "DELETE FROM hole_sections WHERE well_id = :wid",
                        "DELETE FROM well_surveys WHERE well_id = :wid",
                        "DELETE FROM core_samples WHERE well_id = :wid",
                        "DELETE FROM curves WHERE well_id = :wid",
                    ):
                        session.execute(text(statement), {"wid": wid})
                    session.execute(
                        text("DELETE FROM wells WHERE well_id = :wid"),
                        {"wid": wid},
                    )
                    session.flush()

            invalidate_well_cache(project_id=project_id, well_name=well_name)
            if orig_db_name and orig_db_name != well_name:
                invalidate_well_cache(project_id=project_id, well_name=orig_db_name)
            if not is_demo_mode() and target_orm_well is not None:
                try:
                    from quick_pp.database.parquet_store import (
                        get_parquet_curve_store,
                    )

                    get_parquet_curve_store().delete_well_snapshots(
                        project_id, int(target_orm_well.well_id)
                    )
                except Exception as exc:
                    logger.debug(
                        f"Could not clean Parquet cache for deleted well {well_name}: {exc}"
                    )

            return {
                "project_id": project_id,
                "well_name": well_name,
                "deleted": True,
                "message": f"Well '{well_name}' deleted",
            }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to delete well: {e}"
        ) from e


@router.get("/projects/{project_id}/wells", summary="List wells in project")
def list_wells(project_id: int):
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            wells = []
            for well in proj._orm_project.wells:
                wells.append(
                    {
                        "id": str(well.well_id),
                        "name": well.name,
                        "uwi": well.uwi,
                    }
                )
            existing_names = {w["name"] for w in wells}
            for eph_name in _ephemeral_wells.get(project_id, {}):
                if eph_name not in existing_names:
                    wells.append(
                        {"id": f"eph_{eph_name}", "name": eph_name, "uwi": eph_name}
                    )
            wells.sort(key=lambda w: natural_sort_key(w.get("name", "")))
            return {"project_id": proj.project_id, "wells": wells}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list wells: {e}") from e


@router.get(
    "/projects/{project_id}/summary",
    summary="Get lightweight project and per-well summary statistics",
)
def get_project_summary(project_id: int) -> Dict[str, Any]:
    """Return aggregated metadata and statistics for all wells in a project without loading full curve arrays."""
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if project_id in _demo_deleted_projects:
                raise ValueError(f"Project {project_id} not found")
            if project_id in _demo_project_overrides:
                session.expunge(proj._orm_project)
                ovr = _demo_project_overrides[project_id]
                if "name" in ovr:
                    proj._orm_project.name = ovr["name"]
                if "description" in ovr:
                    proj._orm_project.description = ovr["description"]
            deleted_w_set = _demo_deleted_wells.get(project_id, set())
            renamed_w_map = _demo_well_renames.get(project_id, {})
            orm_wells = []
            for w in proj._orm_project.wells:
                curr_name = renamed_w_map.get(w.name, w.name)
                if w.name in deleted_w_set or curr_name in deleted_w_set:
                    continue
                if curr_name != w.name:
                    session.expunge(w)
                    w.name = curr_name
                orm_wells.append(w)
            proj_basis = get_project_poro_sat_basis(project_id, session=session)
            basis_contract_dict = get_basis_contract(proj_basis).to_dict()
            if not orm_wells:
                return {
                    "project_id": proj.project_id,
                    "name": proj.name,
                    "description": proj.description,
                    "poro_sat_basis": proj_basis,
                    "basis_contract": basis_contract_dict,
                    "well_count": 0,
                    "total_depth_sum": 0.0,
                    "all_zones": [],
                    "all_curves": [],
                    "zone_inventory_summary": {},
                    "wells": [],
                }

            well_ids = [w.well_id for w in orm_wells]

            # 1. Curves per well
            curves_stmt = text(
                "SELECT curve_id, well_id, mnemonic FROM curves WHERE well_id IN :well_ids ORDER BY mnemonic"
            ).bindparams(bindparam("well_ids", expanding=True))
            curve_rows = session.execute(curves_stmt, {"well_ids": well_ids}).fetchall()
            curves_by_well: Dict[int, List[str]] = {wid: [] for wid in well_ids}
            curve_ids_by_well_mnemonic: Dict[int, Dict[str, int]] = {
                wid: {} for wid in well_ids
            }
            all_curves_set = set()
            for cid, wid, mnemonic in curve_rows:
                m_up = str(mnemonic).upper()
                curves_by_well.setdefault(wid, []).append(m_up)
                curve_ids_by_well_mnemonic.setdefault(wid, {})[m_up] = int(cid)
                all_curves_set.add(m_up)

            # 2. Depth & per-curve min/max statistics in a single grouped scan (no COUNT(DISTINCT) sort!)
            # UNIQUE(curve_id, depth) guarantees distinct depths per curve, so COUNT(cd.depth)
            # avoids multi-million-row hash-distinct sorts and also populates curve_minmax_map.
            depth_stmt = text("""
                SELECT
                    c.well_id,
                    cd.curve_id,
                    MIN(cd.depth) AS min_depth,
                    MAX(cd.depth) AS max_depth,
                    COUNT(cd.depth) AS row_count,
                    MIN(CASE WHEN cd.value_numeric IS NOT NULL THEN cd.depth END) AS num_min_d,
                    MAX(CASE WHEN cd.value_numeric IS NOT NULL THEN cd.depth END) AS num_max_d,
                    COUNT(cd.value_numeric) AS num_valid_cnt
                FROM curve_data cd
                JOIN curves c ON cd.curve_id = c.curve_id
                WHERE c.well_id IN :well_ids
                GROUP BY c.well_id, cd.curve_id
            """).bindparams(bindparam("well_ids", expanding=True))
            depth_rows = session.execute(depth_stmt, {"well_ids": well_ids}).fetchall()
            depth_by_well: Dict[int, Dict[str, Any]] = {}
            curve_minmax_map: Dict[int, Tuple[float, float]] = {}
            curve_stats_map: Dict[int, Dict[str, Any]] = {}
            for (
                wid_val,
                cid_val,
                c_min,
                c_max,
                c_cnt,
                num_min,
                num_max,
                num_valid_cnt,
            ) in depth_rows:
                entry = depth_by_well.setdefault(
                    wid_val, {"min_depth": None, "max_depth": None, "row_count": 0}
                )
                if c_min is not None:
                    f_min = float(c_min)
                    if entry["min_depth"] is None or f_min < entry["min_depth"]:
                        entry["min_depth"] = f_min
                if c_max is not None:
                    f_max = float(c_max)
                    if entry["max_depth"] is None or f_max > entry["max_depth"]:
                        entry["max_depth"] = f_max
                cnt_i = int(c_cnt or 0)
                if cnt_i > entry["row_count"]:
                    entry["row_count"] = cnt_i
                valid_i = int(num_valid_cnt or 0)
                if num_min is not None and num_max is not None:
                    f_nmin = float(num_min)
                    f_nmax = float(num_max)
                    curve_minmax_map[int(cid_val)] = (f_nmin, f_nmax)
                    curve_stats_map[int(cid_val)] = {
                        "min_depth": round(f_nmin, 2),
                        "max_depth": round(f_nmax, 2),
                        "valid_count": valid_i,
                    }

            # 3. Formation tops (zones) per well
            tops_stmt = text(
                "SELECT well_id, name, depth, fault_block, pressure_system "
                "FROM formation_tops WHERE well_id IN :well_ids ORDER BY depth"
            ).bindparams(bindparam("well_ids", expanding=True))
            top_rows = session.execute(tops_stmt, {"well_ids": well_ids}).fetchall()
            zones_by_well: Dict[int, List[str]] = {wid: [] for wid in well_ids}
            tops_list_by_well: Dict[int, List[Dict[str, Any]]] = {
                wid: [] for wid in well_ids
            }
            tops_count_by_well: Dict[int, int] = dict.fromkeys(well_ids, 0)
            all_zones_set = set()
            for wid, top_name, top_depth, top_fb, top_ps in top_rows:
                tops_count_by_well[wid] = tops_count_by_well.get(wid, 0) + 1
                if top_name:
                    fb_clean = (
                        str(top_fb).strip()
                        if top_fb is not None and str(top_fb).strip()
                        else None
                    )
                    ps_clean = (
                        str(top_ps).strip()
                        if top_ps is not None and str(top_ps).strip()
                        else None
                    )
                    tops_list_by_well.setdefault(wid, []).append(
                        {
                            "name": str(top_name),
                            "depth": round(float(top_depth), 2)
                            if top_depth is not None
                            else None,
                            "fault_block": fb_clean,
                            "pressure_system": ps_clean,
                        }
                    )
                if top_name and top_name not in zones_by_well.setdefault(wid, []):
                    zones_by_well[wid].append(top_name)
                    all_zones_set.add(top_name)

            # Also check if ZONES curve exists in curve_data (for LAS files with ZONES curve)
            zones_curve_bounds: Dict[int, Dict[str, Tuple[float, float]]] = {
                wid: {} for wid in well_ids
            }
            zones_curve_stmt = text("""
                SELECT
                    c.well_id,
                    COALESCE(cd.value_text, CAST(cd.value_numeric AS TEXT)) AS zone_val,
                    MIN(cd.depth) AS z_min,
                    MAX(cd.depth) AS z_max
                FROM curve_data cd
                JOIN curves c ON cd.curve_id = c.curve_id
                WHERE c.well_id IN :well_ids AND UPPER(c.mnemonic) = 'ZONES'
                GROUP BY c.well_id, zone_val
            """).bindparams(bindparam("well_ids", expanding=True))
            for wid, zval, z_min, z_max in session.execute(
                zones_curve_stmt, {"well_ids": well_ids}
            ).fetchall():
                if zval is not None and str(zval).strip():
                    z_str = str(zval).strip()
                    if z_str not in zones_by_well.setdefault(wid, []):
                        zones_by_well[wid].append(z_str)
                        all_zones_set.add(z_str)
                    if z_min is not None and z_max is not None:
                        zones_curve_bounds.setdefault(wid, {})[z_str] = (
                            float(z_min),
                            float(z_max) + 1e-4,
                        )

            # 4. Core samples (RCA) & SCAL (Capillary Pressure / RelPerm) & core curves per well
            from sqlalchemy import inspect as sa_inspect

            from quick_pp.core.zone_inventory import (
                ContactRecord,
                CoreSampleRecord,
                MudGasRecord,
                PerforationRecord,
                PressureRecord,
                ZoneInterval,
                aggregate_field_zone_inventory,
                bin_well_ancillary_by_zone,
                classify_core_measurements,
                is_valid_pressure_quality,
            )

            conn = session.connection()
            inspector = sa_inspect(conn)

            core_samples_rows = session.execute(
                text(
                    "SELECT sample_id, well_id, depth "
                    "FROM core_samples WHERE well_id IN :well_ids ORDER BY well_id, depth"
                ).bindparams(bindparam("well_ids", expanding=True)),
                {"well_ids": well_ids},
            ).fetchall()

            meas_by_sample: Dict[int, List[Tuple[str, Optional[float]]]] = {}
            if core_samples_rows:
                meas_rows = session.execute(
                    text(
                        "SELECT cm.sample_id, cm.property_name, cm.value "
                        "FROM core_measurements cm "
                        "JOIN core_samples cs ON cm.sample_id = cs.sample_id "
                        "WHERE cs.well_id IN :well_ids"
                    ).bindparams(bindparam("well_ids", expanding=True)),
                    {"well_ids": well_ids},
                ).fetchall()
                for sid, pname, pval in meas_rows:
                    meas_by_sample.setdefault(int(sid), []).append(
                        (str(pname or ""), float(pval) if pval is not None else None)
                    )

            pc_by_sample: Dict[int, Tuple[int, Set[str]]] = {}
            scal_pc_counts: Dict[int, Dict[str, int]] = {}
            if core_samples_rows:
                scal_pc_detail_rows = session.execute(
                    text(
                        "SELECT cs.well_id, cp.sample_id, cp.experiment_type, COUNT(cp.pc_id) "
                        "FROM capillary_pressure cp "
                        "JOIN core_samples cs ON cp.sample_id = cs.sample_id "
                        "WHERE cs.well_id IN :well_ids "
                        "GROUP BY cs.well_id, cp.sample_id, cp.experiment_type"
                    ).bindparams(bindparam("well_ids", expanding=True)),
                    {"well_ids": well_ids},
                ).fetchall()
                pc_samples_by_well: Dict[int, Set[int]] = {}
                for wid_v, sid_v, exp_t, cnt_v in scal_pc_detail_rows:
                    wid_i = int(wid_v)
                    sid_i = int(sid_v)
                    cnt_i = int(cnt_v or 0)
                    prev_pts, prev_methods = pc_by_sample.get(sid_i, (0, set()))
                    if exp_t:
                        prev_methods.add(str(exp_t).strip().lower())
                    pc_by_sample[sid_i] = (prev_pts + cnt_i, prev_methods)
                    pc_samples_by_well.setdefault(wid_i, set()).add(sid_i)
                    entry = scal_pc_counts.setdefault(
                        wid_i, {"points": 0, "samples": 0}
                    )
                    entry["points"] += cnt_i
                for wid_i, sids in pc_samples_by_well.items():
                    scal_pc_counts[wid_i]["samples"] = len(sids)

            rp_by_sample: Dict[int, Tuple[int, Set[str]]] = {}
            relperm_counts: Dict[int, Dict[str, int]] = {}
            if core_samples_rows:
                rp_detail_rows = session.execute(
                    text(
                        "SELECT cs.well_id, rp.sample_id, rp.fluid_system, COUNT(rp.relperm_id) "
                        "FROM relative_permeability rp "
                        "JOIN core_samples cs ON rp.sample_id = cs.sample_id "
                        "WHERE cs.well_id IN :well_ids "
                        "GROUP BY cs.well_id, rp.sample_id, rp.fluid_system"
                    ).bindparams(bindparam("well_ids", expanding=True)),
                    {"well_ids": well_ids},
                ).fetchall()
                rp_samples_by_well: Dict[int, Set[int]] = {}
                for wid_v, sid_v, fsys, cnt_v in rp_detail_rows:
                    wid_i = int(wid_v)
                    sid_i = int(sid_v)
                    cnt_i = int(cnt_v or 0)
                    prev_pts, prev_sys = rp_by_sample.get(sid_i, (0, set()))
                    if fsys:
                        prev_sys.add(str(fsys).strip().lower())
                    rp_by_sample[sid_i] = (prev_pts + cnt_i, prev_sys)
                    rp_samples_by_well.setdefault(wid_i, set()).add(sid_i)
                    entry = relperm_counts.setdefault(
                        wid_i, {"points": 0, "samples": 0}
                    )
                    entry["points"] += cnt_i
                for wid_i, sids in rp_samples_by_well.items():
                    relperm_counts[wid_i]["samples"] = len(sids)

            core_counts: Dict[int, int] = dict.fromkeys(well_ids, 0)
            core_records_by_well: Dict[int, List[CoreSampleRecord]] = {
                wid: [] for wid in well_ids
            }
            for sid_v, wid_v, s_depth in core_samples_rows:
                if s_depth is None:
                    continue
                sid_i = int(sid_v)
                wid_i = int(wid_v)
                depth_f = float(s_depth)
                meas_list = meas_by_sample.get(sid_i, [])
                pc_pts, pc_methods = pc_by_sample.get(sid_i, (0, set()))
                rp_pts, rp_systems = rp_by_sample.get(sid_i, (0, set()))
                is_rca = bool(meas_list) or pc_pts == 0
                if is_rca:
                    core_counts[wid_i] = core_counts.get(wid_i, 0) + 1
                flags = classify_core_measurements(depth_f, meas_list)
                core_records_by_well.setdefault(wid_i, []).append(
                    CoreSampleRecord(
                        sample_id=sid_i,
                        depth=depth_f,
                        is_rca=is_rca,
                        has_poro=flags["has_poro"],
                        has_perm=flags["has_perm"],
                        has_perm_v=flags["has_perm_v"],
                        has_grain_density=flags["has_grain_density"],
                        has_sw_core=flags["has_sw_core"],
                        has_electrical=flags["has_electrical"],
                        is_shifted=flags["is_shifted"],
                        has_stress_lineage=flags["has_stress_lineage"],
                        scal_pc_points=pc_pts,
                        scal_pc_methods=tuple(sorted(pc_methods)),
                        relperm_points=rp_pts,
                        relperm_systems=tuple(sorted(rp_systems)),
                    )
                )

            core_curve_depths_by_well: Dict[int, List[float]] = {
                wid: [] for wid in well_ids
            }
            core_curve_depth_rows = session.execute(
                text(
                    "SELECT DISTINCT c.well_id, cd.depth "
                    "FROM curve_data cd "
                    "JOIN curves c ON cd.curve_id = c.curve_id "
                    "WHERE c.well_id IN :well_ids "
                    "  AND UPPER(c.mnemonic) IN ('CPORE', 'CPERM', 'KPORE', 'KPERM') "
                    "  AND cd.value_numeric IS NOT NULL"
                ).bindparams(bindparam("well_ids", expanding=True)),
                {"well_ids": well_ids},
            ).fetchall()
            for wid_v, cd_depth in core_curve_depth_rows:
                if cd_depth is not None:
                    core_curve_depths_by_well.setdefault(int(wid_v), []).append(
                        float(cd_depth)
                    )
            core_curve_counts = {
                wid: len(depths) for wid, depths in core_curve_depths_by_well.items()
            }

            # 5. Fluid contacts, pressure tests, surveys, perforations, mud-gas counts & depth records
            fc_cols = (
                {c["name"] for c in inspector.get_columns("fluid_contacts")}
                if inspector.has_table("fluid_contacts")
                else set()
            )
            contact_counts: Dict[int, int] = dict.fromkeys(well_ids, 0)
            contacts_list_by_well: Dict[int, List[Dict[str, Any]]] = {
                wid: [] for wid in well_ids
            }
            contact_records_by_well: Dict[int, List[ContactRecord]] = {
                wid: [] for wid in well_ids
            }
            if fc_cols:
                if "zone" in fc_cols:
                    contacts_stmt = text(
                        "SELECT well_id, name, depth, zone FROM fluid_contacts "
                        "WHERE well_id IN :well_ids ORDER BY depth"
                    ).bindparams(bindparam("well_ids", expanding=True))
                else:
                    contacts_stmt = text(
                        "SELECT well_id, name, depth, NULL AS zone FROM fluid_contacts "
                        "WHERE well_id IN :well_ids ORDER BY depth"
                    ).bindparams(bindparam("well_ids", expanding=True))
                for wid, cname, cdepth, czone in session.execute(
                    contacts_stmt, {"well_ids": well_ids}
                ).fetchall():
                    contact_counts[wid] = contact_counts.get(wid, 0) + 1
                    ct_upper = str(cname or "OWC").upper()
                    contacts_list_by_well.setdefault(wid, []).append(
                        {
                            "type": ct_upper,
                            "depth": round(float(cdepth), 2)
                            if cdepth is not None
                            else None,
                            "zone": str(czone).strip() if czone else None,
                        }
                    )
                    if cdepth is not None:
                        contact_records_by_well.setdefault(wid, []).append(
                            ContactRecord(
                                depth=float(cdepth),
                                contact_type=ct_upper,
                                zone=str(czone).strip() if czone else None,
                            )
                        )

            pt_cols = (
                {c["name"] for c in inspector.get_columns("pressure_tests")}
                if inspector.has_table("pressure_tests")
                else set()
            )
            pressure_counts: Dict[int, int] = dict.fromkeys(well_ids, 0)
            pressure_valid_counts: Dict[int, int] = dict.fromkeys(well_ids, 0)
            pressure_records_by_well: Dict[int, List[PressureRecord]] = {
                wid: [] for wid in well_ids
            }
            if pt_cols:
                if {"test_quality", "zone", "fluid_type"} <= pt_cols:
                    pressure_stmt = text(
                        "SELECT well_id, depth, test_quality, zone, fluid_type "
                        "FROM pressure_tests WHERE well_id IN :well_ids ORDER BY depth"
                    ).bindparams(bindparam("well_ids", expanding=True))
                else:
                    pressure_stmt = text(
                        "SELECT well_id, depth, NULL AS test_quality, NULL AS zone, NULL AS fluid_type "
                        "FROM pressure_tests WHERE well_id IN :well_ids ORDER BY depth"
                    ).bindparams(bindparam("well_ids", expanding=True))
                for wid, pdepth, pqual, pzone, pfluid in session.execute(
                    pressure_stmt, {"well_ids": well_ids}
                ).fetchall():
                    pressure_counts[wid] = pressure_counts.get(wid, 0) + 1
                    if is_valid_pressure_quality(pqual):
                        pressure_valid_counts[wid] = (
                            pressure_valid_counts.get(wid, 0) + 1
                        )
                    if pdepth is not None:
                        pressure_records_by_well.setdefault(wid, []).append(
                            PressureRecord(
                                depth=float(pdepth),
                                test_quality=str(pqual) if pqual is not None else None,
                                zone=str(pzone).strip() if pzone else None,
                                fluid_type=str(pfluid).strip() if pfluid else None,
                            )
                        )

            survey_stmt = text(
                "SELECT well_id, COUNT(*) FROM well_surveys WHERE well_id IN :well_ids GROUP BY well_id"
            ).bindparams(bindparam("well_ids", expanding=True))
            survey_counts = {
                r[0]: int(r[1] or 0)
                for r in session.execute(survey_stmt, {"well_ids": well_ids}).fetchall()
            }

            perf_counts: Dict[int, int] = dict.fromkeys(well_ids, 0)
            perfs_list_by_well: Dict[int, List[Dict[str, Any]]] = {
                wid: [] for wid in well_ids
            }
            perf_records_by_well: Dict[int, List[PerforationRecord]] = {
                wid: [] for wid in well_ids
            }
            perf_cols = (
                {c["name"] for c in inspector.get_columns("perforations")}
                if inspector.has_table("perforations")
                else set()
            )
            if perf_cols:
                if {
                    "test_type",
                    "kh_reported",
                    "q_oil",
                    "q_gas",
                    "q_water",
                } <= perf_cols:
                    perfs_stmt = text(
                        "SELECT well_id, name, top, bottom, description, "
                        "test_type, kh_reported, q_oil, q_gas, q_water "
                        "FROM perforations WHERE well_id IN :well_ids ORDER BY top, bottom"
                    ).bindparams(bindparam("well_ids", expanding=True))
                else:
                    perfs_stmt = text(
                        "SELECT well_id, name, top, bottom, description, "
                        "NULL AS test_type, NULL AS kh_reported, NULL AS q_oil, "
                        "NULL AS q_gas, NULL AS q_water "
                        "FROM perforations WHERE well_id IN :well_ids ORDER BY top, bottom"
                    ).bindparams(bindparam("well_ids", expanding=True))
                for (
                    wid,
                    pname,
                    ptop,
                    pbot,
                    pdesc,
                    ptype,
                    pkh,
                    pqo,
                    pqg,
                    pqw,
                ) in session.execute(perfs_stmt, {"well_ids": well_ids}).fetchall():
                    perf_counts[wid] = perf_counts.get(wid, 0) + 1
                    has_wt = bool(
                        (ptype is not None and str(ptype).strip())
                        or pkh is not None
                        or pqo is not None
                        or pqg is not None
                        or pqw is not None
                    )
                    perfs_list_by_well.setdefault(wid, []).append(
                        {
                            "name": str(pname or "Perf"),
                            "top": round(float(ptop), 2) if ptop is not None else None,
                            "bottom": round(float(pbot), 2)
                            if pbot is not None
                            else None,
                            "description": str(pdesc or ""),
                            "has_well_test": has_wt,
                        }
                    )
                    if ptop is not None and pbot is not None:
                        perf_records_by_well.setdefault(wid, []).append(
                            PerforationRecord(
                                top=float(ptop),
                                bottom=float(pbot),
                                has_well_test=has_wt,
                            )
                        )

            mud_gas_counts: Dict[int, int] = dict.fromkeys(well_ids, 0)
            mud_gas_records_by_well: Dict[int, List[MudGasRecord]] = {
                wid: [] for wid in well_ids
            }
            if inspector.has_table("mud_gas_peaks"):
                mg_stmt = text(
                    "SELECT well_id, depth, depth_bottom FROM mud_gas_peaks "
                    "WHERE well_id IN :well_ids ORDER BY depth"
                ).bindparams(bindparam("well_ids", expanding=True))
                for wid, mg_d, mg_db in session.execute(
                    mg_stmt, {"well_ids": well_ids}
                ).fetchall():
                    mud_gas_counts[wid] = mud_gas_counts.get(wid, 0) + 1
                    if mg_d is not None:
                        mud_gas_records_by_well.setdefault(wid, []).append(
                            MudGasRecord(
                                depth=float(mg_d),
                                depth_bottom=float(mg_db)
                                if mg_db is not None
                                else None,
                            )
                        )

            hole_sec_counts: Dict[int, int] = dict.fromkeys(well_ids, 0)
            hole_secs_list_by_well: Dict[int, List[Dict[str, Any]]] = {
                wid: [] for wid in well_ids
            }
            try:
                hs_stmt = text(
                    "SELECT well_id, name, top, bottom, bit_size, mud_type, mud_weight, "
                    "mud_salinity, rmf, rmf_temp, bht, bht_depth, rm, rm_temp, rmc, rmc_temp, "
                    "filtrate_density, kcl_pct, barite "
                    "FROM hole_sections WHERE well_id IN :well_ids ORDER BY top, bottom"
                ).bindparams(bindparam("well_ids", expanding=True))
                for (
                    wid,
                    sname,
                    stop,
                    sbot,
                    sbs,
                    smt,
                    smw,
                    ssal,
                    srmf,
                    srmft,
                    sbht,
                    sbhtd,
                    srm,
                    srmt,
                    srmc,
                    srmct,
                    sfden,
                    skcl,
                    sbarite,
                ) in session.execute(hs_stmt, {"well_ids": well_ids}).fetchall():
                    hole_sec_counts[wid] = hole_sec_counts.get(wid, 0) + 1
                    hole_secs_list_by_well.setdefault(wid, []).append(
                        {
                            "name": str(sname or "Section"),
                            "top": round(float(stop), 2) if stop is not None else None,
                            "bottom": round(float(sbot), 2)
                            if sbot is not None
                            else None,
                            "bit_size": round(float(sbs), 3)
                            if sbs is not None
                            else None,
                            "mud_type": str(smt or "WBM").upper(),
                            "mud_weight": round(float(smw), 3)
                            if smw is not None
                            else None,
                            "mud_salinity": round(float(ssal), 1)
                            if ssal is not None
                            else None,
                            "rmf": round(float(srmf), 4) if srmf is not None else None,
                            "rmf_temp": round(float(srmft), 2)
                            if srmft is not None
                            else None,
                            "bht": round(float(sbht), 2) if sbht is not None else None,
                            "bht_depth": round(float(sbhtd), 2)
                            if sbhtd is not None
                            else None,
                            "rm": round(float(srm), 4) if srm is not None else None,
                            "rm_temp": round(float(srmt), 2)
                            if srmt is not None
                            else None,
                            "rmc": round(float(srmc), 4) if srmc is not None else None,
                            "rmc_temp": round(float(srmct), 2)
                            if srmct is not None
                            else None,
                            "filtrate_density": round(float(sfden), 4)
                            if sfden is not None
                            else None,
                            "kcl_pct": round(float(skcl), 2)
                            if skcl is not None
                            else None,
                            "barite": bool(sbarite) if sbarite is not None else None,
                        }
                    )
            except Exception:
                try:
                    session.rollback()
                except Exception:
                    pass

            from quick_pp.las_handler import (
                extract_las_metadata,
                extract_well_df_elevation,
            )

            wells_summary = []
            total_depth_sum = 0.0

            canonical_zone_curve_aliases: Dict[str, Tuple[str, ...]] = (
                Config.CANONICAL_CURVE_ALIASES
            )
            computed_curve_keys = (
                "VCLAY",
                "PHIT",
                "PERM",
                "SWT",
                "ROCK_FLAG",
                "PERM_TRANS",
                "SHF",
            )
            zone_probe_stmt = text("""
                SELECT 1
                FROM curve_data cd
                WHERE cd.curve_id = :cid
                  AND cd.depth >= :d_top
                  AND cd.depth < :d_base
                  AND cd.value_numeric IS NOT NULL
                LIMIT 1
            """)

            # curve_minmax_map was already populated in Step 2's single grouped scan above.

            for w in orm_wells:
                wid = w.well_id
                d_info = depth_by_well.get(
                    wid, {"min_depth": None, "max_depth": None, "row_count": 0}
                )
                min_d = d_info["min_depth"]
                max_d = d_info["max_depth"]
                row_count = d_info["row_count"]
                td = (
                    round(max_d - min_d, 2)
                    if (min_d is not None and max_d is not None and max_d >= min_d)
                    else 0.0
                )
                total_depth_sum += td

                # Include any curves present in live in-memory cache or shared pickle for this well
                well_curve_set = set(curves_by_well.get(wid, []))
                live_df: Optional[pd.DataFrame] = None
                cached_entry = _merged_data_cache.get(f"{project_id}_{w.name}_0.16")
                if cached_entry is not None and isinstance(
                    cached_entry[1], pd.DataFrame
                ):
                    live_df = cached_entry[1]
                else:
                    eph_w = _ephemeral_wells.get(project_id, {}).get(w.name)
                    if isinstance(eph_w, pd.DataFrame):
                        live_df = eph_w
                    elif isinstance(eph_w, dict) and isinstance(
                        eph_w.get("data"), pd.DataFrame
                    ):
                        live_df = eph_w["data"]
                if live_df is not None:
                    for col_name in live_df.columns:
                        c_up = str(col_name).upper()
                        if c_up not in ("DEPTH", "WELL_NAME"):
                            s_col = pd.to_numeric(live_df[col_name], errors="coerce")
                            if s_col.notna().any():
                                well_curve_set.add(c_up)
                                all_curves_set.add(c_up)

                w_hdr_src = (
                    dict(w.header_data) if isinstance(w.header_data, dict) else {}
                )
                eph_hdr_w = _ephemeral_well_headers.get((project_id, w.name))
                if isinstance(eph_hdr_w, dict):
                    w_hdr_src = {**w_hdr_src, **eph_hdr_w}
                w_df_elev = extract_well_df_elevation(
                    w_hdr_src,
                    w.config_data if isinstance(w.config_data, dict) else None,
                    target_depth_uom=w.depth_uom or "m",
                )
                w_meta = dict(
                    extract_las_metadata(w_hdr_src, fallback_well_name=w.name)
                )
                w_ovr = (
                    w_hdr_src.get("header_overrides")
                    if isinstance(w_hdr_src.get("header_overrides"), dict)
                    else {}
                )
                for _src in (
                    w.config_data if isinstance(w.config_data, dict) else {},
                    w_ovr,
                    eph_hdr_w if isinstance(eph_hdr_w, dict) else {},
                ):
                    for _dk in ("spud_date", "log_date"):
                        if _src.get(_dk) is not None and str(_src.get(_dk)).strip():
                            w_meta[_dk] = str(_src.get(_dk)).strip()
                w_spud_date = str(w_meta.get("spud_date") or "").strip() or None
                w_log_date = str(w_meta.get("log_date") or "").strip() or None

                has_tvd_for_well = (
                    survey_counts.get(wid, 0) >= 2
                    or "TVD" in well_curve_set
                    or "TVDSS" in well_curve_set
                    or "DEPT_TVD" in well_curve_set
                    or "DEPTH_TVD" in well_curve_set
                    or "DEPT_TVDSS" in well_curve_set
                    or "DEPTH_TVDSS" in well_curve_set
                )
                if has_tvd_for_well:
                    well_curve_set.add("TVD")
                    all_curves_set.add("TVD")
                    well_curve_set.add("TVDSS")
                    all_curves_set.add("TVDSS")
                for can_key, aliases in canonical_zone_curve_aliases.items():
                    if any(a in well_curve_set for a in aliases):
                        well_curve_set.add(can_key)
                        all_curves_set.add(can_key)
                well_curves_sorted = sorted(well_curve_set)

                # Compute per-formation depth intervals and curve availability
                w_tops = tops_list_by_well.get(wid, [])
                unique_top_depths = sorted(
                    {float(t["depth"]) for t in w_tops if t.get("depth") is not None}
                )
                w_cid_map = curve_ids_by_well_mnemonic.get(wid, {})
                zone_intervals: List[
                    Tuple[str, float, float, Optional[Dict[str, Any]]]
                ] = []
                ancillary_zone_intervals: List[ZoneInterval] = []
                seen_zone_names = set()
                for t in w_tops:
                    z_name = str(t.get("name") or "").strip()
                    d_top = t.get("depth")
                    if not z_name or d_top is None:
                        continue
                    d_top_f = float(d_top)
                    next_d = next(
                        (d for d in unique_top_depths if d > d_top_f + 1e-6),
                        None,
                    )
                    if next_d is not None:
                        d_base_f = float(next_d)
                        anc_base_f = d_base_f
                        is_td_trunc = False
                        t["base_depth"] = round(d_base_f, 2)
                    elif max_d is not None and max_d >= d_top_f:
                        d_base_f = float(max_d) + 1.0
                        anc_base_f = float(max_d) + 1e-4
                        is_td_trunc = True
                        t["base_depth"] = round(float(max_d), 2)
                    else:
                        d_base_f = d_top_f + 1e6
                        anc_base_f = d_base_f
                        is_td_trunc = True
                        t["base_depth"] = None
                    zone_intervals.append((z_name, d_top_f, d_base_f, t))
                    ancillary_zone_intervals.append(
                        ZoneInterval(
                            name=z_name,
                            top_m=d_top_f,
                            base_m=anc_base_f,
                            is_td_truncated=is_td_trunc,
                            fault_block=t.get("fault_block"),
                            pressure_system=t.get("pressure_system"),
                        )
                    )
                    seen_zone_names.add(z_name)

                for z_name, (z_min, z_max) in zones_curve_bounds.get(wid, {}).items():
                    if z_name not in seen_zone_names:
                        zone_intervals.append((z_name, z_min, z_max, None))
                        ancillary_zone_intervals.append(
                            ZoneInterval(
                                name=z_name,
                                top_m=z_min,
                                base_m=z_max,
                                is_td_truncated=False,
                            )
                        )
                        seen_zone_names.add(z_name)

                w_core_basis = (
                    w.config_data.get("core_basis")
                    if isinstance(w.config_data, dict)
                    and isinstance(w.config_data.get("core_basis"), dict)
                    else None
                )
                zone_ancillary_map = bin_well_ancillary_by_zone(
                    ancillary_zone_intervals,
                    core_samples=core_records_by_well.get(wid, ()),
                    core_curve_depths=core_curve_depths_by_well.get(wid, ()),
                    pressure_tests=pressure_records_by_well.get(wid, ()),
                    fluid_contacts=contact_records_by_well.get(wid, ()),
                    perforations=perf_records_by_well.get(wid, ()),
                    mud_gas_peaks=mud_gas_records_by_well.get(wid, ()),
                    well_core_basis=w_core_basis,
                )

                live_depth_np: Optional[np.ndarray] = None
                if live_df is not None and "DEPTH" in live_df.columns:
                    live_depth_np = pd.to_numeric(
                        live_df["DEPTH"], errors="coerce"
                    ).to_numpy(dtype=float)

                zone_curves_map: Dict[str, List[str]] = {}
                for z_name, d_top_f, d_base_f, top_item in zone_intervals:
                    present_can: List[str] = []
                    for can_key, aliases in canonical_zone_curve_aliases.items():
                        if can_key in ("TVD", "TVDSS") and has_tvd_for_well:
                            if (
                                min_d is not None
                                and max_d is not None
                                and d_top_f <= max_d
                                and d_base_f >= min_d
                            ):
                                present_can.append(can_key)
                                continue
                        if not any(a in well_curve_set for a in aliases):
                            continue
                        found_in_zone = False
                        if live_df is not None and live_depth_np is not None:
                            z_mask = (
                                np.isfinite(live_depth_np)
                                & (live_depth_np >= d_top_f)
                                & (live_depth_np < d_base_f)
                            )
                            if z_mask.any():
                                for a in aliases:
                                    if a in live_df.columns:
                                        col_v = pd.to_numeric(
                                            live_df.loc[z_mask, a], errors="coerce"
                                        )
                                        if col_v.notna().any():
                                            found_in_zone = True
                                            break
                        if not found_in_zone:
                            for a in aliases:
                                cid = w_cid_map.get(a)
                                if cid is not None:
                                    bounds = curve_minmax_map.get(cid)
                                    if bounds is None:
                                        continue
                                    c_min, c_max = bounds
                                    if c_max < d_top_f or c_min >= d_base_f:
                                        continue
                                    if (
                                        can_key not in computed_curve_keys
                                        or (d_top_f <= c_min < d_base_f)
                                        or (d_top_f <= c_max < d_base_f)
                                    ):
                                        found_in_zone = True
                                        break
                                    hit = session.execute(
                                        zone_probe_stmt,
                                        {
                                            "cid": cid,
                                            "d_top": d_top_f,
                                            "d_base": d_base_f,
                                        },
                                    ).first()
                                    if hit is not None:
                                        found_in_zone = True
                                        break
                        if found_in_zone:
                            present_can.append(can_key)
                    existing_z = zone_curves_map.get(z_name)
                    if existing_z:
                        merged_z = sorted(set(existing_z) | set(present_can))
                        zone_curves_map[z_name] = merged_z
                    else:
                        zone_curves_map[z_name] = present_can
                    if top_item is not None:
                        top_item["curves"] = present_can
                        top_item["computed_curves"] = [
                            ck for ck in computed_curve_keys if ck in present_can
                        ]

                c_samples = core_counts.get(wid, 0)
                c_curve_pts = core_curve_counts.get(wid, 0)
                effective_core_pts = max(c_samples, c_curve_pts)
                core_pct = (
                    round(min(100.0, (effective_core_pts / row_count) * 100.0), 2)
                    if row_count > 0
                    else 0.0
                )
                scal_info = scal_pc_counts.get(wid, {"points": 0, "samples": 0})
                rp_info = relperm_counts.get(wid, {"points": 0, "samples": 0})

                # Build per-canonical-curve coverage % and valid depth span
                curve_coverage_map: Dict[str, Dict[str, Any]] = {}
                eff_total_rows = (
                    len(live_df)
                    if (live_df is not None and len(live_df) > 0)
                    else row_count
                )
                live_col_lookup: Dict[str, str] = (
                    {str(c).upper(): str(c) for c in live_df.columns}
                    if live_df is not None
                    else {}
                )
                for can_key, aliases in canonical_zone_curve_aliases.items():
                    if can_key == "DEPTH":
                        continue
                    cov_entry: Optional[Dict[str, Any]] = None
                    if (
                        live_df is not None
                        and live_depth_np is not None
                        and eff_total_rows > 0
                    ):
                        for a in aliases:
                            orig_col = live_col_lookup.get(a)
                            if orig_col is None:
                                continue
                            s_col = pd.to_numeric(
                                live_df[orig_col], errors="coerce"
                            ).to_numpy(dtype=float)
                            valid_mask = np.isfinite(s_col) & np.isfinite(live_depth_np)
                            v_cnt = int(valid_mask.sum())
                            if v_cnt > 0:
                                v_depths = live_depth_np[valid_mask]
                                cov_entry = {
                                    "coverage_pct": round(
                                        min(100.0, (v_cnt / eff_total_rows) * 100.0), 1
                                    ),
                                    "min_depth": round(float(v_depths.min()), 2),
                                    "max_depth": round(float(v_depths.max()), 2),
                                    "valid_count": v_cnt,
                                    "source": orig_col,
                                }
                                break
                    if cov_entry is None and row_count > 0:
                        for a in aliases:
                            cid = w_cid_map.get(a)
                            if cid is not None and cid in curve_stats_map:
                                st = curve_stats_map[cid]
                                v_cnt = int(st["valid_count"])
                                if v_cnt > 0:
                                    cov_entry = {
                                        "coverage_pct": round(
                                            min(100.0, (v_cnt / row_count) * 100.0), 1
                                        ),
                                        "min_depth": st["min_depth"],
                                        "max_depth": st["max_depth"],
                                        "valid_count": v_cnt,
                                        "source": a,
                                    }
                                    break
                    if (
                        cov_entry is None
                        and can_key in ("TVD", "TVDSS")
                        and has_tvd_for_well
                        and min_d is not None
                        and max_d is not None
                        and row_count > 0
                    ):
                        cov_entry = {
                            "coverage_pct": 100.0,
                            "min_depth": round(float(min_d), 2),
                            "max_depth": round(float(max_d), 2),
                            "valid_count": row_count,
                            "source": "SURVEY"
                            if survey_counts.get(wid, 0) >= 2
                            else can_key,
                        }
                    if cov_entry is not None:
                        curve_coverage_map[can_key] = cov_entry

                wells_summary.append(
                    {
                        "id": str(wid),
                        "well_id": wid,
                        "name": w.name,
                        "uwi": w.uwi,
                        "spud_date": w_spud_date,
                        "log_date": w_log_date,
                        "depth_uom": w.depth_uom or "m",
                        "df_elev": w_df_elev,
                        "min_depth": min_d,
                        "max_depth": max_d,
                        "total_depth": td,
                        "row_count": row_count,
                        "depth_count": row_count,
                        "available_curves": well_curves_sorted,
                        "curves": well_curves_sorted,
                        "curve_coverage": curve_coverage_map,
                        "zones": zones_by_well.get(wid, []),
                        "formation_tops": tops_list_by_well.get(wid, []),
                        "zone_curves": zone_curves_map,
                        "zone_ancillary": zone_ancillary_map,
                        "core_basis": w_core_basis,
                        "core_sample_count": effective_core_pts,
                        "core_availability_pct": core_pct,
                        "scal_pc_count": scal_info["points"],
                        "scal_sample_count": scal_info["samples"],
                        "relperm_count": rp_info["points"],
                        "relperm_sample_count": rp_info["samples"],
                        "formation_top_count": max(
                            tops_count_by_well.get(wid, 0),
                            len(zones_by_well.get(wid, [])),
                        ),
                        "fluid_contact_count": contact_counts.get(wid, 0),
                        "fluid_contacts": contacts_list_by_well.get(wid, []),
                        "pressure_test_count": pressure_counts.get(wid, 0),
                        "pressure_valid_count": pressure_valid_counts.get(wid, 0),
                        "survey_count": survey_counts.get(wid, 0),
                        "perforation_count": perf_counts.get(wid, 0),
                        "perforations": perfs_list_by_well.get(wid, []),
                        "mud_gas_peak_count": mud_gas_counts.get(wid, 0),
                        "hole_section_count": hole_sec_counts.get(wid, 0),
                        "hole_sections": hole_secs_list_by_well.get(wid, []),
                    }
                )

            wells_summary.sort(key=lambda w: natural_sort_key(w.get("name", "")))
            sorted_all_zones = sorted(all_zones_set)
            zone_inventory_summary = aggregate_field_zone_inventory(
                wells_summary, sorted_all_zones
            )
            return _sanitize_for_json(
                {
                    "project_id": int(proj.project_id),
                    "name": proj.name,
                    "description": proj.description,
                    "poro_sat_basis": proj_basis,
                    "basis_contract": basis_contract_dict,
                    "well_count": len(wells_summary),
                    "min_depth": min(
                        (
                            w["min_depth"]
                            for w in wells_summary
                            if w.get("min_depth") is not None
                        ),
                        default=None,
                    ),
                    "max_depth": max(
                        (
                            w["max_depth"]
                            for w in wells_summary
                            if w.get("max_depth") is not None
                        ),
                        default=None,
                    ),
                    "total_depth_sum": round(float(total_depth_sum), 2),
                    "all_zones": sorted_all_zones,
                    "all_curves": sorted(all_curves_set),
                    "zone_inventory_summary": zone_inventory_summary,
                    "wells": wells_summary,
                }
            )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to get project summary: {e}"
        ) from e


@router.post("/projects/{project_id}/wells", summary="Create a new well in a project")
def create_well(project_id: int, payload: dict):
    """Create a new well record in the project.

    Payload example: {"name": "Well-1", "uwi": "UWI-123", "depth_uom": "m"}
    """
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Invalid payload")

    name = payload.get("name")
    if not name:
        raise HTTPException(status_code=400, detail="Well name is required")

    uwi = payload.get("uwi")
    depth_uom = payload.get("depth_uom")

    try:
        with get_db() as session:
            # check for existing well in this project by name
            existing = session.scalar(
                select(db_models.Well).filter_by(project_id=project_id, name=name)
            )
            if existing:
                return {"message": "Well already exists", "well_name": existing.name}

            well_obj = db_objects.Well(
                session,
                project_id=project_id,
                name=name,
                uwi=uwi or "",
                header_data={},
                depth_uom=depth_uom,
            )
            # persist
            well_obj.save()
            return {"well_name": well_obj.name, "well_id": well_obj.well_id}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to create well: {e}"
        ) from e


@router.post("/projects/{project_id}/read_las", summary="Upload LAS files into project")
@router.post("/projects/{project_id}/upload", include_in_schema=False)
@router.post("/projects/{project_id}/upload-las", include_in_schema=False)
def project_read_las(
    project_id: int,
    files: List[UploadFile] = File(...),
    depth_uom: Optional[str] = Form("m"),
):
    """Upload LAS files and add them into the project in the database synchronously."""
    upload_dir = Path("uploads/las_db/")
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    try:
        for f in files:
            # Prefix uploaded filename with a UUID to avoid collisions when
            # multiple uploads use the same original filename concurrently.
            safe_name = sanitize_filename(f.filename)
            if is_demo_mode():
                f.file.seek(0, 2)
                file_size = f.file.tell()
                f.file.seek(0)
                if file_size > MAX_DEMO_UPLOAD_BYTES:
                    f.file.close()
                    raise HTTPException(
                        status_code=413,
                        detail=f"File '{safe_name}' ({file_size / (1024 * 1024):.2f} MB) exceeds the 5.0 MB demo upload limit.",
                    )
            unique_name = f"{uuid4().hex}_{safe_name}"
            dest = upload_dir / unique_name
            try:
                with dest.open("wb") as buffer:
                    shutil.copyfileobj(f.file, buffer)
            finally:
                f.file.close()
            saved_paths.append(str(dest))

        invalidate_well_cache(project_id=project_id)

        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if is_demo_mode():
                import lasio

                from quick_pp.las_handler import (
                    extract_las_metadata,
                    merge_well_curves_with_dedup,
                )

                proj_eph = _ephemeral_wells.setdefault(project_id, {})
                for p in saved_paths:
                    las = lasio.read(p)
                    ldf = las.df().reset_index()
                    ldf.columns = [
                        re.sub(r":\d+$", "", str(c).strip()).upper()
                        for c in ldf.columns
                    ]
                    if "DEPT" in ldf.columns and "DEPTH" not in ldf.columns:
                        ldf = ldf.rename(columns={"DEPT": "DEPTH"})
                    fallback_stem = Path(p).stem.split("_", 1)[-1] or Path(p).stem
                    meta_d = dict(
                        extract_las_metadata(las, fallback_well_name=fallback_stem)
                    )
                    w_name = str(meta_d.get("well_name") or fallback_stem).strip()
                    ldf["WELL_NAME"] = w_name
                    existing_demo_df = proj_eph.get(w_name)
                    if existing_demo_df is None and w_name in set(
                        proj.get_well_names()
                    ):
                        try:
                            existing_demo_df = proj.get_well_data_optimized(w_name)
                        except Exception:
                            existing_demo_df = None
                    merged_ldf, _ = merge_well_curves_with_dedup(existing_demo_df, ldf)
                    proj_eph[w_name] = merged_ldf
                    prev_hdr = _ephemeral_well_headers.get((project_id, w_name), {})
                    merged_hdr = dict(prev_hdr)
                    for mk, mv in meta_d.items():
                        if mv is not None or mk not in merged_hdr:
                            merged_hdr[mk] = mv
                    _ephemeral_well_headers[(project_id, w_name)] = merged_hdr
                    from quick_pp.app.backend.services.workspace import (
                        _ephemeral_well_configs,
                    )

                    eph_cfg = _ephemeral_well_configs.setdefault(
                        (project_id, w_name), {}
                    )
                    if not eph_cfg.get("hole_sections"):
                        from quick_pp.las_handler import (
                            build_default_hole_section_from_metadata,
                        )

                        seeded = build_default_hole_section_from_metadata(
                            meta_d, df=merged_ldf, depth_uom=depth_uom or "m"
                        )
                        if seeded:
                            eph_cfg["hole_sections"] = [seeded]
                    _merged_data_cache[f"{project_id}_{w_name}_0.16"] = (
                        time.time(),
                        merged_ldf.copy(),
                    )
                # Tier 1 cleanup: immediately remove raw uploaded files from disk after loading into RAM
                for p in saved_paths:
                    try:
                        Path(p).unlink(missing_ok=True)
                    except OSError:
                        pass
                try:
                    from quick_pp.app.backend.services.demo_guard import (
                        mark_demo_state_dirty,
                    )

                    mark_demo_state_dirty()
                except Exception:
                    pass
            else:
                proj.read_las(saved_paths, depth_uom=depth_uom)

        invalidate_well_cache(project_id=project_id)

        return {
            "message": "Files uploaded and processed successfully",
            "files": [Path(p).name for p in saved_paths],
        }

    except db_objects.WellIdentityConflictError as e:
        cleanup_errors = []
        for saved_path in saved_paths:
            try:
                Path(saved_path).unlink(missing_ok=True)
            except OSError as cleanup_error:
                cleanup_errors.append(f"{saved_path}: {cleanup_error}")
        detail = str(e)
        if cleanup_errors:
            detail += " Failed to remove uploaded file(s): " + "; ".join(cleanup_errors)
        raise HTTPException(status_code=409, detail=detail) from e
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=(413 if getattr(e, "status_code", 500) == 413 else 500),
            detail=getattr(e, "detail", f"Failed to read LAS into project: {e}"),
        ) from e


@router.put(
    "/projects/{project_id}/wells/{well_name}/data",
    summary="Save/overwrite well data from frontend",
)
def save_well_data(project_id: int, well_name: str, payload: dict):
    """Save edited well data sent from the frontend.

    Expected payload:
    - Records format: { "data": [ {"DEPTH": 1234.5, "WELL_NAME": "Well-1", "DPHI": 12.3, ...}, ... ] }
    - Columnar format: { "data": {"DEPTH": [1234.5, ...], "DPHI": [12.3, ...]} }

    If `WELL_NAME` column is missing, it will be set to the path parameter `well_name`.
    The endpoint will convert the payload to a pandas DataFrame and call
    `Project.update_data` which performs upserts on curve data.
    """
    if not isinstance(payload, dict) or "data" not in payload:
        raise HTTPException(
            status_code=400, detail="Payload must be a dict with a 'data' key"
        )

    data = payload.get("data")
    if not isinstance(data, (list, dict)):
        raise HTTPException(
            status_code=400,
            detail="'data' must be a list of row objects or a dict of column arrays",
        )

    try:
        # Convert to DataFrame
        df = pd.DataFrame(data)

        # Accept case-insensitive depth and well name column names
        # Find depth column (DEPTH, depth, Depth, etc.)
        depth_col = next((c for c in df.columns if str(c).lower() == "depth"), None)
        if not depth_col:
            raise HTTPException(
                status_code=400,
                detail="Each row must include a 'DEPTH' (case-insensitive) field",
            )

        # Normalize to uppercase 'DEPTH' for internal processing
        if depth_col != "DEPTH":
            df = df.rename(columns={depth_col: "DEPTH"})

        # Ensure WELL_NAME present for Project.update_data; accept case-insensitive and normalize
        well_col = next((c for c in df.columns if str(c).lower() == "well_name"), None)
        if well_col and well_col != "WELL_NAME":
            df = df.rename(columns={well_col: "WELL_NAME"})
        if "WELL_NAME" not in df.columns:
            df["WELL_NAME"] = well_name

        # Cast DEPTH to numeric
        df["DEPTH"] = pd.to_numeric(df["DEPTH"], errors="coerce")
        if df["DEPTH"].isna().any():
            # return which rows failed (up to first 5) to help debugging
            bad_idx = df[df["DEPTH"].isna()].index.tolist()[:5]
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Some DEPTH values could not be parsed as numbers. Failed row indices: {bad_idx}"
                ),
            )

        if is_demo_mode():
            for wn, wdf in df.groupby("WELL_NAME"):
                _ephemeral_wells.setdefault(project_id, {})[str(wn)] = wdf.copy()
                _merged_data_cache[f"{project_id}_{wn}_0.16"] = (
                    time.time(),
                    wdf.copy(),
                )
            return {
                "message": "Well data saved to ephemeral demo session",
                "rows": len(df),
                "wells_updated": int(df["WELL_NAME"].nunique()),
                "ephemeral": True,
            }

        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            # Use Project.update_data which groups by WELL_NAME and upserts per well
            proj.update_data(df, group_by="WELL_NAME")
            # Persist changes
            proj.save()

        # Invalidate cache for updated wells
        wells_updated = df["WELL_NAME"].unique()
        for wn in wells_updated:
            invalidate_well_cache(project_id=project_id, well_name=str(wn))

        return {
            "message": "Well data saved",
            "rows": len(df),
            "wells_updated": len(wells_updated),
        }

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save well data: {e}"
        ) from e


@router.get(
    "/projects/{project_id}/wells/{well_name}/data",
    summary="Get top-to-bottom well data",
)
def get_well_data(
    project_id: int, well_name: str, include_ancillary: bool = False
) -> Any:
    """Return the full well data (curve logs) as a JSON array of rows.

    Each row is a dict mapping column names to values.
    Uses optimized data retrieval and faster JSON serialization.
    """
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)

            # Use optimized method if available
            try:
                df = proj.get_well_data_optimized(
                    resolve_db_well_name(project_id, well_name)
                )
            except AttributeError:
                df = proj.get_well_data(resolve_db_well_name(project_id, well_name))

            if df.empty:
                return []

            df = df.reset_index(drop=True)
            # Fast JSON serialization via Pydantic return annotation
            records = dataframe_to_records(df)

            if include_ancillary:
                well = proj.get_well(resolve_db_well_name(project_id, well_name))
                tops_df = well.get_formation_tops()
                contacts_df = well.get_fluid_contacts()
                pressure_df = well.get_pressure_tests()
                core_raw = well.get_core_data()
                tops = (
                    tops_df.astype(object)
                    .where(pd.notna(tops_df), None)
                    .to_dict(orient="records")
                    if not tops_df.empty
                    else []
                )
                contacts = (
                    contacts_df.to_dict(orient="records")
                    if not contacts_df.empty
                    else []
                )
                pressure = (
                    pressure_df.to_dict(orient="records")
                    if not pressure_df.empty
                    else []
                )
                core_samples = []
                for name, s in core_raw.items():
                    measurements = []
                    if hasattr(s.get("measurements"), "to_dict"):
                        measurements = s.get("measurements").to_dict(orient="records")
                    # Flatten common point measurements onto the sample so the frontend RCA
                    # table can surface them directly (porosity/permeability/grain density).
                    meas_by_prop = {}
                    for m in measurements:
                        prop = str(
                            m.get("property") or m.get("property_name") or ""
                        ).upper()
                        if prop and m.get("value") is not None:
                            meas_by_prop[prop] = m.get("value")
                    sample_entry = {
                        "sample_name": name,
                        "depth": s.get("depth"),
                        "facies": s.get("facies"),
                        "drying_method": s.get("drying_method"),
                        "description": s.get("description"),
                        "remark": s.get("remark"),
                        "measurements": measurements,
                    }
                    # Canonical flattened keys (first match wins).
                    _flatten_map = {
                        "porosity": ("CPORE", "POR", "POROSITY"),
                        "permeability": ("CPERM", "PERM", "PERMEABILITY"),
                        "permeability_vertical": ("CPERMV",),
                        "grain_density": ("CGRAIN_DENSITY", "RHOMA", "RHOG"),
                        "sw": ("CSAT_WATER",),
                        "so": ("CSAT_OIL",),
                        "qv": ("QV", "QV_CORE"),
                        "m": ("M_CORE",),
                        "n": ("N_CORE",),
                    }
                    for flat_key, prop_names in _flatten_map.items():
                        for pn in prop_names:
                            if pn in meas_by_prop:
                                sample_entry[flat_key] = meas_by_prop[pn]
                                break
                    core_samples.append(sample_entry)

                return {
                    "data": records,
                    "formation_tops": tops,
                    "fluid_contacts": contacts,
                    "pressure_tests": pressure,
                    "perforations": (
                        well.get_perforations().to_dict(orient="records")
                        if not well.get_perforations().empty
                        else []
                    ),
                    "hole_sections": (
                        well.get_hole_sections().to_dict(orient="records")
                        if not well.get_hole_sections().empty
                        else []
                    ),
                    "core_samples": core_samples,
                }

            return records
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to get well data: {e}"
        ) from e


def _sanitize_for_json(obj):
    """Recursively sanitize an object to be JSON serializable.

    Converts NaN, Inf, -Inf to None and handles nested structures.
    """
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    elif isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, set)):
        return [_sanitize_for_json(item) for item in obj]
    elif isinstance(obj, np.ndarray):
        return [_sanitize_for_json(item) for item in obj.tolist()]
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, (np.floating, np.integer)):
        # Handle numpy types
        if isinstance(obj, np.floating) and (np.isnan(obj) or np.isinf(obj)):
            return None
        return obj.item() if hasattr(obj, "item") else obj
    return obj


def _series_to_py_list(series: pd.Series) -> list:
    """Convert a pandas Series to a native Python list with NaN/Inf mapped to None."""
    if pd.api.types.is_bool_dtype(series):
        return [None if pd.isna(x) else bool(x) for x in series.tolist()]
    elif pd.api.types.is_numeric_dtype(series):
        arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
        finite = np.isfinite(arr)
        py_vals = arr.tolist()
        return [py_vals[i] if finite[i] else None for i in range(len(py_vals))]
    elif pd.api.types.is_datetime64_any_dtype(series):
        s = series.dt.strftime("%Y-%m-%dT%H:%M:%S")
        return [None if pd.isna(x) else str(x) for x in s.tolist()]
    else:
        out = []
        for x in series.tolist():
            if isinstance(x, (list, tuple, dict, set, np.ndarray)):
                out.append(_sanitize_for_json(x))
            elif pd.isna(x):
                out.append(None)
            else:
                out.append(_sanitize_for_json(x) if isinstance(x, np.generic) else x)
        return out


def dataframe_to_columnar(df: pd.DataFrame) -> Dict[str, Any]:
    """Convert a DataFrame into a compact columnar JSON structure."""
    if df is None or df.empty:
        return {"columns": [], "data": {}, "row_count": 0}
    cols = [str(c) for c in df.columns]
    data = {col: _series_to_py_list(df[col]) for col in cols}
    return {"columns": cols, "data": data, "row_count": len(df)}


def dataframe_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert a DataFrame into a list of row dicts with NaN/Inf sanitized to None."""
    if df is None or df.empty:
        return []
    cols = [str(c) for c in df.columns]
    col_lists = [_series_to_py_list(df[col]) for col in cols]
    return [dict(zip(cols, row, strict=False)) for row in zip(*col_lists, strict=False)]


def filter_merged_dataframe(
    df: pd.DataFrame,
    min_depth: Optional[float] = None,
    max_depth: Optional[float] = None,
    zones: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Filter a merged well DataFrame by depth interval and/or zone names."""
    if df is None or df.empty:
        return pd.DataFrame()

    filtered = df
    if "DEPTH" in filtered.columns:
        if min_depth is not None:
            filtered = filtered[filtered["DEPTH"] >= float(min_depth)]
        if max_depth is not None:
            filtered = filtered[filtered["DEPTH"] <= float(max_depth)]

    if zones:
        valid_zones = [str(z).strip() for z in zones if str(z).strip()]
        if valid_zones and "ZONES" in filtered.columns:
            filtered = filtered[filtered["ZONES"].astype(str).isin(valid_zones)]

    return filtered.reset_index(drop=True)


def _compute_tvd_from_survey(
    md_values: np.ndarray,
    surveys_df: Optional[pd.DataFrame],
) -> Optional[np.ndarray]:
    """Compute TVD along md_values from directional survey minimum curvature (or survey TVD column).
    Returns None if no valid survey with >= 2 stations is available (never assumes TVD == MD).
    """
    if (
        len(md_values) == 0
        or surveys_df is None
        or not isinstance(surveys_df, pd.DataFrame)
        or surveys_df.empty
    ):
        return None

    col_map = {str(c).lower(): c for c in surveys_df.columns}
    md_c = col_map.get("md") or col_map.get("depth")
    inc_c = col_map.get("inc") or col_map.get("incl") or col_map.get("inclination")
    azi_c = col_map.get("azim") or col_map.get("azi") or col_map.get("azimuth")
    tvd_c = col_map.get("tvd")

    if md_c and tvd_c and surveys_df[tvd_c].notna().sum() >= 2:
        s_sub = (
            pd.DataFrame(
                {
                    "md": pd.to_numeric(surveys_df[md_c], errors="coerce"),
                    "tvd": pd.to_numeric(surveys_df[tvd_c], errors="coerce"),
                }
            )
            .dropna()
            .sort_values("md")
            .drop_duplicates(subset=["md"], keep="last")
        )
        if len(s_sub) >= 2:
            # Shared rules: surface tie-in, linear, extrapolate below last station
            return interpolate_tvd_on_md(
                md_values,
                s_sub["md"].to_numpy(dtype=float),
                s_sub["tvd"].to_numpy(dtype=float),
            )

    if md_c and inc_c and azi_c:
        mds, tvds, incs = survey_tvd_stations(
            surveys_df[md_c], surveys_df[inc_c], surveys_df[azi_c]
        )
        if len(mds) >= 2:
            return interpolate_tvd_on_md(md_values, mds, tvds, incs)

    return None


def _get_merged_dataframe_sync(
    project_id: int,
    well_name: str,
    tolerance: Optional[float] = 0.16,
) -> pd.DataFrame:
    """Retrieve or compute the merged well DataFrame with in-memory TTL caching."""
    tol = float(tolerance) if tolerance is not None else 0.16
    cache_key = f"{project_id}_{well_name}_{tol}"
    now = time.time()
    w_tok = _safe_cache_token(well_name)

    inv_ts = 0.0
    mem_ts = 0.0
    mem_pkl_path = _SHARED_CACHE_DIR / f"mem_{project_id}_{w_tok}.pkl"
    try:
        for stamp_p in (
            _SHARED_CACHE_DIR / f"inv_{project_id}_{w_tok}.stamp",
            _SHARED_CACHE_DIR / f"inv_{project_id}__all.stamp",
            _SHARED_CACHE_DIR / "inv_global.stamp",
        ):
            if stamp_p.exists():
                # Read the `time.time()` float written into the stamp file instead of
                # `st_mtime`, because Windows NTFS `st_mtime` can be ahead of `time.time()`
                # by up to ~15 ms and falsely evict immediately-restored cache entries.
                try:
                    stamp_val = float(stamp_p.read_text(encoding="utf-8").strip())
                except Exception:
                    stamp_val = stamp_p.stat().st_mtime
                inv_ts = max(inv_ts, stamp_val)
        if mem_pkl_path.exists():
            mem_ts = mem_pkl_path.stat().st_mtime
    except Exception:
        pass

    inv_ts = max(inv_ts, _redis_get_invalidation_ts(project_id, w_tok))

    cached_entry = _merged_cache_get(cache_key)
    if cached_entry is not None:
        cached_ts, cached_df = cached_entry
        if (
            cached_ts >= inv_ts
            and cached_ts >= mem_ts
            and (is_demo_mode() or (now - cached_ts < _cache_ttl))
        ):
            return Config.canonicalize_dataframe(cached_df.copy())
        with _merged_cache_lock:
            _merged_data_cache.pop(cache_key, None)

    if mem_ts > inv_ts and (is_demo_mode() or (now - mem_ts < _cache_ttl)):
        try:
            with open(mem_pkl_path, "rb") as fh:
                shared_df = pickle.load(fh)
            if isinstance(shared_df, pd.DataFrame) and not shared_df.empty:
                canonical_shared = Config.canonicalize_dataframe(shared_df)
                _merged_cache_put(cache_key, mem_ts, canonical_shared)
                return canonical_shared.copy()
        except Exception as exc:
            _CACHE_LOG.debug("Shared well cache pickle read failed: %s", exc)

    eph_df = _ephemeral_wells.get(project_id, {}).get(well_name)
    if eph_df is not None:
        from quick_pp.las_handler import consolidate_offgrid_sparse_rows

        canonical_eph = Config.canonicalize_dataframe(
            consolidate_offgrid_sparse_rows(eph_df)
        )
        _merged_cache_put(cache_key, now, canonical_eph.copy())
        return canonical_eph.copy()

    def _normalize_df_depth(dframe):
        """Optimize depth normalization with minimal copying."""
        if dframe is None or dframe.empty:
            return None
        if "depth" in dframe.columns:
            d = dframe
        else:
            d = dframe.copy()
            d.columns = [c.lower() for c in d.columns]
            if "depth" not in d.columns:
                candidate = next(
                    (c for c in d.columns if "depth" in c or c in ("md", "tvd")),
                    None,
                )
                if candidate:
                    d = d.rename(columns={candidate: "depth"})

        if "depth" not in d.columns:
            return None

        d["depth"] = pd.to_numeric(d["depth"], errors="coerce")
        d = d.dropna(subset=["depth"]) if not d.empty else d
        return d

    with _merge_locks_guard:
        key_lock = _merge_locks.setdefault(cache_key, threading.Lock())

    with key_lock:
        # Double-check cache after acquiring per-well lock
        cached_entry = _merged_cache_get(cache_key)
        if cached_entry is not None:
            cached_ts, cached_df = cached_entry
            if (
                cached_ts >= inv_ts
                and cached_ts >= mem_ts
                and (is_demo_mode() or (now - cached_ts < _cache_ttl))
            ):
                return Config.canonicalize_dataframe(cached_df.copy())

        try:
            db_well_name = resolve_db_well_name(project_id, well_name)
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                try:
                    df = proj.get_well_data_optimized(db_well_name)
                except AttributeError:
                    df = proj.get_well_data(db_well_name)
                if df.empty:
                    return pd.DataFrame()

                well = proj.get_well(db_well_name)
                well_header_data = (
                    dict(well.header_data) if isinstance(well.header_data, dict) else {}
                )
                well_config_data = (
                    dict(well._orm_well.config_data)
                    if well._orm_well and isinstance(well._orm_well.config_data, dict)
                    else {}
                )
                well_depth_uom = (
                    (well._orm_well.depth_uom if well._orm_well else None)
                    or getattr(well, "depth_uom", None)
                    or "m"
                )
                raw_tops_df = well.get_formation_tops()
                raw_contacts_df = well.get_fluid_contacts()
                raw_pressure_df = well.get_pressure_tests()
                try:
                    raw_surveys_df = well.get_well_surveys()
                except Exception:
                    raw_surveys_df = pd.DataFrame()
                rca_rows = session.execute(
                    text("""
                        SELECT cs.depth, cs.sample_name, cs.facies, UPPER(cm.property_name) AS prop, cm.value
                        FROM core_samples cs
                        LEFT JOIN core_measurements cm
                          ON cm.sample_id = cs.sample_id
                         AND cm.value IS NOT NULL
                         AND UPPER(cm.property_name) IN ('POR', 'CPORE', 'POROSITY', 'PERM', 'CPERM', 'PERMEABILITY')
                        WHERE cs.well_id = :wid
                          AND (cm.measurement_id IS NOT NULL OR (cs.facies IS NOT NULL AND TRIM(cs.facies) != ''))
                        ORDER BY cs.depth
                    """),
                    {"wid": well.well_id},
                ).fetchall()

            # Database session is now closed; perform CPU/DataFrame merging outside DB pool
            df = df.reset_index(drop=True)
            df.columns = [c.lower() for c in df.columns]
            if "depth" not in df.columns:
                candidate = next(
                    (c for c in df.columns if "depth" in c or c in ("md", "tvd")),
                    None,
                )
                if candidate:
                    df = df.rename(columns={candidate: "depth"})

            if "depth" not in df.columns:
                raise ValueError("No depth column found in well data")

            df["depth"] = pd.to_numeric(df["depth"], errors="coerce")
            df = df.dropna(subset=["depth"])
            df = df.sort_values("depth").reset_index(drop=True)
            from quick_pp.las_handler import consolidate_offgrid_sparse_rows

            df = consolidate_offgrid_sparse_rows(df, depth_col="depth")

            tops_df = _normalize_df_depth(raw_tops_df)
            contacts_df = _normalize_df_depth(raw_contacts_df)
            pressure_df = _normalize_df_depth(
                raw_pressure_df.drop(columns=["test_id"], errors="ignore")
                if isinstance(raw_pressure_df, pd.DataFrame)
                else raw_pressure_df
            )

            def _prefixed(dframe, prefix):
                if dframe is None or dframe.empty:
                    return None
                cols_to_rename = [c for c in dframe.columns if c != "depth"]
                rename_map = {c: f"{prefix}{c}" for c in cols_to_rename}
                return (
                    dframe.rename(columns=rename_map)
                    .sort_values("depth")
                    .reset_index(drop=True)
                )

            tops_p = _prefixed(tops_df, "top_")
            contacts_p = _prefixed(contacts_df, "contact_")
            pressure_p = _prefixed(pressure_df, "pressure_")

            merged = df
            log_depths = merged["depth"].to_numpy(dtype=float)
            n_log = len(log_depths)

            def _map_discrete_to_single_nearest_row(
                disc_df: pd.DataFrame, max_tol: float
            ) -> Dict[str, List[Any]]:
                cols = [c for c in disc_df.columns if c != "depth"]
                out_cols: Dict[str, List[Any]] = {c: [np.nan] * n_log for c in cols}
                if n_log == 0 or disc_df.empty or not cols:
                    return out_cols
                best_dist_at_idx: Dict[int, float] = {}
                for _, d_row in disc_df.iterrows():
                    try:
                        d_val = float(d_row["depth"])
                    except (TypeError, ValueError):
                        continue
                    if not np.isfinite(d_val):
                        continue
                    pos = int(np.searchsorted(log_depths, d_val))
                    best_idx = -1
                    best_dist = float("inf")
                    for cand in (pos - 1, pos):
                        if 0 <= cand < n_log:
                            dist = abs(float(log_depths[cand]) - d_val)
                            if dist < best_dist:
                                best_dist = dist
                                best_idx = cand
                    if best_idx < 0 or best_dist > max_tol:
                        continue
                    prev_dist = best_dist_at_idx.get(best_idx, float("inf"))
                    if best_dist <= prev_dist:
                        best_dist_at_idx[best_idx] = best_dist
                        for c in cols:
                            val = d_row[c]
                            out_cols[c][best_idx] = val if pd.notna(val) else np.nan
                return out_cols

            if tops_p is not None and not tops_p.empty:
                mapped_tops = _map_discrete_to_single_nearest_row(tops_p, tol)
                for c, vals in mapped_tops.items():
                    target_c = f"{c}_top" if c in merged.columns else c
                    merged[target_c] = vals
                if "top_name" in tops_p.columns:
                    # Deduplicate co-depth tops deterministically (prefer specific unit/sandstone over broad group)
                    def _top_specificity(name_val: Any) -> tuple:
                        s = str(name_val or "").strip()
                        sl = s.lower()
                        has_res_kw = any(
                            k in sl
                            for k in ("sand", "member", "unit", "tuff", "clay", "silt")
                        )
                        return (1 if has_res_kw else 0, len(s), s)

                    top_merge_cols = ["depth", "top_name"]
                    for opt_col in ("top_fault_block", "top_pressure_system"):
                        if opt_col in tops_p.columns:
                            top_merge_cols.append(opt_col)
                    tops_zone_df = (
                        tops_p[top_merge_cols]
                        .dropna(subset=["depth", "top_name"])
                        .copy()
                    )
                    if not tops_zone_df.empty:
                        tops_zone_df["_spec"] = tops_zone_df["top_name"].map(
                            _top_specificity
                        )
                        tops_zone_df = (
                            tops_zone_df.sort_values(["depth", "_spec"])
                            .drop_duplicates(subset=["depth"], keep="last")
                            .drop(columns=["_spec"])
                            .reset_index(drop=True)
                        )
                        z_merged = pd.merge_asof(
                            merged[["depth"]],
                            tops_zone_df,
                            on="depth",
                            direction="backward",
                        )
                        merged["zones"] = z_merged["top_name"].ffill()
                        # Map fault_block & pressure_system strictly from each sample's active top
                        # interval (no blind ffill so untagged markers do not inherit upstream values).
                        if (
                            "top_fault_block" in z_merged.columns
                            and z_merged["top_fault_block"].notna().any()
                        ):
                            merged["fault_block"] = z_merged["top_fault_block"]
                        if (
                            "top_pressure_system" in z_merged.columns
                            and z_merged["top_pressure_system"].notna().any()
                        ):
                            merged["pressure_system"] = z_merged["top_pressure_system"]
                elif "top_name" in merged.columns:
                    merged["zones"] = merged["top_name"].ffill()

            if contacts_p is not None and not contacts_p.empty:
                mapped_contacts = _map_discrete_to_single_nearest_row(contacts_p, tol)
                for c, vals in mapped_contacts.items():
                    target_c = f"{c}_contact" if c in merged.columns else c
                    merged[target_c] = vals

            if pressure_p is not None and not pressure_p.empty:
                mapped_pressure = _map_discrete_to_single_nearest_row(pressure_p, tol)
                for c, vals in mapped_pressure.items():
                    target_c = f"{c}_pressure" if c in merged.columns else c
                    merged[target_c] = vals

            core_rows_by_depth: Dict[float, Dict[str, Any]] = {}
            for dval, sname, facies_raw, prop_up, raw_val in rca_rows:
                if dval is None:
                    continue
                try:
                    d_float = float(dval)
                except (TypeError, ValueError):
                    continue
                row_entry = core_rows_by_depth.setdefault(
                    d_float,
                    {"depth": d_float, "core_sample_name": sname},
                )
                if facies_raw is not None:
                    f_str = str(facies_raw).strip()
                    if (
                        f_str
                        and f_str.lower() not in ("nan", "none")
                        and "core_facies" not in row_entry
                    ):
                        row_entry["core_facies"] = f_str
                if raw_val is not None:
                    try:
                        val = float(raw_val)
                    except (TypeError, ValueError):
                        val = None
                    if val is not None:
                        if (
                            prop_up in ("POR", "CPORE", "POROSITY")
                            and "cpore" not in row_entry
                        ):
                            row_entry["cpore"] = val / 100.0 if val > 1.0 else val
                        elif (
                            prop_up in ("PERM", "CPERM", "PERMEABILITY")
                            and "cperm" not in row_entry
                        ):
                            row_entry["cperm"] = val

            # Clean up any legacy merge_asof duplicate core values across consecutive log rows
            # jointly as a (cpore, cperm) plug pair BEFORE overlaying discrete core_samples
            # so LAS-imported core curves remain deduplicated even when SCAL/RCA rows also exist.
            has_cp = "cpore" in merged.columns
            has_ck = "cperm" in merged.columns
            if (has_cp or has_ck) and n_log > 1:
                cp_vals = (
                    pd.to_numeric(merged["cpore"], errors="coerce").to_numpy(
                        dtype=float
                    )
                    if has_cp
                    else np.full(n_log, np.nan)
                )
                ck_vals = (
                    pd.to_numeric(merged["cperm"], errors="coerce").to_numpy(
                        dtype=float
                    )
                    if has_ck
                    else np.full(n_log, np.nan)
                )
                cp_clean = cp_vals.copy()
                ck_clean = ck_vals.copy()

                def _same_val_or_both_nan(a: float, b: float) -> bool:
                    a_fin = bool(np.isfinite(a))
                    b_fin = bool(np.isfinite(b))
                    if not a_fin and not b_fin:
                        return True
                    if a_fin != b_fin:
                        return False
                    return abs(a - b) <= 1e-6

                i = 0
                while i < n_log:
                    if not np.isfinite(cp_vals[i]) and not np.isfinite(ck_vals[i]):
                        i += 1
                        continue
                    j = i + 1
                    while (
                        j < n_log
                        and (np.isfinite(cp_vals[j]) or np.isfinite(ck_vals[j]))
                        and _same_val_or_both_nan(cp_vals[j], cp_vals[i])
                        and _same_val_or_both_nan(ck_vals[j], ck_vals[i])
                        and abs(log_depths[j] - log_depths[j - 1]) <= 0.35
                    ):
                        j += 1
                    run_len = j - i
                    if 2 <= run_len <= 4:
                        keep_idx = i + (run_len // 2)
                        for k in range(i, j):
                            if k != keep_idx:
                                cp_clean[k] = np.nan
                                ck_clean[k] = np.nan
                    i = j
                if has_cp:
                    merged["cpore"] = cp_clean
                if has_ck:
                    merged["cperm"] = ck_clean

            if core_rows_by_depth:
                core_df = (
                    pd.DataFrame(list(core_rows_by_depth.values()))
                    .sort_values("depth")
                    .reset_index(drop=True)
                )
                mapped_core = _map_discrete_to_single_nearest_row(
                    core_df, max(tol, 0.5)
                )
                if "core_sample_name" in mapped_core:
                    merged["core_sample_name"] = mapped_core["core_sample_name"]
                if "core_facies" in mapped_core:
                    merged["core_facies"] = mapped_core["core_facies"]
                for c_col in ("cpore", "cperm"):
                    if c_col in mapped_core:
                        s_mapped = pd.Series(
                            mapped_core[c_col], index=merged.index, dtype=float
                        )
                        if s_mapped.notna().any():
                            # Overlay discrete core_samples/SCAL measurements onto existing
                            # LAS-imported CPORE/CPERM curves rather than erasing LAS plugs
                            # when only a subset of plugs (e.g. SCAL) exists in core_samples.
                            if c_col in merged.columns:
                                existing_s = pd.to_numeric(
                                    merged[c_col], errors="coerce"
                                )
                                merged[c_col] = s_mapped.combine_first(existing_s)
                            else:
                                merged[c_col] = s_mapped

            # Resolve TVD and TVDSS (= TVD - DF_elevation) from curves or directional survey (never assume TVD == MD)
            from quick_pp.las_handler import (
                extract_well_df_elevation,
            )

            eph_hdr = _ephemeral_well_headers.get(
                (project_id, well_name)
            ) or _ephemeral_well_headers.get((project_id, db_well_name))
            if isinstance(eph_hdr, dict):
                well_header_data = {**well_header_data, **eph_hdr}
            df_elev_val = float(
                extract_well_df_elevation(
                    well_header_data,
                    well_config_data,
                    target_depth_uom=well_depth_uom,
                )
                or 0.0
            )

            has_valid_tvd = (
                "tvd" in merged.columns
                and pd.to_numeric(merged["tvd"], errors="coerce").notna().sum() >= 2
            )
            if not has_valid_tvd:
                for tvd_alias in ("dept_tvd", "depth_tvd"):
                    if tvd_alias in merged.columns:
                        s_alias = pd.to_numeric(merged[tvd_alias], errors="coerce")
                        if s_alias.notna().sum() >= 2:
                            merged["tvd"] = s_alias
                            has_valid_tvd = True
                            break

            has_valid_tvdss = (
                "tvdss" in merged.columns
                and pd.to_numeric(merged["tvdss"], errors="coerce").notna().sum() >= 2
            )
            if not has_valid_tvdss:
                for tvdss_alias in ("dept_tvdss", "depth_tvdss", "tvd_ss"):
                    if tvdss_alias in merged.columns:
                        s_alias = pd.to_numeric(merged[tvdss_alias], errors="coerce")
                        if s_alias.notna().sum() >= 2:
                            merged["tvdss"] = s_alias
                            has_valid_tvdss = True
                            break
            if has_valid_tvdss:
                s_tvdss_chk = pd.to_numeric(merged["tvdss"], errors="coerce")
                if (s_tvdss_chk.dropna() < 0).mean() > 0.8:
                    merged["tvdss"] = -s_tvdss_chk

            if has_valid_tvd:
                s_tvd_chk = pd.to_numeric(merged["tvd"], errors="coerce")
                if (s_tvd_chk.dropna() < 0).mean() > 0.8:
                    # Stored TVD is negative-down (commonly derived before sign normalization
                    # from negative-convention subsea TVDSS). Prefer survey TVD, then positive
                    # TVDSS + DF elevation, else negate to positive-down.
                    tvd_from_survey = (
                        _compute_tvd_from_survey(
                            merged["depth"].to_numpy(dtype=float), raw_surveys_df
                        )
                        if isinstance(raw_surveys_df, pd.DataFrame)
                        and not raw_surveys_df.empty
                        else None
                    )
                    if (
                        tvd_from_survey is not None
                        and np.isfinite(tvd_from_survey).sum() >= 2
                    ):
                        merged["tvd"] = tvd_from_survey
                    elif has_valid_tvdss:
                        merged["tvd"] = (
                            pd.to_numeric(merged["tvdss"], errors="coerce")
                            + df_elev_val
                        )
                    else:
                        merged["tvd"] = -s_tvd_chk

            tvd_has_gaps = (
                not has_valid_tvd
                or pd.to_numeric(merged["tvd"], errors="coerce").isna().any()
            )
            if (
                tvd_has_gaps
                and isinstance(raw_surveys_df, pd.DataFrame)
                and not raw_surveys_df.empty
            ):
                tvd_from_survey = _compute_tvd_from_survey(
                    merged["depth"].to_numpy(dtype=float), raw_surveys_df
                )
                if (
                    tvd_from_survey is not None
                    and np.isfinite(tvd_from_survey).sum() >= 2
                ):
                    survey_tvd_s = pd.Series(
                        tvd_from_survey, index=merged.index, dtype=float
                    )
                    if has_valid_tvd:
                        existing_tvd_s = pd.to_numeric(merged["tvd"], errors="coerce")
                        merged["tvd"] = existing_tvd_s.combine_first(survey_tvd_s)
                    else:
                        merged["tvd"] = survey_tvd_s
                        has_valid_tvd = True

            if has_valid_tvdss:
                tvdss_num = pd.to_numeric(merged["tvdss"], errors="coerce")
                if not has_valid_tvd:
                    merged["tvd"] = tvdss_num + df_elev_val
                    has_valid_tvd = True
                else:
                    tvd_num = pd.to_numeric(merged["tvd"], errors="coerce")
                    if tvd_num.isna().any():
                        merged["tvd"] = tvd_num.combine_first(tvdss_num + df_elev_val)

            if has_valid_tvd:
                tvd_num = pd.to_numeric(merged["tvd"], errors="coerce")
                if not has_valid_tvdss:
                    merged["tvdss"] = tvd_num - df_elev_val
                    has_valid_tvdss = True
                else:
                    tvdss_num = pd.to_numeric(merged["tvdss"], errors="coerce")
                    if tvdss_num.isna().any():
                        merged["tvdss"] = tvdss_num.combine_first(tvd_num - df_elev_val)

            merged = merged.replace([np.inf, -np.inf], np.nan)
            merged.columns = [c.upper() for c in merged.columns]
            merged = Config.canonicalize_dataframe(merged)

            _merged_cache_put(cache_key, time.time(), merged.copy())
            return merged
        except ValueError as e:
            raise ValueError(str(e)) from e
        except Exception as e:
            raise Exception(f"Failed to produce merged data: {e}") from e


def _compute_merged_data_sync(
    project_id: int,
    well_name: str,
    tolerance: Optional[float] = 0.16,
) -> list:
    """Compute merged well data synchronously (helper function)."""
    merged = _get_merged_dataframe_sync(project_id, well_name, tolerance=tolerance)
    return dataframe_to_records(merged)


@router.get(
    "/projects/{project_id}/wells/{well_name}/merged",
    summary="Get merged well data directly in columnar or records format",
)
def get_merged_well_data(
    project_id: int,
    well_name: str,
    tolerance: float = Query(0.16, description="Merge depth tolerance"),
    format: str = Query(
        "columnar", description="Output format: 'columnar' or 'records'"
    ),
    min_depth: Optional[float] = Query(None, description="Minimum depth filter"),
    max_depth: Optional[float] = Query(None, description="Maximum depth filter"),
    zones: Optional[str] = Query(
        None, description="Comma-separated zone names to filter"
    ),
) -> Any:
    """Return merged well curve and ancillary data directly with in-memory caching and optional depth/zone filtering."""
    try:
        merged = _get_merged_dataframe_sync(project_id, well_name, tolerance=tolerance)
        zone_list = (
            [z.strip() for z in zones.split(",") if z.strip()] if zones else None
        )
        filtered = filter_merged_dataframe(
            merged, min_depth=min_depth, max_depth=max_depth, zones=zone_list
        )
        if format.lower() == "records":
            return dataframe_to_records(filtered)
        return dataframe_to_columnar(filtered)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to get merged well data: {e}"
        ) from e


@router.post(
    "/projects/{project_id}/wells/{well_name}/merged/generate",
    summary="Compute merged data synchronously",
)
def initiate_merged_data_generation(
    project_id: int,
    well_name: str,
    tolerance: Optional[float] = 0.16,
    async_task: bool = False,
) -> Dict[str, Any]:
    """Compute merged well data and return immediately."""
    try:
        result = _compute_merged_data_sync(project_id, well_name, tolerance)
        return {"task_id": "sync", "status": "success", "result": result}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        logging.getLogger(__name__).exception(
            "Failed to initiate merged data generation: %s", e
        )
        raise HTTPException(
            status_code=500,
            detail=f"Failed to initiate merged data generation: {e}",
        ) from e


@router.post("/cache/clear", summary="Clear merged data cache")
def clear_merged_cache(
    project_id: Optional[int] = None, well_name: Optional[str] = None
):
    """Clear the merged data cache.

    If project_id and well_name are provided, clears only that specific cache entry.
    Otherwise, clears the entire cache.
    """
    cleared = invalidate_well_cache(project_id=project_id, well_name=well_name)
    if project_id is not None and well_name is not None:
        return {
            "message": f"Cleared cache for well {well_name}",
            "entries_cleared": cleared,
        }
    return {"message": "Cleared entire merged data cache", "entries_cleared": cleared}


@router.get("/cache/stats", summary="Get cache statistics")
def get_cache_stats():
    """Get statistics about the merged data cache."""
    return {
        "cache_size": len(_merged_data_cache),
        "cache_ttl_seconds": _cache_ttl,
        "cached_wells": list({k.rsplit("_", 1)[0] for k in _merged_data_cache.keys()}),
    }


def _load_project_fluid_systems(project_id: int) -> Optional[pd.DataFrame]:
    """Stored project-level fluid systems for handover export (None on failure)."""
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            return proj.get_fluid_systems(include_tops_systems=False)
    except Exception as e:
        logger.debug(f"Could not load fluid systems for project {project_id}: {e}")
        return None


def _load_project_electrical_zones(project_id: int) -> Optional[pd.DataFrame]:
    """Stored project-level electrical zone parameters for handover export (None on failure)."""
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            return proj.get_electrical_zones(include_tops_zones=False)
    except Exception as e:
        logger.debug(f"Could not load electrical zones for project {project_id}: {e}")
        return None


def _collect_project_handover_bundles(
    project_id: int,
    well_names_filter: Optional[List[str]] = None,
) -> tuple[str, str, List[Dict[str, Any]], Dict[str, Any]]:
    """Gather project metadata, project-level multi-well config, and per-well handover dictionaries (including ephemeral/cached live edits)."""
    from quick_pp.app.backend.services import workspace as ws_service
    from quick_pp.handover import collect_well_handover_dict

    _ephemeral_well_configs = getattr(ws_service, "_ephemeral_well_configs", {})
    _ephemeral_project_module_params = getattr(
        ws_service, "_ephemeral_project_module_params", {}
    )
    _module_params_key = getattr(
        ws_service, "MODULE_PARAMS_CONFIG_KEY", "module_params"
    )

    if project_id in _demo_deleted_projects:
        raise ValueError(f"Project {project_id} not found")

    allowed = (
        {str(w).strip() for w in well_names_filter if str(w).strip()}
        if well_names_filter
        else None
    )
    deleted_w_set = _demo_deleted_wells.get(project_id, set())
    renamed_w_map = _demo_well_renames.get(project_id, {})

    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=project_id)
        ovr = _demo_project_overrides.get(project_id, {})
        proj_name = ovr.get("name", proj.name)
        proj_desc = ovr.get("description", proj.description or "")
        proj_cfg: Dict[str, Any] = dict(
            getattr(proj._orm_project, "config_data", None) or {}
        )
        # Merge saved volumetric_params / volumetric_summary from project ancillary data
        try:
            anc_data = (
                proj.get_project_ancillary_data()
                if hasattr(proj, "get_project_ancillary_data")
                else {}
            )
            if isinstance(anc_data, dict):
                for vol_k in ("volumetric_params", "volumetric_summary"):
                    if vol_k in anc_data and vol_k not in proj_cfg:
                        proj_cfg[vol_k] = anc_data[vol_k]
        except Exception:
            pass
        eph_proj_cfg = _ephemeral_well_configs.get((project_id, "__PROJECT__"))
        if isinstance(eph_proj_cfg, dict):
            proj_cfg.update(eph_proj_cfg)
        eph_proj_mp = _ephemeral_project_module_params.get(project_id)
        if isinstance(eph_proj_mp, dict) and eph_proj_mp:
            existing_mp = (
                dict(proj_cfg.get(_module_params_key))
                if isinstance(proj_cfg.get(_module_params_key), dict)
                else {}
            )
            existing_mp.update(eph_proj_mp)
            proj_cfg[_module_params_key] = existing_mp

        wells_bundle: List[Dict[str, Any]] = []
        seen_names = set()

        target_wells: List[Tuple[int, str, str]] = []
        well_id_to_curr_name: Dict[int, str] = {}
        for orm_well in proj._orm_project.wells:
            curr_name = renamed_w_map.get(orm_well.name, orm_well.name)
            if orm_well.name in deleted_w_set or curr_name in deleted_w_set:
                continue
            if allowed and curr_name not in allowed and orm_well.name not in allowed:
                continue
            seen_names.add(curr_name)
            target_wells.append((orm_well.well_id, orm_well.name, curr_name))
            well_id_to_curr_name[int(orm_well.well_id)] = curr_name

        # Export CalcRun and ParameterSet provenance ledger for the project and exported wells
        try:
            exported_wids = set(well_id_to_curr_name.keys())
            run_rows = (
                session.query(db_models.CalcRun)
                .filter(db_models.CalcRun.project_id == project_id)
                .order_by(db_models.CalcRun.ts_utc.asc())
                .all()
            )
            exported_runs: List[Dict[str, Any]] = []
            for r in run_rows:
                if r.well_id is not None and int(r.well_id) not in exported_wids:
                    continue
                exported_runs.append(
                    {
                        "run_id": r.run_id,
                        "well_name": (
                            well_id_to_curr_name.get(int(r.well_id))
                            if r.well_id is not None
                            else None
                        ),
                        "triggered_by": r.triggered_by,
                        "agent_tool_call_id": r.agent_tool_call_id,
                        "ts_utc": (
                            r.ts_utc.isoformat()
                            if hasattr(r.ts_utc, "isoformat")
                            else str(r.ts_utc)
                        ),
                        "module": r.module,
                        "method": r.method,
                        "ssot_anchor": r.ssot_anchor,
                        "params_resolved": r.params_resolved or {},
                        "input_curve_hashes": r.input_curve_hashes or {},
                        "output_curve_names": r.output_curve_names or [],
                        "seed": r.seed,
                        "code_version": r.code_version,
                        "git_sha": r.git_sha,
                        "qc_summary": r.qc_summary or {},
                        "warnings": r.warnings or [],
                        "override_metadata": r.override_metadata,
                    }
                )
            ps_rows = (
                session.query(db_models.ParameterSet)
                .filter(db_models.ParameterSet.project_id == project_id)
                .order_by(db_models.ParameterSet.ts_utc.asc())
                .all()
            )
            exported_param_sets: List[Dict[str, Any]] = []
            for ps in ps_rows:
                if ps.well_id is not None and int(ps.well_id) not in exported_wids:
                    continue
                exported_param_sets.append(
                    {
                        "well_name": (
                            well_id_to_curr_name.get(int(ps.well_id))
                            if ps.well_id is not None
                            else None
                        ),
                        "module": ps.module,
                        "version": int(ps.version or 1),
                        "params_json": ps.params_json or {},
                        "origin": ps.origin or "user",
                        "triggered_by": ps.triggered_by or "api",
                        "calc_run_id": ps.calc_run_id,
                        "ts_utc": (
                            ps.ts_utc.isoformat()
                            if hasattr(ps.ts_utc, "isoformat")
                            else str(ps.ts_utc)
                        ),
                        "comment": ps.comment,
                    }
                )
            if exported_runs:
                proj_cfg["calc_runs"] = exported_runs
            if exported_param_sets:
                proj_cfg["parameter_sets"] = exported_param_sets
        except Exception as exc_prov:
            logger.debug(
                "Could not collect CalcRun/ParameterSet provenance for project %s: %s",
                project_id,
                exc_prov,
            )

    # Release the outer DB session BEFORE spawning worker threads that check out
    # their own sessions to prevent pool self-deadlocks under concurrent exports.
    def _fetch_well_bundle(w_info: Tuple[int, str, str]) -> Dict[str, Any]:
        w_id, orig_n, curr_n = w_info
        live_df = None
        eph_entry = _ephemeral_wells.get(project_id, {}).get(curr_n)
        if isinstance(eph_entry, pd.DataFrame):
            live_df = eph_entry
        elif isinstance(eph_entry, dict) and isinstance(
            eph_entry.get("data"), pd.DataFrame
        ):
            live_df = eph_entry["data"]
        else:
            try:
                live_df = _get_merged_dataframe_sync(project_id, curr_n)
            except Exception:
                live_df = None

        eph_w_cfg = _ephemeral_well_configs.get(
            (project_id, curr_n)
        ) or _ephemeral_well_configs.get((project_id, orig_n))
        eph_w_hdr = _ephemeral_well_headers.get(
            (project_id, curr_n)
        ) or _ephemeral_well_headers.get((project_id, orig_n))
        with get_db() as w_session:
            well_obj = db_objects.Well(w_session, well_id=w_id)
            b_dict = collect_well_handover_dict(
                well_obj,
                override_df=live_df,
                override_config=eph_w_cfg if isinstance(eph_w_cfg, dict) else None,
            )
            if isinstance(eph_w_hdr, dict) and eph_w_hdr:
                merged_h = dict(b_dict.get("header") or {})
                merged_h.update(eph_w_hdr)
                b_dict["header"] = merged_h
            b_dict["name"] = curr_n
            # Live parameter/header edits that are not persisted yet (used by GATE-09)
            b_dict["has_unsaved_edits"] = bool(
                (isinstance(eph_w_cfg, dict) and eph_w_cfg)
                or (isinstance(eph_w_hdr, dict) and eph_w_hdr)
            )
            b_dict["updated_at"] = str(
                getattr(well_obj._orm_well, "updated_at", "") or ""
            )
            return b_dict

    if len(target_wells) > 1:
        max_w = min(4, len(target_wells), os.cpu_count() or 2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as pool:
            wells_bundle = list(pool.map(_fetch_well_bundle, target_wells))
    elif len(target_wells) == 1:
        wells_bundle = [_fetch_well_bundle(target_wells[0])]
    else:
        wells_bundle = []

    # Include any purely ephemeral uploaded wells in demo mode
    for eph_name, eph_val in _ephemeral_wells.get(project_id, {}).items():
        if eph_name in seen_names or eph_name in deleted_w_set:
            continue
        if allowed and eph_name not in allowed:
            continue
        eph_df = (
            eph_val
            if isinstance(eph_val, pd.DataFrame)
            else eph_val.get("data", pd.DataFrame())
            if isinstance(eph_val, dict)
            else pd.DataFrame()
        )
        eph_hdr = (
            eph_val.get("header", {})
            if isinstance(eph_val, dict) and isinstance(eph_val.get("header"), dict)
            else {}
        )
        eph_cfg = _ephemeral_well_configs.get((project_id, eph_name)) or (
            eph_val.get("config", {})
            if isinstance(eph_val, dict) and isinstance(eph_val.get("config"), dict)
            else {}
        )
        wells_bundle.append(
            {
                "name": eph_name,
                "uwi": eph_name,
                "depth_uom": "m",
                "header": eph_hdr,
                "config": eph_cfg,
                "data": eph_df,
                "formation_tops": pd.DataFrame(
                    columns=["name", "depth", "fault_block", "pressure_system"]
                ),
                "fluid_contacts": pd.DataFrame(columns=["name", "depth"]),
                "perforations": pd.DataFrame(
                    columns=[
                        "name",
                        "top",
                        "bottom",
                        "description",
                        *[c[0] for c in db_models.PERFORATION_TEST_COLUMNS],
                    ]
                ),
                "hole_sections": pd.DataFrame(
                    columns=[
                        "name",
                        "top",
                        "bottom",
                        "bit_size",
                        "mud_type",
                        "mud_weight",
                        "mud_salinity",
                        "rmf",
                        "rmf_temp",
                        "bht",
                        "bht_depth",
                        "rm",
                        "rm_temp",
                        "rmc",
                        "rmc_temp",
                        "filtrate_density",
                        "kcl_pct",
                        "barite",
                    ]
                ),
                "mud_gas_peaks": pd.DataFrame(
                    columns=[
                        "name",
                        "depth",
                        "depth_bottom",
                        "tgas",
                        "c1",
                        "c2",
                        "c3",
                        "ic4",
                        "nc4",
                        "c4",
                        "ic5",
                        "nc5",
                        "c5",
                        "remarks",
                    ]
                ),
                "well_surveys": pd.DataFrame(columns=["md", "inc", "azim"]),
                "pressure_tests": pd.DataFrame(
                    columns=[
                        "depth",
                        "pressure",
                        "pressure_uom",
                        "mobility",
                        "permeability",
                        "temperature",
                        "temperature_uom",
                        "remarks",
                        "tvdss",
                        "fluid_type",
                        "test_quality",
                        "zone",
                        "qc_source",
                        "qc_reason",
                    ]
                ),
                "core_data": {},
                "scal_pc": [],
                "relperm_conditions": [],
            }
        )

    return proj_name, proj_desc, wells_bundle, proj_cfg


@router.get(
    "/projects/{project_id}/export",
    summary="Export Petrophysical Handover Package (.zip) for Techlog / Geolog / IP / Petrel",
)
def export_project_handover(
    project_id: int,
    well_name: Optional[str] = Query(
        None, description="Optional single well name to export"
    ),
    wells: Optional[str] = Query(
        None, description="Optional comma-separated list of well names to export"
    ),
    include_las: bool = Query(True, description="Include LAS 2.0 files"),
    include_excel: bool = Query(
        True, description="Include multi-tab Master Excel Workbook (.xlsx)"
    ),
):
    """Build and stream a standardized Petrophysical Handover Package (.zip)."""
    from quick_pp.handover import _sanitize_name, build_handover_archive_bytes

    try:
        filter_list: Optional[List[str]] = None
        if well_name:
            filter_list = [well_name]
        elif wells:
            filter_list = [w.strip() for w in wells.split(",") if w.strip()]

        proj_name, proj_desc, wells_bundle, proj_cfg = (
            _collect_project_handover_bundles(
                project_id=project_id, well_names_filter=filter_list
            )
        )
        if not wells_bundle:
            raise ValueError("No matching wells found to export.")

        bundle_title = (
            f"{proj_name}_{well_name}"
            if well_name and len(wells_bundle) == 1
            else proj_name
        )
        zip_bytes = build_handover_archive_bytes(
            project_name=bundle_title,
            project_description=proj_desc,
            wells_bundle=wells_bundle,
            include_las=include_las,
            include_excel=include_excel,
            project_config=proj_cfg,
            fluid_systems=_load_project_fluid_systems(project_id),
            electrical_zones=_load_project_electrical_zones(project_id),
        )
        filename = f"{_sanitize_name(bundle_title)}_Handover.zip"
        return ZipStreamingResponse(
            io.BytesIO(zip_bytes),
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(len(zip_bytes)),
            },
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to export handover package: {e}"
        ) from e


def _count_project_wells(project_id: int) -> Optional[int]:
    """Count current (non-deleted, renamed-aware) wells in a project, incl. demo uploads."""
    deleted = _demo_deleted_wells.get(project_id, set())
    renamed = _demo_well_renames.get(project_id, {})
    names: List[str] = []
    try:
        with get_db() as session:
            names = [
                str(w.name)
                for w in session.query(db_models.Well).filter(
                    db_models.Well.project_id == project_id
                )
            ]
    except Exception as exc:
        logger.debug(f"Could not count project wells: {exc}")
    current = {
        renamed.get(n, n)
        for n in names
        if n not in deleted and renamed.get(n, n) not in deleted
    }
    current |= {n for n in _ephemeral_wells.get(project_id, {}) if n not in deleted}
    return len(current) or None


def _apply_export_scope(
    opts: Any, project_id: int, filter_list: Optional[List[str]], n_exported: int
) -> None:
    """Set ``opts.scope`` / ``opts.project_well_count`` from the well filter."""
    total = _count_project_wells(project_id)
    opts.project_well_count = total if total is not None else n_exported
    opts.scope = (
        "wells"
        if filter_list and n_exported < (opts.project_well_count or 0)
        else "project"
    )


def _package_filename(proj_name: str, profile: str) -> str:
    import datetime as _dt

    from quick_pp.handover import PACKAGE_ROOT_SUFFIX, _sanitize_name

    suffix = PACKAGE_ROOT_SUFFIX.get(profile, "Handover")
    stamp = _dt.date.today().isoformat()
    return f"{_sanitize_name(proj_name)}_{suffix}_{stamp}.zip"


def _persist_project_deliverables_config(
    project_id: int, patch: Dict[str, Any]
) -> bool:
    """Persist deliverable export settings into `projects.config_data['deliverables']`."""
    from sqlalchemy.orm.attributes import flag_modified

    from quick_pp.app.backend.services.workspace import _ephemeral_well_configs

    clean_patch = _sanitize_for_json(patch)
    if not isinstance(clean_patch, dict) or not clean_patch:
        return False

    persisted = False
    if not is_demo_mode():
        try:
            with get_db() as session:
                proj = session.get(db_models.Project, project_id)
                if proj is not None:
                    cfg = (
                        dict(proj.config_data)
                        if isinstance(proj.config_data, dict)
                        else {}
                    )
                    deliv = (
                        dict(cfg.get("deliverables"))
                        if isinstance(cfg.get("deliverables"), dict)
                        else {}
                    )
                    deliv.update(clean_patch)
                    cfg["deliverables"] = _sanitize_for_json(deliv)
                    explicit_b = parse_explicit_basis(clean_patch.get("poro_sat_basis"))
                    if explicit_b is not None:
                        cfg["poro_sat_basis"] = explicit_b
                        cfg["deliverables"]["poro_sat_basis"] = explicit_b
                    proj.config_data = cfg
                    flag_modified(proj, "config_data")
                    session.add(proj)
                    persisted = True
        except Exception as exc:
            logger.debug(f"Could not persist project deliverables config: {exc}")
            persisted = False

    if not persisted:
        eph_key = (project_id, "__PROJECT__")
        cur_eph = dict(_ephemeral_well_configs.get(eph_key) or {})
        deliv = (
            dict(cur_eph.get("deliverables"))
            if isinstance(cur_eph.get("deliverables"), dict)
            else {}
        )
        deliv.update(clean_patch)
        cur_eph["deliverables"] = deliv
        explicit_b = parse_explicit_basis(clean_patch.get("poro_sat_basis"))
        if explicit_b is not None:
            cur_eph["poro_sat_basis"] = explicit_b
            cur_eph["deliverables"]["poro_sat_basis"] = explicit_b
        _ephemeral_well_configs[eph_key] = cur_eph

    return persisted


def _parse_deliverables_options(payload: Dict[str, Any]):
    """Convert incoming JSON payload into a normalized `DeliverablesOptions` instance."""
    from quick_pp.deliverables import DeliverablesOptions

    raw_satnum = payload.get("satnum_mapping")
    satnum_map: Optional[Dict[int, int]] = None
    if isinstance(raw_satnum, dict) and raw_satnum:
        satnum_map = {}
        for k, v in raw_satnum.items():
            try:
                satnum_map[int(float(k))] = int(float(v))
            except (TypeError, ValueError):
                continue

    raw_rock = payload.get("rock_compressibility")
    rock_comp = (
        [r for r in raw_rock if isinstance(r, dict)]
        if isinstance(raw_rock, list)
        else None
    )

    raw_dst = payload.get("dst_well_tests")
    dst_tests = (
        [d for d in raw_dst if isinstance(d, dict)]
        if isinstance(raw_dst, list)
        else None
    )

    cell_sz = payload.get("cell_size", 2.0)
    try:
        cell_sz_f: Optional[float] = float(cell_sz) if cell_sz is not None else 2.0
    except (TypeError, ValueError):
        cell_sz_f = 2.0

    try:
        omega_f = float(payload.get("perm_omega", 0.33))
    except (TypeError, ValueError):
        omega_f = 0.33

    return DeliverablesOptions(
        profile=str(payload.get("profile") or "full_handover"),
        unit_system=str(payload.get("unit_system") or "FIELD"),
        tvdss_sign=str(payload.get("tvdss_sign") or "positive_down"),
        simulator=str(payload.get("simulator") or "eclipse"),
        curve_set=str(payload.get("curve_set") or "auto"),
        poro_sat_basis=str(payload.get("poro_sat_basis") or "auto"),
        include_las=bool(payload.get("include_las", True)),
        include_raw_logs=bool(payload.get("include_raw_logs", True)),
        include_excel=bool(payload.get("include_excel", True)),
        include_blocked_logs=bool(payload.get("include_blocked_logs", True)),
        include_qc_plots=bool(payload.get("include_qc_plots", True)),
        include_uncertainty_scenarios=bool(
            payload.get("include_uncertainty_scenarios", True)
        ),
        include_resource_assessment=bool(
            payload.get("include_resource_assessment", True)
        ),
        prms_classification=str(payload.get("prms_classification") or "CONTINGENT"),
        prms_subclass=str(payload.get("prms_subclass") or ""),
        cell_size=cell_sz_f,
        perm_upscale_method=str(payload.get("perm_upscale_method") or "geometric"),
        perm_omega=omega_f,
        satnum_mapping=satnum_map,
        rock_compressibility=rock_comp,
        dst_well_tests=dst_tests,
    )


@router.post(
    "/projects/{project_id}/export/preflight",
    summary="Run Pre-Flight Subsurface Gate Checks before Static/Dynamic Deliverables Export",
)
def preflight_project_deliverables(
    project_id: int,
    payload: Optional[Dict[str, Any]] = None,
):
    """Evaluate all 8 pre-flight gate checks, detected RTs/SATNUMs, EQUIL compartments, and Static-Dynamic reconciliation."""
    from quick_pp.deliverables import (
        build_dynamic_model_deliverables,
        build_resource_assessment_deliverables,
        build_rt_to_satnum_mapping,
        build_static_model_deliverables,
        resolve_deliverables_context,
        run_preflight_validation,
    )

    body = dict(payload or {})
    try:
        raw_wells = body.get("wells")
        filter_list: Optional[List[str]] = None
        if isinstance(raw_wells, list) and raw_wells:
            filter_list = [str(w).strip() for w in raw_wells if str(w).strip()]
        elif isinstance(raw_wells, str) and raw_wells.strip():
            filter_list = [w.strip() for w in raw_wells.split(",") if w.strip()]

        proj_name, proj_desc, wells_bundle, proj_cfg = (
            _collect_project_handover_bundles(
                project_id=project_id, well_names_filter=filter_list
            )
        )
        if not wells_bundle:
            raise ValueError("No matching wells found for pre-flight check.")

        opts = _parse_deliverables_options(body)
        _apply_export_scope(opts, project_id, filter_list, len(wells_bundle))
        # Skip PNG generation during fast pre-flight preview
        opts.include_qc_plots = False

        ctx = resolve_deliverables_context(
            project_name=proj_name,
            project_description=proj_desc,
            wells_bundle=wells_bundle,
            project_config=proj_cfg,
            options=opts,
        )
        satnum_map, _ = build_rt_to_satnum_mapping(ctx)
        static_bundle = build_static_model_deliverables(ctx, satnum_map=satnum_map)
        dynamic_bundle = build_dynamic_model_deliverables(
            ctx, shf_df=static_bundle.shf_table_df
        )
        report = run_preflight_validation(ctx, static_bundle, dynamic_bundle)
        resource_bundle = build_resource_assessment_deliverables(
            ctx, static_bundle, dynamic_bundle
        )

        return _sanitize_for_json(
            {
                "project_id": project_id,
                "project_name": proj_name,
                "wells_count": len(ctx.wells),
                "well_names": [w.name for w in ctx.wells],
                "scope": opts.scope,
                "project_well_count": opts.project_well_count,
                "unit_system": ctx.units.unit_system,
                "tvdss_sign": ctx.units.tvdss_sign,
                "poro_sat_basis": ctx.poro_sat_basis,
                "basis_contract_banner": ctx.basis_contract_banner,
                "satnum_map": {
                    str(k): int(v) for k, v in dynamic_bundle.satnum_map.items()
                },
                "rt_satnum_rows": dynamic_bundle.rt_satnum_df.replace(
                    {np.nan: None}
                ).to_dict(orient="records"),
                "equil_compartments": dynamic_bundle.equil_df.replace(
                    {np.nan: None}
                ).to_dict(orient="records"),
                "rock_compressibility": dynamic_bundle.rock_comp_df.replace(
                    {np.nan: None}
                ).to_dict(orient="records"),
                "prms_readiness": resource_bundle.readiness_dict(),
                "saved_deliverables_config": ctx.deliverables_config,
                "validation": report.to_dict(),
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to run deliverables pre-flight: {e}"
        ) from e


@router.post(
    "/projects/{project_id}/export/deliverables",
    summary="Export Static, Dynamic, or Full Subsurface Model Deliverables (.zip)",
)
def export_project_deliverables(
    project_id: int,
    payload: Optional[Dict[str, Any]] = None,
):
    """Build and stream profile-specific Static / Dynamic / Full deliverables package (.zip) and persist settings."""
    from quick_pp.handover import build_handover_archive_bytes

    body = dict(payload or {})
    try:
        raw_wells = body.get("wells")
        filter_list: Optional[List[str]] = None
        if isinstance(raw_wells, list) and raw_wells:
            filter_list = [str(w).strip() for w in raw_wells if str(w).strip()]
        elif isinstance(raw_wells, str) and raw_wells.strip():
            filter_list = [w.strip() for w in raw_wells.split(",") if w.strip()]

        opts = _parse_deliverables_options(body)
        if body.get("persist_settings", True):
            persist_patch: Dict[str, Any] = {
                "unit_system": opts.unit_system,
                "tvdss_sign": opts.tvdss_sign,
                "simulator": opts.simulator,
                "poro_sat_basis": opts.poro_sat_basis,
                "curve_set": opts.curve_set,
                "cell_size": opts.cell_size,
                "prms_classification": opts.prms_classification,
                "prms_subclass": opts.prms_subclass,
            }
            if opts.satnum_mapping is not None:
                persist_patch["satnum_mapping"] = {
                    str(k): int(v) for k, v in opts.satnum_mapping.items()
                }
            if opts.rock_compressibility is not None:
                persist_patch["rock_compressibility"] = opts.rock_compressibility
            if opts.dst_well_tests is not None:
                persist_patch["dst_well_tests"] = opts.dst_well_tests
            _persist_project_deliverables_config(project_id, persist_patch)

        proj_name, proj_desc, wells_bundle, proj_cfg = (
            _collect_project_handover_bundles(
                project_id=project_id, well_names_filter=filter_list
            )
        )
        if not wells_bundle:
            raise ValueError("No matching wells found to export.")
        _apply_export_scope(opts, project_id, filter_list, len(wells_bundle))

        zip_bytes = build_handover_archive_bytes(
            project_name=proj_name,
            project_description=proj_desc,
            wells_bundle=wells_bundle,
            include_las=opts.include_las,
            include_excel=opts.include_excel,
            project_config=proj_cfg,
            options=opts,
            fluid_systems=_load_project_fluid_systems(project_id),
            electrical_zones=_load_project_electrical_zones(project_id),
        )
        filename = _package_filename(proj_name, opts.normalized_profile())
        return ZipStreamingResponse(
            io.BytesIO(zip_bytes),
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(len(zip_bytes)),
            },
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to export deliverables package: {e}"
        ) from e


@router.get(
    "/projects/{project_id}/wells/{well_name}/export_las",
    summary="Export evaluated well logs and CPI parameters as a LAS 2.0 file",
)
def export_well_las_endpoint(project_id: int, well_name: str):
    """Stream a single well's continuous curves and CPI parameters as a LAS 2.0 file."""
    from quick_pp.handover import _assign_zones_from_tops, _sanitize_name
    from quick_pp.las_handler import export_to_las_string

    try:
        _, _, wells_bundle, _ = _collect_project_handover_bundles(
            project_id=project_id, well_names_filter=[well_name]
        )
        if not wells_bundle:
            raise ValueError(f"Well '{well_name}' not found in project {project_id}")

        w = wells_bundle[0]
        w_df: pd.DataFrame = w["data"]
        if w_df is None or w_df.empty:
            raise ValueError(f"Well '{well_name}' has no log data to export")

        tops_df: pd.DataFrame = w["formation_tops"]
        if not tops_df.empty and (
            "ZONES" not in w_df.columns or w_df["ZONES"].isna().all()
        ):
            w_df = w_df.copy()
            w_df["ZONES"] = _assign_zones_from_tops(
                pd.to_numeric(w_df["DEPTH"], errors="coerce").to_numpy(dtype=float),
                tops_df,
            )

        las_content = export_to_las_string(
            well_data=w_df,
            well_name=w["name"],
            uwi=w["uwi"],
            depth_uom=w["depth_uom"],
            parameters=w["config"],
            well_header=w.get("header"),
        )
        filename = f"{_sanitize_name(w['name'])}.las"
        return Response(
            content=las_content.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
            },
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to export LAS file: {e}"
        ) from e


@router.post(
    "/projects/import-handover/inspect",
    summary="Inspect a Petrophysical Handover Package (.zip) before ingestion",
)
def inspect_handover_package_endpoint(file: UploadFile = File(...)):
    """Inspect an uploaded Petrophysical Handover Package (.zip) and return metadata preview."""
    from sqlalchemy import func

    from quick_pp.handover import inspect_handover_archive

    try:
        content = file.file.read()
        preview = inspect_handover_archive(content)
        base_name = str(preview.get("project_name") or "Imported_Project").strip()
        preview["project_name"] = base_name
        with get_db() as session:
            existing_names_lower = {
                str(n).strip().lower()
                for (n,) in session.query(db_models.Project.name).all()
                if n is not None
            }
            existing = (
                session.query(db_models.Project)
                .filter(func.lower(db_models.Project.name) == base_name.lower())
                .first()
            )
            preview["is_duplicate_name"] = bool(existing)
            if existing:
                candidate = f"{base_name}_Imported"
                suffix = 2
                while candidate.lower() in existing_names_lower:
                    candidate = f"{base_name}_Imported_{suffix}"
                    suffix += 1
                preview["suggested_name"] = candidate
            else:
                preview["suggested_name"] = base_name
        return preview
    except Exception as e:
        logger.exception("Failed to inspect handover package")
        raise HTTPException(
            status_code=400, detail=f"Invalid handover package: {e}"
        ) from e


@router.post(
    "/projects/import-handover/commit",
    summary="Ingest a Petrophysical Handover Package (.zip) into database",
)
def commit_handover_package_endpoint(
    request: Request,
    file: UploadFile = File(...),
    project_name: Optional[str] = Form(None),
    project_id: Optional[int] = Form(None),
    overwrite_existing: bool = Form(True),
):
    """Import a complete Petrophysical Handover Package (.zip) into database."""
    if is_demo_mode():
        raise HTTPException(
            status_code=403,
            detail="Importing full database handover archives is disabled in the read-only live demo.",
        )
    from quick_pp.handover import import_handover_archive

    try:
        current_user = get_current_user_optional(request)
        user_id = int(current_user["user_id"]) if current_user else None
        cleaned_name = (
            project_name.strip()
            if isinstance(project_name, str) and project_name.strip()
            else None
        )
        content = file.file.read()
        with get_db() as session:
            res = import_handover_archive(
                db_session=session,
                zip_source=content,
                target_project_name=cleaned_name,
                target_project_id=project_id,
                created_by_user_id=user_id,
                overwrite_existing_wells=overwrite_existing,
            )
            if res.get("project_id") is not None:
                invalidate_well_cache(project_id=int(res["project_id"]))
            return res
    except Exception as e:
        logger.exception("Failed to import handover package")
        raise HTTPException(
            status_code=500, detail=f"Failed to import handover package: {e}"
        ) from e
