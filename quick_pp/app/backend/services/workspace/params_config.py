"""Workspace compute submodule: params_config."""

from typing import (
    Any,
    Dict,
    List,
    Optional,
)

import numpy as np
from fastapi import (
    APIRouter,
    HTTPException,
)
from sqlalchemy.orm.attributes import flag_modified

from quick_pp.app.backend.services.database import (
    _ephemeral_well_headers,
    _ephemeral_wells,
    _sanitize_for_json,
    invalidate_well_cache,
    reset_demo_project_state,
    resolve_db_well_name,
)
from quick_pp.app.backend.utils.auth import is_demo_mode
from quick_pp.app.backend.utils.db import get_db
from quick_pp.database import models as db_models
from quick_pp.las_handler import extract_las_metadata

from ._common import (
    MODULE_PARAMS_CONFIG_KEY,
    _ephemeral_project_module_params,
    _ephemeral_well_configs,
    _find_well_orm,
    _load_project_module_params,
    _merge_module_params,
)
from ._schemas import (
    WorkspaceModuleParamsEntry,
    WorkspaceModuleParamsRequest,
    WorkspaceWellConfigRequest,
)

router = APIRouter()


@router.post(
    "/wells/{well_name}/config",
    summary="Save per-well persistent configuration such as working top/bottom depth interval",
)
@router.patch(
    "/wells/{well_name}/config",
    include_in_schema=False,
)
def workspace_update_well_config(
    project_id: int, well_name: str, req: WorkspaceWellConfigRequest
) -> Dict[str, Any]:
    """Persist working top and bottom focus depth (and optional well config/header keys) for a specific well."""
    try:
        cfg_updates: Dict[str, Any] = {}
        if req.clear_focus_depth:
            cfg_updates["focus_min_depth"] = None
            cfg_updates["focus_max_depth"] = None
        else:
            if req.focus_min_depth is not None or req.focus_max_depth is not None:
                cfg_updates["focus_min_depth"] = req.focus_min_depth
                cfg_updates["focus_max_depth"] = req.focus_max_depth
        if req.extra:
            cfg_updates.update(req.extra)

        clean_header_updates: Dict[str, Any] = {}
        if req.header and isinstance(req.header, dict):
            for hk, hv in req.header.items():
                if hk in ("raw_well_header", "raw_parameters"):
                    continue
                if (
                    hk in ("mud_filtrate_salinity", "mud_filtrate_density")
                    and hv is not None
                ):
                    try:
                        hv = float(hv)
                    except (TypeError, ValueError) as e:
                        raise HTTPException(
                            status_code=422,
                            detail=f"{hk} must be a positive number with valid units.",
                        ) from e
                    invalid = not np.isfinite(hv) or (
                        hv < 0 if hk == "mud_filtrate_salinity" else hv <= 0
                    )
                    if invalid:
                        requirement = (
                            "non-negative"
                            if hk == "mud_filtrate_salinity"
                            else "positive"
                        )
                        raise HTTPException(
                            status_code=422,
                            detail=f"{hk} must be a {requirement} number with valid units.",
                        )
                clean_header_updates[hk] = hv
            cfg_updates.update(clean_header_updates)
            curr_eph_hdr = dict(
                _ephemeral_well_headers.get((project_id, well_name), {})
            )
            curr_eph_hdr.update(clean_header_updates)
            _ephemeral_well_headers[(project_id, well_name)] = curr_eph_hdr

        well_keys = {well_name, resolve_db_well_name(project_id, well_name)}
        eph = dict(_ephemeral_well_configs.get((project_id, well_name), {}))
        eph.update(cfg_updates)

        saved_cfg = dict(eph)
        saved_hdr = dict(_ephemeral_well_headers.get((project_id, well_name), {}))
        persisted = False
        if not is_demo_mode():
            with get_db() as session:
                well_orm = _find_well_orm(session, project_id, well_name)
                if well_orm:
                    well_keys.add(well_orm.name)
                    current_cfg = (
                        dict(well_orm.config_data)
                        if isinstance(well_orm.config_data, dict)
                        else {}
                    )
                    current_cfg.update(cfg_updates)
                    if req.clear_focus_depth:
                        current_cfg.pop("focus_min_depth", None)
                        current_cfg.pop("focus_max_depth", None)
                    well_orm.config_data = _sanitize_for_json(current_cfg)
                    flag_modified(well_orm, "config_data")

                    if clean_header_updates:
                        current_hdr = (
                            dict(well_orm.header_data)
                            if isinstance(well_orm.header_data, dict)
                            else {}
                        )
                        current_hdr.update(clean_header_updates)
                        ovr = (
                            dict(current_hdr.get("header_overrides"))
                            if isinstance(current_hdr.get("header_overrides"), dict)
                            else {}
                        )
                        ovr.update(clean_header_updates)
                        current_hdr["header_overrides"] = ovr
                        if isinstance(current_hdr.get("well_metadata"), dict):
                            wm = dict(current_hdr["well_metadata"])
                            wm.update(clean_header_updates)
                            current_hdr["well_metadata"] = wm
                        if clean_header_updates.get("uwi"):
                            well_orm.uwi = str(clean_header_updates["uwi"]).strip()
                        well_orm.header_data = _sanitize_for_json(current_hdr)
                        flag_modified(well_orm, "header_data")
                        saved_hdr = dict(
                            extract_las_metadata(
                                well_orm.header_data, fallback_well_name=well_name
                            )
                        )
                        saved_hdr.update(ovr)

                    session.add(well_orm)
                    session.flush()
                    saved_cfg = current_cfg
                    persisted = True

        if persisted:
            # Drop persisted keys from ephemeral cache so DB remains the source of truth
            for w_key in well_keys:
                existing_eph = _ephemeral_well_configs.get((project_id, w_key))
                if existing_eph:
                    cleaned_eph = dict(existing_eph)
                    for ck in cfg_updates:
                        cleaned_eph.pop(ck, None)
                    if cleaned_eph:
                        _ephemeral_well_configs[(project_id, w_key)] = cleaned_eph
                    else:
                        _ephemeral_well_configs.pop((project_id, w_key), None)
        else:
            for w_key in well_keys:
                existing_eph = dict(
                    _ephemeral_well_configs.get((project_id, w_key), {})
                )
                existing_eph.update(cfg_updates)
                _ephemeral_well_configs[(project_id, w_key)] = existing_eph

        if clean_header_updates:
            invalidate_well_cache(project_id=project_id, well_name=well_name)

        return _sanitize_for_json(
            {
                "project_id": project_id,
                "well_name": well_name,
                "config": saved_cfg,
                "header": saved_hdr,
                "saved": True,
                "persisted": persisted,
                "demo_mode": is_demo_mode(),
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to update well configuration: {e}"
        ) from e


def _extract_well_override_updates_from_entries(
    entries: List[WorkspaceModuleParamsEntry],
) -> Dict[str, Any]:
    """Extract canonical well-level manual override fields from saved module parameter entries."""
    updates: Dict[str, Any] = {}
    for entry in entries:
        module = str(entry.module or "").strip()
        params = entry.params if isinstance(entry.params, dict) else {}
        if module == "litho-poro":
            litho_p = (
                params.get("litho") if isinstance(params.get("litho"), dict) else {}
            )
            if isinstance(litho_p.get("manualOverrides"), list):
                updates["litho_manual_overrides"] = list(litho_p["manualOverrides"])
            elif isinstance(params.get("manualOverrides"), list):
                updates["litho_manual_overrides"] = list(params["manualOverrides"])
            if isinstance(litho_p.get("bypassManualOverrides"), bool):
                updates["litho_bypass_manual_overrides"] = litho_p[
                    "bypassManualOverrides"
                ]
            elif isinstance(params.get("bypassManualOverrides"), bool):
                updates["litho_bypass_manual_overrides"] = params[
                    "bypassManualOverrides"
                ]
        elif module == "saturation":
            if isinstance(params.get("manualOverrides"), list):
                updates["saturation_manual_overrides"] = list(params["manualOverrides"])
            if isinstance(params.get("bypassManualOverrides"), bool):
                updates["saturation_bypass_manual_overrides"] = params[
                    "bypassManualOverrides"
                ]
    return updates


@router.post(
    "/wells/{well_name}/module_params",
    summary="Persist single-well module parameters keyed by the active zone / depth selection",
)
def workspace_save_module_params(
    project_id: int, well_name: str, req: WorkspaceModuleParamsRequest
) -> Dict[str, Any]:
    """Store parameter snapshots per module and per selection (zones or depth interval) in well config."""
    try:
        if not req.entries:
            return {"well_name": well_name, "module_params": {}, "saved": False}

        well_keys = {well_name, resolve_db_well_name(project_id, well_name)}
        override_updates = _extract_well_override_updates_from_entries(req.entries)
        merged: Dict[str, Any] = {}
        persisted = False
        if not is_demo_mode():
            with get_db() as session:
                well_orm = _find_well_orm(session, project_id, well_name)
                if well_orm:
                    well_keys.add(well_orm.name)
                    current_cfg = (
                        dict(well_orm.config_data)
                        if isinstance(well_orm.config_data, dict)
                        else {}
                    )
                    merged = _merge_module_params(
                        current_cfg.get(MODULE_PARAMS_CONFIG_KEY), req.entries
                    )
                    current_cfg[MODULE_PARAMS_CONFIG_KEY] = merged
                    if override_updates:
                        current_cfg.update(override_updates)
                    well_orm.config_data = _sanitize_for_json(current_cfg)
                    flag_modified(well_orm, "config_data")
                    session.add(well_orm)
                    persisted = True
            # Drop any stale ephemeral copy so DB remains the source of truth on reload
            if persisted:
                drop_keys = {MODULE_PARAMS_CONFIG_KEY, *override_updates.keys()}
                for w_key in well_keys:
                    eph = _ephemeral_well_configs.get((project_id, w_key))
                    if eph and any(dk in eph for dk in drop_keys):
                        eph = dict(eph)
                        for dk in drop_keys:
                            eph.pop(dk, None)
                        if eph:
                            _ephemeral_well_configs[(project_id, w_key)] = eph
                        else:
                            _ephemeral_well_configs.pop((project_id, w_key), None)

        if not persisted:
            # Demo mode or ephemeral (uploaded) well: keep in session memory only
            base: Any = None
            for w_key in well_keys:
                eph = _ephemeral_well_configs.get((project_id, w_key)) or {}
                if isinstance(eph.get(MODULE_PARAMS_CONFIG_KEY), dict):
                    base = eph[MODULE_PARAMS_CONFIG_KEY]
                    break
            merged = _merge_module_params(base, req.entries)
            for w_key in well_keys:
                eph = dict(_ephemeral_well_configs.get((project_id, w_key), {}))
                eph[MODULE_PARAMS_CONFIG_KEY] = merged
                if override_updates:
                    eph.update(override_updates)
                _ephemeral_well_configs[(project_id, w_key)] = eph

        return _sanitize_for_json(
            {
                "well_name": well_name,
                "module_params": merged,
                "saved": True,
                "persisted": persisted,
                "demo_mode": is_demo_mode(),
            }
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save module parameters: {e}"
        ) from e


@router.get(
    "/core_exclusions",
    summary="Get project-level manual core-point exclusions",
)
def workspace_get_core_exclusions(project_id: int) -> Dict[str, Any]:
    from .rock_typing import get_core_exclusions

    return get_core_exclusions(project_id)


@router.put(
    "/core_exclusions",
    summary="Replace project-level manual core-point exclusions",
)
def workspace_put_core_exclusions(
    project_id: int, payload: Dict[str, Any]
) -> Dict[str, Any]:
    from .rock_typing import put_core_exclusions

    return put_core_exclusions(project_id, payload)


@router.get(
    "/module_params",
    summary="Get project-level (multi-well) module parameters keyed by zone selection",
)
def workspace_get_project_module_params(project_id: int) -> Dict[str, Any]:
    """Return saved multi-well module parameters stored in the project config."""
    mp, from_db = _load_project_module_params(project_id)
    return _sanitize_for_json(
        {
            "project_id": project_id,
            "module_params": mp,
            "persisted": from_db,
        }
    )


@router.post(
    "/module_params",
    summary="Persist project-level (multi-well) module parameters keyed by zone selection",
)
def workspace_save_project_module_params(
    project_id: int, req: WorkspaceModuleParamsRequest
) -> Dict[str, Any]:
    """Merge multi-well module parameter snapshots into `projects.config_data.module_params`."""
    try:
        if not req.entries:
            mp, _ = _load_project_module_params(project_id)
            return {"project_id": project_id, "module_params": mp, "saved": False}

        merged: Dict[str, Any] = {}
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
                        merged = _merge_module_params(
                            cfg.get(MODULE_PARAMS_CONFIG_KEY), req.entries
                        )
                        cfg[MODULE_PARAMS_CONFIG_KEY] = merged
                        proj.config_data = _sanitize_for_json(cfg)
                        flag_modified(proj, "config_data")
                        session.add(proj)
                        persisted = True
            except Exception:
                persisted = False

        if not persisted:
            merged = _merge_module_params(
                _ephemeral_project_module_params.get(project_id), req.entries
            )
            _ephemeral_project_module_params[project_id] = merged
        else:
            _ephemeral_project_module_params.pop(project_id, None)

        return _sanitize_for_json(
            {
                "project_id": project_id,
                "module_params": merged,
                "saved": True,
                "persisted": persisted,
            }
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save project module parameters: {e}"
        ) from e


@router.delete(
    "/wells/{well_name}/module_params",
    summary="Delete or reset single-well module parameters",
)
def workspace_delete_well_module_params(
    project_id: int,
    well_name: str,
    module: Optional[str] = None,
    key: Optional[str] = None,
) -> Dict[str, Any]:
    """Delete saved single-well module parameters for a given module and/or selection key."""
    try:
        well_keys = {well_name, resolve_db_well_name(project_id, well_name)}
        merged: Dict[str, Any] = {}
        persisted = False
        if not is_demo_mode():
            with get_db() as session:
                well_orm = _find_well_orm(session, project_id, well_name)
                if well_orm:
                    well_keys.add(well_orm.name)
                    current_cfg = (
                        dict(well_orm.config_data)
                        if isinstance(well_orm.config_data, dict)
                        else {}
                    )
                    merged = dict(current_cfg.get(MODULE_PARAMS_CONFIG_KEY) or {})
                    if module:
                        if key and module in merged:
                            mod_map = dict(merged[module])
                            mod_map.pop(key, None)
                            if mod_map:
                                merged[module] = mod_map
                            else:
                                merged.pop(module, None)
                        else:
                            merged.pop(module, None)
                    else:
                        merged = {}

                    current_cfg[MODULE_PARAMS_CONFIG_KEY] = merged
                    well_orm.config_data = _sanitize_for_json(current_cfg)
                    flag_modified(well_orm, "config_data")
                    session.add(well_orm)
                    persisted = True

            for w_key in well_keys:
                eph = _ephemeral_well_configs.get((project_id, w_key))
                if eph and MODULE_PARAMS_CONFIG_KEY in eph:
                    eph = dict(eph)
                    eph[MODULE_PARAMS_CONFIG_KEY] = merged
                    _ephemeral_well_configs[(project_id, w_key)] = eph

        if not persisted:
            base: Any = None
            for w_key in well_keys:
                eph = _ephemeral_well_configs.get((project_id, w_key)) or {}
                if isinstance(eph.get(MODULE_PARAMS_CONFIG_KEY), dict):
                    base = eph[MODULE_PARAMS_CONFIG_KEY]
                    break
            merged = dict(base or {})
            if module:
                if key and module in merged:
                    mod_map = dict(merged[module])
                    mod_map.pop(key, None)
                    if mod_map:
                        merged[module] = mod_map
                    else:
                        merged.pop(module, None)
                else:
                    merged.pop(module, None)
            else:
                merged = {}
            for w_key in well_keys:
                eph = dict(_ephemeral_well_configs.get((project_id, w_key), {}))
                eph[MODULE_PARAMS_CONFIG_KEY] = merged
                _ephemeral_well_configs[(project_id, w_key)] = eph

        return _sanitize_for_json(
            {
                "well_name": well_name,
                "module_params": merged,
                "deleted": True,
                "persisted": persisted,
            }
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to delete module parameters: {e}"
        ) from e


@router.delete(
    "/module_params",
    summary="Delete or reset project-level module parameters",
)
def workspace_delete_project_module_params(
    project_id: int,
    module: Optional[str] = None,
    key: Optional[str] = None,
) -> Dict[str, Any]:
    """Delete saved multi-well module parameters for a given module and/or zone key."""
    try:
        merged: Dict[str, Any] = {}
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
                        merged = dict(cfg.get(MODULE_PARAMS_CONFIG_KEY) or {})
                        if module:
                            if key and module in merged:
                                mod_map = dict(merged[module])
                                mod_map.pop(key, None)
                                if mod_map:
                                    merged[module] = mod_map
                                else:
                                    merged.pop(module, None)
                            else:
                                merged.pop(module, None)
                        else:
                            merged = {}
                        cfg[MODULE_PARAMS_CONFIG_KEY] = merged
                        proj.config_data = _sanitize_for_json(cfg)
                        flag_modified(proj, "config_data")
                        session.add(proj)
                        persisted = True
            except Exception:
                persisted = False

        if not persisted:
            merged = dict(_ephemeral_project_module_params.get(project_id) or {})
            if module:
                if key and module in merged:
                    mod_map = dict(merged[module])
                    mod_map.pop(key, None)
                    if mod_map:
                        merged[module] = mod_map
                    else:
                        merged.pop(module, None)
                else:
                    merged.pop(module, None)
            else:
                merged = {}
            _ephemeral_project_module_params[project_id] = merged
        else:
            _ephemeral_project_module_params.pop(project_id, None)

        return _sanitize_for_json(
            {
                "project_id": project_id,
                "module_params": merged,
                "deleted": True,
                "persisted": persisted,
            }
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to delete project module parameters: {e}"
        ) from e


@router.post(
    "/demo/reset",
    summary="Reset ephemeral demo session edits back to pre-seeded Volve/Costa state",
)
def workspace_demo_reset(project_id: int) -> Dict[str, Any]:
    """Clear in-memory ephemeral session curves and uploaded LAS wells for the project."""
    _ephemeral_wells.pop(project_id, None)
    reset_demo_project_state(project_id)
    for k in [k for k in _ephemeral_well_configs if k[0] == project_id]:
        _ephemeral_well_configs.pop(k, None)
    _ephemeral_project_module_params.pop(project_id, None)
    cleared = invalidate_well_cache(project_id=project_id)
    return {
        "project_id": project_id,
        "status": "reset",
        "entries_cleared": cleared,
        "message": "Ephemeral session reset to pre-seeded Volve & Costa state.",
    }
