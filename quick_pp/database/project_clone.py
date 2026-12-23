"""Transactional, Parquet-Aware Template Project Cloning & Reset Helpers.

Supports university lab provisioning ("1 Master Template -> 50 isolated student/team
sandboxes") and 1-click workspace reset from a template source without mutating or
sharing mutable state with the template project.
"""

from __future__ import annotations

import copy
import logging
import shutil
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from quick_pp.database import models as db_models
from quick_pp.database.parquet_store import get_parquet_curve_store

logger = logging.getLogger(__name__)


def _row_column_dict(obj: Any, *, exclude: Tuple[str, ...]) -> Dict[str, Any]:
    """Copy all mapped scalar column values from an ORM row except ``exclude``."""
    out: Dict[str, Any] = {}
    for col in obj.__table__.columns:
        name = col.name
        if name in exclude:
            continue
        val = getattr(obj, name)
        if isinstance(val, (dict, list)):
            val = copy.deepcopy(val)
        out[name] = val
    return out


def _copy_well_parquet_snapshot(
    source_project_id: int,
    source_well_id: int,
    target_project_id: int,
    target_well_id: int,
) -> None:
    """Copy latest immutable Parquet curve snapshot (if any) into the cloned well directory."""
    try:
        store = get_parquet_curve_store()
        latest_ver = store.latest_version(source_project_id, source_well_id)
        if latest_ver is None:
            return
        src_path = store.snapshot_path(source_project_id, source_well_id, latest_ver)
        if not src_path.is_file():
            return
        dst_path = store.snapshot_path(target_project_id, target_well_id, 1)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)
    except OSError as exc:
        logger.debug(
            "Skipped Parquet snapshot clone (%s/%s -> %s/%s): %s",
            source_project_id,
            source_well_id,
            target_project_id,
            target_well_id,
            exc,
        )


def _clone_project_contents(
    session: Session,
    source_proj: db_models.Project,
    target_proj: db_models.Project,
) -> Tuple[int, List[Tuple[int, int]]]:
    """Copy fluid systems, electrical zones, wells, curves, and ancillary rows into ``target_proj``.

    Returns ``(well_count, [(source_well_id, target_well_id), ...])``.
    """
    src_pid = int(source_proj.project_id)
    dst_pid = int(target_proj.project_id)
    now_iso = datetime.now(timezone.utc).isoformat()

    # 1. Project-level FluidSystem & ElectricalZone rows
    for fs in (
        session.execute(
            select(db_models.FluidSystem).where(
                db_models.FluidSystem.project_id == src_pid
            )
        )
        .scalars()
        .all()
    ):
        data = _row_column_dict(fs, exclude=("fluid_system_id", "project_id"))
        session.add(db_models.FluidSystem(project_id=dst_pid, **data))

    for ez in (
        session.execute(
            select(db_models.ElectricalZone).where(
                db_models.ElectricalZone.project_id == src_pid
            )
        )
        .scalars()
        .all()
    ):
        data = _row_column_dict(ez, exclude=("electrical_zone_id", "project_id"))
        session.add(db_models.ElectricalZone(project_id=dst_pid, **data))

    # 2. Wells and all well-scoped children
    source_wells = (
        session.execute(
            select(db_models.Well)
            .where(db_models.Well.project_id == src_pid)
            .order_by(db_models.Well.well_id)
        )
        .scalars()
        .all()
    )

    well_id_pairs: List[Tuple[int, int]] = []
    for src_w in source_wells:
        w_data = _row_column_dict(
            src_w, exclude=("well_id", "project_id", "created_at", "updated_at")
        )
        new_w = db_models.Well(
            project_id=dst_pid,
            created_at=now_iso,
            updated_at=now_iso,
            **w_data,
        )
        session.add(new_w)
        session.flush()
        src_wid = int(src_w.well_id)
        dst_wid = int(new_w.well_id)
        well_id_pairs.append((src_wid, dst_wid))

        # Curves + CurveData (bulk insert for fast cloning)
        src_curves = (
            session.execute(
                select(db_models.Curve)
                .where(db_models.Curve.well_id == src_wid)
                .order_by(db_models.Curve.curve_id)
            )
            .scalars()
            .all()
        )
        for src_c in src_curves:
            c_data = _row_column_dict(src_c, exclude=("curve_id", "well_id"))
            new_c = db_models.Curve(well_id=dst_wid, **c_data)
            session.add(new_c)
            session.flush()
            dst_cid = int(new_c.curve_id)

            cd_rows = session.execute(
                select(
                    db_models.CurveData.depth,
                    db_models.CurveData.value_numeric,
                    db_models.CurveData.value_text,
                ).where(db_models.CurveData.curve_id == src_c.curve_id)
            ).all()
            if cd_rows:
                session.bulk_insert_mappings(
                    db_models.CurveData,
                    [
                        {
                            "curve_id": dst_cid,
                            "depth": d,
                            "value_numeric": vn,
                            "value_text": vt,
                        }
                        for d, vn, vt in cd_rows
                    ],
                )

        # Direct well-scoped tables
        for model_cls, pk_name in (
            (db_models.FormationTop, "top_id"),
            (db_models.FluidContact, "contact_id"),
            (db_models.PressureTest, "test_id"),
            (db_models.Perforation, "perf_id"),
            (db_models.MudGasPeak, "peak_id"),
            (db_models.HoleSection, "section_id"),
            (db_models.WellSurvey, "survey_id"),
        ):
            child_rows = (
                session.execute(select(model_cls).where(model_cls.well_id == src_wid))
                .scalars()
                .all()
            )
            if child_rows:
                mappings = [
                    {
                        "well_id": dst_wid,
                        **_row_column_dict(r, exclude=(pk_name, "well_id")),
                    }
                    for r in child_rows
                ]
                session.bulk_insert_mappings(model_cls, mappings)

        # CoreSample and nested SCAL/RCAL child tables
        src_samples = (
            session.execute(
                select(db_models.CoreSample).where(
                    db_models.CoreSample.well_id == src_wid
                )
            )
            .scalars()
            .all()
        )
        for src_s in src_samples:
            s_data = _row_column_dict(src_s, exclude=("sample_id", "well_id"))
            new_s = db_models.CoreSample(well_id=dst_wid, **s_data)
            session.add(new_s)
            session.flush()
            dst_sid = int(new_s.sample_id)

            for sub_cls, sub_pk in (
                (db_models.CoreMeasurement, "measurement_id"),
                (db_models.RelativePermeability, "relperm_id"),
                (db_models.CapillaryPressure, "pc_id"),
                (db_models.RelpermConditions, "condition_id"),
            ):
                sub_rows = (
                    session.execute(
                        select(sub_cls).where(sub_cls.sample_id == src_s.sample_id)
                    )
                    .scalars()
                    .all()
                )
                if sub_rows:
                    sub_mappings = [
                        {
                            "sample_id": dst_sid,
                            **_row_column_dict(r, exclude=(sub_pk, "sample_id")),
                        }
                        for r in sub_rows
                    ]
                    session.bulk_insert_mappings(sub_cls, sub_mappings)

    session.flush()
    return len(well_id_pairs), well_id_pairs


def clone_project(
    session: Session,
    *,
    source_project_id: int,
    target_name: str,
    description: Optional[str] = None,
    owner_user_id: Optional[int] = None,
    cohort_id: Optional[int] = None,
    member_roles: Optional[List[Tuple[int, str]]] = None,
) -> Dict[str, Any]:
    """Clone ``source_project_id`` into a brand-new isolated project with all wells, curves & ancillary data."""
    source_proj = session.get(db_models.Project, int(source_project_id))
    if source_proj is None:
        raise ValueError(f"Source template project {source_project_id} not found.")

    now_iso = datetime.now(timezone.utc).isoformat()
    src_cfg = (
        copy.deepcopy(source_proj.config_data)
        if isinstance(getattr(source_proj, "config_data", None), dict)
        else None
    )

    new_proj = db_models.Project(
        name=target_name.strip(),
        description=(
            description
            if description is not None
            else (source_proj.description or f"Cloned from {source_proj.name}")
        ),
        config_data=src_cfg,
        created_by=owner_user_id,
        is_template=0,
        is_locked=0,
        template_source_id=int(source_proj.project_id),
        cohort_id=cohort_id,
        created_at=now_iso,
        updated_at=now_iso,
    )
    session.add(new_proj)
    session.flush()

    well_count, well_pairs = _clone_project_contents(session, source_proj, new_proj)

    assigned: Dict[int, str] = {}
    if owner_user_id is not None:
        assigned[int(owner_user_id)] = "admin"
    for uid, role in member_roles or ():
        clean_role = role if role in ("viewer", "editor", "admin") else "editor"
        assigned[int(uid)] = clean_role

    for uid, role in assigned.items():
        if session.get(db_models.User, uid) is not None:
            session.add(
                db_models.ProjectMember(
                    project_id=int(new_proj.project_id),
                    user_id=uid,
                    role=role,
                )
            )
    session.flush()

    for src_wid, dst_wid in well_pairs:
        _copy_well_parquet_snapshot(
            int(source_proj.project_id), src_wid, int(new_proj.project_id), dst_wid
        )

    return {
        "project_id": int(new_proj.project_id),
        "name": new_proj.name,
        "well_count": well_count,
        "template_source_id": int(source_proj.project_id),
        "cohort_id": cohort_id,
    }


def reset_project_from_template(
    session: Session,
    *,
    project_id: int,
    template_project_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Wipe a student's project wells/curves/ancillary data and re-seed cleanly from its template."""
    target_proj = session.get(db_models.Project, int(project_id))
    if target_proj is None:
        raise ValueError(f"Project {project_id} not found.")
    if bool(getattr(target_proj, "is_template", 0)):
        raise ValueError("Cannot reset a Master Template project in place.")

    src_pid = template_project_id or getattr(target_proj, "template_source_id", None)
    if src_pid is None:
        raise ValueError(
            "This project has no linked template_source_id; specify a template project."
        )
    if int(src_pid) == int(project_id):
        raise ValueError("A project cannot be reset from itself.")

    source_proj = session.get(db_models.Project, int(src_pid))
    if source_proj is None:
        raise ValueError(f"Template project {src_pid} no longer exists.")

    # Clear existing wells, curves, ancillary, fluid systems, and electrical zones while preserving members
    pid = int(project_id)
    for stmt in (
        "DELETE FROM curve_data WHERE curve_id IN "
        "(SELECT c.curve_id FROM curves c JOIN wells w ON c.well_id = w.well_id WHERE w.project_id = :pid)",
        "DELETE FROM core_measurements WHERE sample_id IN "
        "(SELECT cs.sample_id FROM core_samples cs JOIN wells w ON cs.well_id = w.well_id WHERE w.project_id = :pid)",
        "DELETE FROM relative_permeability WHERE sample_id IN "
        "(SELECT cs.sample_id FROM core_samples cs JOIN wells w ON cs.well_id = w.well_id WHERE w.project_id = :pid)",
        "DELETE FROM relperm_conditions WHERE sample_id IN "
        "(SELECT cs.sample_id FROM core_samples cs JOIN wells w ON cs.well_id = w.well_id WHERE w.project_id = :pid)",
        "DELETE FROM capillary_pressure WHERE sample_id IN "
        "(SELECT cs.sample_id FROM core_samples cs JOIN wells w ON cs.well_id = w.well_id WHERE w.project_id = :pid)",
        "DELETE FROM formation_tops WHERE well_id IN (SELECT well_id FROM wells WHERE project_id = :pid)",
        "DELETE FROM fluid_contacts WHERE well_id IN (SELECT well_id FROM wells WHERE project_id = :pid)",
        "DELETE FROM pressure_tests WHERE well_id IN (SELECT well_id FROM wells WHERE project_id = :pid)",
        "DELETE FROM perforations WHERE well_id IN (SELECT well_id FROM wells WHERE project_id = :pid)",
        "DELETE FROM hole_sections WHERE well_id IN (SELECT well_id FROM wells WHERE project_id = :pid)",
        "DELETE FROM mud_gas_peaks WHERE well_id IN (SELECT well_id FROM wells WHERE project_id = :pid)",
        "DELETE FROM well_surveys WHERE well_id IN (SELECT well_id FROM wells WHERE project_id = :pid)",
        "DELETE FROM core_samples WHERE well_id IN (SELECT well_id FROM wells WHERE project_id = :pid)",
        "DELETE FROM curves WHERE well_id IN (SELECT well_id FROM wells WHERE project_id = :pid)",
        "DELETE FROM wells WHERE project_id = :pid",
        "DELETE FROM fluid_systems WHERE project_id = :pid",
        "DELETE FROM electrical_zones WHERE project_id = :pid",
    ):
        session.execute(text(stmt), {"pid": pid})

    target_proj.config_data = (
        copy.deepcopy(source_proj.config_data)
        if isinstance(getattr(source_proj, "config_data", None), dict)
        else None
    )
    target_proj.template_source_id = int(source_proj.project_id)
    target_proj.updated_at = datetime.now(timezone.utc).isoformat()
    session.add(target_proj)
    session.flush()

    try:
        get_parquet_curve_store().delete_project_snapshots(pid)
    except OSError:
        pass

    well_count, well_pairs = _clone_project_contents(session, source_proj, target_proj)
    for src_wid, dst_wid in well_pairs:
        _copy_well_parquet_snapshot(int(source_proj.project_id), src_wid, pid, dst_wid)

    return {
        "project_id": pid,
        "name": target_proj.name,
        "template_source_id": int(source_proj.project_id),
        "template_name": source_proj.name,
        "well_count": well_count,
    }
