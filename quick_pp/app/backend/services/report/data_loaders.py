"""Report service submodule: data_loaders."""

from typing import (
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
import pandas as pd
from sqlalchemy import (
    func,
    select,
)

from quick_pp import logger
from quick_pp.app.backend.services.database import get_project_summary
from quick_pp.app.backend.services.workspace import _ephemeral_well_configs
from quick_pp.app.backend.utils.db import get_db
from quick_pp.database import objects as db_objects

from ._common import (
    _load_saved_project_module_entry,
    _safe_float,
)


def _load_project_wells_fast(
    project_id: int,
    well_names: Optional[List[str]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Fetch project name and selected well metadata + ancillary counts in a single fast DB session."""
    with get_db() as session:
        try:
            proj = db_objects.Project.load(session, project_id=project_id)
        except Exception:
            proj = None
        if proj is None:
            summary = get_project_summary(project_id)
            project_name = str(summary.get("name") or f"Project #{project_id}")
            raw_wells = summary.get("wells") or []
            if not raw_wells:
                raise ValueError(
                    f"No wells found in project {project_id} ({project_name})."
                )
            return project_name, [
                {
                    "id": w.get("id", idx + 1),
                    "name": str(w.get("name", f"Well-{idx + 1}")),
                    "uwi": str(w.get("uwi") or w.get("name", f"Well-{idx + 1}")),
                    "core_sample_count": int(w.get("core_sample_count", 0)),
                    "pressure_test_count": int(w.get("pressure_test_count", 0)),
                    "formation_top_count": int(
                        w.get("formation_top_count") or len(w.get("tops") or [])
                    ),
                    "hole_section_count": int(
                        w.get("hole_section_count") or len(w.get("hole_sections") or [])
                    ),
                    "hole_sections": list(w.get("hole_sections") or []),
                    "depth_uom": w.get("depth_uom"),
                    "well_config": w.get("well_config") or {},
                }
                for idx, w in enumerate(raw_wells)
            ]
        project_name = str(proj.name or f"Project #{project_id}")
        orm_wells = (
            session.execute(
                select(db_objects.ORMWell).where(
                    db_objects.ORMWell.project_id == project_id
                )
            )
            .scalars()
            .all()
        )
        if not orm_wells:
            raise ValueError(
                f"No wells found in project {project_id} ({project_name})."
            )

        requested_all = (
            not well_names
            or "ALL" in [str(w).upper() for w in well_names]
            or len(well_names) == 0
        )
        if not requested_all:
            req_upper = {
                str(w).strip().upper().replace("/", "-").replace("_", "-")
                for w in well_names
                if w
            }
            filtered = [
                w
                for w in orm_wells
                if str(w.name).strip().upper().replace("/", "-").replace("_", "-")
                in req_upper
                or str(w.uwi or "").strip().upper().replace("/", "-").replace("_", "-")
                in req_upper
            ]
            if filtered:
                orm_wells = filtered

        well_ids = [w.well_id for w in orm_wells]
        core_counts = dict(
            session.execute(
                select(
                    db_objects.ORMCoreSample.well_id,
                    func.count(),
                )
                .where(db_objects.ORMCoreSample.well_id.in_(well_ids))
                .group_by(db_objects.ORMCoreSample.well_id)
            ).all()
        )
        press_counts = dict(
            session.execute(
                select(
                    db_objects.ORMPressureTest.well_id,
                    func.count(),
                )
                .where(db_objects.ORMPressureTest.well_id.in_(well_ids))
                .group_by(db_objects.ORMPressureTest.well_id)
            ).all()
        )
        top_counts = dict(
            session.execute(
                select(
                    db_objects.ORMFormationTop.well_id,
                    func.count(),
                )
                .where(db_objects.ORMFormationTop.well_id.in_(well_ids))
                .group_by(db_objects.ORMFormationTop.well_id)
            ).all()
        )
        facies_counts: Dict[int, int] = {}
        try:
            facies_counts = dict(
                session.execute(
                    select(
                        db_objects.ORMCoreSample.well_id,
                        func.count(),
                    )
                    .where(
                        db_objects.ORMCoreSample.well_id.in_(well_ids),
                        db_objects.ORMCoreSample.facies.isnot(None),
                        db_objects.ORMCoreSample.facies != "",
                    )
                    .group_by(db_objects.ORMCoreSample.well_id)
                ).all()
            )
        except Exception as exc:
            logger.debug(f"Core facies count query skipped in report loader: {exc}")

        mud_gas_peaks_by_well: Dict[int, List[Dict[str, Any]]] = {}
        try:
            mg_rows = (
                session.execute(
                    select(db_objects.ORMMudGasPeak)
                    .where(db_objects.ORMMudGasPeak.well_id.in_(well_ids))
                    .order_by(db_objects.ORMMudGasPeak.depth)
                )
                .scalars()
                .all()
            )
            for mg in mg_rows:
                mud_gas_peaks_by_well.setdefault(mg.well_id, []).append(
                    {
                        "depth": mg.depth,
                        "top_depth": getattr(mg, "top_depth", None),
                        "bottom_depth": getattr(mg, "bottom_depth", None),
                        "zone": getattr(mg, "zone", None),
                        "tgas": getattr(mg, "tgas", None),
                        "c1": getattr(mg, "c1", None),
                        "c2": getattr(mg, "c2", None),
                        "c3": getattr(mg, "c3", None),
                        "ic4": getattr(mg, "ic4", None),
                        "nc4": getattr(mg, "nc4", None),
                        "c4": getattr(mg, "c4", None),
                        "ic5": getattr(mg, "ic5", None),
                        "nc5": getattr(mg, "nc5", None),
                        "c5": getattr(mg, "c5", None),
                        "remarks": getattr(mg, "remarks", None),
                    }
                )
        except Exception as exc:
            logger.debug(f"Mud gas peaks query skipped in report loader: {exc}")
        hole_sections_by_well: Dict[int, List[Dict[str, Any]]] = {}
        try:
            hs_rows = (
                session.execute(
                    select(db_objects.ORMHoleSection)
                    .where(db_objects.ORMHoleSection.well_id.in_(well_ids))
                    .order_by(
                        db_objects.ORMHoleSection.top,
                        db_objects.ORMHoleSection.bottom,
                    )
                )
                .scalars()
                .all()
            )
            for hs in hs_rows:
                hole_sections_by_well.setdefault(hs.well_id, []).append(
                    {
                        "name": str(hs.name or "Section"),
                        "top": hs.top,
                        "bottom": hs.bottom,
                        "bit_size": hs.bit_size,
                        "mud_type": hs.mud_type or "WBM",
                        "mud_weight": hs.mud_weight,
                        "mud_salinity": hs.mud_salinity,
                        "rmf": hs.rmf,
                        "rmf_temp": hs.rmf_temp,
                        "bht": getattr(hs, "bht", None),
                        "bht_depth": getattr(hs, "bht_depth", None),
                        "rm": getattr(hs, "rm", None),
                        "rm_temp": getattr(hs, "rm_temp", None),
                        "rmc": getattr(hs, "rmc", None),
                        "rmc_temp": getattr(hs, "rmc_temp", None),
                        "filtrate_density": getattr(hs, "filtrate_density", None),
                        "kcl_pct": getattr(hs, "kcl_pct", None),
                        "barite": getattr(hs, "barite", None),
                    }
                )
        except Exception as exc:
            logger.debug(f"Hole sections query skipped in report loader: {exc}")

        selected_wells_meta: List[Dict[str, Any]] = []
        for w in orm_wells:
            w_cfg = dict(w.config_data) if isinstance(w.config_data, dict) else {}
            if isinstance(w.header_data, dict):
                w_cfg["_header_data"] = dict(w.header_data)
            eph_cfg = _ephemeral_well_configs.get((project_id, w.name))
            if eph_cfg:
                w_cfg = {**w_cfg, **eph_cfg}
            w_hs = (
                list(eph_cfg["hole_sections"])
                if isinstance(eph_cfg, dict)
                and isinstance(eph_cfg.get("hole_sections"), list)
                else hole_sections_by_well.get(w.well_id, [])
            )
            w_mg = (
                list(eph_cfg["mud_gas_peaks"])
                if isinstance(eph_cfg, dict)
                and isinstance(eph_cfg.get("mud_gas_peaks"), list)
                else mud_gas_peaks_by_well.get(w.well_id, [])
            )
            selected_wells_meta.append(
                {
                    "id": w.well_id,
                    "name": str(w.name),
                    "uwi": str(w.uwi or w.name),
                    "depth_uom": getattr(w, "depth_uom", None),
                    "core_sample_count": int(core_counts.get(w.well_id, 0)),
                    "core_facies_count": int(facies_counts.get(w.well_id, 0)),
                    "pressure_test_count": int(press_counts.get(w.well_id, 0)),
                    "formation_top_count": int(top_counts.get(w.well_id, 0)),
                    "hole_section_count": len(w_hs),
                    "hole_sections": w_hs,
                    "mud_gas_peak_count": len(w_mg),
                    "mud_gas_peaks": w_mg,
                    "well_config": w_cfg,
                }
            )
        return project_name, selected_wells_meta


def _collect_relperm_summary(
    project_id: int,
    well_names: List[str],
    target_zones: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Measured rel-perm tests per plug/process and the saved per-rock-type parameter sets.

    Returns `(relperm_measured, relperm_rt_rows)`. Both are empty when nothing is stored.
    """
    from quick_pp.scal import extract_relperm_endpoints, qc_relperm_sample

    measured: List[Dict[str, Any]] = []
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=int(project_id))
            for wn in well_names or []:
                try:
                    well = proj.get_well(wn)
                    rows = well.get_scal_relperm_data()
                    conds = {
                        (
                            c["sample_name"],
                            round(float(c["depth"]), 2),
                            str(c.get("fluid_system") or "water_oil"),
                        ): c
                        for c in well.get_relperm_conditions()
                    }
                except Exception:
                    continue
                groups: Dict[Tuple[str, float, str, str], List[Dict[str, Any]]] = {}
                for r in rows:
                    fs = str(r.get("fluid_system") or "water_oil")
                    key = (
                        str(r["sample_name"]),
                        round(float(r["depth"]), 2),
                        fs,
                        str(r.get("process") or "drainage"),
                    )
                    groups.setdefault(key, []).append(r)
                for (sname, depth, fs, process), g in sorted(
                    groups.items(),
                    key=lambda kv: (kv[0][2], kv[0][1], kv[0][0], kv[0][3]),
                ):
                    sat_key = "sg" if fs == "gas_oil" else "sw"
                    g = sorted(
                        g,
                        key=lambda x: float(
                            x.get(sat_key)
                            if x.get(sat_key) is not None
                            else x.get("sw") or 0.0
                        ),
                    )
                    sat = [
                        float(
                            x.get(sat_key)
                            if x.get(sat_key) is not None
                            else x.get("sw") or 0.0
                        )
                        for x in g
                    ]
                    krw = [x.get("krw") for x in g]
                    kro = [x.get("kro") for x in g]
                    krg = [x.get("krg") for x in g]
                    krog = [
                        x.get("krog") if x.get("krog") is not None else x.get("kro")
                        for x in g
                    ]
                    cond = (
                        conds.get((sname, depth, fs))
                        or conds.get((sname, depth, "water_oil"))
                        or {}
                    )
                    ep = extract_relperm_endpoints(
                        sat,
                        krw=krw,
                        kro=kro,
                        krg=krg,
                        krog=krog,
                        fluid_system=fs,
                        swc_test=cond.get("swc_test"),
                    )
                    flags = qc_relperm_sample(
                        sat,
                        krw=krw,
                        kro=kro,
                        krg=krg,
                        krog=krog,
                        fluid_system=fs,
                        swc_test=cond.get("swc_test"),
                        method=next(
                            (x.get("method") for x in g if x.get("method")), None
                        ),
                        mu_w=cond.get("mu_w_cp"),
                        mu_o=cond.get("mu_o_cp"),
                        net_stress_psi=cond.get("net_stress_psi"),
                        base_perm_type=cond.get("base_perm_type"),
                    )
                    measured.append(
                        {
                            "well": wn,
                            "sample": sname,
                            "depth": depth,
                            "fluid_system": fs,
                            "process": process,
                            "method": next(
                                (x.get("method") for x in g if x.get("method")), None
                            ),
                            "porosity": g[0].get("porosity"),
                            "permeability": g[0].get("permeability"),
                            "n_points": len(g),
                            "swc": ep.get("swc") if fs != "gas_oil" else ep.get("sgc"),
                            "sor": ep.get("sorg")
                            if fs == "gas_oil"
                            else (
                                ep.get("sgr") if fs == "gas_water" else ep.get("sor")
                            ),
                            "krw_at_sor": ep.get("krg_at_sorg")
                            if fs == "gas_oil"
                            else (
                                ep.get("krw_at_sgr")
                                if fs == "gas_water"
                                else ep.get("krw_at_sor")
                            ),
                            "kro_at_swc": ep.get("krog_at_sg0")
                            if fs == "gas_oil"
                            else (
                                ep.get("krg_at_swc")
                                if fs == "gas_water"
                                else ep.get("kro_at_swc")
                            ),
                            "wettability": cond.get("wettability"),
                            "amott_index": cond.get("amott_index"),
                            "qc": ", ".join(
                                f["code"].replace("_", " ")
                                for f in flags
                                if f["severity"] != "info"
                            )
                            or "OK",
                        }
                    )
    except Exception as exc:
        logger.debug(f"Measured rel-perm summary unavailable: {exc}")

    rt_rows: List[Dict[str, Any]] = []
    saved = _load_saved_project_module_entry(int(project_id), "relperm", target_zones)
    saved_params = (saved.get("params") or {}) if saved else {}

    def _append_rt_sets(sets_obj: Any, fs_code: str, fs_label: str) -> None:
        if not isinstance(sets_obj, dict):
            return
        rows_local: List[Dict[str, Any]] = []
        for key, s in sets_obj.items():
            if not isinstance(s, dict):
                continue
            model = str(s.get("model") or "corey").lower()
            if fs_code == "gas_oil":
                if model == "let":
                    shape_1 = f"L {_safe_float(s.get('lg')):.2f} / E {_safe_float(s.get('eg')):.2f} / T {_safe_float(s.get('tg')):.2f}"
                    shape_2 = f"L {_safe_float(s.get('log')):.2f} / E {_safe_float(s.get('eog')):.2f} / T {_safe_float(s.get('tog')):.2f}"
                elif model == "brooks_corey":
                    shape_1 = shape_2 = f"λ {_safe_float(s.get('lam')):.2f}"
                else:
                    shape_1 = f"{_safe_float(s.get('ng')):.2f}"
                    shape_2 = f"{_safe_float(s.get('nog')):.2f}"
                rows_local.append(
                    {
                        "fluid_system": fs_label,
                        "rt": "Field" if key == "all" else f"RT {key}",
                        "_sort": -1 if key == "all" else _safe_float(key, 999.0),
                        "model": model.replace("_", "-").upper(),
                        "swirr": _safe_float(s.get("sgc")),
                        "sor": _safe_float(s.get("sorg")),
                        "krw_max": _safe_float(s.get("krg_max")),
                        "kro_max": _safe_float(s.get("krog_max")),
                        "shape_w": shape_1,
                        "shape_o": shape_2,
                        "n_samples": int(_safe_float(s.get("n_samples"), 0.0)),
                        "process": str(s.get("process") or "—"),
                        "source": "Edited by hand"
                        if s.get("source") == "edited"
                        else "Fitted to lab tests",
                    }
                )
            elif fs_code == "gas_water":
                if model == "let":
                    shape_1 = f"L {_safe_float(s.get('lw')):.2f} / E {_safe_float(s.get('ew')):.2f} / T {_safe_float(s.get('tw')):.2f}"
                    shape_2 = f"L {_safe_float(s.get('lg')):.2f} / E {_safe_float(s.get('eg')):.2f} / T {_safe_float(s.get('tg')):.2f}"
                elif model == "brooks_corey":
                    shape_1 = shape_2 = f"λ {_safe_float(s.get('lam')):.2f}"
                else:
                    shape_1 = f"{_safe_float(s.get('nw')):.2f}"
                    shape_2 = f"{_safe_float(s.get('ng')):.2f}"
                rows_local.append(
                    {
                        "fluid_system": fs_label,
                        "rt": "Field" if key == "all" else f"RT {key}",
                        "_sort": -1 if key == "all" else _safe_float(key, 999.0),
                        "model": model.replace("_", "-").upper(),
                        "swirr": _safe_float(s.get("swirr")),
                        "sor": _safe_float(s.get("sgr")),
                        "krw_max": _safe_float(s.get("krw_max")),
                        "kro_max": _safe_float(s.get("krg_max")),
                        "shape_w": shape_1,
                        "shape_o": shape_2,
                        "n_samples": int(_safe_float(s.get("n_samples"), 0.0)),
                        "process": str(s.get("process") or "—"),
                        "source": "Edited by hand"
                        if s.get("source") == "edited"
                        else "Fitted to lab tests",
                    }
                )
            else:
                if model == "let":
                    shape_1 = f"L {_safe_float(s.get('lw')):.2f} / E {_safe_float(s.get('ew')):.2f} / T {_safe_float(s.get('tw')):.2f}"
                    shape_2 = f"L {_safe_float(s.get('lo')):.2f} / E {_safe_float(s.get('eo')):.2f} / T {_safe_float(s.get('to')):.2f}"
                elif model == "brooks_corey":
                    shape_1 = shape_2 = f"λ {_safe_float(s.get('lam')):.2f}"
                else:
                    shape_1 = f"{_safe_float(s.get('nw')):.2f}"
                    shape_2 = f"{_safe_float(s.get('no')):.2f}"
                rows_local.append(
                    {
                        "fluid_system": fs_label,
                        "rt": "Field" if key == "all" else f"RT {key}",
                        "_sort": -1 if key == "all" else _safe_float(key, 999.0),
                        "model": model.replace("_", "-").upper(),
                        "swirr": _safe_float(s.get("swirr")),
                        "sor": _safe_float(s.get("sor")),
                        "krw_max": _safe_float(s.get("krw_max")),
                        "kro_max": _safe_float(s.get("kro_max")),
                        "shape_w": shape_1,
                        "shape_o": shape_2,
                        "n_samples": int(_safe_float(s.get("n_samples"), 0.0)),
                        "process": str(s.get("process") or "—"),
                        "source": "Edited by hand"
                        if s.get("source") == "edited"
                        else "Fitted to lab tests",
                    }
                )
        rows_local.sort(key=lambda r: r["_sort"])
        rt_rows.extend(rows_local)

    _append_rt_sets(saved_params.get("relperm_rt_sets"), "water_oil", "Water–Oil")
    _append_rt_sets(saved_params.get("relperm_gas_oil_rt_sets"), "gas_oil", "Gas–Oil")
    _append_rt_sets(
        saved_params.get("relperm_gas_water_rt_sets"), "gas_water", "Gas–Water"
    )
    return measured, rt_rows


def _compute_field_summary(zonal_summary: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Single source for field-level pay metrics used by the executive summary and Section 8.4.

    Definitions (each zone row already holds the per-well mean for that zone):
    - `column_hcpt` / `column_net_pay`: sum of zone means, i.e. what a typical well penetrating every
      evaluated zone would encounter.
    - `mean_zone_hcpt` / `mean_zone_net_pay`: the same totals divided by the number of evaluated zones.
    - `phie` / `sw`: net-pay-thickness weighted porosity and pore-volume weighted water saturation over the
      zones that carry pay.
    - `ntg_pay`: total net pay over total gross across zones.
    """
    zones = list(zonal_summary or [])
    n_zones = len(zones)
    column_hcpt = sum(float(z.get("hcpt", 0.0)) for z in zones)
    column_net_pay = sum(float(z.get("net_pay", 0.0)) for z in zones)
    column_gross = sum(float(z.get("gross", 0.0)) for z in zones)
    pay_zones = [z for z in zones if float(z.get("net_pay", 0.0)) > 0]
    phie = sw = None
    if pay_zones:
        h = np.array([max(float(z.get("net_pay", 0.0)), 1e-6) for z in pay_zones])
        phi_z = np.array(
            [float(z.get("phie_pay", z.get("phie", 0.0))) for z in pay_zones]
        )
        sw_z = np.array([float(z.get("sw_pay", z.get("sw", 0.0))) for z in pay_zones])
        phie = float(np.sum(h * phi_z) / np.sum(h))
        pv = np.maximum(h * phi_z, 1e-6)
        sw = float(np.sum(pv * sw_z) / np.sum(pv))
    return {
        "n_zones": n_zones,
        "n_pay_zones": len(pay_zones),
        "column_hcpt": round(column_hcpt, 2),
        "column_net_pay": round(column_net_pay, 1),
        "mean_zone_hcpt": round(column_hcpt / max(n_zones, 1), 2),
        "mean_zone_net_pay": round(column_net_pay / max(n_zones, 1), 1),
        "ntg_pay": round(column_net_pay / column_gross, 3) if column_gross > 0 else 0.0,
        "phie": round(phie, 3) if phie is not None else None,
        "sw": round(sw, 3) if sw is not None else None,
    }


def _build_shf_reconciliation_sentence(shf_p: Dict[str, Any]) -> str:
    """Describe the SHF vs log Sw agreement truthfully, including Pseudo-J, failure and missing-data cases."""
    sc = shf_p.get("ift_cos_theta", 26.0)
    src = shf_p.get("fit_source", "unspecified")
    cal_src = str(shf_p.get("calibration_source") or "scal").lower()
    pj_form = str(shf_p.get("pseudo_j_form") or "leverett_pc").lower()
    sat_col = str(shf_p.get("sat_col") or "SWE")
    if cal_src == "pseudo_j":
        form_lbl = (
            "simplified height formulation ($J_{\\text{pseudo}} = h\\sqrt{K/\\phi}$)"
            if pj_form == "height"
            else f"buoyancy-scaled Leverett $P_c$ formulation ($\\sigma\\cos\\theta = {sc}\\text{{ dynes/cm}}$)"
        )
        model_intro = f"The log-calibrated Pseudo-$J$ saturation-height model ({form_lbl}, fit source: {src})"
    else:
        model_intro = (
            f"The reservoir-rebased Leverett $J$-Function saturation-height model "
            f"($\\sigma\\cos\\theta = {sc}\\text{{ dynes/cm}}$, fit source: {src})"
        )
    rmse = shf_p.get("reconciliation_rmse")
    if rmse is None:
        return (
            f"{model_intro} could not be reconciled with log `{sat_col}` because too few overlapping "
            f"target-zone samples above the FWL were available. "
        )
    bias = shf_p.get("reconciliation_bias") or 0.0
    text = (
        f"{model_intro} gives $\\text{{RMSE}} = {rmse:.3f}\\text{{ v/v}}$ and mean bias "
        f"${bias:+.3f}\\text{{ v/v}}$ against wireline log `{sat_col}` (n={shf_p.get('reconciliation_n', 0)}). "
    )
    if rmse > 0.12:
        text += (
            "This exceeds the 0.12 v/v acceptance limit, so the saturation-height function does not yet reproduce "
            "the log saturation and should not be used to initialise the static model until the rock-type fits, "
            "FWL and fluid densities are revisited. "
        )
    if not shf_p.get("uses_saved_fit"):
        text += "No saved per-rock-type SHF fit was applied, so the curve uses a generic fallback J-function. "
    return text


def _build_rock_typing_narrative(
    rock_types: List[Dict[str, Any]],
    rt_sum: Dict[str, Any],
    cutoffs: List[float],
) -> str:
    """Narrative derived strictly from the fitted classes, cutoffs, method and their provenance."""
    n_rt = len(rock_types)
    cut_txt = ", ".join(f"{c:g}" for c in cutoffs) if cutoffs else "n/a"
    src = rt_sum.get("cutoff_source", "unspecified source")
    m_lbl = rt_sum.get("method_label") or "Hydraulic Flow Unit (FZI)"
    ind_sym = rt_sum.get("indicator") or "FZI"
    ind_unit = rt_sum.get("indicator_unit") or ""
    unit_suffix = f"\\text{{ {ind_unit}}}" if ind_unit else ""
    parts = [
        f"{m_lbl} partitioning on **{rt_sum.get('basis', 'Target-Zone Dataset')}** classified the "
        f"reservoir into **{n_rt}** Discrete Rock Types using {ind_sym} cut-offs of "
        f"${cut_txt}{unit_suffix}$ (source: {src}). "
    ]
    sep = rt_sum.get("phi_k_separation")
    if (
        isinstance(sep, dict)
        and sep.get("grouped_r2") is not None
        and sep.get("global_r2") is not None
    ):
        parts.append(
            f"Grouped rock-type $\\phi$-$K$ regression achieves $R^2 = {float(sep['grouped_r2']):.2f}$ "
            f"versus global ungrouped $R^2 = {float(sep['global_r2']):.2f}$ "
            f"($\\Delta R^2 = {float(sep.get('r2_gain') or 0.0):+.2f}$). "
        )
    dom = rt_sum.get("dominant_codes") or []
    if dom and rt_sum.get("dominant_kh_pct") is not None:
        parts.append(
            f"Flow capacity is concentrated in **{', '.join(dom)}**, which together hold "
            f"**{rt_sum['dominant_share_pct']:.1f}%** of samples and **{rt_sum['dominant_kh_pct']:.1f}%** of "
            f"cumulative permeability-thickness ($\\sum K\\cdot h$). "
        )
    weak = [
        r["name"].split("—")[0].strip()
        for r in rock_types
        if r.get("fit_status") != "fitted"
    ]
    if weak:
        parts.append(
            f"No porosity-permeability regression is reported for {', '.join(weak)} because fewer than "
            f"3 samples (or no porosity spread) fall in the class. "
        )
    if rt_sum.get("method_note"):
        parts.append(str(rt_sum["method_note"]) + " ")
    return "".join(parts).strip()


def _gather_and_analyze_fpt_data(
    project_id: int,
    wells_inventory: List[Dict[str, Any]],
    merged_configs: Dict[str, Any],
    fluid_contacts_rows: List[Dict[str, Any]],
    target_zones: List[str],
    fwl_val: Optional[float] = None,
    fwl_is_committed: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Gather and analyze Formation Pressure Test (FPT) data for Section 6.3 (GAP-13).

    Points are restricted to the target zones, valid quality and plausible pressure. Gradient fits are
    accepted only inside physical density ranges. Contact reconciliation is flagged INDICATIVE unless the
    reference FWL comes from a committed contact or an explicit user override (`fwl_is_committed`).
    """
    raw_points: List[Dict[str, Any]] = []

    # Priority 1: Direct injection in configs (e.g. tests or pre-calculated)
    if "fpt_points" in merged_configs and isinstance(
        merged_configs["fpt_points"], list
    ):
        raw_points = list(merged_configs["fpt_points"])
    elif any(int(w.get("pressure_test_count", 0)) > 0 for w in wells_inventory):
        try:
            from quick_pp.app.backend.services.fpt import _collect_fpt_points

            w_names = [w["name"] for w in wells_inventory]
            raw_points = _collect_fpt_points(int(project_id), w_names)
        except Exception as exc:
            logger.debug(f"Failed collecting FPT points via service: {exc}")

    if not raw_points:
        return {
            "has_data": False,
            "total_stations": 0,
            "valid_stations": 0,
            "well_fpt_rows": [],
            "fpt_gradient_rows": [],
            "fpt_contacts": [],
            "fitted_densities": {},
            "fwl": fwl_val,
        }, []

    # Filter valid stations: quality, finite depth, plausible pressure, and active target zone.
    tz_upper = {str(z).strip().upper() for z in (target_zones or []) if str(z).strip()}
    any_zone_info = any(
        str(p.get("zone") or "").strip() not in ("", "None", "nan") for p in raw_points
    )
    exclusions = {"quality": 0, "bad_pressure": 0, "no_depth": 0, "outside_target": 0}
    valid_points = []
    for p in raw_points:
        if str(p.get("test_quality", "VALID")).strip().upper() != "VALID":
            exclusions["quality"] += 1
            continue
        try:
            pr = float(p.get("pressure"))
            tv = p.get("tvdss")
            tv = float(tv) if tv is not None else float("nan")
        except (TypeError, ValueError):
            exclusions["bad_pressure"] += 1
            continue
        if not np.isfinite(tv):
            exclusions["no_depth"] += 1
            continue
        # Reject physically implausible points (< 0.2 or > 1.2 psi/ft equivalent over TVDSS).
        grad_eq = pr / max(tv * 3.28084, 1.0)
        if not np.isfinite(pr) or pr <= 0 or tv <= 0 or not (0.2 <= grad_eq <= 1.2):
            exclusions["bad_pressure"] += 1
            continue
        if tz_upper and any_zone_info:
            if str(p.get("zone") or "").strip().upper() not in tz_upper:
                exclusions["outside_target"] += 1
                continue
        valid_points.append(p)
    fpt_filter_note = (
        f"{len(valid_points)} of {len(raw_points)} stations retained for gradient analysis "
        f"(excluded: {exclusions['outside_target']} outside target zones, "
        f"{exclusions['quality']} non-valid quality, "
        f"{exclusions['bad_pressure']} implausible pressure, "
        f"{exclusions['no_depth']} without TVDSS)."
    )

    well_fpt_rows = []
    wells_with_pts = sorted({p["well_name"] for p in raw_points})
    for wn in wells_with_pts:
        w_all = [p for p in raw_points if p["well_name"] == wn]
        w_val = [p for p in valid_points if p["well_name"] == wn]
        tvdss_l = [
            float(p["tvdss"])
            for p in w_val
            if p.get("tvdss") is not None and np.isfinite(float(p["tvdss"]))
        ]
        p_l = [
            float(p["pressure"])
            for p in w_val
            if p.get("pressure") is not None and np.isfinite(float(p["pressure"]))
        ]
        mob_l = [
            float(p["mobility"])
            for p in w_val
            if p.get("mobility") is not None
            and np.isfinite(float(p["mobility"]))
            and float(p["mobility"]) > 0
        ]

        d_str = f"{min(tvdss_l):.1f} – {max(tvdss_l):.1f} m TVDss" if tvdss_l else "—"
        p_str = f"{min(p_l):.1f} – {max(p_l):.1f} psia" if p_l else "—"
        m_str = f"{min(mob_l):.1f} – {max(mob_l):.1f} mD/cP" if mob_l else "—"

        # Determine overpressure regime relative to normal hydrostatic (0.433 - 0.465 psi/ft)
        if tvdss_l and p_l:
            mean_p = float(np.mean(p_l))
            mean_z_ft = float(np.mean(tvdss_l)) * 3.28084
            grad_est = mean_p / max(mean_z_ft, 1.0)
            if grad_est < 0.42:
                regime = "Depleted / Sub-Hydrostatic"
            elif grad_est <= 0.47:
                regime = "Normal Hydrostatic"
            else:
                regime = "Moderately Overpressured"
        else:
            regime = "Normal Hydrostatic"

        well_fpt_rows.append(
            {
                "well_name": wn,
                "total_count": len(w_all),
                "valid_count": len(w_val),
                "depth_range": d_str,
                "pressure_range": p_str,
                "mobility_range": m_str,
                "overpressure_regime": regime,
            }
        )

    # Fit fluid gradients via FormationPressureAnalyzer — honoring saved FPT zone groups / compartments
    fpt_gradient_rows = []
    fpt_contacts = []
    fitted_densities: Dict[str, Dict[str, Any]] = {}
    compartment_summary: List[Dict[str, Any]] = []
    offset_warnings: List[Dict[str, Any]] = []
    excess_ref_mode = "shared"
    shared_reference: Optional[Dict[str, Any]] = None

    saved_fpt_entry = _load_saved_project_module_entry(
        int(project_id), "fpt", target_zones
    )
    saved_fpt_p = (
        saved_fpt_entry.get("params") if isinstance(saved_fpt_entry, dict) else None
    ) or {}
    saved_group_zones = bool(saved_fpt_p.get("groupZones", False))
    saved_zone_groups = (
        saved_fpt_p.get("zoneGroups")
        if isinstance(saved_fpt_p.get("zoneGroups"), list)
        else []
    )
    saved_group_mode = str(saved_fpt_p.get("groupMode") or "").strip().lower()
    if not saved_group_mode:
        if saved_group_zones and saved_zone_groups:
            saved_group_mode = "custom"
        elif "groupZones" in saved_fpt_p and not saved_group_zones:
            saved_group_mode = "none"
    excess_ref_mode = str(saved_fpt_p.get("excessRefMode") or "shared").strip().lower()

    if len(valid_points) >= 2:
        try:
            from quick_pp.app.backend.services.fpt import (
                build_zone_group_lookup,
                resolve_point_compartment,
            )
            from quick_pp.fluid_type import FormationPressureAnalyzer

            # Partition points into compartments from saved FPT mode/groups or live Tops Block/System tags
            compartments: List[Tuple[str, List[str], List[Dict[str, Any]]]] = []
            has_tops_tags = any(
                str(p.get("fault_block") or "").strip()
                or str(p.get("pressure_system") or "").strip()
                for p in valid_points
            )
            effective_report_mode = (
                saved_group_mode
                if saved_group_mode
                else ("tops" if has_tops_tags else "")
            )
            if effective_report_mode and effective_report_mode != "none":
                lookup = (
                    build_zone_group_lookup(saved_zone_groups)
                    if effective_report_mode == "custom"
                    else None
                )
                buckets: Dict[str, List[Dict[str, Any]]] = {}
                bucket_zones: Dict[str, set[str]] = {}
                for p in valid_points:
                    g_name, _ = resolve_point_compartment(
                        p, effective_report_mode, lookup=lookup, split_by_well=False
                    )
                    buckets.setdefault(g_name, []).append(p)
                    pz = str(p.get("zone") or "").strip()
                    if pz:
                        bucket_zones.setdefault(g_name, set()).add(pz)
                declared_zones_map = (
                    lookup.get("group_declared_zones", {}) if lookup else {}
                )
                ordered_names = [
                    g for g in (lookup.get("group_order") or []) if g in buckets
                ] + sorted(
                    g
                    for g in buckets
                    if not lookup or g not in (lookup.get("group_order") or [])
                )
                for b_name in ordered_names:
                    b_pts = buckets[b_name]
                    if len(b_pts) >= 2:
                        z_set = set(bucket_zones.get(b_name, set())) | set(
                            declared_zones_map.get(b_name, [])
                        )
                        compartments.append(
                            (b_name, sorted(z_set) if z_set else [b_name], b_pts)
                        )
            if not compartments:
                compartments = [
                    (
                        ", ".join(target_zones) if target_zones else "Target Reservoir",
                        list(target_zones or []),
                        valid_points,
                    )
                ]

            ref_fwl = fwl_val if fwl_val is not None else 2500.0
            for comp_name, comp_zones, comp_pts in compartments:
                fpa_df = pd.DataFrame(
                    {
                        "ID": [p.get("id", i + 1) for i, p in enumerate(comp_pts)],
                        "WELL_NAME": [p["well_name"] for p in comp_pts],
                        "TVDSS": [
                            float(p["tvdss"]) if p.get("tvdss") is not None else np.nan
                            for p in comp_pts
                        ],
                        "PRESSURE": [float(p["pressure"]) for p in comp_pts],
                        "FLUID_TYPE": [
                            str(p.get("fluid_type", "UNASSIGNED")).upper()
                            for p in comp_pts
                        ],
                        "TEST_QUALITY": [
                            str(p.get("test_quality", "VALID")).upper()
                            for p in comp_pts
                        ],
                        "MOBILITY": [p.get("mobility") for p in comp_pts],
                    }
                ).dropna(subset=["TVDSS", "PRESSURE"])

                if len(fpa_df) < 2:
                    continue

                fpa = FormationPressureAnalyzer(
                    fpa_df,
                    pressure_unit="psi",
                    depth_unit="m",
                    id_col="ID",
                )
                if all(f == "UNASSIGNED" for f in fpa_df["FLUID_TYPE"]):
                    fpa.auto_classify_points()

                fpa.fit_all()
                contacts_res = fpa.estimate_contacts()

                # Check intra-group zone pressure offsets if multiple zones are pooled
                if len(comp_zones) > 1:
                    try:
                        from quick_pp.app.backend.services.fpt import (
                            _check_group_zone_offsets,
                        )

                        z_off, z_warns = _check_group_zone_offsets(
                            comp_pts,
                            fpa,
                            "psi",
                            "m",
                        )
                        for w_msg in z_warns or []:
                            offset_warnings.append(
                                {
                                    "compartment": comp_name,
                                    "message": str(w_msg),
                                }
                            )
                        if not z_warns:
                            for o_item in z_off or []:
                                if isinstance(o_item, dict) and o_item.get("warning"):
                                    offset_warnings.append(
                                        {
                                            "compartment": comp_name,
                                            "message": str(o_item["warning"]),
                                        }
                                    )
                    except Exception:
                        pass

                comp_accepted_phases: set[str] = set()
                for fl, g in fpa.gradients.items():
                    g_dict = g.to_dict()
                    g_psi_m = _safe_float(g_dict.get("gradient"), 0.0)
                    g_psi_ft = round(g_psi_m * 0.3048, 4)
                    rho_gcc = round(_safe_float(g_dict.get("density_gcc"), 0.0), 3)
                    r2 = round(_safe_float(g_dict.get("r_squared"), 0.0), 3)
                    t_range = g_dict.get("tvdss_range", [0, 0])
                    t_str = (
                        f"{t_range[0]:.1f} – {t_range[1]:.1f} m TVDss"
                        if t_range and t_range[0] is not None
                        else "—"
                    )
                    intercept_v = _safe_float(g_dict.get("intercept"), 0.0)
                    datum_p = round(g_psi_m * ref_fwl + intercept_v, 1)

                    dens_bounds = {
                        "GAS": (0.02, 0.45),
                        "OIL": (0.40, 1.00),
                        "WATER": (0.95, 1.25),
                    }.get(str(fl).upper())
                    n_fit = int(g_dict.get("n_points", 0))
                    reject_reason = ""
                    if dens_bounds and not (
                        dens_bounds[0] <= rho_gcc <= dens_bounds[1]
                    ):
                        reject_reason = (
                            f"density {rho_gcc:.3f} g/cc outside physical range "
                            f"{dens_bounds[0]:.2f}–{dens_bounds[1]:.2f}"
                        )
                    elif n_fit < 3:
                        reject_reason = f"only {n_fit} station(s)"
                    elif r2 < 0.80:
                        reject_reason = f"poor fit (R²={r2:.2f})"

                    t_lo = t_range[0] if t_range and t_range[0] is not None else None
                    t_hi = t_range[1] if t_range and len(t_range) > 1 else None
                    if t_lo is not None and t_hi is not None:
                        fit_zones = sorted(
                            {
                                str(p.get("zone")).strip()
                                for p in comp_pts
                                if p.get("tvdss") is not None
                                and t_lo - 0.5 <= float(p["tvdss"]) <= t_hi + 0.5
                                and str(p.get("zone") or "").strip()
                                not in ("", "None", "nan")
                            }
                        )
                    else:
                        fit_zones = []
                    zone_label = (
                        comp_name
                        if len(compartments) > 1
                        else (", ".join(fit_zones) if fit_zones else comp_name)
                    )

                    fpt_gradient_rows.append(
                        {
                            "compartment": comp_name,
                            "zone": zone_label,
                            "member_zones": comp_zones,
                            "fluid_type": fl.title(),
                            "gradient_psi_ft": g_psi_ft,
                            "density_gcc": rho_gcc,
                            "datum_pressure": datum_p,
                            "r_squared": r2,
                            "n_points": n_fit,
                            "tvdss_range": t_str,
                            "accepted": not reject_reason,
                            "reject_reason": reject_reason,
                        }
                    )
                    if not reject_reason:
                        comp_accepted_phases.add(fl.upper())
                        if (
                            fl.upper() not in fitted_densities
                            or n_fit > fitted_densities[fl.upper()].get("n_points", 0)
                        ):
                            fitted_densities[fl.upper()] = {
                                "density_gcc": rho_gcc,
                                "r_squared": r2,
                                "n_points": n_fit,
                                "gradient_psi_ft": g_psi_ft,
                                "fluid_type": fl,
                            }
                        if (
                            fl.upper() == "WATER"
                            and shared_reference is None
                            and g_psi_m > 0
                        ):
                            shared_reference = {
                                "gradient_psi_m": round(g_psi_m, 4),
                                "intercept_psi": round(intercept_v, 2),
                                "label": f"fitted water ({rho_gcc:.2f} g/cc)",
                            }

                compartment_summary.append(
                    {
                        "name": comp_name,
                        "zones": comp_zones,
                        "n_stations": len(comp_pts),
                        "accepted_phases": sorted(comp_accepted_phases),
                    }
                )

                if len(comp_accepted_phases) < 2:
                    contacts_res = {}
                for c_key, c_val in contacts_res.items():
                    c_dict = c_val.to_dict()
                    c_type_up = str(c_dict.get("contact_type", c_key)).upper()
                    p50_tvdss = _safe_float(c_dict.get("tvdss_p50"))
                    p10_tvdss = _safe_float(c_dict.get("tvdss_p10"), p50_tvdss)
                    p90_tvdss = _safe_float(c_dict.get("tvdss_p90"), p50_tvdss)
                    p_contact = _safe_float(c_dict.get("pressure_at_contact"), 0.0)
                    is_water_contact = c_type_up in ("FWL", "OWC", "GWC")
                    if is_water_contact:
                        delta_log: Optional[float] = round(p50_tvdss - ref_fwl, 1)
                        if not fwl_is_committed:
                            status_str = (
                                "INDICATIVE (no committed contact to reconcile against)"
                            )
                        elif abs(delta_log) <= 2.0:
                            status_str = "✓ RECONCILED (< 2.0 m)"
                        else:
                            status_str = f"Δ = {delta_log:+.1f} m"
                    else:
                        # Never compare GOC against ref_fwl
                        delta_log = None
                        status_str = "PRESSURE INTERSECTION (GOC)"

                    if c_dict.get("is_extrapolated"):
                        status_str = f"{status_str} · Extrapolated"

                    c_lbl = c_dict.get("label", c_dict.get("contact_type", c_key))
                    if len(compartments) > 1:
                        c_lbl = f"{c_lbl} ({comp_name})"
                    fpt_contacts.append(
                        {
                            "compartment": comp_name,
                            "contact_type": c_lbl,
                            "fluid_pair": c_dict.get("fluid_pair"),
                            "tvdss_p50": p50_tvdss,
                            "tvdss_p10": p10_tvdss,
                            "tvdss_p90": p90_tvdss,
                            "pressure_at_contact": p_contact,
                            "is_extrapolated": bool(
                                c_dict.get("is_extrapolated", False)
                            ),
                            "delta_log_tvdss": delta_log,
                            "status": status_str,
                        }
                    )
        except Exception as exc:
            logger.debug(f"Formation pressure gradient regression fallback: {exc}")

    fpt_summary = {
        "has_data": len(raw_points) > 0,
        "total_stations": len(raw_points),
        "valid_stations": len(valid_points),
        "well_fpt_rows": well_fpt_rows,
        "fpt_gradient_rows": fpt_gradient_rows,
        "fpt_contacts": fpt_contacts,
        "fitted_densities": fitted_densities,
        "fwl": fwl_val,
        "filter_note": fpt_filter_note,
        "fwl_is_committed": fwl_is_committed,
        "rejected_fits": [r for r in fpt_gradient_rows if not r.get("accepted", True)],
        "grouped_compartments": len(compartment_summary) > 1
        or bool(saved_group_zones and saved_zone_groups),
        "compartment_summary": compartment_summary,
        "offset_warnings": offset_warnings,
        "excess_ref_mode": excess_ref_mode,
        "shared_reference": shared_reference,
    }
    return fpt_summary, valid_points
