"""Per-depth resolution of project-level fluid systems.

A fluid system holds the fluid properties of one pressure system (formation water
salinity, oil API, GOR, gas SG). Formation tops tag each interval with a
``pressure_system`` name, which the merged well DataFrame exposes as the
``PRESSURE_SYSTEM`` column. This module maps those names onto per-row property
arrays so calculations can use them in place of a single global value.

Rules:
  * Matching is by case-insensitive name.
  * A blank property, an untagged interval, or an unknown system name yields NaN,
    and callers fall back to their request-level default for those rows.
  * Phase (gas / oil / water) is decided by fluid contacts, not by the fluid system.
    When contacts leave a row unconstrained and the system defines only one
    hydrocarbon phase, that phase is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from quick_pp import logger
from quick_pp.database import objects as db_objects

FLUID_SYSTEM_FIELDS: Tuple[str, ...] = (
    "formation_water_salinity_ppm",
    "oil_api",
    "gor_scf_stb",
    "gas_sg",
)

# scf/stb -> Sm3/Sm3
SCF_STB_TO_SM3_SM3 = 0.1781076067


def _opt_float(val: Any) -> Optional[float]:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def load_fluid_system_map(project_id: int) -> Dict[str, Dict[str, Optional[float]]]:
    """Stored fluid systems keyed by lower-case name. Returns {} on any failure."""
    # Resolve get_db at call time via the database service so the session source is the
    # same one the calling endpoint uses (and test fixtures that patch it apply here too).
    from quick_pp.app.backend.services import database as _db_service

    try:
        with _db_service.get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            df = proj.get_fluid_systems(include_tops_systems=False)
    except Exception as exc:
        logger.debug(f"Fluid systems unavailable for project {project_id}: {exc}")
        return {}
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for rec in df.to_dict(orient="records"):
        name = str(rec.get("name") or "").strip()
        if not name:
            continue
        vals = {f: _opt_float(rec.get(f)) for f in FLUID_SYSTEM_FIELDS}
        if any(v is not None for v in vals.values()):
            out[name.lower()] = {"name": name, **vals}
    return out


def row_system_keys(df: pd.DataFrame) -> np.ndarray:
    """Lower-case pressure system name per row ('' when untagged)."""
    if "PRESSURE_SYSTEM" not in df.columns:
        return np.full(len(df), "", dtype=object)
    raw = df["PRESSURE_SYSTEM"].astype(object).to_numpy()
    keys = np.full(len(df), "", dtype=object)
    for i, v in enumerate(raw):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            continue
        s = str(v).strip()
        if s and s.lower() not in ("nan", "none", "null"):
            keys[i] = s.lower()
    return keys


@dataclass
class FluidSystemRows:
    """Per-row fluid system properties (NaN where not defined)."""

    keys: np.ndarray
    values: Dict[str, np.ndarray]
    systems: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)

    def array(self, name: str) -> np.ndarray:
        return self.values[name]

    def with_default(self, name: str, default: float) -> Tuple[np.ndarray, int]:
        """Values with NaN replaced by ``default``; also returns the count of rows from fluid systems."""
        arr = self.values[name]
        mask = np.isfinite(arr)
        return np.where(mask, arr, float(default)), int(mask.sum())

    def summary(self, name: str) -> Dict[str, Any]:
        """Which systems supplied ``name`` and on how many rows (for response metadata)."""
        arr = self.values[name]
        used: Dict[str, Any] = {}
        for key, sys_vals in self.systems.items():
            if sys_vals.get(name) is None:
                continue
            n = int(np.sum((self.keys == key) & np.isfinite(arr)))
            if n:
                used[str(sys_vals["name"])] = {"value": sys_vals[name], "rows": n}
        return {"rows": int(np.isfinite(arr).sum()), "systems": used}


def resolve_fluid_system_rows(
    df: pd.DataFrame, systems: Dict[str, Dict[str, Optional[float]]]
) -> FluidSystemRows:
    """Map ``systems`` onto the rows of ``df`` via its ``PRESSURE_SYSTEM`` column."""
    n = len(df)
    keys = row_system_keys(df)
    values = {f: np.full(n, np.nan, dtype=float) for f in FLUID_SYSTEM_FIELDS}
    if systems and n:
        for key, sys_vals in systems.items():
            mask = keys == key
            if not mask.any():
                continue
            for f in FLUID_SYSTEM_FIELDS:
                v = sys_vals.get(f)
                if v is not None:
                    values[f][mask] = float(v)
    return FluidSystemRows(keys=keys, values=values, systems=systems)


def load_fluid_system_rows(project_id: int, df: pd.DataFrame) -> FluidSystemRows:
    return resolve_fluid_system_rows(df, load_fluid_system_map(project_id))


def infer_hc_phase(rows: FluidSystemRows, contact_phase: np.ndarray) -> np.ndarray:
    """Per-row hydrocarbon phase: 'GAS' | 'OIL' | '' (undecided).

    Contacts decide first ('GAS'/'OIL' from ``contact_phase``). Where contacts leave
    a row unconstrained, a system defining only gas SG is gas and one defining only
    oil API/GOR is oil. Rows with both or neither stay ''.
    """
    n = len(rows.keys)
    phase = np.full(n, "", dtype=object)
    cp = np.asarray(contact_phase, dtype=object) if contact_phase is not None else None
    if cp is not None and len(cp) == n:
        phase[cp == "GAS"] = "GAS"
        phase[cp == "OIL"] = "OIL"
    has_gas = np.isfinite(rows.values["gas_sg"])
    has_oil = np.isfinite(rows.values["oil_api"]) | np.isfinite(
        rows.values["gor_scf_stb"]
    )
    undecided = phase == ""
    if cp is not None and len(cp) == n:
        undecided &= cp != "WATER"
    phase[undecided & has_gas & ~has_oil] = "GAS"
    phase[undecided & has_oil & ~has_gas] = "OIL"
    return phase


def group_rows_by_system(rows: FluidSystemRows) -> List[Tuple[str, np.ndarray]]:
    """(system key, row mask) for every system present in the rows, '' for untagged/unknown."""
    groups: List[Tuple[str, np.ndarray]] = []
    known = set(rows.systems)
    covered = np.zeros(len(rows.keys), dtype=bool)
    for key in known:
        mask = rows.keys == key
        if mask.any():
            groups.append((key, mask))
            covered |= mask
    if (~covered).any():
        groups.append(("", ~covered))
    return groups


def expected_phase_densities(
    sys_vals: Dict[str, Optional[float]],
    tvdss_m: float,
    pressure_psi: Optional[float] = None,
    temp_grad_c_per_km: float = 30.0,
    surf_temp_c: float = 25.0,
) -> Dict[str, Optional[float]]:
    """In-situ density (g/cc) expected for each phase the fluid system defines.

    Water uses salinity, oil uses API + GOR (blank GOR = dead oil), gas uses gas SG.
    Temperature comes from the geothermal gradient at ``tvdss_m``; pressure from the
    measured ``pressure_psi`` when given, else a hydrostatic estimate.
    Phases without inputs are returned as None.
    """
    from quick_pp.fluid_type import estimate_fluid_properties

    tvd = max(float(tvdss_m), 0.0)
    pres_mpa = (
        float(pressure_psi) * 0.006894757 + 0.1013
        if pressure_psi is not None and np.isfinite(pressure_psi)
        else None
    )
    sal = sys_vals.get("formation_water_salinity_ppm")
    api = sys_vals.get("oil_api")
    gor = sys_vals.get("gor_scf_stb")
    sg = sys_vals.get("gas_sg")
    props = estimate_fluid_properties(
        tvd=np.array([tvd]),
        temp_grad=float(temp_grad_c_per_km),
        surf_temp=float(surf_temp_c),
        gas_gravity=float(sg) if sg is not None and sg > 0 else 0.65,
        oil_api=float(api) if api is not None else 35.0,
        gor=float(gor) * SCF_STB_TO_SM3_SM3 if gor is not None else 0.0,
        salinity_ppm=float(sal) if sal is not None else 30000.0,
        pres_curve=np.array([pres_mpa]) if pres_mpa is not None else None,
    )

    def _v(key: str) -> Optional[float]:
        val = float(np.asarray(props[key], dtype=float).ravel()[0])
        return round(val, 4) if np.isfinite(val) else None

    return {
        "WATER": _v("RHO_W") if sal is not None else None,
        "OIL": _v("RHO_O") if (api is not None or gor is not None) else None,
        "GAS": _v("RHO_G") if sg is not None else None,
        "temperature_c": round(surf_temp_c + temp_grad_c_per_km * tvd / 1000.0, 1),
        "pressure_mpa": round(pres_mpa, 3) if pres_mpa is not None else None,
    }
