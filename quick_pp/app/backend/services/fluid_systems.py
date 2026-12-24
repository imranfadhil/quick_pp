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

FLUID_SYSTEM_NUMERIC_FIELDS: Tuple[str, ...] = (
    "formation_water_salinity_ppm",
    "rw_ref",
    "rw_ref_temp_c",
    "oil_api",
    "gor_scf_stb",
    "gas_sg",
)
FLUID_SYSTEM_STR_FIELDS: Tuple[str, ...] = ("salinity_source",)
FLUID_SYSTEM_FIELDS: Tuple[str, ...] = (
    *FLUID_SYSTEM_NUMERIC_FIELDS,
    *FLUID_SYSTEM_STR_FIELDS,
)

# Default relative Rw uncertainty (half-width / 1-sigma guidance) by provenance tier
SALINITY_SOURCE_REL_UNCERTAINTY: Dict[str, float] = {
    "water_sample": 0.05,
    "water_chemistry": 0.07,
    "pickett": 0.10,
    "sp": 0.15,
    "regional_analog": 0.25,
}

# scf/stb -> Sm3/Sm3
SCF_STB_TO_SM3_SM3 = 0.1781076067


def _opt_float(val: Any) -> Optional[float]:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _opt_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return None
    return s


def load_fluid_system_map(project_id: int) -> Dict[str, Dict[str, Any]]:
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
    out: Dict[str, Dict[str, Any]] = {}
    for rec in df.to_dict(orient="records"):
        name = str(rec.get("name") or "").strip()
        if not name:
            continue
        vals: Dict[str, Any] = {
            f: _opt_float(rec.get(f)) for f in FLUID_SYSTEM_NUMERIC_FIELDS
        }
        for sf in FLUID_SYSTEM_STR_FIELDS:
            vals[sf] = _opt_str(rec.get(sf))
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
    systems: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    sources: np.ndarray = field(default_factory=lambda: np.array([], dtype=object))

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
    df: pd.DataFrame, systems: Dict[str, Dict[str, Any]]
) -> FluidSystemRows:
    """Map ``systems`` onto the rows of ``df`` via its ``PRESSURE_SYSTEM`` column."""
    from quick_pp.saturation import salinity_from_rw

    n = len(df)
    keys = row_system_keys(df)
    values = {f: np.full(n, np.nan, dtype=float) for f in FLUID_SYSTEM_NUMERIC_FIELDS}
    sources = np.full(n, "", dtype=object)
    if systems and n:
        for key, sys_vals in systems.items():
            mask = keys == key
            if not mask.any():
                continue
            for f in FLUID_SYSTEM_NUMERIC_FIELDS:
                v = sys_vals.get(f)
                if v is not None:
                    values[f][mask] = float(v)
            # If direct measured rw_ref is provided without explicit salinity, derive
            # NaCl-equivalent salinity via Bateman-Konen Gen-9 + Arps so brine density,
            # neutron Cl, and continuous-m stay consistent with rw_ref.
            rw_ref_val = sys_vals.get("rw_ref")
            if (
                rw_ref_val is not None
                and rw_ref_val > 0
                and sys_vals.get("formation_water_salinity_ppm") is None
            ):
                t_ref = (
                    float(sys_vals["rw_ref_temp_c"])
                    if sys_vals.get("rw_ref_temp_c") is not None
                    else 25.0
                )
                derived_sal = float(salinity_from_rw(float(rw_ref_val), temp_c=t_ref))
                if np.isfinite(derived_sal) and derived_sal > 0:
                    values["formation_water_salinity_ppm"][mask] = derived_sal
            src_val = sys_vals.get("salinity_source")
            if src_val:
                sources[mask] = str(src_val)
    return FluidSystemRows(keys=keys, values=values, systems=systems, sources=sources)


def resolve_water_salinity_and_rw(
    rows: FluidSystemRows,
    temp_c: np.ndarray,
    default_salinity: float = 35000.0,
    fallback_mode: str = "default",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[Dict[str, Any]]]:
    """Resolve per-row salinity (ppm wt), Rw (ohm.m), relative Rw uncertainty, and metadata.

    Precedence per row:
      1. Pressure system ``rw_ref @ rw_ref_temp_c`` (Arps-shifted directly to ``temp_c``).
      2. Pressure system ``formation_water_salinity_ppm`` (Bateman-Konen Gen-9 + Arps).
      3. When ``fallback_mode == 'nearest_salinity'`` and at least one row matched a Fluid System,
         untagged/blank rows inherit **salinity / Rw_ref only** from the nearest tagged pressure
         system along depth (``ffill`` then ``bfill``) — hydrocarbon PVT (oil API, GOR, gas SG)
         is never propagated across stratigraphic boundaries.
      4. Request fallback ``default_salinity`` (Bateman-Konen Gen-9 + Arps).
    """
    from quick_pp.saturation import estimate_rw_temperature_salinity, salinity_from_rw

    t_arr = np.asarray(temp_c, dtype=float)
    n = len(rows.keys)
    fb_mode = str(fallback_mode or "default").strip().lower()
    if fb_mode not in ("default", "nearest_salinity"):
        fb_mode = "default"
    sal_default = max(float(default_salinity), 100.0)
    sal_arr = np.full(n, sal_default, dtype=float)
    rw_arr = np.asarray(
        estimate_rw_temperature_salinity(t_arr, sal_arr), dtype=float
    ).ravel()
    rel_unc_arr = np.full(n, 0.15, dtype=float)

    rw_ref_arr = rows.values["rw_ref"]
    rw_ref_t_arr = rows.values["rw_ref_temp_c"]
    sal_fs_arr = rows.values["formation_water_salinity_ppm"]

    has_rw_ref = np.isfinite(rw_ref_arr) & (rw_ref_arr > 0.0)
    has_sal_fs = np.isfinite(sal_fs_arr) & (sal_fs_arr > 0.0)
    from_fs = has_rw_ref | has_sal_fs

    if has_sal_fs.any():
        sal_arr = np.where(has_sal_fs, np.maximum(sal_fs_arr, 100.0), sal_arr)
        rw_sal = np.asarray(
            estimate_rw_temperature_salinity(t_arr, sal_arr), dtype=float
        ).ravel()
        rw_arr = np.where(has_sal_fs, rw_sal, rw_arr)

    if has_rw_ref.any():
        t_ref_c = np.where(np.isfinite(rw_ref_t_arr), rw_ref_t_arr, 25.0)
        t_ref_f = np.maximum(t_ref_c * 9.0 / 5.0 + 32.0, 40.0)
        t_f = np.maximum(t_arr * 9.0 / 5.0 + 32.0, 40.0)
        rw_shifted = rw_ref_arr * (t_ref_f + 6.77) / (t_f + 6.77)
        rw_arr = np.where(has_rw_ref, rw_shifted, rw_arr)
        # Ensure sal_arr is populated from rw_ref wherever explicit salinity was blank
        need_sal = has_rw_ref & ~has_sal_fs
        if need_sal.any():
            derived_sal = np.asarray(
                salinity_from_rw(rw_ref_arr[need_sal], t_ref_c[need_sal]), dtype=float
            ).ravel()
            sal_arr[need_sal] = np.maximum(
                np.where(np.isfinite(derived_sal), derived_sal, sal_default), 100.0
            )

    # Provenance-based default relative Rw uncertainty
    if len(rows.sources) == n:
        for i in range(n):
            src = str(rows.sources[i] or "").strip().lower()
            if src in SALINITY_SOURCE_REL_UNCERTAINTY:
                rel_unc_arr[i] = SALINITY_SOURCE_REL_UNCERTAINTY[src]
            elif has_rw_ref[i]:
                rel_unc_arr[i] = SALINITY_SOURCE_REL_UNCERTAINTY["water_sample"]

    propagated_mask = np.zeros(n, dtype=bool)
    if fb_mode == "nearest_salinity" and from_fs.any() and not from_fs.all():
        # Propagate ONLY water salinity / Rw_ref (ffill then bfill) to untagged intervals.
        sal_matched = pd.Series(np.where(from_fs, sal_arr, np.nan), dtype=float)
        sal_prop = sal_matched.ffill().bfill().to_numpy(dtype=float)

        # Preserve direct rw_ref if the nearest tagged system supplied measured rw_ref
        rw_ref_matched = pd.Series(
            np.where(has_rw_ref, rw_ref_arr, np.nan), dtype=float
        )
        rw_ref_t_matched = pd.Series(
            np.where(
                has_rw_ref,
                np.where(np.isfinite(rw_ref_t_arr), rw_ref_t_arr, 25.0),
                np.nan,
            ),
            dtype=float,
        )
        # Track whether nearest tagged row used rw_ref vs salinity (so a salinity-only system
        # between an rw_ref system and an untagged zone doesn't leak stale rw_ref across it)
        kind_matched = pd.Series(
            np.where(has_rw_ref, 2.0, np.where(has_sal_fs, 1.0, np.nan)), dtype=float
        )
        kind_prop = kind_matched.ffill().bfill().to_numpy(dtype=float)
        rw_ref_prop = rw_ref_matched.ffill().bfill().to_numpy(dtype=float)
        rw_ref_t_prop = rw_ref_t_matched.ffill().bfill().to_numpy(dtype=float)

        untagged = (~from_fs) & np.isfinite(sal_prop)
        if untagged.any():
            propagated_mask = untagged
            sal_arr = np.where(untagged, np.maximum(sal_prop, 100.0), sal_arr)
            rw_from_sal = np.asarray(
                estimate_rw_temperature_salinity(t_arr, sal_arr), dtype=float
            ).ravel()
            rw_arr = np.where(untagged, rw_from_sal, rw_arr)

            prop_rw_ref = (
                untagged
                & (kind_prop == 2.0)
                & np.isfinite(rw_ref_prop)
                & (rw_ref_prop > 0.0)
            )
            if prop_rw_ref.any():
                t_ref_f_p = np.maximum(
                    np.where(np.isfinite(rw_ref_t_prop), rw_ref_t_prop, 25.0)
                    * 9.0
                    / 5.0
                    + 32.0,
                    40.0,
                )
                t_f_p = np.maximum(t_arr * 9.0 / 5.0 + 32.0, 40.0)
                rw_shifted_p = rw_ref_prop * (t_ref_f_p + 6.77) / (t_f_p + 6.77)
                rw_arr = np.where(prop_rw_ref, rw_shifted_p, rw_arr)

            # Extrapolating salinity across a stratigraphic boundary carries higher uncertainty
            rel_unc_arr = np.where(untagged, np.maximum(rel_unc_arr, 0.20), rel_unc_arr)

    if not from_fs.any():
        return sal_arr, rw_arr, rel_unc_arr, None

    used: Dict[str, Any] = {}
    for key, sys_vals in rows.systems.items():
        mask = (rows.keys == key) & from_fs
        cnt = int(mask.sum())
        if not cnt:
            continue
        rw_med = (
            round(float(np.nanmedian(rw_arr[mask])), 4)
            if np.isfinite(rw_arr[mask]).any()
            else None
        )
        sal_med = (
            round(float(np.nanmedian(sal_arr[mask])), 1)
            if np.isfinite(sal_arr[mask]).any()
            else None
        )
        used[str(sys_vals["name"])] = {
            "value": sys_vals.get("formation_water_salinity_ppm")
            if sys_vals.get("formation_water_salinity_ppm") is not None
            else sal_med,
            "rw_ref": sys_vals.get("rw_ref"),
            "rw_ref_temp_c": (
                sys_vals.get("rw_ref_temp_c")
                if sys_vals.get("rw_ref_temp_c") is not None
                else (25.0 if sys_vals.get("rw_ref") is not None else None)
            ),
            "salinity_source": sys_vals.get("salinity_source"),
            "rw_p50": rw_med,
            "rows": cnt,
        }

    prop_count = int(propagated_mask.sum())
    meta = {
        "rows": int(from_fs.sum()),
        "total_rows": n,
        "propagated_rows": prop_count,
        "fallback_rows": int(n - from_fs.sum() - prop_count),
        "fallback_mode": fb_mode,
        "systems": used,
    }
    return sal_arr, rw_arr, rel_unc_arr, meta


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
    if sal is None and sys_vals.get("rw_ref") is not None and sys_vals["rw_ref"] > 0:
        from quick_pp.saturation import salinity_from_rw

        t_ref = (
            float(sys_vals["rw_ref_temp_c"])
            if sys_vals.get("rw_ref_temp_c") is not None
            else 25.0
        )
        sal = float(salinity_from_rw(float(sys_vals["rw_ref"]), temp_c=t_ref))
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


def build_fluid_salinity_provenance_params(
    fluid_salinity_meta: Optional[Dict[str, Any]],
    *,
    rw_values: Any,
    salinity_ppm: float,
    default_salinity: float,
    use_pickett_rw: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Build structured ``params_used`` entries for ``water_salinity_ppm`` and ``rw_p50``.

    When project Fluid Systems are applied, preserves per-pressure-system salinity and
    downhole ``Rw`` values in ``{"systems": {...}, "fallback": {...}}`` form instead of
    collapsing all pressure systems into a single whole-well median scalar.
    """
    rw_arr = np.asarray(rw_values, dtype=float)
    rw_med = (
        round(float(np.nanmedian(rw_arr)), 4)
        if rw_arr.size > 0 and np.isfinite(rw_arr).any()
        else None
    )

    systems_dict = (
        fluid_salinity_meta.get("systems")
        if isinstance(fluid_salinity_meta, dict)
        and isinstance(fluid_salinity_meta.get("systems"), dict)
        else None
    )
    if not systems_dict:
        rw_origin = "calibrated" if use_pickett_rw else "user"
        return {
            "rw_p50": {"value": rw_med, "origin": rw_origin},
            "water_salinity_ppm": {
                "value": round(float(salinity_ppm), 0),
                "origin": rw_origin,
            },
        }

    fb_rows = int(fluid_salinity_meta.get("fallback_rows") or 0)
    prop_rows = int(fluid_salinity_meta.get("propagated_rows") or 0)
    fb_mode = str(fluid_salinity_meta.get("fallback_mode") or "default")
    has_fb = fb_rows > 0
    sal_origin = (
        "fluid_system + fallback"
        if has_fb
        else ("fluid_system + nearest" if prop_rows > 0 else "fluid_system")
    )

    sal_by_sys: Dict[str, float] = {}
    rw_by_sys: Dict[str, float] = {}
    for sys_name, s_info in systems_dict.items():
        if not isinstance(s_info, dict):
            continue
        s_val = s_info.get("value")
        if s_val is not None:
            try:
                fv = float(s_val)
                if np.isfinite(fv):
                    sal_by_sys[str(sys_name)] = round(fv, 0)
            except (TypeError, ValueError):
                pass
        rw_v = s_info.get("rw_p50")
        if rw_v is not None:
            try:
                fv_rw = float(rw_v)
                if np.isfinite(fv_rw):
                    rw_by_sys[str(sys_name)] = round(fv_rw, 4)
            except (TypeError, ValueError):
                pass

    if sal_by_sys:
        sal_val_obj: Dict[str, Any] = {"systems": sal_by_sys}
        if has_fb:
            sal_val_obj["fallback"] = {
                "rows": fb_rows,
                "mode": fb_mode,
                "value": round(float(default_salinity), 0),
            }
        elif prop_rows > 0:
            sal_val_obj["fallback"] = {
                "rows": prop_rows,
                "mode": "nearest_salinity",
            }
        sal_entry: Dict[str, Any] = {"value": sal_val_obj, "origin": sal_origin}
    else:
        sal_entry = {"value": round(float(salinity_ppm), 0), "origin": sal_origin}

    if use_pickett_rw:
        rw_entry: Dict[str, Any] = {"value": rw_med, "origin": "calibrated"}
    elif rw_by_sys:
        rw_val_obj: Dict[str, Any] = {"systems": rw_by_sys}
        if has_fb:
            rw_val_obj["fallback"] = {"rows": fb_rows, "mode": fb_mode}
        elif prop_rows > 0:
            rw_val_obj["fallback"] = {"rows": prop_rows, "mode": "nearest_salinity"}
        rw_entry = {"value": rw_val_obj, "origin": sal_origin}
    else:
        rw_entry = {"value": rw_med, "origin": sal_origin}

    return {
        "rw_p50": rw_entry,
        "water_salinity_ppm": sal_entry,
    }
