"""Centralized 7-Level Zone Parameter Cascade Resolver.

Enforces a single deterministic backend precedence hierarchy across overlapping
depth intervals and project/well configurations:

    1. ``depth_override``      (explicit analyst depth-interval override; last-wins on overlap)
    2. ``electrical_zone``     (zonal electrical parameters: a, m, n, Rw, continuous m)
    3. ``fluid_system``        (reservoir pressure-system fluid properties & salinity/Rw_ref)
    4. ``stratigraphic_zone``  (formation-top / zone-level parameter map)
    5. ``well_config``         (well-level configured default)
    6. ``project_default``     (project-level configured default)
    7. ``global_constant``     (canonical ``quick_pp/constants.py`` fallback)

Every resolution returns both the sample-aligned parameter array AND per-sample
/ per-zone provenance origin tags so calculation responses and UI inspectors can
echo exact parameter lineage without guesswork.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

PRECEDENCE_ORDER: Tuple[str, ...] = (
    "depth_override",
    "electrical_zone",
    "fluid_system",
    "stratigraphic_zone",
    "well_config",
    "project_default",
    "global_constant",
)


@dataclass(frozen=True)
class CascadeResolution:
    """Resolved sample-level values plus provenance origin per sample and per zone."""

    param_name: str
    values: np.ndarray
    origins: List[str]
    origin_counts: Dict[str, int]
    zone_provenance: Dict[str, Dict[str, Any]]

    def to_summary_dict(self) -> Dict[str, Any]:
        finite = self.values[np.isfinite(self.values)]
        return {
            "param_name": self.param_name,
            "precedence_order": list(PRECEDENCE_ORDER),
            "origin_counts": dict(self.origin_counts),
            "zone_provenance": dict(self.zone_provenance),
            "min": float(np.min(finite)) if len(finite) else None,
            "max": float(np.max(finite)) if len(finite) else None,
            "mean": float(np.mean(finite)) if len(finite) else None,
        }


def _to_finite_float(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _norm_key(s: Any) -> str:
    return str(s or "").strip().lower()


def _resolve_zones_per_depth(
    depths: np.ndarray,
    zones: Optional[Sequence[Any]] = None,
    tops: Optional[Iterable[Dict[str, Any]]] = None,
) -> Tuple[List[str], List[Optional[str]]]:
    """Return ``(zone_names, pressure_systems)`` aligned to ``depths``."""
    n = len(depths)
    zone_out = [""] * n
    ps_out: List[Optional[str]] = [None] * n

    if zones is not None and len(zones) == n:
        zone_out = [str(z or "").strip() for z in zones]

    sorted_tops = sorted(
        [
            {
                "name": str(t.get("name") or t.get("zone_name") or "").strip(),
                "depth": _to_finite_float(
                    t.get("depth") if "depth" in t else t.get("top")
                ),
                "pressure_system": str(t.get("pressure_system") or "").strip() or None,
            }
            for t in (tops or [])
            if _to_finite_float(t.get("depth") if "depth" in t else t.get("top"))
            is not None
        ],
        key=lambda t: float(t["depth"]),
    )

    if not sorted_tops:
        return zone_out, ps_out

    top_depths = np.array([float(t["depth"]) for t in sorted_tops], dtype=np.float64)
    finite_mask = np.isfinite(depths)
    if np.any(finite_mask):
        idxs = np.searchsorted(top_depths, depths[finite_mask], side="right") - 1
        finite_positions = np.flatnonzero(finite_mask)
        top_names = [t["name"] for t in sorted_tops]
        top_ps = [t["pressure_system"] for t in sorted_tops]
        hit_mask = idxs >= 0
        for pos, top_idx in zip(
            finite_positions[hit_mask], idxs[hit_mask], strict=True
        ):
            i = int(pos)
            t_i = int(top_idx)
            if not zone_out[i]:
                zone_out[i] = top_names[t_i]
            ps_out[i] = top_ps[t_i]
    return zone_out, ps_out


def resolve_parameter_cascade(
    depths: Sequence[float],
    param_name: str,
    *,
    zones: Optional[Sequence[Any]] = None,
    tops: Optional[Iterable[Dict[str, Any]]] = None,
    depth_overrides: Optional[Iterable[Dict[str, Any]]] = None,
    electrical_zones: Optional[Iterable[Dict[str, Any]]] = None,
    fluid_systems: Optional[Iterable[Dict[str, Any]]] = None,
    stratigraphic_zones: Optional[Dict[str, Dict[str, Any]]] = None,
    well_config: Optional[Dict[str, Any]] = None,
    project_defaults: Optional[Dict[str, Any]] = None,
    global_default: Optional[float] = None,
) -> CascadeResolution:
    """Resolve ``param_name`` across all 7 precedence levels for every sample in ``depths``.

    Parameters
    ----------
    depths:
        Sample measured depths (same unit as tops and depth_overrides).
    param_name:
        Parameter key to resolve (e.g. ``'m'``, ``'n'``, ``'a'``, ``'rw'``,
        ``'water_salinity'``, ``'vsh_cutoff'``).
    depth_overrides:
        Iterable of ``{'top': float, 'bottom': float, 'enabled': True, <param_name>: float}``
        (or ``'value': float``). Later enabled entries win on overlapping intervals.
    electrical_zones:
        Iterable of electrical zone dicts with ``zone_name`` (or ``top``/``bottom``) and parameter fields.
    fluid_systems:
        Iterable of fluid system dicts with ``name`` and parameter fields.
    stratigraphic_zones:
        Mapping ``{zone_name: {param_name: value, ...}}``.
    well_config:
        Well-level config dict.
    project_defaults:
        Project-level default dict.
    global_default:
        Final fallback from ``quick_pp/constants.py``.
    """
    d_arr = np.asarray(depths, dtype=np.float64)
    n = len(d_arr)
    values = np.full(n, np.nan, dtype=np.float64)
    origins = ["unresolved"] * n

    zone_names, ps_names = _resolve_zones_per_depth(d_arr, zones=zones, tops=tops)

    # Index lookup maps (case-insensitive)
    ez_by_zone: Dict[str, float] = {}
    ez_intervals: List[Tuple[float, float, float]] = []
    for ez in electrical_zones or []:
        val = _to_finite_float(ez.get(param_name))
        if val is None:
            continue
        zname = _norm_key(ez.get("zone_name") or ez.get("zone"))
        if zname:
            ez_by_zone[zname] = val
        t_v = _to_finite_float(ez.get("top"))
        b_v = _to_finite_float(ez.get("bottom"))
        if t_v is not None and b_v is not None:
            ez_intervals.append((min(t_v, b_v), max(t_v, b_v), val))

    fs_by_name: Dict[str, float] = {}
    for fs in fluid_systems or []:
        val = _to_finite_float(fs.get(param_name))
        name = _norm_key(fs.get("name"))
        if name and val is not None:
            fs_by_name[name] = val

    strat_by_zone: Dict[str, float] = {}
    for zkey, zdict in (stratigraphic_zones or {}).items():
        if isinstance(zdict, dict):
            val = _to_finite_float(zdict.get(param_name))
            if val is not None:
                strat_by_zone[_norm_key(zkey)] = val

    well_val = _to_finite_float((well_config or {}).get(param_name))
    proj_val = _to_finite_float((project_defaults or {}).get(param_name))
    glob_val = _to_finite_float(global_default)

    # Parse enabled depth overrides preserving input order (last wins)
    parsed_overrides: List[Tuple[float, float, float]] = []
    for ov in depth_overrides or []:
        if ov.get("enabled") is False:
            continue
        t_v = _to_finite_float(ov.get("top") if "top" in ov else ov.get("md_top"))
        b_v = _to_finite_float(
            ov.get("bottom") if "bottom" in ov else ov.get("md_bottom")
        )
        val = _to_finite_float(
            ov.get(param_name) if param_name in ov else ov.get("value")
        )
        if t_v is not None and b_v is not None and val is not None:
            parsed_overrides.append((min(t_v, b_v), max(t_v, b_v), val))

    # Vectorized bottom-up precedence application (Levels 7 -> 1):
    # higher-precedence levels cleanly overwrite lower levels in O(N) NumPy array ops.
    _ORIGIN_NAMES = (
        "unresolved",
        "global_constant",
        "project_default",
        "well_config",
        "stratigraphic_zone",
        "fluid_system",
        "electrical_zone",
        "depth_override",
    )
    origin_codes = np.zeros(n, dtype=np.int8)

    # Level 7: GlobalConstant
    if glob_val is not None:
        values[:] = glob_val
        origin_codes[:] = 1
    # Level 6: ProjectDefault
    if proj_val is not None:
        values[:] = proj_val
        origin_codes[:] = 2
    # Level 5: WellConfig
    if well_val is not None:
        values[:] = well_val
        origin_codes[:] = 3

    z_arr = np.asarray(zone_names, dtype=object)
    z_norm_map = (
        {raw_z: _norm_key(raw_z) for raw_z in set(zone_names)}
        if (strat_by_zone or ez_by_zone)
        else {}
    )

    # Level 4: StratigraphicZone
    if strat_by_zone:
        for raw_z, z_k in z_norm_map.items():
            if z_k and z_k in strat_by_zone:
                mask = z_arr == raw_z
                values[mask] = strat_by_zone[z_k]
                origin_codes[mask] = 4

    # Level 3: FluidSystem
    if fs_by_name:
        ps_arr = np.asarray(ps_names, dtype=object)
        for raw_ps in set(ps_names):
            ps_k = _norm_key(raw_ps)
            if ps_k and ps_k in fs_by_name:
                mask = ps_arr == raw_ps
                values[mask] = fs_by_name[ps_k]
                origin_codes[mask] = 5

    # Level 2: ElectricalZone (zone-name match first, then interval overrides in input order)
    if ez_by_zone:
        for raw_z, z_k in z_norm_map.items():
            if z_k and z_k in ez_by_zone:
                mask = z_arr == raw_z
                values[mask] = ez_by_zone[z_k]
                origin_codes[mask] = 6
    if ez_intervals:
        finite_d = np.isfinite(d_arr)
        for t_v, b_v, val in ez_intervals:
            mask = finite_d & (d_arr >= t_v) & (d_arr <= b_v)
            values[mask] = val
            origin_codes[mask] = 6

    # Level 1: DepthOverride (applied in input order so later enabled intervals win)
    if parsed_overrides:
        finite_d = np.isfinite(d_arr)
        for t_v, b_v, val in parsed_overrides:
            mask = finite_d & (d_arr >= t_v) & (d_arr <= b_v)
            values[mask] = val
            origin_codes[mask] = 7

    origins = [_ORIGIN_NAMES[c] for c in origin_codes.tolist()]

    uniq_codes, code_counts = np.unique(origin_codes, return_counts=True)
    origin_counts: Dict[str, int] = {
        _ORIGIN_NAMES[int(c)]: int(cnt)
        for c, cnt in zip(uniq_codes, code_counts, strict=True)
    }

    z_labels_arr = np.where(z_arr == "", "UNZONED", z_arr)
    unique_zones_ordered: List[str] = []
    seen_z_labels: set[str] = set()
    for z_val in z_labels_arr.tolist():
        if z_val not in seen_z_labels:
            seen_z_labels.add(z_val)
            unique_zones_ordered.append(z_val)

    zone_provenance: Dict[str, Dict[str, Any]] = {}
    for z_label in unique_zones_ordered:
        z_mask = z_labels_arr == z_label
        z_codes = origin_codes[z_mask]
        z_u_codes, z_u_cnts = np.unique(z_codes, return_counts=True)
        z_origins = {
            _ORIGIN_NAMES[int(c)]: int(cnt)
            for c, cnt in zip(z_u_codes, z_u_cnts, strict=True)
        }
        dominant_origin = max(z_origins.items(), key=lambda kv: kv[1])[0]
        z_vals = values[z_mask]
        z_finite = z_vals[np.isfinite(z_vals)]
        zone_provenance[z_label] = {
            "dominant_origin": dominant_origin,
            "origins": z_origins,
            "sample_count": int(z_mask.sum()),
            "mean": float(np.mean(z_finite)) if z_finite.size else None,
            "min": float(np.min(z_finite)) if z_finite.size else None,
            "max": float(np.max(z_finite)) if z_finite.size else None,
        }

    return CascadeResolution(
        param_name=param_name,
        values=values,
        origins=origins,
        origin_counts=origin_counts,
        zone_provenance=zone_provenance,
    )


__all__ = [
    "PRECEDENCE_ORDER",
    "CascadeResolution",
    "resolve_parameter_cascade",
]
