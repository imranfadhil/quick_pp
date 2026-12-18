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
    for i in range(n):
        d = depths[i]
        if not np.isfinite(d):
            continue
        idx = int(np.searchsorted(top_depths, d, side="right")) - 1
        if idx >= 0:
            if not zone_out[i]:
                zone_out[i] = sorted_tops[idx]["name"]
            ps_out[i] = sorted_tops[idx]["pressure_system"]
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

    for i in range(n):
        d = d_arr[i]
        z_key = _norm_key(zone_names[i])
        ps_key = _norm_key(ps_names[i])

        # Level 1: DepthOverride (last matching enabled interval wins)
        ov_hit: Optional[float] = None
        if np.isfinite(d) and parsed_overrides:
            for t_v, b_v, val in reversed(parsed_overrides):
                if t_v <= d <= b_v:
                    ov_hit = val
                    break
        if ov_hit is not None:
            values[i] = ov_hit
            origins[i] = "depth_override"
            continue

        # Level 2: ElectricalZone (interval or zone-name match)
        ez_hit: Optional[float] = None
        if np.isfinite(d) and ez_intervals:
            for t_v, b_v, val in reversed(ez_intervals):
                if t_v <= d <= b_v:
                    ez_hit = val
                    break
        if ez_hit is None and z_key and z_key in ez_by_zone:
            ez_hit = ez_by_zone[z_key]
        if ez_hit is not None:
            values[i] = ez_hit
            origins[i] = "electrical_zone"
            continue

        # Level 3: FluidSystem
        if ps_key and ps_key in fs_by_name:
            values[i] = fs_by_name[ps_key]
            origins[i] = "fluid_system"
            continue

        # Level 4: StratigraphicZone
        if z_key and z_key in strat_by_zone:
            values[i] = strat_by_zone[z_key]
            origins[i] = "stratigraphic_zone"
            continue

        # Level 5: WellConfig
        if well_val is not None:
            values[i] = well_val
            origins[i] = "well_config"
            continue

        # Level 6: ProjectDefault
        if proj_val is not None:
            values[i] = proj_val
            origins[i] = "project_default"
            continue

        # Level 7: GlobalConstant
        if glob_val is not None:
            values[i] = glob_val
            origins[i] = "global_constant"

    origin_counts: Dict[str, int] = {}
    zone_prov_acc: Dict[str, Dict[str, Any]] = {}
    for i in range(n):
        orig = origins[i]
        origin_counts[orig] = origin_counts.get(orig, 0) + 1
        z_label = zone_names[i] or "UNZONED"
        z_entry = zone_prov_acc.setdefault(
            z_label,
            {"origins": {}, "sample_count": 0, "values": []},
        )
        z_entry["sample_count"] += 1
        z_entry["origins"][orig] = z_entry["origins"].get(orig, 0) + 1
        if np.isfinite(values[i]):
            z_entry["values"].append(float(values[i]))

    zone_provenance: Dict[str, Dict[str, Any]] = {}
    for z_label, z_entry in zone_prov_acc.items():
        vals = z_entry["values"]
        dominant_origin = max(z_entry["origins"].items(), key=lambda kv: kv[1])[0]
        zone_provenance[z_label] = {
            "dominant_origin": dominant_origin,
            "origins": z_entry["origins"],
            "sample_count": z_entry["sample_count"],
            "mean": float(np.mean(vals)) if vals else None,
            "min": float(np.min(vals)) if vals else None,
            "max": float(np.max(vals)) if vals else None,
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
