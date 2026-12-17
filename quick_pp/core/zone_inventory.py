"""Pure-Python per-zone ancillary & core data inventory aggregation.

Bins depth-indexed well ancillary records (RCA core plugs, SCAL capillary
pressure, relative permeability, MDT/RFT pressure tests, fluid contacts,
perforations/DSTs, and mud-gas peaks) into stratigraphic zone intervals and
computes industry-standard petrophysical QA/QC readiness indicators:

- Three-state penetration vs. sampling visibility (unpenetrated vs. uncored vs. cored)
- Contiguous cored-interval thickness & coverage % (gap-capped, never bridging
  separate core runs)
- Core property completeness (paired phi-k, grain density, Kv, Dean-Stark Sw,
  electrical m/n/Qv)
- API RP 40 stress-state / permeability-basis homogeneity & depth-shift flags
- Valid vs. total MDT/RFT pressure quality filtering & tag-vs-depth conflict detection
- Explicit out-of-zone (``__unassigned__``) accounting so zone totals reconcile
  with whole-well counts

This module belongs to ``quick_pp/core/`` and uses Python standard library only.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

UNASSIGNED_ZONE_KEY = "__unassigned__"
DEFAULT_MAX_CORE_GAP_M = 1.5
SINGLE_PLUG_FOOTPRINT_M = 0.3

# Core measurement property name groupings (upper-cased)
PORO_PROPS: frozenset[str] = frozenset(
    {"CPORE", "POR", "POROSITY", "CPHI", "CORE_POR", "PHIC", "KPORE"}
)
PERM_PROPS: frozenset[str] = frozenset(
    {
        "CPERM",
        "PERM",
        "PERMEABILITY",
        "KLOGH",
        "KH",
        "KAIR",
        "KKLINK",
        "CORE_PERM",
        "KPERM",
    }
)
PERMV_PROPS: frozenset[str] = frozenset({"CPERMV", "KV", "KVERT", "PERM_V"})
GRAIN_DENSITY_PROPS: frozenset[str] = frozenset(
    {"CGRAIN_DENSITY", "CGD", "GD", "RHOG", "GRAIN_DENSITY", "RHO_GRAIN"}
)
SW_CORE_PROPS: frozenset[str] = frozenset(
    {"CSAT_WATER", "SW_CORE", "SWC_CORE", "DS_SW", "CORE_SW"}
)
ELECTRICAL_PROPS: frozenset[str] = frozenset(
    {"M_CORE", "N_CORE", "QV", "CEC", "F_CORE", "RI_CORE", "ARCHIE_M", "ARCHIE_N"}
)
STRESS_LINEAGE_PROPS: frozenset[str] = frozenset(
    {"CPORE_AMB", "CPORE_ORI", "POR_AMB", "CPERM_AIR", "CPERM_ORI", "PERM_AIR"}
)
SHIFT_PROPS: frozenset[str] = frozenset({"SHIFT_M", "CORE_SHIFT"})
RAW_DEPTH_PROPS: frozenset[str] = frozenset(
    {"RAW_DEPTH", "CORE_DEPTH_RAW", "DRILLER_DEPTH", "CORE_DEPTH_DRILLER"}
)

INVALID_PRESSURE_QUALITIES: frozenset[str] = frozenset(
    {"TIGHT", "SUPERCHARGED", "LOST_SEAL", "DRY", "EXCLUDED", "INVALID", "NO_SEAL"}
)


@dataclass(frozen=True)
class ZoneInterval:
    """Half-open depth interval ``[top_m, base_m)`` representing one stratigraphic zone pick."""

    name: str
    top_m: float
    base_m: float
    is_td_truncated: bool = False
    fault_block: Optional[str] = None
    pressure_system: Optional[str] = None


@dataclass(frozen=True)
class CoreSampleRecord:
    """Lightweight representation of one core plug row and its measurement flags."""

    sample_id: int
    depth: float
    is_rca: bool = True
    has_poro: bool = False
    has_perm: bool = False
    has_perm_v: bool = False
    has_grain_density: bool = False
    has_sw_core: bool = False
    has_electrical: bool = False
    is_shifted: bool = False
    has_stress_lineage: bool = False
    scal_pc_points: int = 0
    scal_pc_methods: Tuple[str, ...] = ()
    relperm_points: int = 0
    relperm_systems: Tuple[str, ...] = ()


@dataclass(frozen=True)
class PressureRecord:
    """Lightweight representation of one MDT/RFT/RCI pressure test point."""

    depth: float
    test_quality: Optional[str] = "VALID"
    zone: Optional[str] = None
    fluid_type: Optional[str] = None


@dataclass(frozen=True)
class ContactRecord:
    """Lightweight representation of one discrete fluid contact."""

    depth: float
    contact_type: str = "OWC"
    zone: Optional[str] = None


@dataclass(frozen=True)
class PerforationRecord:
    """Lightweight representation of a perforation / DST interval."""

    top: float
    bottom: float
    has_well_test: bool = False


@dataclass(frozen=True)
class MudGasRecord:
    """Lightweight representation of a discrete mud-gas show peak or interval."""

    depth: float
    depth_bottom: Optional[float] = None


@dataclass
class _ZoneBucket:
    """Mutable accumulator for a single well-zone cell."""

    gross_thickness_m: float = 0.0
    has_finite_thickness: bool = False
    is_td_truncated: bool = False
    occurrences: int = 0
    rca_table_plugs: int = 0
    rca_curve_pts: int = 0
    rca_phi_k_pairs: int = 0
    rca_poro: int = 0
    rca_perm: int = 0
    rca_perm_v: int = 0
    rca_grain_density: int = 0
    rca_sw_core: int = 0
    rca_electrical: int = 0
    rca_shifted: int = 0
    rca_stress_corrected: int = 0
    rca_depths: List[float] = field(default_factory=list)
    curve_core_depths: List[float] = field(default_factory=list)
    scal_pc_points: int = 0
    scal_pc_plugs: int = 0
    scal_pc_methods: Set[str] = field(default_factory=set)
    relperm_points: int = 0
    relperm_plugs: int = 0
    relperm_systems: Set[str] = field(default_factory=set)
    pressure_total: int = 0
    pressure_valid: int = 0
    pressure_zone_conflicts: int = 0
    contact_count: int = 0
    contact_types: List[str] = field(default_factory=list)
    perforation_count: int = 0
    dst_count: int = 0
    mud_gas_peaks: int = 0

    def to_dict(
        self,
        *,
        core_stress_state: Optional[str],
        core_perm_basis: Optional[str],
        max_core_gap_m: float = DEFAULT_MAX_CORE_GAP_M,
    ) -> Dict[str, Any]:
        gross_m: Optional[float] = (
            round(self.gross_thickness_m, 2)
            if self.has_finite_thickness and self.gross_thickness_m > 0.0
            else None
        )
        effective_rca = max(self.rca_table_plugs, self.rca_curve_pts)
        # Prefer discrete plug depths for coverage; fall back to LAS core curve depths
        cov_depths = self.rca_depths if self.rca_depths else self.curve_core_depths
        cored_m, med_spacing_m = compute_cored_coverage_m(
            cov_depths,
            gross_thickness_m=gross_m,
            max_gap_m=max_core_gap_m,
        )
        cov_pct: Optional[float] = None
        if gross_m is not None and gross_m > 0.0 and cored_m > 0.0:
            cov_pct = round(min(100.0, (cored_m / gross_m) * 100.0), 1)
        elif gross_m is not None and gross_m > 0.0:
            cov_pct = 0.0

        # Deduplicate contact types preserving encounter order
        seen_ct: Set[str] = set()
        unique_contacts: List[str] = []
        for ct in self.contact_types:
            if ct not in seen_ct:
                seen_ct.add(ct)
                unique_contacts.append(ct)

        # Effective stress/perm basis: explicit well metadata wins, otherwise infer from plug lineage
        eff_stress = core_stress_state
        eff_perm = core_perm_basis
        if effective_rca > 0 and self.rca_stress_corrected > 0:
            if eff_stress is None:
                eff_stress = "overburden"
            if eff_perm is None:
                eff_perm = "klinkenberg"

        return {
            "gross_thickness_m": gross_m,
            "is_td_truncated": self.is_td_truncated,
            "occurrences": self.occurrences,
            "rca_plugs": effective_rca,
            "rca_table_plugs": self.rca_table_plugs,
            "rca_curve_pts": self.rca_curve_pts,
            "rca_phi_k_pairs": self.rca_phi_k_pairs,
            "rca_poro": self.rca_poro,
            "rca_perm": self.rca_perm,
            "rca_perm_v": self.rca_perm_v,
            "rca_grain_density": self.rca_grain_density,
            "rca_sw_core": self.rca_sw_core,
            "rca_electrical": self.rca_electrical,
            "rca_shifted": self.rca_shifted,
            "rca_stress_corrected": self.rca_stress_corrected,
            "cored_thickness_m": cored_m,
            "core_coverage_pct": cov_pct,
            "core_median_spacing_m": med_spacing_m,
            "core_stress_state": eff_stress if effective_rca > 0 else None,
            "core_perm_basis": eff_perm if effective_rca > 0 else None,
            "scal_pc_points": self.scal_pc_points,
            "scal_pc_plugs": self.scal_pc_plugs,
            "scal_pc_methods": sorted(self.scal_pc_methods),
            "relperm_points": self.relperm_points,
            "relperm_plugs": self.relperm_plugs,
            "relperm_systems": sorted(self.relperm_systems),
            "pressure_total": self.pressure_total,
            "pressure_valid": self.pressure_valid,
            "pressure_zone_conflicts": self.pressure_zone_conflicts,
            "contact_count": self.contact_count,
            "contact_types": unique_contacts,
            "perforation_count": self.perforation_count,
            "dst_count": self.dst_count,
            "mud_gas_peaks": self.mud_gas_peaks,
        }


def is_valid_pressure_quality(quality: Optional[str]) -> bool:
    """Return True when an MDT/RFT test quality is usable for gradient/FWL analysis."""
    if quality is None:
        return True
    cleaned = str(quality).strip().upper()
    if not cleaned:
        return True
    return cleaned not in INVALID_PRESSURE_QUALITIES


def classify_core_measurements(
    depth: float,
    measurements: Sequence[Tuple[str, Optional[float]]],
) -> Dict[str, bool]:
    """Derive property completeness, stress-lineage, and depth-shift flags for a plug."""
    has_poro = False
    has_perm = False
    has_perm_v = False
    has_gd = False
    has_sw = False
    has_elec = False
    has_stress_lineage = False
    is_shifted = False

    for prop_name, val in measurements:
        if val is None or not math.isfinite(val):
            continue
        p_up = str(prop_name or "").strip().upper()
        if not p_up:
            continue
        if p_up in PORO_PROPS:
            has_poro = True
        if p_up in PERM_PROPS:
            has_perm = True
        if p_up in PERMV_PROPS:
            has_perm_v = True
        if p_up in GRAIN_DENSITY_PROPS:
            has_gd = True
        if p_up in SW_CORE_PROPS:
            has_sw = True
        if p_up in ELECTRICAL_PROPS:
            has_elec = True
        if p_up in STRESS_LINEAGE_PROPS:
            has_stress_lineage = True
        if p_up in SHIFT_PROPS and abs(val) > 1e-4:
            is_shifted = True
        if p_up in RAW_DEPTH_PROPS and math.isfinite(depth) and abs(val - depth) > 1e-4:
            is_shifted = True

    return {
        "has_poro": has_poro,
        "has_perm": has_perm,
        "has_perm_v": has_perm_v,
        "has_grain_density": has_gd,
        "has_sw_core": has_sw,
        "has_electrical": has_elec,
        "has_stress_lineage": has_stress_lineage,
        "is_shifted": is_shifted,
    }


def compute_cored_coverage_m(
    depths: Sequence[float],
    *,
    gross_thickness_m: Optional[float] = None,
    max_gap_m: float = DEFAULT_MAX_CORE_GAP_M,
) -> Tuple[float, Optional[float]]:
    """Estimate contiguous cored thickness (m) without bridging across un-cored runs.

    Consecutive plug spacings ``<= max_gap_m`` are accumulated as a continuous
    cored run; spacings exceeding ``max_gap_m`` start a new run. Each contiguous
    run receives a nominal plug end-cap (capped at ``SINGLE_PLUG_FOOTPRINT_M``).
    """
    finite = sorted(d for d in depths if d is not None and math.isfinite(d))
    if not finite:
        return 0.0, None
    if len(finite) == 1:
        single = SINGLE_PLUG_FOOTPRINT_M
        if gross_thickness_m is not None and gross_thickness_m > 0.0:
            single = min(single, gross_thickness_m)
        return round(single, 2), None

    in_run_gaps: List[float] = []
    total_m = 0.0
    run_count = 1
    for idx in range(1, len(finite)):
        gap = finite[idx] - finite[idx - 1]
        if gap <= 1e-6:
            continue
        if gap <= max_gap_m:
            total_m += gap
            in_run_gaps.append(gap)
        else:
            run_count += 1

    med_spacing: Optional[float] = None
    if in_run_gaps:
        med_spacing = round(float(median(in_run_gaps)), 3)
        end_cap = min(SINGLE_PLUG_FOOTPRINT_M, med_spacing)
    else:
        end_cap = SINGLE_PLUG_FOOTPRINT_M

    total_m += run_count * end_cap
    if gross_thickness_m is not None and gross_thickness_m > 0.0:
        total_m = min(total_m, gross_thickness_m)

    return round(total_m, 2), med_spacing


def _find_zone_for_depth(
    depth: float,
    sorted_intervals: Sequence[ZoneInterval],
    sorted_tops: Sequence[float],
) -> Optional[str]:
    """Return the zone name containing ``depth`` in ``[top_m, base_m)``, or None."""
    if not sorted_intervals or not math.isfinite(depth):
        return None
    idx = bisect_right(sorted_tops, depth) - 1
    if idx < 0:
        return None
    # Walk backwards briefly in case of overlapping/duplicate top depths
    while idx >= 0:
        iv = sorted_intervals[idx]
        if iv.top_m <= depth < iv.base_m:
            return iv.name
        if depth - iv.top_m > 1e-6 and iv.base_m <= depth:
            break
        idx -= 1
    return None


def _find_overlapping_zones(
    top: float,
    bottom: float,
    sorted_intervals: Sequence[ZoneInterval],
) -> List[str]:
    """Return distinct zone names overlapped by ``[top, bottom]``."""
    if not sorted_intervals or not (math.isfinite(top) and math.isfinite(bottom)):
        return []
    lo, hi = (top, bottom) if top <= bottom else (bottom, top)
    matched: List[str] = []
    seen: Set[str] = set()
    is_point = abs(hi - lo) <= 1e-6
    for iv in sorted_intervals:
        if iv.top_m > hi + 1e-6:
            break
        overlaps = (
            (iv.top_m <= lo < iv.base_m)
            if is_point
            else (lo < iv.base_m and hi > iv.top_m)
        )
        if overlaps and iv.name not in seen:
            seen.add(iv.name)
            matched.append(iv.name)
    return matched


def bin_well_ancillary_by_zone(
    zone_intervals: Sequence[ZoneInterval],
    *,
    core_samples: Sequence[CoreSampleRecord] = (),
    core_curve_depths: Sequence[float] = (),
    pressure_tests: Sequence[PressureRecord] = (),
    fluid_contacts: Sequence[ContactRecord] = (),
    perforations: Sequence[PerforationRecord] = (),
    mud_gas_peaks: Sequence[MudGasRecord] = (),
    well_core_basis: Optional[Mapping[str, Any]] = None,
    max_core_gap_m: float = DEFAULT_MAX_CORE_GAP_M,
) -> Dict[str, Dict[str, Any]]:
    """Bin a single well's ancillary records into its stratigraphic zone intervals.

    Returns a mapping ``zone_name -> ZoneAncillarySummary`` (plus
    ``UNASSIGNED_ZONE_KEY`` when any record falls outside all zone intervals).
    """
    sorted_ivs = sorted(zone_intervals, key=lambda iv: (iv.top_m, iv.base_m))
    sorted_tops = [iv.top_m for iv in sorted_ivs]

    buckets: Dict[str, _ZoneBucket] = {}
    canonical_name_by_lower: Dict[str, str] = {}

    for iv in sorted_ivs:
        canonical_name_by_lower.setdefault(iv.name.strip().lower(), iv.name)
        b = buckets.setdefault(iv.name, _ZoneBucket())
        b.occurrences += 1
        if iv.is_td_truncated:
            b.is_td_truncated = True
        span = iv.base_m - iv.top_m
        # Guard against sentinel +1e6 unbounded base depths
        if math.isfinite(span) and 0.0 < span < 5e5:
            b.gross_thickness_m += span
            b.has_finite_thickness = True

    def _bucket(z_name: Optional[str]) -> _ZoneBucket:
        key = z_name if z_name else UNASSIGNED_ZONE_KEY
        return buckets.setdefault(key, _ZoneBucket())

    # 1. Discrete Core Samples (RCA + SCAL Pc + RelPerm)
    for rec in core_samples:
        if not math.isfinite(rec.depth):
            continue
        z_name = _find_zone_for_depth(rec.depth, sorted_ivs, sorted_tops)
        b = _bucket(z_name)
        if rec.is_rca:
            b.rca_table_plugs += 1
            b.rca_depths.append(rec.depth)
            if rec.has_poro:
                b.rca_poro += 1
            if rec.has_perm:
                b.rca_perm += 1
            if rec.has_poro and rec.has_perm:
                b.rca_phi_k_pairs += 1
            if rec.has_perm_v:
                b.rca_perm_v += 1
            if rec.has_grain_density:
                b.rca_grain_density += 1
            if rec.has_sw_core:
                b.rca_sw_core += 1
            if rec.has_electrical:
                b.rca_electrical += 1
            if rec.is_shifted:
                b.rca_shifted += 1
            if rec.has_stress_lineage:
                b.rca_stress_corrected += 1
        if rec.scal_pc_points > 0:
            b.scal_pc_points += rec.scal_pc_points
            b.scal_pc_plugs += 1
            for m in rec.scal_pc_methods:
                if m:
                    b.scal_pc_methods.add(str(m).strip().lower())
        if rec.relperm_points > 0:
            b.relperm_points += rec.relperm_points
            b.relperm_plugs += 1
            for s in rec.relperm_systems:
                if s:
                    b.relperm_systems.add(str(s).strip().lower())

    # 2. LAS Core Curve Points (CPORE/CPERM/KPORE/KPERM)
    for d in core_curve_depths:
        if d is None or not math.isfinite(d):
            continue
        z_name = _find_zone_for_depth(d, sorted_ivs, sorted_tops)
        b = _bucket(z_name)
        b.rca_curve_pts += 1
        b.curve_core_depths.append(d)

    # 3. MDT / RFT Pressure Tests (prefer explicit zone tag; detect depth conflict)
    for p in pressure_tests:
        depth_zone = (
            _find_zone_for_depth(p.depth, sorted_ivs, sorted_tops)
            if math.isfinite(p.depth)
            else None
        )
        explicit_zone: Optional[str] = None
        if p.zone and str(p.zone).strip():
            z_low = str(p.zone).strip().lower()
            explicit_zone = canonical_name_by_lower.get(z_low)
        target_zone = explicit_zone or depth_zone
        b = _bucket(target_zone)
        b.pressure_total += 1
        if is_valid_pressure_quality(p.test_quality):
            b.pressure_valid += 1
        if explicit_zone and depth_zone and explicit_zone != depth_zone:
            b.pressure_zone_conflicts += 1

    # 4. Fluid Contacts
    for c in fluid_contacts:
        depth_zone = (
            _find_zone_for_depth(c.depth, sorted_ivs, sorted_tops)
            if math.isfinite(c.depth)
            else None
        )
        explicit_zone = None
        if c.zone and str(c.zone).strip():
            explicit_zone = canonical_name_by_lower.get(str(c.zone).strip().lower())
        target_zone = explicit_zone or depth_zone
        b = _bucket(target_zone)
        b.contact_count += 1
        ct = str(c.contact_type or "OWC").strip().upper()
        if ct:
            b.contact_types.append(ct)

    # 5. Perforations & DST / Well Tests (interval overlap)
    for pf in perforations:
        matched_zones = _find_overlapping_zones(pf.top, pf.bottom, sorted_ivs)
        if not matched_zones:
            b = _bucket(None)
            b.perforation_count += 1
            if pf.has_well_test:
                b.dst_count += 1
        else:
            for z_name in matched_zones:
                b = _bucket(z_name)
                b.perforation_count += 1
                if pf.has_well_test:
                    b.dst_count += 1

    # 6. Mud-Gas Peaks / Show Intervals
    for mg in mud_gas_peaks:
        if mg.depth_bottom is not None and math.isfinite(mg.depth_bottom):
            matched_zones = _find_overlapping_zones(
                mg.depth, mg.depth_bottom, sorted_ivs
            )
            if not matched_zones:
                _bucket(None).mud_gas_peaks += 1
            else:
                for z_name in matched_zones:
                    _bucket(z_name).mud_gas_peaks += 1
        else:
            z_name = _find_zone_for_depth(mg.depth, sorted_ivs, sorted_tops)
            _bucket(z_name).mud_gas_peaks += 1

    core_stress_state: Optional[str] = None
    core_perm_basis: Optional[str] = None
    if isinstance(well_core_basis, Mapping):
        ss = well_core_basis.get("stress_state")
        pb = well_core_basis.get("perm_basis")
        if ss is not None and str(ss).strip():
            core_stress_state = str(ss).strip().lower()
        if pb is not None and str(pb).strip():
            core_perm_basis = str(pb).strip().lower()

    out: Dict[str, Dict[str, Any]] = {}
    for z_key, b in buckets.items():
        # Only emit __unassigned__ when at least one record fell outside all zones
        if z_key == UNASSIGNED_ZONE_KEY and (
            b.rca_table_plugs == 0
            and b.rca_curve_pts == 0
            and b.scal_pc_points == 0
            and b.relperm_points == 0
            and b.pressure_total == 0
            and b.contact_count == 0
            and b.perforation_count == 0
            and b.mud_gas_peaks == 0
        ):
            continue
        out[z_key] = b.to_dict(
            core_stress_state=core_stress_state,
            core_perm_basis=core_perm_basis,
            max_core_gap_m=max_core_gap_m,
        )
    return out


def aggregate_field_zone_inventory(
    wells: Iterable[Mapping[str, Any]],
    all_zones: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Aggregate per-zone field KPIs and QA/QC flags across all project wells.

    Returns ``zone_name -> FieldZoneInventorySummary`` (plus
    ``UNASSIGNED_ZONE_KEY`` when any well has out-of-zone ancillary records).
    """
    well_list = list(wells)
    zone_keys: List[str] = list(all_zones)
    has_unassigned = any(
        UNASSIGNED_ZONE_KEY in (w.get("zone_ancillary") or {}) for w in well_list
    )
    if has_unassigned and UNASSIGNED_ZONE_KEY not in zone_keys:
        zone_keys.append(UNASSIGNED_ZONE_KEY)

    summary: Dict[str, Dict[str, Any]] = {}
    for z_name in zone_keys:
        z_low = z_name.strip().lower()
        is_unassigned = z_name == UNASSIGNED_ZONE_KEY

        penetrated_wells = 0
        cored_wells = 0
        scal_pc_wells = 0
        relperm_wells = 0
        pressure_wells = 0
        pressure_valid_wells = 0
        contact_wells = 0
        perf_wells = 0
        dst_wells = 0
        mud_gas_wells = 0

        rca_plugs = 0
        rca_phi_k_pairs = 0
        rca_poro = 0
        rca_perm = 0
        rca_perm_v = 0
        rca_grain_density = 0
        rca_sw_core = 0
        rca_electrical = 0
        rca_shifted = 0
        unshifted_core_wells = 0

        scal_pc_points = 0
        scal_pc_plugs = 0
        relperm_points = 0
        relperm_plugs = 0
        pressure_total = 0
        pressure_valid = 0
        pressure_zone_conflicts = 0
        contact_count = 0
        perforation_count = 0
        dst_count = 0
        mud_gas_peaks = 0

        stress_states: Set[str] = set()
        perm_bases: Set[str] = set()
        rca_by_well: List[Tuple[str, int]] = []
        coverages: List[float] = []

        for w in well_list:
            w_name = str(w.get("name") or w.get("well_id") or "")
            za_map = w.get("zone_ancillary") or {}
            cell: Optional[Mapping[str, Any]] = None
            if is_unassigned:
                cell = za_map.get(UNASSIGNED_ZONE_KEY)
            else:
                cell = za_map.get(z_name)
                if cell is None:
                    for k, v in za_map.items():
                        if k.strip().lower() == z_low:
                            cell = v
                            break

            if cell is None:
                continue

            if not is_unassigned:
                penetrated_wells += 1

            w_rca = int(cell.get("rca_plugs") or 0)
            if w_rca > 0:
                cored_wells += 1
                rca_by_well.append((w_name, w_rca))
                w_shifted = int(cell.get("rca_shifted") or 0)
                if w_shifted == 0 and int(cell.get("rca_table_plugs") or 0) > 0:
                    unshifted_core_wells += 1
                ss = cell.get("core_stress_state")
                pb = cell.get("core_perm_basis")
                if ss:
                    stress_states.add(str(ss))
                if pb:
                    perm_bases.add(str(pb))
                cov = cell.get("core_coverage_pct")
                if cov is not None and math.isfinite(float(cov)):
                    coverages.append(float(cov))

            rca_plugs += w_rca
            rca_phi_k_pairs += int(cell.get("rca_phi_k_pairs") or 0)
            rca_poro += int(cell.get("rca_poro") or 0)
            rca_perm += int(cell.get("rca_perm") or 0)
            rca_perm_v += int(cell.get("rca_perm_v") or 0)
            rca_grain_density += int(cell.get("rca_grain_density") or 0)
            rca_sw_core += int(cell.get("rca_sw_core") or 0)
            rca_electrical += int(cell.get("rca_electrical") or 0)
            rca_shifted += int(cell.get("rca_shifted") or 0)

            w_sc_pts = int(cell.get("scal_pc_points") or 0)
            w_sc_plg = int(cell.get("scal_pc_plugs") or 0)
            if w_sc_pts > 0:
                scal_pc_wells += 1
                scal_pc_points += w_sc_pts
                scal_pc_plugs += w_sc_plg

            w_rp_pts = int(cell.get("relperm_points") or 0)
            w_rp_plg = int(cell.get("relperm_plugs") or 0)
            if w_rp_pts > 0:
                relperm_wells += 1
                relperm_points += w_rp_pts
                relperm_plugs += w_rp_plg

            w_p_tot = int(cell.get("pressure_total") or 0)
            w_p_val = int(cell.get("pressure_valid") or 0)
            if w_p_tot > 0:
                pressure_wells += 1
                pressure_total += w_p_tot
            if w_p_val > 0:
                pressure_valid_wells += 1
                pressure_valid += w_p_val
            pressure_zone_conflicts += int(cell.get("pressure_zone_conflicts") or 0)

            w_ct = int(cell.get("contact_count") or 0)
            if w_ct > 0:
                contact_wells += 1
                contact_count += w_ct

            w_pf = int(cell.get("perforation_count") or 0)
            if w_pf > 0:
                perf_wells += 1
                perforation_count += w_pf

            w_dst = int(cell.get("dst_count") or 0)
            if w_dst > 0:
                dst_wells += 1
                dst_count += w_dst

            w_mg = int(cell.get("mud_gas_peaks") or 0)
            if w_mg > 0:
                mud_gas_wells += 1
                mud_gas_peaks += w_mg

        dominant_well: Optional[str] = None
        dominant_share_pct: Optional[float] = None
        if rca_plugs > 0 and rca_by_well:
            top_w, top_cnt = max(rca_by_well, key=lambda x: (x[1], x[0]))
            dominant_well = top_w
            dominant_share_pct = round((top_cnt / rca_plugs) * 100.0, 1)

        spatial_bias_warning = bool(
            cored_wells >= 1
            and rca_plugs >= 5
            and dominant_share_pct is not None
            and dominant_share_pct >= 70.0
            and penetrated_wells >= 2
        )
        mixed_core_basis = len(stress_states) > 1 or len(perm_bases) > 1
        mean_core_cov = round(sum(coverages) / len(coverages), 1) if coverages else None

        summary[z_name] = {
            "penetrated_wells": penetrated_wells,
            "cored_wells": cored_wells,
            "scal_pc_wells": scal_pc_wells,
            "relperm_wells": relperm_wells,
            "pressure_wells": pressure_wells,
            "pressure_valid_wells": pressure_valid_wells,
            "contact_wells": contact_wells,
            "perf_wells": perf_wells,
            "dst_wells": dst_wells,
            "mud_gas_wells": mud_gas_wells,
            "rca_plugs": rca_plugs,
            "rca_phi_k_pairs": rca_phi_k_pairs,
            "rca_poro": rca_poro,
            "rca_perm": rca_perm,
            "rca_perm_v": rca_perm_v,
            "rca_grain_density": rca_grain_density,
            "rca_sw_core": rca_sw_core,
            "rca_electrical": rca_electrical,
            "rca_shifted": rca_shifted,
            "unshifted_core_wells": unshifted_core_wells,
            "mean_core_coverage_pct": mean_core_cov,
            "dominant_core_well": dominant_well,
            "dominant_core_share_pct": dominant_share_pct,
            "spatial_bias_warning": spatial_bias_warning,
            "blind_well_ml_ready": cored_wells >= 3,
            "mixed_core_basis": mixed_core_basis,
            "core_stress_states": sorted(stress_states),
            "core_perm_bases": sorted(perm_bases),
            "scal_pc_points": scal_pc_points,
            "scal_pc_plugs": scal_pc_plugs,
            "relperm_points": relperm_points,
            "relperm_plugs": relperm_plugs,
            "pressure_total": pressure_total,
            "pressure_valid": pressure_valid,
            "pressure_zone_conflicts": pressure_zone_conflicts,
            "contact_count": contact_count,
            "perforation_count": perforation_count,
            "dst_count": dst_count,
            "mud_gas_peaks": mud_gas_peaks,
        }

    return summary
