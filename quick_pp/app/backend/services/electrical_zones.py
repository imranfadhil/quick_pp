"""Per-depth resolution of project-level electrical rock parameters by stratigraphic zone.

An electrical zone record holds Archie / shaly-sand electrical parameters (``a``, ``m_mode``,
``m``, ``m_slope``, ``m_intercept``, ``n``) and SCAL provenance metadata (``m_source``,
``n_source``, ``exponent_basis``, ``wettability``, ``net_stress_psi``) keyed by stratigraphic
zone name (matching ``formation_tops.name`` / ``df['ZONES']``).

Rules:
  * Matching is case-insensitive against ``df['ZONES']``.
  * Every field is optional: a zone can specify ``n`` from SCAL while inheriting fallback ``m``,
    or specify a continuous ``m_mode`` (e.g. ``nugent``, ``lucia_vug``, ``rasmus``, ``borai``,
    ``byrnes_cluff``, ``unconsolidated``, ``calibrated``, ``curve``) for that zone alone.
  * Unset/untagged intervals never bleed across stratigraphic boundaries; they fall back to
    either the well-level constant ``(a, m, n)`` or the well-level continuous ``m(phi)`` model.
  * Unit-``a`` empirical/dual-porosity ``m`` models enforce ``a = 1.0`` only on rows where
    that model is active, avoiding double-counting tortuosity while preserving custom ``a``
    in other zones.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from quick_pp import logger
from quick_pp.database import objects as db_objects
from quick_pp.saturation import compute_continuous_m, is_unit_a_continuous_m_model

ELECTRICAL_ZONE_NUMERIC_FIELDS: Tuple[str, ...] = (
    "a",
    "m",
    "m_slope",
    "m_intercept",
    "n",
    "net_stress_psi",
)
ELECTRICAL_ZONE_STR_FIELDS: Tuple[str, ...] = (
    "m_mode",
    "m_source",
    "n_source",
    "exponent_basis",
    "wettability",
    "remarks",
)
ELECTRICAL_ZONE_FIELDS: Tuple[str, ...] = (
    *ELECTRICAL_ZONE_NUMERIC_FIELDS,
    *ELECTRICAL_ZONE_STR_FIELDS,
)

# Provenance-based default 1-sigma absolute uncertainty guidance for Monte Carlo
M_SOURCE_UNCERTAINTY: Dict[str, float] = {
    "scal_nobp": 0.05,
    "water_leg_calib": 0.10,
    "log_curve": 0.10,
    "scal_ambient": 0.12,
    "pickett": 0.12,
    "correlation": 0.15,
    "regional_analog": 0.20,
}

N_SOURCE_UNCERTAINTY: Dict[str, float] = {
    "scal_restored": 0.10,
    "shf_reconciled": 0.12,
    "scal_cleaned": 0.20,
    "scal_ambient": 0.20,
    "regional_analog": 0.25,
    "default": 0.25,
}

SONIC_DUAL_POROSITY_M_MODES = frozenset({"nugent", "lucia_vug", "rasmus"})
INTRINSIC_SAT_METHODS = frozenset({"waxman_smits", "dual_water"})
APPARENT_SAT_METHODS = frozenset({"archie", "simandoux", "indonesian"})


def _opt_float(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, str) and not val.strip()):
        return None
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


def load_electrical_zone_map(project_id: int) -> Dict[str, Dict[str, Any]]:
    """Stored electrical zone records keyed by lower-case zone_name. Returns {} on failure."""
    from quick_pp.app.backend.services import database as _db_service

    try:
        with _db_service.get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            df = proj.get_electrical_zones(include_tops_zones=False)
    except Exception as exc:
        logger.debug(f"Electrical zones unavailable for project {project_id}: {exc}")
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for rec in df.to_dict(orient="records"):
        zname = str(rec.get("zone_name") or "").strip()
        if not zname:
            continue
        vals: Dict[str, Any] = {
            f: _opt_float(rec.get(f)) for f in ELECTRICAL_ZONE_NUMERIC_FIELDS
        }
        for sf in ELECTRICAL_ZONE_STR_FIELDS:
            vals[sf] = _opt_str(rec.get(sf))
        if any(v is not None for v in vals.values()):
            out[zname.lower()] = {"zone_name": zname, **vals}
    return out


def row_zone_keys(df: pd.DataFrame) -> np.ndarray:
    """Lower-case stratigraphic zone name per row ('' when untagged)."""
    if "ZONES" not in df.columns:
        return np.full(len(df), "", dtype=object)
    raw = df["ZONES"].astype(object).to_numpy()
    keys = np.full(len(df), "", dtype=object)
    for i, v in enumerate(raw):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            continue
        s = str(v).strip()
        if s and s.lower() not in ("nan", "none", "null"):
            keys[i] = s.lower()
    return keys


def _eval_zone_m(
    phi_arr: np.ndarray,
    mode: str,
    m_val: float,
    slope: Optional[float],
    intercept: Optional[float],
    sal_arr: Optional[np.ndarray],
    phis_arr: Optional[np.ndarray],
    phi_vug_arr: Optional[np.ndarray],
    m_curve_arr: Optional[np.ndarray],
) -> np.ndarray:
    mode_norm = str(mode or "constant").strip().lower()
    if mode_norm == "constant":
        return np.full(len(phi_arr), float(np.clip(m_val, 1.0, 3.5)), dtype=float)
    return np.asarray(
        compute_continuous_m(
            phi_arr,
            method=mode_norm,
            slope=slope,
            intercept=intercept,
            default_m=m_val,
            salinity_ppm=sal_arr if sal_arr is not None else 35000.0,
            phis=phis_arr,
            phi_vug=phi_vug_arr,
            m_curve=m_curve_arr,
        ),
        dtype=float,
    ).ravel()


def resolve_electrical_params(
    df: pd.DataFrame,
    zones_map: Optional[Dict[str, Dict[str, Any]]],
    phit: np.ndarray,
    phie: Optional[np.ndarray] = None,
    salinity_ppm: Optional[np.ndarray] = None,
    phis: Optional[np.ndarray] = None,
    phi_vug: Optional[np.ndarray] = None,
    m_curve: Optional[np.ndarray] = None,
    default_a: float = 1.0,
    default_m: float = 2.0,
    default_n: float = 2.0,
    apply_continuous_m: bool = False,
    continuous_m_model: str = "calibrated",
    water_leg_slope: Optional[float] = None,
    water_leg_intercept: Optional[float] = None,
    fallback_mode: str = "auto",
    saturation_method: str = "archie",
) -> Dict[str, Any]:
    """Resolve per-row ``(a, m_phit, m_phie, n)``, provenance uncertainties, QC warnings, and metadata.

    Fallback resolution for unset/untagged zones:
      * ``fallback_mode == 'constant'``: use scalar ``(default_a, default_m, default_n)``.
      * ``fallback_mode == 'correlation'``: use ``continuous_m_model`` (enforcing ``a=1.0``
        when unit-a) plus ``default_n``.
      * ``fallback_mode == 'auto'`` (default): mirrors ``apply_continuous_m`` (uses correlation
        if ``apply_continuous_m=True``, else constant).
    """
    n_rows = len(df)
    phit_arr = np.asarray(phit, dtype=float).ravel()
    phie_arr = (
        np.asarray(phie, dtype=float).ravel()
        if phie is not None and len(phie) == n_rows
        else phit_arr
    )
    sal_arr = (
        np.asarray(salinity_ppm, dtype=float).ravel()
        if salinity_ppm is not None and len(salinity_ppm) == n_rows
        else np.full(n_rows, 35000.0, dtype=float)
    )
    phis_arr = (
        np.asarray(phis, dtype=float).ravel()
        if phis is not None and len(phis) == n_rows
        else None
    )
    phi_vug_arr = (
        np.asarray(phi_vug, dtype=float).ravel()
        if phi_vug is not None and len(phi_vug) == n_rows
        else None
    )
    m_curve_arr = (
        np.asarray(m_curve, dtype=float).ravel()
        if m_curve is not None and len(m_curve) == n_rows
        else None
    )

    fb_norm = str(fallback_mode or "auto").strip().lower()
    if fb_norm not in ("auto", "constant", "correlation"):
        fb_norm = "auto"
    fb_uses_corr = (fb_norm == "correlation") or (
        fb_norm == "auto" and bool(apply_continuous_m)
    )
    fb_m_mode = (
        str(continuous_m_model or "calibrated").strip().lower()
        if fb_uses_corr
        else "constant"
    )
    fb_unit_a = fb_uses_corr and is_unit_a_continuous_m_model(fb_m_mode)
    fb_a_val = 1.0 if fb_unit_a else max(float(default_a), 1e-4)

    a_arr = np.full(n_rows, fb_a_val, dtype=float)
    m_phit_arr = _eval_zone_m(
        phit_arr,
        fb_m_mode,
        float(default_m),
        water_leg_slope,
        water_leg_intercept,
        sal_arr,
        phis_arr,
        phi_vug_arr,
        m_curve_arr,
    )
    m_phie_arr = _eval_zone_m(
        phie_arr,
        fb_m_mode,
        float(default_m),
        water_leg_slope,
        water_leg_intercept,
        sal_arr,
        phis_arr,
        phi_vug_arr,
        m_curve_arr,
    )
    # Keep finite m_phit where phie is NaN/0
    m_phie_arr = np.where(
        np.isfinite(phie_arr) & (phie_arr > 0), m_phie_arr, m_phit_arr
    )
    n_arr = np.full(n_rows, max(float(default_n), 0.1), dtype=float)

    default_m_unc = (
        M_SOURCE_UNCERTAINTY["correlation"]
        if fb_uses_corr
        else M_SOURCE_UNCERTAINTY["regional_analog"]
    )
    m_unc_arr = np.full(n_rows, default_m_unc, dtype=float)
    n_unc_arr = np.full(n_rows, N_SOURCE_UNCERTAINTY["default"], dtype=float)

    warnings_list: List[str] = []
    unit_a_enforced_zones: List[str] = []

    if fb_unit_a and abs(float(default_a) - 1.0) > 1e-3:
        unit_a_enforced_zones.append("Fallback")

    if (
        fb_m_mode in SONIC_DUAL_POROSITY_M_MODES
        and phis_arr is None
        and (fb_m_mode != "lucia_vug" or phi_vug_arr is None)
    ):
        warnings_list.append(
            f"Continuous m model '{fb_m_mode}' requires sonic/secondary porosity (PHIS / PHI_VUG); "
            f"none found on well, falling back to m = {float(default_m):.2f}."
        )
    if fb_m_mode == "curve" and m_curve_arr is None:
        warnings_list.append(
            f"Continuous m model 'curve' requested, but no M_LOG / external m curve is available; "
            f"falling back to m = {float(default_m):.2f}."
        )

    zone_keys = row_zone_keys(df)
    matched_mask = np.zeros(n_rows, dtype=bool)
    zones_used: Dict[str, Any] = {}
    sat_meth = str(saturation_method or "archie").strip().lower()

    if zones_map and n_rows > 0:
        for key, zcfg in zones_map.items():
            mask = zone_keys == key
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue

            z_label = str(zcfg.get("zone_name") or key)
            z_a = _opt_float(zcfg.get("a"))
            z_m_mode_raw = _opt_str(zcfg.get("m_mode"))
            z_m = _opt_float(zcfg.get("m"))
            z_slope = _opt_float(zcfg.get("m_slope"))
            z_intercept = _opt_float(zcfg.get("m_intercept"))
            z_n = _opt_float(zcfg.get("n"))
            z_m_src = _opt_str(zcfg.get("m_source"))
            z_n_src = _opt_str(zcfg.get("n_source"))
            z_basis = _opt_str(zcfg.get("exponent_basis"))
            z_wett = _opt_str(zcfg.get("wettability"))

            # Determine whether this zone specifies an electrical override
            has_m_override = (
                z_m_mode_raw is not None
                or z_m is not None
                or (z_slope is not None and z_intercept is not None)
            )
            has_any_override = has_m_override or (z_a is not None) or (z_n is not None)
            if not has_any_override:
                continue

            matched_mask |= mask

            # Resolve zone m_mode
            if z_m_mode_raw is not None:
                eff_m_mode = z_m_mode_raw.lower()
            elif z_slope is not None and z_intercept is not None:
                eff_m_mode = "calibrated"
            elif z_m is not None:
                eff_m_mode = "constant"
            else:
                eff_m_mode = fb_m_mode

            z_unit_a = is_unit_a_continuous_m_model(eff_m_mode)
            if z_unit_a:
                a_target = 1.0
                if z_a is not None and abs(z_a - 1.0) > 1e-3:
                    unit_a_enforced_zones.append(z_label)
            elif z_a is not None and z_a > 0.0:
                a_target = max(z_a, 1e-4)
            else:
                a_target = max(float(default_a), 1e-4)
            a_arr[mask] = a_target

            if has_m_override:
                base_m_val = (
                    z_m if (z_m is not None and z_m > 0.0) else float(default_m)
                )
                if (
                    eff_m_mode in SONIC_DUAL_POROSITY_M_MODES
                    and phis_arr is None
                    and (eff_m_mode != "lucia_vug" or phi_vug_arr is None)
                ):
                    warnings_list.append(
                        f"Zone '{z_label}' uses dual-porosity model '{eff_m_mode}' which requires "
                        f"PHIS / PHI_VUG; missing on this well, falling back to m = {base_m_val:.2f}."
                    )
                if eff_m_mode == "curve" and m_curve_arr is None:
                    warnings_list.append(
                        f"Zone '{z_label}' uses external m curve mode ('curve'), but no M_LOG curve "
                        f"is present; falling back to m = {base_m_val:.2f}."
                    )
                z_m_phit = _eval_zone_m(
                    phit_arr[mask],
                    eff_m_mode,
                    base_m_val,
                    z_slope if z_slope is not None else water_leg_slope,
                    z_intercept if z_intercept is not None else base_m_val,
                    sal_arr[mask],
                    phis_arr[mask] if phis_arr is not None else None,
                    phi_vug_arr[mask] if phi_vug_arr is not None else None,
                    m_curve_arr[mask] if m_curve_arr is not None else None,
                )
                z_m_phie = _eval_zone_m(
                    phie_arr[mask],
                    eff_m_mode,
                    base_m_val,
                    z_slope if z_slope is not None else water_leg_slope,
                    z_intercept if z_intercept is not None else base_m_val,
                    sal_arr[mask],
                    phis_arr[mask] if phis_arr is not None else None,
                    phi_vug_arr[mask] if phi_vug_arr is not None else None,
                    m_curve_arr[mask] if m_curve_arr is not None else None,
                )
                z_m_phie = np.where(
                    np.isfinite(phie_arr[mask]) & (phie_arr[mask] > 0),
                    z_m_phie,
                    z_m_phit,
                )
                m_phit_arr[mask] = z_m_phit
                m_phie_arr[mask] = z_m_phie

            if z_n is not None and z_n > 0.0:
                n_arr[mask] = max(z_n, 0.1)

            # Provenance-based uncertainty assignment
            if z_m_src and z_m_src.lower() in M_SOURCE_UNCERTAINTY:
                m_unc_arr[mask] = M_SOURCE_UNCERTAINTY[z_m_src.lower()]
            elif has_m_override and eff_m_mode != "constant":
                m_unc_arr[mask] = M_SOURCE_UNCERTAINTY["correlation"]

            if z_n_src and z_n_src.lower() in N_SOURCE_UNCERTAINTY:
                n_unc_arr[mask] = N_SOURCE_UNCERTAINTY[z_n_src.lower()]

            # Industry-standard technical QC guardrails per zone
            if z_basis:
                b_low = z_basis.lower()
                if b_low == "apparent" and sat_meth in INTRINSIC_SAT_METHODS:
                    warnings_list.append(
                        f"Zone '{z_label}' electrical parameters are tagged 'apparent' (Archie) "
                        f"while active model '{sat_meth}' expects intrinsic (clay-corrected m*, n*); "
                        "verify clay conductivity is not double-counted."
                    )
                elif b_low == "intrinsic" and sat_meth in APPARENT_SAT_METHODS:
                    warnings_list.append(
                        f"Zone '{z_label}' electrical parameters are tagged 'intrinsic' (m*, n*) "
                        f"while active model '{sat_meth}' expects apparent Archie m, n."
                    )
            if z_m_src and z_m_src.lower() == "scal_ambient":
                warnings_list.append(
                    f"Zone '{z_label}' uses ambient-stress SCAL m ('scal_ambient'); "
                    "net overburden stress (NOBP) typically increases m by +0.05 to +0.20 in stress-sensitive rocks."
                )
            if (
                z_n_src
                and z_n_src.lower() in ("scal_cleaned", "scal_ambient")
                and z_wett
                and z_wett.lower() in ("mixed_wet", "oil_wet")
            ):
                warnings_list.append(
                    f"Zone '{z_label}' is tagged '{z_wett}' but n comes from '{z_n_src}'; "
                    "cleaned water-wet plugs underestimate reservoir n in oil/mixed-wet rocks (consider restored-state SCAL)."
                )

            m_fin = m_phit_arr[mask]
            m_fin = m_fin[np.isfinite(m_fin)]
            n_fin = n_arr[mask]
            n_fin = n_fin[np.isfinite(n_fin)]
            zones_used[z_label] = {
                "a": round(float(a_target), 3),
                "m_mode": eff_m_mode,
                "m": round(float(z_m), 3) if z_m is not None else None,
                "m_p50": round(float(np.median(m_fin)), 3) if m_fin.size else None,
                "m_p10": round(float(np.percentile(m_fin, 10)), 3)
                if m_fin.size
                else None,
                "m_p90": round(float(np.percentile(m_fin, 90)), 3)
                if m_fin.size
                else None,
                "n": round(float(np.median(n_fin)), 3) if n_fin.size else None,
                "m_source": z_m_src,
                "n_source": z_n_src,
                "exponent_basis": z_basis,
                "wettability": z_wett,
                "rows": cnt,
            }

    untagged_zones: List[str] = []
    if "ZONES" in df.columns and (~matched_mask).any():
        z_unmatched = df.loc[~matched_mask, "ZONES"].dropna().astype(str).str.strip()
        untagged_zones = list(
            dict.fromkeys(z for z in z_unmatched.tolist() if z and z.lower() != "nan")
        )

    matched_rows = int(np.sum(matched_mask))
    meta: Optional[Dict[str, Any]] = None
    if matched_rows > 0:
        meta = {
            "rows": matched_rows,
            "total_rows": n_rows,
            "fallback_rows": int(n_rows - matched_rows),
            "fallback_mode": "correlation" if fb_uses_corr else "constant",
            "fallback_m_mode": fb_m_mode,
            "untagged_zones": untagged_zones,
            "zones": zones_used,
        }

    return {
        "a": a_arr,
        "m_phit": m_phit_arr,
        "m_phie": m_phie_arr,
        "n": n_arr,
        "m_unc": m_unc_arr,
        "n_unc": n_unc_arr,
        "matched_mask": matched_mask,
        "unit_a_enforced_zones": unit_a_enforced_zones,
        "warnings": warnings_list,
        "meta": meta,
    }


def summarize_core_electrical_by_zone(project_id: int) -> List[Dict[str, Any]]:
    """Aggregate core SCAL ``M_CORE`` and ``N_CORE`` measurements per stratigraphic zone across all project wells."""
    from quick_pp.app.backend.services import database as _db_service

    m_aliases = {"M_CORE", "CORE_M", "M_CEMENTATION", "M"}
    n_aliases = {"N_CORE", "CORE_N", "N_SATURATION", "N"}

    buckets: Dict[str, Dict[str, Any]] = {}

    def _zone_at(d: float, well_tops: List[Tuple[float, str]]) -> Optional[str]:
        best: Optional[str] = None
        for td, tname in well_tops:
            if td <= d:
                best = tname
            else:
                break
        return best

    with _db_service.get_db() as session:
        proj = db_objects.Project.load(session, project_id=project_id)
        for orm_well in proj._orm_project.wells:
            tops = sorted(
                [
                    (float(t.depth), str(t.name).strip())
                    for t in (orm_well.formation_tops or [])
                    if t.depth is not None and str(t.name or "").strip()
                ],
                key=lambda x: x[0],
            )
            if not tops:
                continue

            for sample in orm_well.core_samples or []:
                if sample.depth is None:
                    continue
                zname = _zone_at(float(sample.depth), tops)
                if not zname:
                    continue
                m_val: Optional[float] = None
                n_val: Optional[float] = None
                for meas in sample.measurements or []:
                    prop = str(meas.property_name or "").strip().upper()
                    val = _opt_float(meas.value)
                    if val is None:
                        continue
                    if prop in m_aliases and 0.5 <= val <= 5.0:
                        m_val = val
                    elif prop in n_aliases and 0.5 <= val <= 8.0:
                        n_val = val
                if m_val is None and n_val is None:
                    continue
                key = zname.lower()
                b = buckets.setdefault(
                    key,
                    {"zone_name": zname, "m_vals": [], "n_vals": [], "wells": set()},
                )
                if m_val is not None:
                    b["m_vals"].append(m_val)
                if n_val is not None:
                    b["n_vals"].append(n_val)
                b["wells"].add(str(orm_well.name))

    summary: List[Dict[str, Any]] = []
    for _, b in sorted(buckets.items(), key=lambda kv: kv[0]):
        mv = np.asarray(b["m_vals"], dtype=float)
        nv = np.asarray(b["n_vals"], dtype=float)
        z_warns: List[str] = []
        if 0 < mv.size < 3:
            z_warns.append(f"Low core m plug count (n={mv.size} < 3)")
        if mv.size >= 3 and float(np.percentile(mv, 90) - np.percentile(mv, 10)) > 0.30:
            z_warns.append(
                "High core m spread (P90-P10 > 0.30) — consider continuous m(phi) or dual-porosity model"
            )
        if 0 < nv.size < 3:
            z_warns.append(f"Low core n plug count (n={nv.size} < 3)")
        if nv.size >= 3 and float(np.percentile(nv, 90) - np.percentile(nv, 10)) > 0.40:
            z_warns.append(
                "High core n spread (P90-P10 > 0.40) — check wettability / mixed rock types"
            )

        summary.append(
            {
                "zone_name": b["zone_name"],
                "m_count": int(mv.size),
                "m_median": round(float(np.median(mv)), 3) if mv.size else None,
                "m_mean": round(float(np.mean(mv)), 3) if mv.size else None,
                "m_p10": round(float(np.percentile(mv, 10)), 3) if mv.size else None,
                "m_p90": round(float(np.percentile(mv, 90)), 3) if mv.size else None,
                "n_count": int(nv.size),
                "n_median": round(float(np.median(nv)), 3) if nv.size else None,
                "n_mean": round(float(np.mean(nv)), 3) if nv.size else None,
                "n_p10": round(float(np.percentile(nv, 10)), 3) if nv.size else None,
                "n_p90": round(float(np.percentile(nv, 90)), 3) if nv.size else None,
                "wells": sorted(b["wells"]),
                "warnings": z_warns,
            }
        )
    return summary


def build_electrical_provenance_params(
    zone_electrical_meta: Optional[Dict[str, Any]],
    *,
    a_values: Any,
    m_values: Any,
    n_values: Any,
    default_a: float,
    default_m: float,
    default_n: float,
    apply_continuous_m: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Build structured ``params_used`` entries for ``a``, ``m_p50``, and ``n``.

    When zone electrical parameters are active, preserves per-zone values in
    ``{"zones": {...}, "fallback": {...}}`` form instead of collapsing all zones
    to a single whole-well median.
    """
    a_arr = np.asarray(a_values, dtype=float)
    m_arr = np.asarray(m_values, dtype=float)
    n_arr = np.asarray(n_values, dtype=float)

    a_med = (
        round(float(np.nanmedian(a_arr)), 3)
        if a_arr.size > 0 and np.isfinite(a_arr).any()
        else round(float(default_a), 3)
    )
    m_med = (
        round(float(np.nanmedian(m_arr)), 3)
        if m_arr.size > 0 and np.isfinite(m_arr).any()
        else round(float(default_m), 3)
    )
    n_med = (
        round(float(np.nanmedian(n_arr)), 3)
        if n_arr.size > 0 and np.isfinite(n_arr).any()
        else round(float(default_n), 3)
    )

    zones_dict = (
        zone_electrical_meta.get("zones")
        if isinstance(zone_electrical_meta, dict)
        and isinstance(zone_electrical_meta.get("zones"), dict)
        else None
    )
    if not zones_dict:
        base_origin = "calibrated" if apply_continuous_m else "user"
        return {
            "a": {"value": a_med, "origin": "user"},
            "m_p50": {"value": m_med, "origin": base_origin},
            "n": {"value": n_med, "origin": "user"},
        }

    fb_rows = int(zone_electrical_meta.get("fallback_rows") or 0)
    fb_mode = str(zone_electrical_meta.get("fallback_mode") or "constant")
    fb_m_mode = str(zone_electrical_meta.get("fallback_m_mode") or fb_mode)
    origin = "electrical_zone + fallback" if fb_rows > 0 else "electrical_zone"

    def _pack(
        key: str,
        fb_val: float,
        *,
        is_m: bool = False,
    ) -> Dict[str, Any]:
        z_map: Dict[str, float] = {}
        for z_name, z_info in zones_dict.items():
            if not isinstance(z_info, dict):
                continue
            raw_v = z_info.get(key)
            if raw_v is None and key == "m_p50":
                raw_v = z_info.get("m")
            if raw_v is not None:
                try:
                    fv = float(raw_v)
                    if np.isfinite(fv):
                        z_map[str(z_name)] = round(fv, 3)
                except (TypeError, ValueError):
                    pass
        if not z_map:
            return {"value": round(float(fb_val), 3), "origin": origin}
        val_obj: Dict[str, Any] = {"zones": z_map}
        if fb_rows > 0:
            if is_m and fb_mode == "correlation":
                val_obj["fallback"] = {"rows": fb_rows, "mode": fb_m_mode}
            else:
                val_obj["fallback"] = {
                    "rows": fb_rows,
                    "mode": "constant",
                    "value": round(float(fb_val), 3),
                }
        return {"value": val_obj, "origin": origin}

    return {
        "a": _pack("a", default_a),
        "m_p50": _pack("m_p50", default_m, is_m=True),
        "n": _pack("n", default_n),
    }
