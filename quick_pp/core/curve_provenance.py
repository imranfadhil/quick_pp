"""Canonical Curve Provenance & Unit Compatibility Helpers (SSOT).

Separates immutable LAS/DLIS ingest lineage (``header_data["curve_lineage"]``)
from mutable per-curve provenance (``header_data["curve_provenance"]``) so that
analyst actions (duplicate, rename, math transform, splice, alias harmonize,
delete, restore from ``*_ORI``) always reflect the *current* source and edit
trail of every curve without corrupting original LAS ingest records or units.

This module lives in ``quick_pp/core/`` and MUST remain featherlight (stdlib +
``quick_pp.core.units`` only).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from quick_pp.core.units import (
    CANONICAL_UNITS,
    UnrecognizedUnitError,
    normalize_unit_symbol,
    resolve_dimension_for_mnemonic,
)

MAX_PROVENANCE_HISTORY = 10

PROTECTED_INDEX_COLUMNS = frozenset({"DEPTH", "DEPT", "WELL_NAME", "ZONES"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean_mnem(name: Optional[str]) -> str:
    return str(name or "").strip().upper()


def check_curve_unit_compatibility(
    source_curve: str,
    target_curve: str,
    source_unit: Optional[str],
) -> Dict[str, Any]:
    """Validate whether ``source_unit`` is compatible with ``target_curve``.

    Returns a non-blocking assessment dictionary so analysts working with messy
    vendor LAS files are warned rather than blocked:

    - ``target_dimension``: expected physical dimension of ``target_curve`` (or ``None``)
    - ``canonical_unit``: canonical unit for ``target_dimension`` (or ``None``)
    - ``source_unit``: cleaned source unit string (or ``None``)
    - ``normalized_unit``: normalized symbol if recognized (or ``None``)
    - ``compatible``: ``True`` if unit matches canonical/compatible dimension or
      no dimension rule applies; ``False`` if unrecognized or non-canonical
    - ``warning``: human-readable non-blocking remediation message (or ``None``)
    - ``suggested_scale``: linear multiplier to canonical unit when linear (or ``None``)
    """
    src = _clean_mnem(source_curve)
    dst = _clean_mnem(target_curve)
    raw_u = str(source_unit or "").strip()
    dim = resolve_dimension_for_mnemonic(dst)
    if dim is None:
        return {
            "target_dimension": None,
            "canonical_unit": None,
            "source_unit": raw_u or None,
            "normalized_unit": raw_u or None,
            "compatible": True,
            "warning": None,
            "suggested_scale": None,
        }

    canonical_u = CANONICAL_UNITS.get(dim)
    if not raw_u:
        return {
            "target_dimension": dim,
            "canonical_unit": canonical_u,
            "source_unit": None,
            "normalized_unit": None,
            "compatible": True,
            "warning": None,
            "suggested_scale": None,
        }

    try:
        spec = normalize_unit_symbol(raw_u, dim, curve_name=dst)
    except UnrecognizedUnitError:
        return {
            "target_dimension": dim,
            "canonical_unit": canonical_u,
            "source_unit": raw_u,
            "normalized_unit": None,
            "compatible": False,
            "warning": (
                f"Unit '{raw_u}' on {src} does not match expected {dim} unit "
                f"'{canonical_u}' for {dst}; verify scaling before downstream runs."
            ),
            "suggested_scale": None,
        }

    if canonical_u and spec.canonical_symbol != canonical_u:
        scale_hint = (
            f" (multiply by {spec.linear_scale:g})"
            if spec.linear_scale is not None
            else " (reciprocal/nonlinear conversion required)"
        )
        return {
            "target_dimension": dim,
            "canonical_unit": canonical_u,
            "source_unit": raw_u,
            "normalized_unit": spec.canonical_symbol,
            "compatible": False,
            "warning": (
                f"{src} has unit '{spec.canonical_symbol}', while {dst} expects "
                f"canonical '{canonical_u}'{scale_hint}."
            ),
            "suggested_scale": spec.linear_scale,
        }

    return {
        "target_dimension": dim,
        "canonical_unit": canonical_u,
        "source_unit": raw_u,
        "normalized_unit": spec.canonical_symbol,
        "compatible": True,
        "warning": None,
        "suggested_scale": 1.0,
    }


def seed_provenance_from_lineage(
    curve_lineage: Optional[Sequence[Dict[str, Any]]],
    existing_provenance: Optional[Dict[str, Dict[str, Any]]] = None,
    *,
    present_curves: Optional[Iterable[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Build a normalized ``curve_provenance`` map from existing provenance + immutable LAS lineage.

    - Preserves all explicit entries already in ``existing_provenance`` (user edits
      never get overwritten by initial LAS import records).
    - Seeds ``las_import`` entries from ``curve_lineage`` ONLY when a curve was
      mapped from a different source mnemonic (``stored_curve != source_mnemonic``)
      and has no explicit provenance entry yet.
    - When ``present_curves`` is supplied, drops stale provenance entries for
      curves that no longer exist on the well.
    """
    present_set = (
        {_clean_mnem(c) for c in present_curves if _clean_mnem(c)}
        if present_curves is not None
        else None
    )

    out: Dict[str, Dict[str, Any]] = {}
    if isinstance(existing_provenance, dict):
        for raw_key, raw_entry in existing_provenance.items():
            key = _clean_mnem(raw_key)
            if not key or key in PROTECTED_INDEX_COLUMNS:
                continue
            if present_set is not None and key not in present_set:
                continue
            if not isinstance(raw_entry, dict):
                continue
            # Skip tombstones when surfacing active provenance
            if raw_entry.get("deleted"):
                continue
            out[key] = dict(raw_entry)

    deleted_keys = {
        _clean_mnem(k)
        for k, v in (existing_provenance or {}).items()
        if isinstance(v, dict) and v.get("deleted")
    }

    if isinstance(curve_lineage, (list, tuple)):
        for entry in curve_lineage:
            if not isinstance(entry, dict):
                continue
            stored = _clean_mnem(entry.get("stored_curve"))
            src = _clean_mnem(entry.get("source_mnemonic") or entry.get("raw_curve"))
            if not stored or not src or stored == src:
                continue
            if stored in PROTECTED_INDEX_COLUMNS:
                continue
            if present_set is not None and stored not in present_set:
                continue
            if stored in out or stored in deleted_keys:
                continue
            # Ignore legacy mutated "Curve Editor" pseudo-entries written by old code
            filename = str(entry.get("filename") or "").strip() or None
            if filename == "Curve Editor":
                origin = "rename"
            else:
                origin = "las_import"
            out[stored] = {
                "origin": origin,
                "sources": [src],
                "root_source": src,
                "operation": f"LAS import ({filename})"
                if filename and origin == "las_import"
                else None,
                "filename": filename if origin == "las_import" else None,
                "source_unit": str(entry.get("source_unit") or "").strip() or None,
                "stored_unit": str(entry.get("stored_unit") or "").strip() or None,
                "backup_curve": None,
                "backup_source": None,
                "unit_warning": None,
                "history": [
                    {
                        "origin": origin,
                        "sources": [src],
                        "operation": (
                            f"LAS import ({filename})"
                            if filename and origin == "las_import"
                            else "Renamed"
                        ),
                    }
                ],
            }

    return out


def _append_history(
    prior_entry: Optional[Dict[str, Any]],
    *,
    origin: str,
    sources: List[str],
    operation: Optional[str],
    at_utc: str,
) -> List[Dict[str, Any]]:
    history: List[Dict[str, Any]] = []
    if isinstance(prior_entry, dict):
        prior_hist = prior_entry.get("history")
        if isinstance(prior_hist, list):
            history = [dict(h) for h in prior_hist if isinstance(h, dict)]
        elif prior_entry.get("origin") and not prior_entry.get("deleted"):
            history = [
                {
                    "origin": prior_entry.get("origin"),
                    "sources": list(prior_entry.get("sources") or []),
                    "operation": prior_entry.get("operation"),
                    "at_utc": prior_entry.get("updated_at_utc"),
                }
            ]
    history.append(
        {
            "origin": origin,
            "sources": list(sources),
            "operation": operation,
            "at_utc": at_utc,
        }
    )
    if len(history) > MAX_PROVENANCE_HISTORY:
        history = history[-MAX_PROVENANCE_HISTORY:]
    return history


def record_curve_provenance(
    provenance_map: Optional[Dict[str, Dict[str, Any]]],
    *,
    target_curve: str,
    origin: str,
    sources: Sequence[str],
    operation: Optional[str] = None,
    source_unit: Optional[str] = None,
    stored_unit: Optional[str] = None,
    backup_curve: Optional[str] = None,
    backup_source: Optional[str] = None,
    unit_warning: Optional[str] = None,
    drop_source_keys: Sequence[str] = (),
    curve_lineage: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return a new ``curve_provenance`` dict with an atomic update for ``target_curve``."""
    dst = _clean_mnem(target_curve)
    if not dst or dst in PROTECTED_INDEX_COLUMNS:
        return dict(provenance_map or {})

    # Preserve existing entries (including tombstones) while seeding prior target
    # history from immutable curve_lineage if target had no explicit entry yet.
    next_map: Dict[str, Dict[str, Any]] = {
        _clean_mnem(k): dict(v)
        for k, v in (provenance_map or {}).items()
        if _clean_mnem(k) and isinstance(v, dict)
    }

    seeded = seed_provenance_from_lineage(curve_lineage, next_map)
    prior_dst = next_map.get(dst)
    if (prior_dst is None or prior_dst.get("deleted")) and dst in seeded:
        prior_dst = seeded[dst]

    clean_sources = []
    for s in sources:
        su = _clean_mnem(s)
        if su and su not in clean_sources:
            clean_sources.append(su)
    if not clean_sources:
        clean_sources = [dst]

    # Resolve root_source:
    # - For in-place edits (sources == [dst]), preserve prior target's root_source.
    # - For single-source copy/rename/transform/alias (src != dst), trace through
    #   src's prior root_source if src itself was mapped, else src.
    # - For multi-source splice, root_source is None (sources list is authoritative).
    if len(clean_sources) == 1:
        only_src = clean_sources[0]
        if only_src == dst:
            root_source = (prior_dst or {}).get("root_source") or (
                (prior_dst or {}).get("sources") or [dst]
            )[0]
        else:
            src_entry = next_map.get(only_src) or seeded.get(only_src)
            if isinstance(src_entry, dict) and not src_entry.get("deleted"):
                root_source = src_entry.get("root_source") or only_src
            else:
                root_source = only_src
    else:
        root_source = None

    # Resolve backup metadata (never lose what an existing *_ORI curve holds)
    resolved_backup_curve = _clean_mnem(backup_curve) if backup_curve else None
    resolved_backup_source = _clean_mnem(backup_source) if backup_source else None
    if not resolved_backup_curve and isinstance(prior_dst, dict):
        prev_bc = _clean_mnem(prior_dst.get("backup_curve"))
        if prev_bc:
            resolved_backup_curve = prev_bc
            resolved_backup_source = (
                resolved_backup_source
                or _clean_mnem(prior_dst.get("backup_source"))
                or None
            )
    if resolved_backup_curve and not resolved_backup_source:
        if isinstance(prior_dst, dict) and not prior_dst.get("deleted"):
            resolved_backup_source = (
                _clean_mnem(
                    prior_dst.get("root_source")
                    or ((prior_dst.get("sources") or [None])[0])
                )
                or dst
            )
        else:
            resolved_backup_source = dst

    # Snapshot the pre-backup provenance so restore_ori can cleanly restore it
    pre_backup_entry: Optional[Dict[str, Any]] = None
    if isinstance(prior_dst, dict) and not prior_dst.get("deleted"):
        if prior_dst.get("pre_backup_provenance"):
            pre_backup_entry = dict(prior_dst["pre_backup_provenance"])
        elif resolved_backup_curve and not prior_dst.get("backup_curve"):
            pre_backup_entry = {
                k: v
                for k, v in prior_dst.items()
                if k not in ("pre_backup_provenance", "backup_curve", "backup_source")
            }

    now_iso = _utc_now_iso()
    history = _append_history(
        prior_dst,
        origin=origin,
        sources=clean_sources,
        operation=operation,
        at_utc=now_iso,
    )

    entry: Dict[str, Any] = {
        "origin": origin,
        "sources": clean_sources,
        "root_source": root_source,
        "operation": operation,
        "source_unit": str(source_unit).strip() if source_unit else None,
        "stored_unit": str(stored_unit).strip() if stored_unit else None,
        "filename": None,
        "backup_curve": resolved_backup_curve,
        "backup_source": resolved_backup_source,
        "unit_warning": str(unit_warning).strip() if unit_warning else None,
        "updated_at_utc": now_iso,
        "history": history,
    }
    if pre_backup_entry is not None:
        entry["pre_backup_provenance"] = pre_backup_entry

    next_map[dst] = entry

    for drop_k in drop_source_keys:
        dk = _clean_mnem(drop_k)
        if dk and dk != dst:
            next_map.pop(dk, None)

    return next_map


def record_curve_deletion(
    provenance_map: Optional[Dict[str, Dict[str, Any]]],
    curve_name: str,
    *,
    curve_lineage: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Remove provenance for a deleted curve and tombstone LAS-imported aliases.

    Tombstoning ensures that if an analyst deletes a LAS-imported alias (e.g.
    ``RT`` originally mapped from ``ILD``), subsequent reads will not resurrect
    the old ``ILD`` lineage from immutable ``curve_lineage``.
    """
    mnem = _clean_mnem(curve_name)
    next_map: Dict[str, Dict[str, Any]] = {
        _clean_mnem(k): dict(v)
        for k, v in (provenance_map or {}).items()
        if _clean_mnem(k) and isinstance(v, dict)
    }
    if not mnem:
        return next_map

    was_in_lineage = any(
        isinstance(e, dict) and _clean_mnem(e.get("stored_curve")) == mnem
        for e in (curve_lineage or ())
    )
    if was_in_lineage:
        next_map[mnem] = {"deleted": True, "updated_at_utc": _utc_now_iso()}
    else:
        next_map.pop(mnem, None)
    return next_map


def record_curve_restore(
    provenance_map: Optional[Dict[str, Dict[str, Any]]],
    curve_name: str,
    *,
    drop_ori: bool = True,
    curve_lineage: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Update provenance after restoring ``curve_name`` from its ``*_ORI`` backup."""
    mnem = _clean_mnem(curve_name)
    next_map: Dict[str, Dict[str, Any]] = {
        _clean_mnem(k): dict(v)
        for k, v in (provenance_map or {}).items()
        if _clean_mnem(k) and isinstance(v, dict)
    }
    if not mnem:
        return next_map

    existing = next_map.get(mnem)
    restored_entry: Optional[Dict[str, Any]] = None
    if isinstance(existing, dict) and isinstance(
        existing.get("pre_backup_provenance"), dict
    ):
        restored_entry = dict(existing["pre_backup_provenance"])
        if not drop_ori:
            restored_entry["backup_curve"] = existing.get("backup_curve")
            restored_entry["backup_source"] = existing.get("backup_source")
        else:
            restored_entry["backup_curve"] = None
            restored_entry["backup_source"] = None
        next_map[mnem] = restored_entry
    else:
        # Check if curve originally came from a LAS alias import; if so restore that
        seeded = seed_provenance_from_lineage(curve_lineage, {})
        if mnem in seeded:
            next_map[mnem] = seeded[mnem]
        else:
            # Native raw curve restored to raw baseline
            next_map.pop(mnem, None)

    return next_map


def public_provenance_view(
    provenance_map: Optional[Dict[str, Dict[str, Any]]],
    *,
    curve_lineage: Optional[Sequence[Dict[str, Any]]] = None,
    present_curves: Optional[Iterable[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return a clean, JSON-safe ``curve_provenance`` view (no internal tombstones)."""
    seeded = seed_provenance_from_lineage(
        curve_lineage,
        provenance_map,
        present_curves=present_curves,
    )
    cleaned: Dict[str, Dict[str, Any]] = {}
    for key, entry in seeded.items():
        if entry.get("deleted"):
            continue
        cleaned[key] = {
            k: v
            for k, v in entry.items()
            if k not in ("deleted", "pre_backup_provenance")
        }
    return cleaned


def resolve_curve_unit_from_header(
    header: Optional[Dict[str, Any]],
    curve_name: str,
) -> Optional[str]:
    """Resolve the best-known unit for ``curve_name`` from a well header dict."""
    mnem = _clean_mnem(curve_name)
    if not mnem or not isinstance(header, dict):
        return None
    prov = header.get("curve_provenance")
    if isinstance(prov, dict):
        entry = prov.get(mnem)
        if isinstance(entry, dict) and not entry.get("deleted"):
            u = entry.get("stored_unit") or entry.get("source_unit")
            if u:
                return str(u).strip()
    lineage = header.get("curve_lineage")
    if isinstance(lineage, list):
        for entry in reversed(lineage):
            if not isinstance(entry, dict):
                continue
            if _clean_mnem(entry.get("stored_curve")) == mnem:
                u = entry.get("stored_unit") or entry.get("source_unit")
                if u:
                    return str(u).strip()
            if _clean_mnem(entry.get("raw_curve")) == mnem:
                u = entry.get("source_unit")
                if u:
                    return str(u).strip()
    cu = header.get("curve_units")
    if isinstance(cu, dict):
        for k, v in cu.items():
            if _clean_mnem(k) == mnem and v:
                return str(v).strip()
    return None


def build_unit_update_tuple(
    header: Optional[Dict[str, Any]],
    source_curve: str,
    target_curve: str,
    db_source_unit: Optional[str] = None,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Resolve source unit and check dimensional compatibility with ``target_curve``."""
    src_u = (
        str(db_source_unit).strip()
        if db_source_unit and str(db_source_unit).strip()
        else resolve_curve_unit_from_header(header, source_curve)
    )
    compat = check_curve_unit_compatibility(source_curve, target_curve, src_u)
    return src_u, compat


__all__ = [
    "MAX_PROVENANCE_HISTORY",
    "check_curve_unit_compatibility",
    "seed_provenance_from_lineage",
    "record_curve_provenance",
    "record_curve_deletion",
    "record_curve_restore",
    "public_provenance_view",
    "resolve_curve_unit_from_header",
    "build_unit_update_tuple",
]
