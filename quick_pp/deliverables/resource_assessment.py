"""SPE-PRMS (2018) Hydrocarbon Resource Assessment Deliverables Builder.

Produces an audit-ready Resource Assessment package tailored for Reserves Auditors,
Asset Managers, JV Partners, and Regulators following SPE-PRMS (2018) conventions:
1. Strict PRMS nomenclature:
   - **PIIP (STOIIP / GIIP)** reported strictly as ``Low (P90) / Best (P50) / High (P10) / Mean``
     (never labeled 1P/2P/3P).
   - **Recoverable Volumes** reported according to the selected PRMS Resource Class:
     ``Reserves (1P / 2P / 3P)``, ``Contingent Resources (1C / 2C / 3C)``, or
     ``Prospective Resources (1U / 2U / 3U)``.
   - Explicit probabilistic aggregation disclosure (only Means are arithmetically additive
     across reservoirs; P90/P50/P10 field totals must be aggregated via realization vectors).
2. ``PRMS_Resource_Summary.csv``: Field rollup + zonal PIIP & Recoverable volumes.
3. ``PRMS_Well_Zone_HCPT_Inputs.csv``: TVT-integrated well × zone petrophysical inputs with
   well-observed Lowest Known Hydrocarbons (``LKH_TVDSS``) and Highest Known Water (``HKW_TVDSS``).
4. ``PRMS_Contacts_and_LKH_Basis.csv``: Compartment fluid contacts (``FWL``, ``OWC``, ``GOC``,
   ``GWC``) reconciled against well-observed ``LKH`` / ``HKW`` for 1P/1C contact auditing.
5. ``PRMS_Input_Distributions.csv``: Volumetric Monte Carlo input distribution register.
6. ``PRMS_Cutoff_Justification.csv`` + ``prms_cutoff_sensitivity.png``: Empirical 95% HCPV
   cutoff retention audit aligned with the active SSOT Porosity/Saturation basis.
7. ``prms_exceedance_curve.png`` & ``prms_volumetric_tornado.png`` +
   ``PRMS_Resource_Assessment_Summary.md`` executive brief.
"""

from __future__ import annotations

import datetime
import io
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from quick_pp import __version__ as quick_pp_version
from quick_pp import logger
from quick_pp.deliverables.context import DeliverablesContext
from quick_pp.deliverables.dynamic_model import DynamicDeliverablesBundle
from quick_pp.deliverables.static_model import StaticDeliverablesBundle
from quick_pp.ressum import cutoffs_analysis

PRMS_CLASS_SPECS: Dict[str, Dict[str, Any]] = {
    "RESERVES": {
        "title": "Reserves",
        "labels": ("1P", "2P", "3P"),
        "default_subclass": "Justified for Development",
    },
    "CONTINGENT": {
        "title": "Contingent Resources",
        "labels": ("1C", "2C", "3C"),
        "default_subclass": "Development Pending",
    },
    "PROSPECTIVE": {
        "title": "Prospective Resources",
        "labels": ("1U", "2U", "3U"),
        "default_subclass": "Prospect",
    },
}


@dataclass
class ResourceAssessmentBundle:
    """Aggregated SPE-PRMS Hydrocarbon Resource Assessment deliverables."""

    classification: str  # RESERVES | CONTINGENT | PROSPECTIVE
    subclass: str
    recoverable_labels: Tuple[str, str, str]  # (1P,2P,3P) | (1C,2C,3C) | (1U,2U,3U)
    has_volumetrics: bool
    readiness_status: str  # READY | HCPT_ONLY
    readiness_message: str
    prms_summary_df: pd.DataFrame
    well_hcpt_audit_df: pd.DataFrame
    contacts_lkh_df: pd.DataFrame
    input_distributions_df: pd.DataFrame
    cutoff_justification_df: pd.DataFrame
    prms_executive_brief_md: str = ""
    exceedance_png: Optional[bytes] = None
    volumetric_tornado_png: Optional[bytes] = None
    cutoff_sensitivity_png: Optional[bytes] = None
    notes: List[str] = field(default_factory=list)

    def readiness_dict(self) -> Dict[str, Any]:
        return {
            "classification": self.classification,
            "subclass": self.subclass,
            "recoverable_labels": list(self.recoverable_labels),
            "has_volumetrics": self.has_volumetrics,
            "status": self.readiness_status,
            "message": self.readiness_message,
            "zones_evaluated": int(
                len(self.prms_summary_df[self.prms_summary_df["LEVEL"] == "ZONE"])
            )
            if not self.prms_summary_df.empty
            and "LEVEL" in self.prms_summary_df.columns
            else 0,
        }


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _normalize_prms_class(
    raw_cls: Optional[str], raw_sub: Optional[str]
) -> Tuple[str, str, Tuple[str, str, str], str]:
    key = str(raw_cls or "CONTINGENT").strip().upper()
    if key.startswith("RES"):
        key = "RESERVES"
    elif key.startswith("PROS"):
        key = "PROSPECTIVE"
    else:
        key = "CONTINGENT"
    spec = PRMS_CLASS_SPECS[key]
    subclass = str(raw_sub or "").strip() or str(spec["default_subclass"])
    return key, subclass, tuple(spec["labels"]), str(spec["title"])


def _compute_well_lkh_hkw_table(
    ctx: DeliverablesContext,
    static_bundle: StaticDeliverablesBundle,
    dynamic_bundle: Optional[DynamicDeliverablesBundle],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Enrich Well × Zone summary with observed LKH/HKW TVDSS and build Compartment Contact/LKH basis."""
    sign = -1.0 if ctx.units.tvdss_sign == "negative_down" else 1.0
    wz_df = (
        static_bundle.ressum_well_zone_df.copy()
        if static_bundle is not None and not static_bundle.ressum_well_zone_df.empty
        else pd.DataFrame()
    )

    lkh_by_wz: Dict[Tuple[str, str], Optional[float]] = {}
    hkw_by_wz: Dict[Tuple[str, str], Optional[float]] = {}
    zone_lkh_pos: Dict[str, List[float]] = {}
    zone_hkw_pos: Dict[str, List[float]] = {}

    for w in ctx.wells:
        if w.df.empty or not w.poro_col or not w.sw_col:
            continue
        df = w.df.sort_values("DEPTH").reset_index(drop=True)
        scale = ctx.units.depth_scale_from(w.depth_uom)
        tvd = (
            pd.to_numeric(df["TVD"], errors="coerce").to_numpy(dtype=float)
            if "TVD" in df.columns and df["TVD"].notna().sum() >= 2
            else pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
        )
        tvdss_raw = (
            pd.to_numeric(df["TVDSS"], errors="coerce").to_numpy(dtype=float) * scale
            if "TVDSS" in df.columns and df["TVDSS"].notna().any()
            else (tvd - w.datum_elevation) * scale
        )
        tvdss_pos = np.where(np.isfinite(tvdss_raw), np.abs(tvdss_raw), np.nan)

        vsh = (
            pd.to_numeric(df[w.vsh_col], errors="coerce").to_numpy(dtype=float)
            if w.vsh_col and w.vsh_col in df.columns
            else np.zeros(len(df), dtype=float)
        )
        phi = pd.to_numeric(df[w.poro_col], errors="coerce").to_numpy(dtype=float)
        sw = pd.to_numeric(df[w.sw_col], errors="coerce").to_numpy(dtype=float)
        zones = (
            df["ZONES"].fillna("UNZONED").astype(str).to_numpy()
            if "ZONES" in df.columns and df["ZONES"].notna().any()
            else np.array(["UNZONED"] * len(df))
        )
        vsh_cut, phi_cut, sw_cut, _ = ctx.resolve_well_cutoffs(w)

        res_m = np.isfinite(phi) & np.isfinite(vsh) & (vsh < vsh_cut) & (phi > phi_cut)
        pay_m = res_m & np.isfinite(sw) & (sw < sw_cut)
        wat_m = res_m & np.isfinite(sw) & (sw >= max(sw_cut + 0.15, 0.80))

        for z_name in pd.unique(zones):
            zm = zones == z_name
            pm = zm & pay_m & np.isfinite(tvdss_pos)
            wm = zm & wat_m & np.isfinite(tvdss_pos)
            lkh_v = float(np.nanmax(tvdss_pos[pm])) if np.any(pm) else None
            hkw_v = float(np.nanmin(tvdss_pos[wm])) if np.any(wm) else None
            lkh_by_wz[(w.name, str(z_name))] = (
                round(lkh_v * sign, 2) if lkh_v is not None else None
            )
            hkw_by_wz[(w.name, str(z_name))] = (
                round(hkw_v * sign, 2) if hkw_v is not None else None
            )
            if lkh_v is not None:
                zone_lkh_pos.setdefault(str(z_name).upper(), []).append(lkh_v)
            if hkw_v is not None:
                zone_hkw_pos.setdefault(str(z_name).upper(), []).append(hkw_v)

    if not wz_df.empty:
        wz_df["LKH_TVDSS"] = [
            lkh_by_wz.get((str(r["WELL_NAME"]), str(r["ZONE"])))
            for _, r in wz_df.iterrows()
        ]
        wz_df["HKW_TVDSS"] = [
            hkw_by_wz.get((str(r["WELL_NAME"]), str(r["ZONE"])))
            for _, r in wz_df.iterrows()
        ]

    # Build Compartment / Zone Contact & LKH Basis table
    contact_rows: List[Dict[str, Any]] = []
    seen_zones_upper: set[str] = set()
    if dynamic_bundle is not None and not dynamic_bundle.equil_df.empty:
        for _, er in dynamic_bundle.equil_df.iterrows():
            comp = str(er.get("COMPARTMENT") or "ALL")
            z_tokens = [
                z.strip() for z in str(er.get("ZONES") or comp).split(",") if z.strip()
            ]
            lkh_cands: List[float] = []
            hkw_cands: List[float] = []
            for zt in z_tokens:
                seen_zones_upper.add(zt.upper())
                lkh_cands.extend(zone_lkh_pos.get(zt.upper(), []))
                hkw_cands.extend(zone_hkw_pos.get(zt.upper(), []))
            if not lkh_cands and comp.upper() in ("ALL", "ALL_ZONES"):
                for vals in zone_lkh_pos.values():
                    lkh_cands.extend(vals)
                for vals in zone_hkw_pos.values():
                    hkw_cands.extend(vals)

            lkh_deepest = round(max(lkh_cands) * sign, 2) if lkh_cands else None
            hkw_shallowest = round(min(hkw_cands) * sign, 2) if hkw_cands else None
            fwl_v = _safe_float(er.get("FWL_TVDSS"))
            owc_v = _safe_float(er.get("OWC_TVDSS"))
            src = str(er.get("SOURCE") or "EQUIL")
            if fwl_v is not None and "FPT" in src.upper():
                basis_1p = "FPT Pressure-Supported FWL / OWC (Eligible for 1P/1C below LKH per PRMS 2.2)"
            elif owc_v is not None and lkh_deepest is not None:
                basis_1p = "Log-Observed OWC / LKH (Proved/1P capped at LKH/OWC)"
            elif lkh_deepest is not None:
                basis_1p = (
                    "LKH / ODT Only (No penetrated water contact — cap 1P/1C at LKH)"
                )
            else:
                basis_1p = "Unconstrained (No pay / contact detected)"

            contact_rows.append(
                {
                    "COMPARTMENT": comp,
                    "ZONES": ", ".join(z_tokens) if z_tokens else comp,
                    "FWL_TVDSS": fwl_v,
                    "OWC_TVDSS": owc_v,
                    "GOC_TVDSS": _safe_float(er.get("GOC_TVDSS")),
                    "GWC_TVDSS": _safe_float(er.get("GWC_TVDSS")),
                    "LKH_TVDSS_DEEPEST": lkh_deepest,
                    "HKW_TVDSS_SHALLOWEST": hkw_shallowest,
                    "CONTACT_SOURCE": src,
                    "PRMS_1P_1C_CONTACT_BASIS": basis_1p,
                    "DEPTH_UOM": ctx.units.depth_unit,
                    "TVDSS_SIGN": ctx.units.tvdss_sign,
                }
            )

    # Add any remaining evaluated zones with observed LKH/HKW not covered above
    for zk_up, lkh_vals in sorted(zone_lkh_pos.items()):
        if zk_up in seen_zones_upper:
            continue
        hkw_vals = zone_hkw_pos.get(zk_up, [])
        contact_rows.append(
            {
                "COMPARTMENT": zk_up,
                "ZONES": zk_up,
                "FWL_TVDSS": None,
                "OWC_TVDSS": None,
                "GOC_TVDSS": None,
                "GWC_TVDSS": None,
                "LKH_TVDSS_DEEPEST": round(max(lkh_vals) * sign, 2)
                if lkh_vals
                else None,
                "HKW_TVDSS_SHALLOWEST": round(min(hkw_vals) * sign, 2)
                if hkw_vals
                else None,
                "CONTACT_SOURCE": "WELL_LOG_LKH_HKW",
                "PRMS_1P_1C_CONTACT_BASIS": "LKH / ODT Only (Verify contact before booking below LKH)",
                "DEPTH_UOM": ctx.units.depth_unit,
                "TVDSS_SIGN": ctx.units.tvdss_sign,
            }
        )

    contacts_lkh_df = pd.DataFrame(contact_rows)
    return wz_df, contacts_lkh_df


def _build_cutoff_justification(
    ctx: DeliverablesContext,
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """Run empirical 95% HCPV cutoff retention audit across project wells."""
    frames: List[pd.DataFrame] = []
    for w in ctx.wells:
        if w.df.empty or not w.poro_col or not w.sw_col:
            continue
        sub = pd.DataFrame(
            {
                "VSHALE": pd.to_numeric(df_col, errors="coerce")
                if (df_col := w.df.get(w.vsh_col)) is not None
                else np.zeros(len(w.df)),
                ctx.primary_poro_name: pd.to_numeric(w.df[w.poro_col], errors="coerce"),
                ctx.primary_sw_name: pd.to_numeric(w.df[w.sw_col], errors="coerce"),
            }
        )
        frames.append(sub)

    if not frames:
        return pd.DataFrame(), None

    merged = pd.concat(frames, ignore_index=True).dropna()
    if len(merged) < 5:
        return pd.DataFrame(), None

    try:
        res = cutoffs_analysis(
            merged,
            percentile=95.0,
            plot=False,
            return_dict=True,
            porosity_col=ctx.primary_poro_name,
            saturation_col=ctx.primary_sw_name,
        )
    except Exception as exc:
        logger.debug(f"PRMS cutoff justification analysis skipped: {exc}")
        return pd.DataFrame(), None

    if not isinstance(res, dict):
        return pd.DataFrame(), None

    vsh_cut, phi_cut, sw_cut, _ = ctx.resolve_well_cutoffs(
        ctx.wells[0] if ctx.wells else None
    )
    opt = res.get("optimal_cutoffs") or {}
    rows: List[Dict[str, Any]] = []
    mapping = [
        (
            "VSHALE",
            "Vshale Cutoff (max)",
            vsh_cut,
            opt.get("vshale"),
            res.get("vsh_sensitivity") or res.get("vshale") or [],
        ),
        (
            ctx.primary_poro_name,
            f"{ctx.primary_poro_name} Cutoff (min)",
            phi_cut,
            opt.get("phit"),
            res.get("phi_sensitivity") or res.get("phit") or [],
        ),
        (
            ctx.primary_sw_name,
            f"{ctx.primary_sw_name} Cutoff (max)",
            sw_cut,
            opt.get("swt"),
            res.get("sw_sensitivity") or res.get("swt") or [],
        ),
    ]
    for param_key, label, applied, rec_95, curve in mapping:
        # Interpolate % HCPV retained at applied cutoff
        retained_at_applied: Optional[float] = None
        if curve:
            xs = np.array([float(pt["cutoff"]) for pt in curve], dtype=float)
            ys = np.array([float(pt["hcpv_pct"]) for pt in curve], dtype=float)
            order = np.argsort(xs)
            retained_at_applied = round(
                float(np.interp(applied, xs[order], ys[order])), 2
            )
        rows.append(
            {
                "PARAMETER": param_key,
                "CUTOFF_RULE": label,
                "APPLIED_CUTOFF": round(float(applied), 4),
                "RECOMMENDED_95PCT_HCPV_CUTOFF": round(float(rec_95), 4)
                if rec_95 is not None
                else None,
                "HCPV_RETAINED_AT_APPLIED_PCT": retained_at_applied,
                "PORO_SAT_BASIS": ctx.poro_sat_basis,
                "PRMS_AUDIT_NOTE": (
                    "Retains >= 95% HCPV (screening heuristic; confirm with core/flow/test data)"
                    if (retained_at_applied is not None and retained_at_applied >= 94.5)
                    else "Retains < 95% HCPV — document economic/flow-capacity justification"
                    if retained_at_applied is not None
                    else "Insufficient pay samples"
                ),
            }
        )
    return pd.DataFrame(rows), res


def _build_prms_volumetric_tables(
    ctx: DeliverablesContext,
    rec_labels: Tuple[str, str, str],
    prms_title: str,
    prms_subclass: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Convert committed Multi-Well Volumetrics results into strict SPE-PRMS audit tables."""
    vol_sum = ctx.volumetric_summary or {}
    vol_params = ctx.volumetric_params or {}
    ft = (
        vol_sum.get("field_totals")
        if isinstance(vol_sum.get("field_totals"), dict)
        else {}
    )
    zs_list = (
        vol_sum.get("zonal_summaries")
        if isinstance(vol_sum.get("zonal_summaries"), list)
        else []
    )

    lbl_low, lbl_best, lbl_high = rec_labels
    summary_rows: List[Dict[str, Any]] = []
    dist_rows: List[Dict[str, Any]] = []

    if not ft and not zs_list:
        return pd.DataFrame(), pd.DataFrame(), False

    def _get_stat(blob: Any, k: str) -> float:
        if isinstance(blob, dict):
            v = _safe_float(blob.get(k), 0.0)
            return round(float(v or 0.0), 3)
        return 0.0

    n_mc = int(vol_params.get("n_samples") or 5000)
    mode_lbl = str(vol_params.get("mode") or "area").upper()

    if ft:
        summary_rows.append(
            {
                "LEVEL": "FIELD_ROLLUP",
                "ZONE_RESERVOIR": "FIELD TOTAL (Probabilistic Aggregation)",
                "PRMS_CLASS": prms_title,
                "PRMS_SUBCLASS": prms_subclass,
                "GEOMETRY_MODE": mode_lbl,
                "STOIIP_LOW_P90_MMBBL": _get_stat(ft.get("stoiip"), "p90"),
                "STOIIP_BEST_P50_MMBBL": _get_stat(ft.get("stoiip"), "p50"),
                "STOIIP_HIGH_P10_MMBBL": _get_stat(ft.get("stoiip"), "p10"),
                "STOIIP_MEAN_MMBBL": _get_stat(ft.get("stoiip"), "mean"),
                f"REC_OIL_{lbl_low}_P90_MMBBL": _get_stat(ft.get("rec_oil"), "p90"),
                f"REC_OIL_{lbl_best}_P50_MMBBL": _get_stat(ft.get("rec_oil"), "p50"),
                f"REC_OIL_{lbl_high}_P10_MMBBL": _get_stat(ft.get("rec_oil"), "p10"),
                "REC_OIL_MEAN_MMBBL": _get_stat(ft.get("rec_oil"), "mean"),
                "GIIP_LOW_P90_BCF": _get_stat(ft.get("giip"), "p90"),
                "GIIP_BEST_P50_BCF": _get_stat(ft.get("giip"), "p50"),
                "GIIP_HIGH_P10_BCF": _get_stat(ft.get("giip"), "p10"),
                "GIIP_MEAN_BCF": _get_stat(ft.get("giip"), "mean"),
                f"REC_GAS_{lbl_low}_P90_BCF": _get_stat(ft.get("rec_gas"), "p90"),
                f"REC_GAS_{lbl_best}_P50_BCF": _get_stat(ft.get("rec_gas"), "p50"),
                f"REC_GAS_{lbl_high}_P10_BCF": _get_stat(ft.get("rec_gas"), "p10"),
                "REC_GAS_MEAN_BCF": _get_stat(ft.get("rec_gas"), "mean"),
                "ASSOC_GAS_BEST_P50_BCF": _get_stat(ft.get("assoc_gas"), "p50"),
                "PORO_SAT_BASIS": ctx.poro_sat_basis,
                "AGGREGATION_METHOD": f"LHS MC Realization Summation (N={n_mc}; P90/P10 non-additive, Means additive)",
            }
        )

    for z in zs_list:
        if not isinstance(z, dict):
            continue
        summary_rows.append(
            {
                "LEVEL": "ZONE",
                "ZONE_RESERVOIR": str(z.get("zone") or "UNKNOWN"),
                "PRMS_CLASS": prms_title,
                "PRMS_SUBCLASS": prms_subclass,
                "GEOMETRY_MODE": str(z.get("mode") or mode_lbl).upper(),
                "STOIIP_LOW_P90_MMBBL": _get_stat(z.get("stoiip"), "p90"),
                "STOIIP_BEST_P50_MMBBL": _get_stat(z.get("stoiip"), "p50"),
                "STOIIP_HIGH_P10_MMBBL": _get_stat(z.get("stoiip"), "p10"),
                "STOIIP_MEAN_MMBBL": _get_stat(z.get("stoiip"), "mean"),
                f"REC_OIL_{lbl_low}_P90_MMBBL": _get_stat(z.get("rec_oil"), "p90"),
                f"REC_OIL_{lbl_best}_P50_MMBBL": _get_stat(z.get("rec_oil"), "p50"),
                f"REC_OIL_{lbl_high}_P10_MMBBL": _get_stat(z.get("rec_oil"), "p10"),
                "REC_OIL_MEAN_MMBBL": _get_stat(z.get("rec_oil"), "mean"),
                "GIIP_LOW_P90_BCF": _get_stat(z.get("giip"), "p90"),
                "GIIP_BEST_P50_BCF": _get_stat(z.get("giip"), "p50"),
                "GIIP_HIGH_P10_BCF": _get_stat(z.get("giip"), "p10"),
                "GIIP_MEAN_BCF": _get_stat(z.get("giip"), "mean"),
                f"REC_GAS_{lbl_low}_P90_BCF": _get_stat(z.get("rec_gas"), "p90"),
                f"REC_GAS_{lbl_best}_P50_BCF": _get_stat(z.get("rec_gas"), "p50"),
                f"REC_GAS_{lbl_high}_P10_BCF": _get_stat(z.get("rec_gas"), "p10"),
                "REC_GAS_MEAN_BCF": _get_stat(z.get("rec_gas"), "mean"),
                "ASSOC_GAS_BEST_P50_BCF": _get_stat(z.get("assoc_gas"), "p50"),
                "PORO_SAT_BASIS": ctx.poro_sat_basis,
                "AGGREGATION_METHOD": f"Zone LHS MC (N={n_mc})",
            }
        )

    # Extract input distribution register from field_totals.input_distributions or zone_params
    in_dists = (
        ft.get("input_distributions")
        if isinstance(ft.get("input_distributions"), dict)
        else {}
    )
    if in_dists:
        for p_key, d_obj in in_dists.items():
            if not isinstance(d_obj, dict):
                continue
            dist_rows.append(
                {
                    "SCOPE": "FIELD",
                    "PARAMETER": str(d_obj.get("label") or p_key),
                    "SYMBOL": str(p_key),
                    "UNIT": str(d_obj.get("unit") or ""),
                    "DISTRIBUTION": "Truncated Normal (LHS)",
                    "LOW_P90": _safe_float(d_obj.get("p90")),
                    "BEST_P50": _safe_float(d_obj.get("p50")),
                    "HIGH_P10": _safe_float(d_obj.get("p10")),
                    "MEAN": _safe_float(d_obj.get("mean")),
                    "STD": _safe_float(d_obj.get("std")),
                }
            )
    else:
        z_params = (
            vol_params.get("zone_params")
            if isinstance(vol_params.get("zone_params"), dict)
            else {}
        )
        for z_k, zp in z_params.items():
            if not isinstance(zp, dict):
                continue
            for p_k, bnd in zp.items():
                if isinstance(bnd, (list, tuple)) and len(bnd) >= 4:
                    dist_rows.append(
                        {
                            "SCOPE": str(z_k),
                            "PARAMETER": str(p_k).upper(),
                            "SYMBOL": str(p_k),
                            "UNIT": "",
                            "DISTRIBUTION": "Truncated Normal (LHS)",
                            "LOW_P90": _safe_float(bnd[0]),
                            "BEST_P50": _safe_float(bnd[2]),
                            "HIGH_P10": _safe_float(bnd[1]),
                            "MEAN": _safe_float(bnd[2]),
                            "STD": _safe_float(bnd[3]),
                        }
                    )
                elif isinstance(bnd, (int, float)):
                    dist_rows.append(
                        {
                            "SCOPE": str(z_k),
                            "PARAMETER": str(p_k).upper(),
                            "SYMBOL": str(p_k),
                            "UNIT": "",
                            "DISTRIBUTION": "Deterministic",
                            "LOW_P90": float(bnd),
                            "BEST_P50": float(bnd),
                            "HIGH_P10": float(bnd),
                            "MEAN": float(bnd),
                            "STD": 0.0,
                        }
                    )

    return pd.DataFrame(summary_rows), pd.DataFrame(dist_rows), bool(summary_rows)


def _render_prms_exceedance_png(
    vol_sum: Dict[str, Any], project_name: str
) -> Optional[bytes]:
    """Render SPE-PRMS Exceedance (1 - CDF) S-curve PNG for Field PIIP."""
    ft = (
        vol_sum.get("field_totals")
        if isinstance(vol_sum.get("field_totals"), dict)
        else {}
    )
    exc = ft.get("exceedance_curve")
    if not isinstance(exc, list) or len(exc) < 3:
        return None
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except Exception:
        return None

    try:
        vols = np.array([float(pt["volume"]) for pt in exc], dtype=float)
        probs = np.array([float(pt["prob"]) * 100.0 for pt in exc], dtype=float)
        st = ft.get("stoiip") or {}
        gi = ft.get("giip") or {}
        is_oil = float(st.get("p50") or 0.0) > 0.0
        stats = st if is_oil else gi
        metric_lbl = "STOIIP (MMbbl)" if is_oil else "GIIP (Bcf)"

        fig = Figure(figsize=(9.0, 5.2), dpi=140)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(1, 1, 1)
        fig.patch.set_facecolor("white")
        ax.plot(
            vols,
            probs,
            color="#1d4ed8",
            lw=2.3,
            label=f"Exceedance Curve ({metric_lbl})",
        )
        ax.fill_between(vols, probs, 0, color="#dbeafe", alpha=0.35)

        for lbl, key, pct_y, col in (
            ("Low (P90)", "p90", 90.0, "#dc2626"),
            ("Best (P50)", "p50", 50.0, "#0f172a"),
            ("High (P10)", "p10", 10.0, "#15803d"),
        ):
            val = _safe_float(stats.get(key))
            if val is not None and val > 0:
                ax.axvline(val, color=col, ls="--", lw=1.1, alpha=0.8)
                ax.axhline(pct_y, color=col, ls=":", lw=0.9, alpha=0.6)
                ax.scatter([val], [pct_y], color=col, s=36, zorder=5)
                ax.annotate(
                    f"{lbl}: {val:,.2f}",
                    xy=(val, pct_y),
                    xytext=(8, 6),
                    textcoords="offset points",
                    fontsize=8.2,
                    fontweight="bold",
                    color=col,
                )

        mean_v = _safe_float(stats.get("mean"))
        if mean_v is not None and mean_v > 0:
            ax.axvline(
                mean_v, color="#7c3aed", ls="-.", lw=1.2, label=f"Mean: {mean_v:,.2f}"
            )

        ax.set_ylim(0, 102)
        ax.set_xlabel(metric_lbl, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Probability of Exceedance (%)", fontsize=9.5, fontweight="bold")
        ax.set_title(
            f"{project_name} — SPE-PRMS Probabilistic PIIP Exceedance Curve",
            fontsize=11,
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.legend(loc="upper right", fontsize=8.5)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=140)
        return buf.getvalue()
    except Exception as exc_err:
        logger.debug(f"Could not render PRMS exceedance PNG: {exc_err}")
        return None


def _render_prms_tornado_png(
    vol_sum: Dict[str, Any], project_name: str
) -> Optional[bytes]:
    """Render Volumetric Sensitivity Tornado PNG from committed Field Tornado items."""
    ft = (
        vol_sum.get("field_totals")
        if isinstance(vol_sum.get("field_totals"), dict)
        else {}
    )
    items = ft.get("tornado")
    if not isinstance(items, list) or not items:
        return None
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except Exception:
        return None

    try:
        sorted_items = sorted(items, key=lambda x: float(x.get("swing") or 0.0))
        base_v = float(sorted_items[-1].get("base_vol") or 0.0)
        if base_v <= 1e-9:
            return None
        labels = [str(it.get("label") or it.get("param") or "") for it in sorted_items]
        lo_d = [float(it.get("vol_at_low") or base_v) - base_v for it in sorted_items]
        hi_d = [float(it.get("vol_at_high") or base_v) - base_v for it in sorted_items]
        y_pos = np.arange(len(sorted_items))

        st = ft.get("stoiip") or {}
        vol_unit = "MMbbl" if float(st.get("p50") or 0.0) > 0.0 else "Bcf"

        fig = Figure(figsize=(9.5, max(4.0, 0.55 * len(sorted_items) + 1.8)), dpi=140)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(1, 1, 1)
        fig.patch.set_facecolor("white")
        ax.barh(
            y_pos,
            lo_d,
            height=0.58,
            color="#dc2626",
            alpha=0.82,
            label="Low Input (P90)",
        )
        ax.barh(
            y_pos,
            hi_d,
            height=0.58,
            color="#2563eb",
            alpha=0.82,
            label="High Input (P10)",
        )
        ax.axvline(0.0, color="#0f172a", lw=1.1)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.set_xlabel(
            f"Volume Delta vs. Base ({base_v:,.2f} {vol_unit})",
            fontsize=9.2,
            fontweight="bold",
        )
        ax.set_title(
            f"{project_name} — SPE-PRMS Volumetric Sensitivity Tornado",
            fontsize=11,
            fontweight="bold",
        )
        ax.grid(True, axis="x", alpha=0.3, linestyle="--")
        ax.legend(loc="lower right", fontsize=8.5)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=140)
        return buf.getvalue()
    except Exception as exc_err:
        logger.debug(f"Could not render PRMS volumetric tornado PNG: {exc_err}")
        return None


def _render_cutoff_sensitivity_png(
    cutoffs_res: Optional[Dict[str, Any]],
    ctx: DeliverablesContext,
) -> Optional[bytes]:
    """Render 3-panel SPE-PRMS Cutoff Sensitivity PNG (% HCPV retained vs Vsh, Phi, Sw)."""
    if not isinstance(cutoffs_res, dict):
        return None
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except Exception:
        return None

    try:
        vsh_cut, phi_cut, sw_cut, _ = ctx.resolve_well_cutoffs(
            ctx.wells[0] if ctx.wells else None
        )
        opt = cutoffs_res.get("optimal_cutoffs") or {}
        panels = [
            (
                "VSHALE Cutoff (v/v)",
                cutoffs_res.get("vsh_sensitivity") or cutoffs_res.get("vshale") or [],
                vsh_cut,
                opt.get("vshale"),
            ),
            (
                f"{ctx.primary_poro_name} Cutoff (v/v)",
                cutoffs_res.get("phi_sensitivity") or cutoffs_res.get("phit") or [],
                phi_cut,
                opt.get("phit"),
            ),
            (
                f"{ctx.primary_sw_name} Cutoff (v/v)",
                cutoffs_res.get("sw_sensitivity") or cutoffs_res.get("swt") or [],
                sw_cut,
                opt.get("swt"),
            ),
        ]
        if not any(p[1] for p in panels):
            return None

        fig = Figure(figsize=(13.2, 4.2), dpi=140)
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 3)
        fig.patch.set_facecolor("white")
        for ax, (xlabel, pts, app_v, rec_v) in zip(axes, panels, strict=True):
            if not pts:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", color="#64748b")
                ax.set_xlabel(xlabel)
                continue
            xs = [float(p["cutoff"]) for p in pts]
            ys = [float(p["hcpv_pct"]) for p in pts]
            ax.plot(xs, ys, color="#1d4ed8", lw=2.0)
            ax.fill_between(xs, ys, 0, color="#dbeafe", alpha=0.35)
            ax.axhline(95.0, color="#64748b", ls=":", lw=1.0, label="95% HCPV")
            ax.axvline(
                app_v, color="#dc2626", ls="--", lw=1.3, label=f"Applied ({app_v:.3g})"
            )
            if rec_v is not None:
                ax.axvline(
                    float(rec_v),
                    color="#15803d",
                    ls="-.",
                    lw=1.2,
                    label=f"95% Opt ({float(rec_v):.3g})",
                )
            ax.set_ylim(0, 105)
            ax.set_xlabel(xlabel, fontsize=8.8, fontweight="bold")
            ax.set_ylabel("HCPV Retained (%)", fontsize=8.5)
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=7.4, loc="lower left")

        fig.suptitle(
            f"{ctx.project_name} — SPE-PRMS Petrophysical Cutoff Justification (Basis: {ctx.poro_sat_basis})",
            fontsize=10.8,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=140)
        return buf.getvalue()
    except Exception as exc_err:
        logger.debug(f"Could not render cutoff sensitivity PNG: {exc_err}")
        return None


def _generate_prms_executive_brief_md(
    ctx: DeliverablesContext,
    classification: str,
    prms_title: str,
    subclass: str,
    rec_labels: Tuple[str, str, str],
    has_volumetrics: bool,
    prms_summary_df: pd.DataFrame,
    well_hcpt_df: pd.DataFrame,
    contacts_lkh_df: pd.DataFrame,
    cutoff_df: pd.DataFrame,
) -> str:
    """Generate concise, audit-ready SPE-PRMS (2018) Resource Assessment Executive Summary (Markdown)."""
    eval_date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    lbl_low, lbl_best, lbl_high = rec_labels

    lines = [
        f"# SPE-PRMS Hydrocarbon Resource Assessment — `{ctx.project_name}`",
        "",
        "> **Standard:** SPE-PRMS (2018) Petroleum Resources Management System  ",
        f"> **Resource Classification:** **{prms_title}** (`{lbl_low} / {lbl_best} / {lbl_high}`) — Sub-class: *{subclass}*  ",
        f"> **Basis Contract:** {ctx.basis_contract_banner}  ",
        f"> **Evaluation Date:** `{eval_date}` | **Unit System:** `{ctx.units.unit_system}` | **TVDSS Sign:** `{ctx.units.tvdss_sign}`  ",
        f"> **Generated by:** `quick_pp v{quick_pp_version}`",
        "",
        "---",
        "",
        "## 1. Resource Nomenclature & Probabilistic Aggregation Governance",
        "",
        "- **Petroleum Initially-in-Place (PIIP — STOIIP / GIIP)** is reported strictly as **Low (P90) / Best (P50) / High (P10) / Mean** (never `1P/2P/3P`).",
        f"- **Recoverable Resources** are classified as **{prms_title}** (`{lbl_low}` = P90 Low, `{lbl_best}` = P50 Best, `{lbl_high}` = P10 High).",
        "- **Aggregation Rule (SPE-PRMS §4.2.5):** Probabilistic P90 and P10 percentiles are **non-additive** across reservoirs; field totals are aggregated from Monte Carlo realization vectors. Only **Mean (Expected)** values are arithmetically additive.",
        "",
    ]

    if has_volumetrics and not prms_summary_df.empty:
        lines.extend(
            [
                "## 2. Probabilistic PIIP & Recoverable Volumes Summary",
                "",
                f"| Level | Reservoir / Zone | Low (P90) STOIIP (MMbbl) | Best (P50) STOIIP (MMbbl) | High (P10) STOIIP (MMbbl) | Mean STOIIP (MMbbl) | {lbl_best} Rec Oil (MMbbl) | Low (P90) GIIP (Bcf) | Best (P50) GIIP (Bcf) | High (P10) GIIP (Bcf) | {lbl_best} Rec Gas (Bcf) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, r in prms_summary_df.iterrows():
            lines.append(
                f"| {r['LEVEL']} | **{r['ZONE_RESERVOIR']}** | {r['STOIIP_LOW_P90_MMBBL']:,.2f} | **{r['STOIIP_BEST_P50_MMBBL']:,.2f}** | {r['STOIIP_HIGH_P10_MMBBL']:,.2f} | {r['STOIIP_MEAN_MMBBL']:,.2f} | **{r[f'REC_OIL_{lbl_best}_P50_MMBBL']:,.2f}** | {r['GIIP_LOW_P90_BCF']:,.2f} | **{r['GIIP_BEST_P50_BCF']:,.2f}** | {r['GIIP_HIGH_P10_BCF']:,.2f} | **{r[f'REC_GAS_{lbl_best}_P50_BCF']:,.2f}** |"
            )
        lines.append("")
    else:
        tot_hcpt = (
            float(well_hcpt_df["HCPV_THICKNESS"].sum())
            if not well_hcpt_df.empty and "HCPV_THICKNESS" in well_hcpt_df.columns
            else 0.0
        )
        lines.extend(
            [
                "## 2. Volumetric Readiness Notice (Well-Level HCPT Audit Mode)",
                "",
                "> **Action Required for Full STOIIP/GIIP Booking:** 3D Gross Rock Volume (GRV) or Drainage Area and PVT/RF distributions have not been saved from the *Multi-Well Volumetrics* module yet. This package exports the audited well-level TVT petrophysical inputs, LKH/HKW contact basis, and 95% HCPV cutoff justification ready for volumetric booking.",
                f"- **Evaluated Wells:** {len(ctx.wells)} | **Cumulative Well-Track HCPT:** `{tot_hcpt:.3f} {ctx.units.depth_unit}`",
                "",
            ]
        )

    if not contacts_lkh_df.empty:
        lines.extend(
            [
                f"## 3. Fluid Contacts & Lowest Known Hydrocarbons (LKH) Audit ({ctx.units.depth_unit} TVDSS, `{ctx.units.tvdss_sign}`)",
                "",
                "| Compartment | Zones | FWL | OWC | GOC | Deepest LKH | Shallowest HKW | PRMS 1P/1C Contact Basis |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for _, cr in contacts_lkh_df.iterrows():

            def _f(v: Any) -> str:
                return f"{float(v):.2f}" if pd.notna(v) else "—"

            lines.append(
                f"| `{cr['COMPARTMENT']}` | {cr['ZONES']} | {_f(cr.get('FWL_TVDSS'))} | {_f(cr.get('OWC_TVDSS'))} | {_f(cr.get('GOC_TVDSS'))} | {_f(cr.get('LKH_TVDSS_DEEPEST'))} | {_f(cr.get('HKW_TVDSS_SHALLOWEST'))} | {cr['PRMS_1P_1C_CONTACT_BASIS']} |"
            )
        lines.append("")

    if not cutoff_df.empty:
        lines.extend(
            [
                "## 4. Petrophysical Cutoff Justification (95% HCPV Retention Check)",
                "",
                "| Parameter | Applied Cutoff | 95% HCPV Recommended | HCPV Retained (%) | Audit Note |",
                "| :--- | ---: | ---: | ---: | :--- |",
            ]
        )
        for _, cf in cutoff_df.iterrows():
            rec_s = (
                f"{float(cf['RECOMMENDED_95PCT_HCPV_CUTOFF']):.4g}"
                if pd.notna(cf.get("RECOMMENDED_95PCT_HCPV_CUTOFF"))
                else "—"
            )
            ret_s = (
                f"{float(cf['HCPV_RETAINED_AT_APPLIED_PCT']):.1f}%"
                if pd.notna(cf.get("HCPV_RETAINED_AT_APPLIED_PCT"))
                else "—"
            )
            lines.append(
                f"| `{cf['PARAMETER']}` | {float(cf['APPLIED_CUTOFF']):.4g} | {rec_s} | {ret_s} | {cf['PRMS_AUDIT_NOTE']} |"
            )
        lines.append("")

    return "\n".join(lines)


def build_resource_assessment_deliverables(
    ctx: DeliverablesContext,
    static_bundle: StaticDeliverablesBundle,
    dynamic_bundle: Optional[DynamicDeliverablesBundle] = None,
) -> ResourceAssessmentBundle:
    """Orchestrate the SPE-PRMS Hydrocarbon Resource Assessment deliverables bundle."""
    prms_cls, prms_sub, rec_labels, prms_title = _normalize_prms_class(
        ctx.options.prms_classification,
        ctx.options.prms_subclass,
    )

    well_hcpt_df, contacts_lkh_df = _compute_well_lkh_hkw_table(
        ctx, static_bundle, dynamic_bundle
    )
    cutoff_df, cutoffs_res = _build_cutoff_justification(ctx)
    prms_summary_df, input_dist_df, has_vol = _build_prms_volumetric_tables(
        ctx, rec_labels, prms_title, prms_sub
    )

    if has_vol:
        readiness_status = "READY"
        readiness_msg = (
            f"Committed SPE-PRMS {prms_title} ({'/'.join(rec_labels)}) volumetrics loaded "
            f"across {int((prms_summary_df['LEVEL'] == 'ZONE').sum())} zone(s)."
        )
    else:
        readiness_status = "HCPT_ONLY"
        readiness_msg = (
            "No saved Multi-Well Volumetrics (GRV/Area, PVT, RF) found — exporting audited "
            "well-level TVT HCPT, LKH/HKW contacts, and 95% HCPV cutoff justification."
        )

    brief_md = _generate_prms_executive_brief_md(
        ctx=ctx,
        classification=prms_cls,
        prms_title=prms_title,
        subclass=prms_sub,
        rec_labels=rec_labels,
        has_volumetrics=has_vol,
        prms_summary_df=prms_summary_df,
        well_hcpt_df=well_hcpt_df,
        contacts_lkh_df=contacts_lkh_df,
        cutoff_df=cutoff_df,
    )

    exceedance_png = None
    vol_tornado_png = None
    cutoff_png = None
    if ctx.options.include_qc_plots:
        if has_vol:
            exceedance_png = _render_prms_exceedance_png(
                ctx.volumetric_summary, ctx.project_name
            )
            vol_tornado_png = _render_prms_tornado_png(
                ctx.volumetric_summary, ctx.project_name
            )
        cutoff_png = _render_cutoff_sensitivity_png(cutoffs_res, ctx)

    return ResourceAssessmentBundle(
        classification=prms_cls,
        subclass=prms_sub,
        recoverable_labels=rec_labels,
        has_volumetrics=has_vol,
        readiness_status=readiness_status,
        readiness_message=readiness_msg,
        prms_summary_df=prms_summary_df,
        well_hcpt_audit_df=well_hcpt_df,
        contacts_lkh_df=contacts_lkh_df,
        input_distributions_df=input_dist_df,
        cutoff_justification_df=cutoff_df,
        prms_executive_brief_md=brief_md,
        exceedance_png=exceedance_png,
        volumetric_tornado_png=vol_tornado_png,
        cutoff_sensitivity_png=cutoff_png,
        notes=[
            "PIIP (STOIIP/GIIP) uses SPE-PRMS Low (P90) / Best (P50) / High (P10) / Mean.",
            f"Recoverable volumes use {prms_title} ({'/'.join(rec_labels)}) classification.",
            "Only Mean volumes are additive across reservoirs; field P90/P50/P10 use realization summation.",
        ],
    )
