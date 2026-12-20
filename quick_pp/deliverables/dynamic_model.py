"""Dynamic Model (Reservoir Engineer) Deliverables Builder.

Produces Eclipse / Intersect / tNavigator and CMG-ready dynamic simulation deliverables:
1. Rock Type to `SATNUM` Mapping & Lumping Table (writing `SATNUM` curve onto well DataFrames)
2. Multi-`SATNUM` Capillary Pressure & Relative Permeability Tables (`SWOF`, `SGOF`, `SWFN`/`SGFN`/`SOF3`,
   `JFUNC`, `ENDSCALE`, optional `EHYSTR`, and CMG `*SWT`/`*SLT`) coupled directly to SHF / SCAL
3. Compartmentalized Fluid Contacts & Pressure Gradient Table (`EQUIL` keyword) explicitly separating
   `FWL` ($P_c = 0$) from log-observed `OWC` / `GWC`
4. Core-to-Dynamic Permeability (`k-phi` transforms with $R^2$, stress factor, $k_v/k_h$),
   Pore Volume Compressibility (`ROCK` / `*CPOR`), and `kh` Reconciliation (`kh_Log` / `kh_Core` /
   `kh_MDT` / `kh_DST`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from quick_pp import logger
from quick_pp.core_analysis import fit_poroperm_curve
from quick_pp.deliverables.context import DeliverablesContext
from quick_pp.deliverables.formats.cmg import format_cmg_rock, format_cmg_swt_slt
from quick_pp.deliverables.formats.eclipse import (
    format_ehystr_inc,
    format_endscale_inc,
    format_equil_inc,
    format_jfunc_inc,
    format_rock_inc,
    format_sgof_inc,
    format_swfn_sgfn_sof3_inc,
    format_swof_inc,
)
from quick_pp.deliverables.units import PSI_TO_BAR
from quick_pp.fluid_type import FormationPressureAnalyzer
from quick_pp.ressum import arith_upscale, cardwell_parsons_bounds, geom_upscale
from quick_pp.scal import (
    estimate_rock_compressibility,
    extract_endscale_endpoints,
    fit_relperm_by_rock_type,
    generate_jfunc_table,
    generate_scal_uncertainty_cases,
    generate_sgof_table,
    generate_swfn_sgfn_tables,
    generate_swof_table,
    pc_lab_to_reservoir,
)


@dataclass
class DynamicDeliverablesBundle:
    """Aggregated Dynamic Model (Reservoir Engineer) handover artifacts."""

    satnum_map: Dict[int, int]
    rt_satnum_df: pd.DataFrame
    swof_by_satnum: Dict[int, pd.DataFrame]
    sgof_by_satnum: Dict[int, pd.DataFrame]
    three_phase_by_satnum: Dict[int, Dict[str, pd.DataFrame]]
    jfunc_by_satnum: Dict[int, pd.DataFrame]
    satnum_metadata: Dict[int, Dict[str, Any]]
    endpoints_df: pd.DataFrame
    equil_df: pd.DataFrame
    k_phi_df: pd.DataFrame
    rock_comp_df: pd.DataFrame
    kh_reconciliation_df: pd.DataFrame
    scal_basis_status: str = "NO_LAB_SCAL"
    scal_basis_notes: str = ""
    has_imbibition: bool = False
    # Formatted simulator decks
    eclipse_swof_inc: str = ""
    eclipse_sgof_inc: str = ""
    eclipse_swof_low_inc: str = ""
    eclipse_swof_high_inc: str = ""
    eclipse_sgof_low_inc: str = ""
    eclipse_sgof_high_inc: str = ""
    eclipse_three_phase_inc: str = ""
    eclipse_jfunc_inc: str = ""
    eclipse_endscale_inc: str = ""
    eclipse_equil_inc: str = ""
    eclipse_rock_inc: str = ""
    eclipse_ehystr_inc: str = ""
    cmg_rockfluid_inc: str = ""
    cmg_rock_inc: str = ""
    notes: List[str] = field(default_factory=list)


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def build_rt_to_satnum_mapping(
    ctx: DeliverablesContext,
) -> Tuple[Dict[int, int], pd.DataFrame]:
    """Build Static RT -> Dynamic `SATNUM` mapping, write `SATNUM` curve onto wells, and summarize per region."""
    raw_override = ctx.deliverables_config.get("satnum_mapping") or {}
    override_map: Dict[int, int] = {}
    if isinstance(raw_override, dict):
        for k, v in raw_override.items():
            try:
                override_map[int(float(k))] = int(float(v))
            except (TypeError, ValueError):
                continue

    # Discover all active positive ROCK_FLAG values across wells
    discovered_rts: set[int] = set()
    for w in ctx.wells:
        if w.rock_flag_col and w.rock_flag_col in w.df.columns:
            vals = (
                pd.to_numeric(w.df[w.rock_flag_col], errors="coerce")
                .dropna()
                .round()
                .astype(int)
            )
            for v in vals.unique().tolist():
                if v > 0:
                    discovered_rts.add(int(v))

    for k in override_map:
        if k > 0:
            discovered_rts.add(k)

    sorted_rts = sorted(discovered_rts)
    if not sorted_rts:
        # Single default rock-fluid region when no ROCK_FLAG curve exists yet
        sorted_rts = [1]

    satnum_map: Dict[int, int] = {}
    if override_map:
        # Respect user lumping; map any unmentioned RT sequentially after max mapped SATNUM
        used_sns = sorted({int(v) for v in override_map.values() if int(v) > 0})
        next_sn = (max(used_sns) + 1) if used_sns else 1
        for rt in sorted_rts:
            if rt in override_map and override_map[rt] > 0:
                satnum_map[rt] = int(override_map[rt])
            else:
                satnum_map[rt] = next_sn
                next_sn += 1
        # Re-index SATNUMs to contiguous 1..K if gaps exist
        unique_sns = sorted(set(satnum_map.values()))
        compact = {old: idx + 1 for idx, old in enumerate(unique_sns)}
        satnum_map = {rt: compact[sn] for rt, sn in satnum_map.items()}
    else:
        for idx, rt in enumerate(sorted_rts):
            satnum_map[rt] = idx + 1

    # Write SATNUM curve onto each well's DataFrame copy in ctx
    drt_method = str(
        ctx.rock_typing_params.get("drtMethod")
        or ctx.rock_typing_params.get("method")
        or "fzi"
    ).upper()

    rt_samples: Dict[int, Dict[str, List[float]]] = {
        rt: {"phi": [], "perm": [], "sw": [], "swirr": [], "pay": []}
        for rt in sorted_rts
    }
    total_pay_samples = 0

    for w in ctx.wells:
        if w.df.empty:
            continue
        if w.rock_flag_col and w.rock_flag_col in w.df.columns:
            rt_s = pd.to_numeric(w.df[w.rock_flag_col], errors="coerce").round()
            sn_s = rt_s.map(
                lambda x: satnum_map.get(int(x), 0) if pd.notna(x) and int(x) > 0 else 0
            )
            w.df["SATNUM"] = sn_s.astype(int)
        else:
            w.df["SATNUM"] = 1

        phi_arr = (
            pd.to_numeric(w.df[w.poro_col], errors="coerce").to_numpy(dtype=float)
            if w.poro_col and w.poro_col in w.df.columns
            else np.full(len(w.df), np.nan)
        )
        perm_arr = (
            pd.to_numeric(w.df[w.perm_col], errors="coerce").to_numpy(dtype=float)
            if w.perm_col and w.perm_col in w.df.columns
            else np.full(len(w.df), np.nan)
        )
        sw_arr = (
            pd.to_numeric(w.df[w.sw_col], errors="coerce").to_numpy(dtype=float)
            if w.sw_col and w.sw_col in w.df.columns
            else np.full(len(w.df), np.nan)
        )
        swirr_arr = (
            pd.to_numeric(w.df["SWIRR"], errors="coerce").to_numpy(dtype=float)
            if "SWIRR" in w.df.columns
            else np.full(len(w.df), np.nan)
        )
        _, pay_cut_phi, pay_cut_sw, _ = ctx.resolve_well_cutoffs(w)
        is_pay = (
            np.isfinite(phi_arr)
            & np.isfinite(sw_arr)
            & (phi_arr > pay_cut_phi)
            & (sw_arr < pay_cut_sw)
        )
        total_pay_samples += int(np.sum(is_pay))

        if w.rock_flag_col and w.rock_flag_col in w.df.columns:
            rt_vals = (
                pd.to_numeric(w.df[w.rock_flag_col], errors="coerce").round().to_numpy()
            )
        else:
            rt_vals = np.ones(len(w.df), dtype=float)

        for rt in sorted_rts:
            m = rt_vals == rt
            if np.any(m):
                rt_samples[rt]["phi"].extend(phi_arr[m & np.isfinite(phi_arr)].tolist())
                rt_samples[rt]["perm"].extend(
                    perm_arr[m & np.isfinite(perm_arr)].tolist()
                )
                rt_samples[rt]["sw"].extend(sw_arr[m & np.isfinite(sw_arr)].tolist())
                rt_samples[rt]["swirr"].extend(
                    swirr_arr[m & np.isfinite(swirr_arr)].tolist()
                )
                rt_samples[rt]["pay"].append(float(np.sum(is_pay[m])))

    rows: List[Dict[str, Any]] = []
    for rt in sorted_rts:
        sn = satnum_map[rt]
        s = rt_samples[rt]
        n_samp = max(len(s["phi"]), len(s["perm"]), len(s["sw"]))
        pay_cnt = sum(s["pay"])
        pay_share = (
            round(100.0 * pay_cnt / total_pay_samples, 2)
            if total_pay_samples > 0
            else 0.0
        )
        mean_phi = arith_upscale(s["phi"]) if s["phi"] else np.nan
        k_bounds = (
            cardwell_parsons_bounds(s["perm"])
            if s["perm"]
            else {
                "k_geom": np.nan,
                "k_arith": np.nan,
                "k_harm": np.nan,
                "kv_kh_ratio": np.nan,
            }
        )
        if s["swirr"]:
            swirr_rep = float(np.nanmedian(s["swirr"]))
        elif s["sw"]:
            swirr_rep = float(np.clip(np.nanpercentile(s["sw"], 10), 0.05, 0.45))
        else:
            # Sensible permeability-tiered fallback
            kg = k_bounds["k_geom"]
            swirr_rep = (
                0.10
                if np.isfinite(kg) and kg >= 100.0
                else 0.18
                if np.isfinite(kg) and kg >= 10.0
                else 0.28
            )

        rows.append(
            {
                "STATIC_RT": int(rt),
                "SATNUM": int(sn),
                "SATNUM_NAME": f"SATNUM_{sn}",
                "DRT_METHOD": drt_method,
                "N_SAMPLES": int(n_samp),
                "NET_PAY_SHARE_PCT": pay_share,
                f"MEAN_{ctx.primary_poro_name}": round(float(mean_phi), 4)
                if np.isfinite(mean_phi)
                else np.nan,
                "GEOM_K_MD": round(float(k_bounds["k_geom"]), 4)
                if np.isfinite(k_bounds["k_geom"])
                else np.nan,
                "ARITH_K_MD": round(float(k_bounds["k_arith"]), 4)
                if np.isfinite(k_bounds["k_arith"])
                else np.nan,
                "HARM_K_MD": round(float(k_bounds["k_harm"]), 4)
                if np.isfinite(k_bounds["k_harm"])
                else np.nan,
                "KV_KH_RATIO": round(float(k_bounds["kv_kh_ratio"]), 4)
                if np.isfinite(k_bounds["kv_kh_ratio"])
                else np.nan,
                "SWIRR_REP": round(swirr_rep, 4),
            }
        )

    return satnum_map, pd.DataFrame(rows)


def _collect_lab_scal_by_satnum(
    ctx: DeliverablesContext,
    satnum_map: Dict[int, int],
) -> Tuple[
    Dict[int, List[Dict[str, Any]]], Dict[int, List[pd.DataFrame]], bool, str, str
]:
    """Collect laboratory SCAL Pc and RelPerm points mapped to their nearest `SATNUM`."""
    pc_by_sn: Dict[int, List[Dict[str, Any]]] = {}
    rp_by_sn: Dict[int, List[pd.DataFrame]] = {}
    has_imbibition = False
    lab_exp_types: set[str] = set()

    def _lookup_satnum(w_df: pd.DataFrame, depth_val: Optional[float]) -> int:
        if (
            depth_val is None
            or w_df.empty
            or "DEPTH" not in w_df.columns
            or "SATNUM" not in w_df.columns
        ):
            return 1
        d_s = pd.to_numeric(w_df["DEPTH"], errors="coerce")
        if d_s.isna().all():
            return 1
        idx = int((d_s - float(depth_val)).abs().idxmin())
        sn_v = int(w_df["SATNUM"].iloc[idx])
        return sn_v if sn_v > 0 else 1

    for w in ctx.wells:
        for pc_pt in w.scal_pc:
            cyc = str(pc_pt.get("cycle") or "drainage").strip().lower()
            if cyc == "imbibition":
                has_imbibition = True
                continue
            exp_t = str(pc_pt.get("experiment_type") or "micp").strip().lower()
            lab_exp_types.add(exp_t)
            sn = _lookup_satnum(w.df, _safe_float(pc_pt.get("depth")))
            pc_by_sn.setdefault(sn, []).append(pc_pt)

        for _, s_info in w.core_data.items():
            rp_df = s_info.get("relperm")
            if isinstance(rp_df, pd.DataFrame) and not rp_df.empty:
                sn = _lookup_satnum(w.df, _safe_float(s_info.get("depth")))
                rp_by_sn.setdefault(sn, []).append(rp_df)

    # SCAL basis reconciliation check (humidity-dried/MICP ~ effective vs Dean-Stark ~ total)
    if not lab_exp_types and not rp_by_sn:
        return (
            pc_by_sn,
            rp_by_sn,
            has_imbibition,
            "NO_LAB_SCAL",
            "No lab SCAL Pc/kr records loaded; using SHF/correlation parameters.",
        )

    if ctx.poro_sat_basis == "TOTAL" and any(
        t in ("micp", "porous-plate", "porous_plate", "centrifuge", "air-brine")
        for t in lab_exp_types
    ):
        return (
            pc_by_sn,
            rp_by_sn,
            has_imbibition,
            "WARN_BASIS_CHECK",
            "Project contract is TOTAL (PHIT/SWT) while lab Pc experiments are "
            f"{sorted(lab_exp_types)} (typically humidity-dried / effective Sw). "
            "Verify CBW reconciliation via dean_stark_cbw_correction before freezing SWOF.",
        )

    return (
        pc_by_sn,
        rp_by_sn,
        has_imbibition,
        "MATCHED",
        f"Lab SCAL ({sorted(lab_exp_types) or ['RelPerm']}) aligned with {ctx.poro_sat_basis} basis contract.",
    )


_RELPERM_SET_NUM_KEYS = (
    "swirr",
    "swcr",
    "sor",
    "krw_max",
    "kro_max",
    "nw",
    "no",
    "lam",
    "lw",
    "ew",
    "tw",
    "lo",
    "eo",
    "to",
)
_RELPERM_OG_NUM_KEYS = (
    "swirr",
    "sgc",
    "sorg",
    "krg_max",
    "krog_max",
    "ng",
    "nog",
    "lam",
    "lg",
    "eg",
    "tg",
    "log",
    "eog",
    "tog",
)
_RELPERM_SHAPE_KEYS = ("lam", "lw", "ew", "tw", "lo", "eo", "to")
_RELPERM_OG_SHAPE_KEYS = ("lam", "lg", "eg", "tg", "log", "eog", "tog")


def _pick_saved_relperm_set(
    saved_rt_sets: Dict[str, Any],
    static_rts: List[int],
    num_keys: Tuple[str, ...] = _RELPERM_SET_NUM_KEYS,
) -> Dict[str, Any]:
    """Pick the saved per-rock-type rel-perm set for a SATNUM.

    When several rock types are lumped into one SATNUM, the set fitted on the most tests wins.
    Falls back to the field-wide set saved under `all`.
    """
    cands = [
        saved_rt_sets.get(str(rt))
        for rt in static_rts
        if isinstance(saved_rt_sets.get(str(rt)), dict)
    ]
    if not cands and isinstance(saved_rt_sets.get("all"), dict):
        cands = [saved_rt_sets["all"]]
    if not cands:
        return {}
    best = max(cands, key=lambda c: _safe_float(c.get("n_samples")) or 0.0)
    out: Dict[str, Any] = {"model": str(best.get("model") or "corey").strip().lower()}
    for k in num_keys:
        v = _safe_float(best.get(k))
        if v is not None:
            out[k] = v
    return out


def _relperm_shape_kwargs(
    rp_params: Dict[str, Any],
    shape_keys: Tuple[str, ...] = _RELPERM_SHAPE_KEYS,
) -> Dict[str, float]:
    """Brooks-Corey / LET shape parameters for `generate_swof_table` / `generate_sgof_table`."""
    out: Dict[str, float] = {}
    for k in shape_keys:
        v = _safe_float(rp_params.get(k))
        if v is not None and v > 0:
            out[k] = v
    return out


def _relperm_tests_from_frames(
    frames: List[pd.DataFrame],
    fluid_system: str = "water_oil",
) -> List[Dict[str, Any]]:
    """Turn per-plug rel-perm frames into tests for `fit_relperm_by_rock_type`.

    Filters by `fluid_system` (`water_oil` or `gas_oil`). Imbibition tests are preferred for
    water-oil SWOF; drainage tests are preferred for gas-oil SGOF.
    """
    fs = (fluid_system or "water_oil").strip().lower()
    tests: List[Dict[str, Any]] = []
    for i, df in enumerate(frames):
        cols_u = {str(c).upper(): c for c in df.columns}
        fs_c = cols_u.get("FLUID_SYSTEM")
        sub_df = df
        if fs_c:
            sub_df = df[df[fs_c].fillna("water_oil").astype(str).str.lower() == fs]
            if sub_df.empty:
                continue
        elif fs == "gas_oil":
            # Legacy frame without fluid_system column: require gas column
            if not (cols_u.get("KR_GAS") or cols_u.get("KRG") or cols_u.get("GAS")):
                continue

        sat_c = (
            (cols_u.get("SG") or cols_u.get("SATURATION"))
            if fs == "gas_oil"
            else (cols_u.get("SATURATION") or cols_u.get("SW"))
        )
        krw_c = cols_u.get("KR_WATER") or cols_u.get("KRW") or cols_u.get("WATER")
        kro_c = cols_u.get("KR_OIL") or cols_u.get("KRO") or cols_u.get("OIL")
        krg_c = cols_u.get("KR_GAS") or cols_u.get("KRG") or cols_u.get("GAS")
        krog_c = cols_u.get("KROG") or kro_c
        proc_c = cols_u.get("PROCESS")

        if fs == "gas_oil":
            if not sat_c or not (krg_c or krog_c):
                continue
        else:
            if not sat_c or not (krw_c or kro_c):
                continue

        groups = (
            sub_df.groupby(sub_df[proc_c].fillna("drainage").astype(str).str.lower())
            if proc_c
            else [("drainage", sub_df)]
        )
        for proc, g in groups:
            g = g.sort_values(sat_c)
            sat = pd.to_numeric(g[sat_c], errors="coerce")

            def _col(c, g=g):
                if not c:
                    return [None] * len(g)
                s = pd.to_numeric(g[c], errors="coerce")
                return [None if pd.isna(v) else float(v) for v in s]

            if fs == "gas_oil":
                tests.append(
                    {
                        "rt": "sn",
                        "label": f"test-{i + 1}-{proc}",
                        "process": str(proc),
                        "sg": [float(v) for v in sat.fillna(np.nan)],
                        "krg": _col(krg_c),
                        "krog": _col(krog_c),
                    }
                )
            else:
                tests.append(
                    {
                        "rt": "sn",
                        "label": f"test-{i + 1}-{proc}",
                        "process": str(proc),
                        "sw": [float(v) for v in sat.fillna(np.nan)],
                        "krw": _col(krw_c),
                        "kro": _col(kro_c),
                    }
                )
    if fs == "gas_oil":
        drn = [t for t in tests if t["process"].startswith("dr")]
        return drn or tests
    imb = [t for t in tests if t["process"].startswith("imb")]
    return imb or tests


def build_rock_fluid_tables(
    ctx: DeliverablesContext,
    satnum_map: Dict[int, int],
    rt_satnum_df: pd.DataFrame,
    shf_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Generate coupled multi-`SATNUM` `SWOF`, `SGOF`, `SWFN`/`SGFN`/`SOF3`, `JFUNC`, and `ENDSCALE`."""
    pc_lab_by_sn, rp_lab_by_sn, has_imbibition, scal_status, scal_notes = (
        _collect_lab_scal_by_satnum(ctx, satnum_map)
    )

    relperm_overrides = ctx.deliverables_config.get("relperm_by_satnum") or {}
    relperm_og_overrides = (
        ctx.deliverables_config.get("relperm_gas_oil_by_satnum") or {}
    )
    saved_rt_sets = (ctx.relperm_params or {}).get("relperm_rt_sets") or {}
    saved_og_rt_sets = (ctx.relperm_params or {}).get("relperm_gas_oil_rt_sets") or {}
    if not isinstance(saved_rt_sets, dict):
        saved_rt_sets = {}
    if not isinstance(saved_og_rt_sets, dict):
        saved_og_rt_sets = {}
    sync_kro_ep = bool(
        (ctx.relperm_params or {}).get("relperm_sync_kro_endpoint", True)
    )
    hysteresis_land_c = (
        _safe_float((ctx.relperm_params or {}).get("hysteresis_land_c"), 1.5) or 1.5
    )
    shf_raw = ctx.shf_params or {}
    shf_inner = (
        dict(shf_raw.get("shfParams"))
        if isinstance(shf_raw.get("shfParams"), dict)
        else dict(shf_raw)
    )
    ift_res = (
        _safe_float(
            shf_inner.get("ift") or shf_inner.get("iftDynesCm") or shf_raw.get("ift"),
            30.0,
        )
        or 30.0
    )
    theta_res = (
        _safe_float(
            shf_inner.get("theta")
            or shf_inner.get("contactAngleDeg")
            or shf_raw.get("theta"),
            30.0,
        )
        or 30.0
    )
    ift_cos_ow = max(ift_res * abs(math.cos(math.radians(theta_res))), 1.0)
    ift_og = (
        _safe_float(
            (ctx.relperm_params or {}).get("ift_og")
            or ctx.deliverables_config.get("ift_og"),
            20.0,
        )
        or 20.0
    )
    theta_og = (
        _safe_float(
            (ctx.relperm_params or {}).get("theta_og")
            or ctx.deliverables_config.get("theta_og"),
            0.0,
        )
        or 0.0
    )
    ift_cos_og = max(ift_og * abs(math.cos(math.radians(theta_og))), 1.0)

    poro_col_rt = f"MEAN_{ctx.primary_poro_name}"
    satnums = sorted(set(satnum_map.values()))

    swof_by_sn: Dict[int, pd.DataFrame] = {}
    sgof_by_sn: Dict[int, pd.DataFrame] = {}
    swof_low_by_sn: Dict[int, pd.DataFrame] = {}
    swof_high_by_sn: Dict[int, pd.DataFrame] = {}
    sgof_low_by_sn: Dict[int, pd.DataFrame] = {}
    sgof_high_by_sn: Dict[int, pd.DataFrame] = {}
    three_phase_by_sn: Dict[int, Dict[str, pd.DataFrame]] = {}
    jfunc_by_sn: Dict[int, pd.DataFrame] = {}
    meta_by_sn: Dict[int, Dict[str, Any]] = {}
    endpoint_rows: List[Dict[str, Any]] = []
    include_uncertainty = bool(
        ctx.deliverables_config.get(
            "include_scal_uncertainty",
            getattr(ctx.options, "include_uncertainty_scenarios", False),
        )
    )

    for sn in satnums:
        sn_rows = rt_satnum_df[rt_satnum_df["SATNUM"] == sn]
        static_rts = sorted(sn_rows["STATIC_RT"].astype(int).tolist())
        phi_rep = (
            float(np.nanmean(sn_rows[poro_col_rt]))
            if poro_col_rt in sn_rows.columns and sn_rows[poro_col_rt].notna().any()
            else 0.18
        )
        k_rep = (
            float(geom_upscale(sn_rows["GEOM_K_MD"].dropna().to_numpy(dtype=float)))
            if "GEOM_K_MD" in sn_rows.columns and sn_rows["GEOM_K_MD"].notna().any()
            else 50.0
        )
        k_rep = max(k_rep, 0.01)
        phi_rep = float(np.clip(phi_rep, 0.02, 0.45))

        swirr_default = (
            float(np.nanmedian(sn_rows["SWIRR_REP"]))
            if "SWIRR_REP" in sn_rows.columns and sn_rows["SWIRR_REP"].notna().any()
            else 0.15
        )
        swirr_default = float(np.clip(swirr_default, 0.03, 0.50))

        # 1. Resolve SHF parameters matching this SATNUM
        shf_match = None
        if not shf_df.empty and "SATNUM" in shf_df.columns:
            cand = shf_df[shf_df["SATNUM"] == sn]
            if not cand.empty:
                shf_match = cand.iloc[0]
        if shf_match is None and not shf_df.empty:
            cand_rt = shf_df[shf_df["ROCK_TYPE"].isin(static_rts)]
            if not cand_rt.empty:
                shf_match = cand_rt.iloc[0]

        shf_a = (
            _safe_float(shf_match["A"])
            if shf_match is not None and "A" in shf_match
            else None
        )
        shf_b = (
            _safe_float(shf_match["B"])
            if shf_match is not None and "B" in shf_match
            else None
        )
        shf_sw_min = (
            _safe_float(shf_match["SW_MIN"])
            if shf_match is not None and "SW_MIN" in shf_match
            else None
        )

        # 2. Resolve Water-Oil RelPerm parameters
        rp_ovr = relperm_overrides.get(str(sn)) or relperm_overrides.get(sn) or {}
        rp_source = "DEFAULT_FALLBACK"
        rp_params: Dict[str, Any] = {
            "model": "corey",
            "swirr": shf_sw_min if shf_sw_min is not None else swirr_default,
            "sor": 0.20 if k_rep >= 50.0 else 0.25 if k_rep >= 5.0 else 0.30,
            "krw_max": 0.35 if k_rep >= 50.0 else 0.25,
            "kro_max": 0.90,
            "nw": 2.5 if k_rep >= 50.0 else 3.2,
            "no": 2.2 if k_rep >= 50.0 else 2.8,
        }

        if isinstance(rp_ovr, dict) and rp_ovr:
            rp_params.update({k: v for k, v in rp_ovr.items() if v is not None})
            rp_source = "USER_CONFIGURED"
        elif _pick_saved_relperm_set(saved_rt_sets, static_rts):
            rp_params.update(_pick_saved_relperm_set(saved_rt_sets, static_rts))
            rp_source = "SCAL_RELPERM_MODULE"
        elif sn in rp_lab_by_sn and rp_lab_by_sn[sn]:
            try:
                lab_tests = _relperm_tests_from_frames(
                    rp_lab_by_sn[sn], fluid_system="water_oil"
                )
                if lab_tests:
                    fit_by_rt = fit_relperm_by_rock_type(lab_tests, model="corey")
                    fit_rp = fit_by_rt["fits"].get("sn")
                    if fit_rp:
                        rp_params.update(
                            {
                                k: v
                                for k, v in fit_rp.items()
                                if k
                                in (
                                    "model",
                                    "swirr",
                                    "swcr",
                                    "sor",
                                    "krw_max",
                                    "kro_max",
                                    "nw",
                                    "no",
                                )
                                and v is not None
                            }
                        )
                        rp_source = "SCAL_LAB_FIT"
            except Exception as exc:
                logger.debug(
                    f"Could not fit lab water-oil relperm for SATNUM {sn}: {exc}"
                )

        swl_val = float(np.clip(rp_params["swirr"], 0.03, 0.55))
        sor_val = float(np.clip(rp_params["sor"], 0.05, max(0.90 - swl_val, 0.05)))
        swcr_val = _safe_float(rp_params.get("swcr"))
        if swcr_val is not None and swcr_val <= swl_val + 1e-4:
            swcr_val = None
        rp_params["swirr"] = swl_val
        rp_params["sor"] = sor_val

        # Build base SWOF grid (drainage all the way to Sw=1.0)
        base_swof = generate_swof_table(
            n_points=21,
            model=str(rp_params.get("model", "corey")),
            swirr=swl_val,
            swcr=swcr_val,
            sor=sor_val,
            krw_max=float(rp_params.get("krw_max", 0.30)),
            kro_max=float(rp_params.get("kro_max", 0.90)),
            nw=float(rp_params.get("nw", 3.0)),
            no=float(rp_params.get("no", 2.5)),
            **_relperm_shape_kwargs(rp_params),
            drainage_to_sw1=True,
        )["table"]
        sw_grid = base_swof["SW"].to_numpy(dtype=float)

        # 3. Compute SHF-coupled or Lab-SCAL drainage Pc(Sw) in target unit system
        pc_source = "DEFAULT_FALLBACK"
        j_df: pd.DataFrame
        pc_max_target = float(ctx.units.pressure_from_psi(100.0) or 100.0)

        if shf_a is not None and shf_b is not None and shf_a > 0 and abs(shf_b) > 1e-4:
            j_df = generate_jfunc_table(
                sw_grid=sw_grid,
                a=shf_a,
                b=shf_b,
                sw_min=shf_sw_min if shf_sw_min is not None else swl_val,
                j_max=50.0,
            )
            pc_vals = (
                j_df["J"].to_numpy(dtype=float)
                * (ift_cos_ow / ctx.units.jfunc_const)
                * math.sqrt(phi_rep / k_rep)
            )
            pc_vals = np.where(sw_grid >= 1.0 - 1e-9, 0.0, pc_vals)
            pc_vals = np.minimum.accumulate(np.clip(pc_vals, 0.0, pc_max_target * 5.0))
            pc_source = "SHF_COUPLED_LEVERETT_J"
        elif sn in pc_lab_by_sn and len(pc_lab_by_sn[sn]) >= 3:
            pts = pc_lab_by_sn[sn]
            sw_l = np.array(
                [
                    float(p["sw"])
                    for p in pts
                    if p.get("sw") is not None and p.get("pc") is not None
                ]
            )
            pc_l = np.array(
                [
                    float(p["pc"])
                    for p in pts
                    if p.get("sw") is not None and p.get("pc") is not None
                ]
            )
            exp_t = str(pts[0].get("experiment_type") or "micp").strip().lower()
            ift_lab = (
                485.0 if "micp" in exp_t or "hg" in exp_t or "merc" in exp_t else 72.0
            )
            theta_lab = (
                140.0 if "micp" in exp_t or "hg" in exp_t or "merc" in exp_t else 0.0
            )
            pc_res_psi = np.asarray(
                pc_lab_to_reservoir(
                    pc_l,
                    ift_lab=ift_lab,
                    theta_lab=theta_lab,
                    ift_res=ift_res,
                    theta_res=theta_res,
                ),
                dtype=float,
            )
            pc_res_target = np.asarray(
                ctx.units.pressure_from_psi(pc_res_psi), dtype=float
            )
            order = np.argsort(sw_l)
            pc_vals = np.interp(sw_grid, sw_l[order], pc_res_target[order])
            pc_vals = np.where(sw_grid >= 1.0 - 1e-9, 0.0, pc_vals)
            pc_vals = np.minimum.accumulate(np.maximum(pc_vals, 0.0))
            j_vals = (
                pc_vals
                * (ctx.units.jfunc_const / ift_cos_ow)
                * math.sqrt(k_rep / phi_rep)
            )
            j_df = pd.DataFrame({"SW": np.round(sw_grid, 4), "J": np.round(j_vals, 5)})
            pc_source = f"SCAL_LAB_{exp_t.upper()}"
        else:
            pd_psi = float(np.clip(2.5 * math.sqrt(phi_rep / k_rep) * 10.0, 0.5, 25.0))
            pc_max_psi = float(np.clip(pd_psi * 25.0, 25.0, 250.0))
            pd_u = float(ctx.units.pressure_from_psi(pd_psi) or pd_psi)
            pc_max_u = float(ctx.units.pressure_from_psi(pc_max_psi) or pc_max_psi)
            swn_pc = np.clip((sw_grid - swl_val) / max(1.0 - swl_val, 1e-6), 1e-3, 1.0)
            pc_vals = np.where(
                sw_grid >= 1.0 - 1e-9,
                0.0,
                np.clip(pd_u * np.power(swn_pc, -1.0 / 1.5), 0.0, pc_max_u),
            )
            pc_vals = np.minimum.accumulate(pc_vals)
            j_vals = (
                pc_vals
                * (ctx.units.jfunc_const / ift_cos_ow)
                * math.sqrt(k_rep / phi_rep)
            )
            j_df = pd.DataFrame({"SW": np.round(sw_grid, 4), "J": np.round(j_vals, 5)})

        swof_df = generate_swof_table(
            n_points=21,
            model=str(rp_params.get("model", "corey")),
            swirr=swl_val,
            swcr=swcr_val,
            sor=sor_val,
            krw_max=float(rp_params.get("krw_max", 0.30)),
            kro_max=float(rp_params.get("kro_max", 0.90)),
            nw=float(rp_params.get("nw", 3.0)),
            no=float(rp_params.get("no", 2.5)),
            **_relperm_shape_kwargs(rp_params),
            pc_max=max(float(np.nanmax(pc_vals)), 1.0),
            pc_values=pc_vals,
            drainage_to_sw1=True,
        )["table"]

        # 4. Resolve Gas-Oil RelPerm parameters (override > saved OG set > lab OG fit > quality-tiered default)
        og_ovr = relperm_og_overrides.get(str(sn)) or relperm_og_overrides.get(sn) or {}
        sgof_source = "DEFAULT_FALLBACK"
        krow_at_swc = float(swof_df["KROW"].iloc[0])
        og_params: Dict[str, Any] = {
            "model": "corey",
            "swirr": swl_val,
            "sgc": 0.04 if k_rep >= 50.0 else 0.06,
            "sorg": min(0.15 if k_rep >= 50.0 else 0.22, max(0.05, 0.85 - swl_val)),
            "krg_max": 0.85 if k_rep >= 50.0 else 0.75,
            "krog_max": krow_at_swc,
            "ng": 2.2 if k_rep >= 50.0 else 2.8,
            "nog": 2.4 if k_rep >= 50.0 else 3.0,
        }
        if isinstance(og_ovr, dict) and og_ovr:
            og_params.update({k: v for k, v in og_ovr.items() if v is not None})
            sgof_source = "USER_CONFIGURED"
        elif _pick_saved_relperm_set(
            saved_og_rt_sets, static_rts, _RELPERM_OG_NUM_KEYS
        ):
            og_params.update(
                _pick_saved_relperm_set(
                    saved_og_rt_sets, static_rts, _RELPERM_OG_NUM_KEYS
                )
            )
            sgof_source = "SCAL_RELPERM_MODULE"
        elif sn in rp_lab_by_sn and rp_lab_by_sn[sn]:
            try:
                og_tests = _relperm_tests_from_frames(
                    rp_lab_by_sn[sn], fluid_system="gas_oil"
                )
                if og_tests:
                    for t in og_tests:
                        t.setdefault("swc_test", swl_val)
                    fit_og = fit_relperm_by_rock_type(
                        og_tests, model="corey", fluid_system="gas_oil"
                    )["fits"].get("sn")
                    if fit_og:
                        og_params.update(
                            {
                                k: v
                                for k, v in fit_og.items()
                                if k
                                in (
                                    "model",
                                    "sgc",
                                    "sorg",
                                    "krg_max",
                                    "krog_max",
                                    "ng",
                                    "nog",
                                )
                                and v is not None
                            }
                        )
                        sgof_source = "SCAL_LAB_FIT"
            except Exception as exc:
                logger.debug(
                    f"Could not fit lab gas-oil relperm for SATNUM {sn}: {exc}"
                )

        # PHY-02: enforce KROG(Sg=0) == KROW(Swc) for 3-phase simulator consistency
        if sync_kro_ep:
            og_params["krog_max"] = krow_at_swc

        sgc_val = float(
            np.clip(og_params.get("sgc", 0.05), 0.0, max(0.85 - swl_val, 0.02))
        )
        sorg_val = float(
            np.clip(
                og_params.get("sorg", 0.15), 0.03, max(0.90 - swl_val - sgc_val, 0.03)
            )
        )

        # Build base SGOF grid and couple PCOG to Leverett-J when SHF is available (IND-05)
        pcog_entry_u = float(ctx.units.pressure_from_psi(0.5) or 0.5)
        pcog_max_u = float(ctx.units.pressure_from_psi(35.0) or 35.0)
        base_sgof = generate_sgof_table(
            n_points=21,
            model=str(og_params.get("model", "corey")),
            swirr=swl_val,
            sgc=sgc_val,
            sorg=sorg_val,
            krg_max=float(og_params.get("krg_max", 0.85)),
            krog_max=float(og_params.get("krog_max", krow_at_swc)),
            ng=float(og_params.get("ng", 2.5)),
            nog=float(og_params.get("nog", 2.5)),
            **_relperm_shape_kwargs(og_params, _RELPERM_OG_SHAPE_KEYS),
            pcog_entry=pcog_entry_u,
            pcog_max=pcog_max_u,
        )["table"]

        pcog_source = "DEFAULT_FALLBACK"
        pcog_vals = None
        if shf_a is not None and shf_b is not None and shf_a > 0 and abs(shf_b) > 1e-4:
            sg_grid = base_sgof["SG"].to_numpy(dtype=float)
            sl_grid = np.clip(1.0 - sg_grid, swl_val, 1.0)
            j_og = generate_jfunc_table(
                sw_grid=sl_grid,
                a=shf_a,
                b=shf_b,
                sw_min=shf_sw_min if shf_sw_min is not None else swl_val,
                j_max=50.0,
            )["J"].to_numpy(dtype=float)
            pcog_vals = (
                j_og * (ift_cos_og / ctx.units.jfunc_const) * math.sqrt(phi_rep / k_rep)
            )
            pcog_vals = np.where(
                sg_grid <= 1e-9, 0.0, np.clip(pcog_vals, 0.0, pcog_max_u * 5.0)
            )
            pcog_vals = np.maximum.accumulate(pcog_vals)
            pcog_source = "SHF_COUPLED_LEVERETT_J"

        sgof_df = generate_sgof_table(
            n_points=21,
            model=str(og_params.get("model", "corey")),
            swirr=swl_val,
            sgc=sgc_val,
            sorg=sorg_val,
            krg_max=float(og_params.get("krg_max", 0.85)),
            krog_max=float(og_params.get("krog_max", krow_at_swc)),
            ng=float(og_params.get("ng", 2.5)),
            nog=float(og_params.get("nog", 2.5)),
            **_relperm_shape_kwargs(og_params, _RELPERM_OG_SHAPE_KEYS),
            pcog_entry=pcog_entry_u,
            pcog_max=pcog_max_u,
            pcog_values=pcog_vals,
        )["table"]

        if include_uncertainty:
            ow_u = generate_scal_uncertainty_cases(rp_params, fluid_system="water_oil")
            og_u = generate_scal_uncertainty_cases(og_params, fluid_system="gas_oil")
            for tag, target_ow, target_og in (
                ("pessimistic", swof_low_by_sn, sgof_low_by_sn),
                ("optimistic", swof_high_by_sn, sgof_high_by_sn),
            ):
                pu = ow_u[tag]
                target_ow[sn] = generate_swof_table(
                    n_points=21,
                    model=str(pu.get("model", "corey")),
                    swirr=float(pu.get("swirr", swl_val)),
                    swcr=swcr_val,
                    sor=float(pu.get("sor", sor_val)),
                    krw_max=float(pu.get("krw_max", 0.30)),
                    kro_max=float(pu.get("kro_max", 0.90)),
                    nw=float(pu.get("nw", 3.0)),
                    no=float(pu.get("no", 2.5)),
                    **_relperm_shape_kwargs(pu),
                    pc_max=max(float(np.nanmax(pc_vals)), 1.0),
                    drainage_to_sw1=True,
                )["table"]
                gu = og_u[tag]
                target_og[sn] = generate_sgof_table(
                    n_points=21,
                    model=str(gu.get("model", "corey")),
                    swirr=float(gu.get("swirr", swl_val)),
                    sgc=float(gu.get("sgc", sgc_val)),
                    sorg=float(gu.get("sorg", sorg_val)),
                    krg_max=float(gu.get("krg_max", 0.85)),
                    krog_max=float(target_ow[sn]["KROW"].iloc[0])
                    if sync_kro_ep
                    else float(gu.get("krog_max", krow_at_swc)),
                    ng=float(gu.get("ng", 2.5)),
                    nog=float(gu.get("nog", 2.5)),
                    **_relperm_shape_kwargs(gu, _RELPERM_OG_SHAPE_KEYS),
                    pcog_entry=pcog_entry_u,
                    pcog_max=pcog_max_u,
                )["table"]

        three_p = generate_swfn_sgfn_tables(swof_df, sgof_df)
        ep = extract_endscale_endpoints(
            swof_df, sgof_df=sgof_df, satnum=sn, swcr=swcr_val
        )
        ep["STATIC_RTS"] = ",".join(str(r) for r in static_rts)
        ep["PHI_REP"] = round(phi_rep, 4)
        ep["K_REP_MD"] = round(k_rep, 4)
        ep["PC_SOURCE"] = pc_source
        ep["RELPERM_SOURCE"] = rp_source
        ep["SGOF_SOURCE"] = sgof_source
        ep["PCOG_SOURCE"] = pcog_source
        ep["PRESSURE_UOM"] = ctx.units.pressure_unit
        endpoint_rows.append(ep)

        swof_by_sn[sn] = swof_df
        sgof_by_sn[sn] = sgof_df
        three_phase_by_sn[sn] = three_p
        jfunc_by_sn[sn] = j_df
        meta_by_sn[sn] = {
            "static_rts": ",".join(str(r) for r in static_rts),
            "phi_rep": phi_rep,
            "k_rep": k_rep,
            "pc_source": pc_source,
            "relperm_source": rp_source,
            "sgof_source": sgof_source,
            "pcog_source": pcog_source,
            "shf_a": shf_a,
            "shf_b": shf_b,
            "shf_sw_min": shf_sw_min if shf_sw_min is not None else swl_val,
        }

    return {
        "swof_by_satnum": swof_by_sn,
        "sgof_by_satnum": sgof_by_sn,
        "swof_low_by_satnum": swof_low_by_sn,
        "swof_high_by_satnum": swof_high_by_sn,
        "sgof_low_by_satnum": sgof_low_by_sn,
        "sgof_high_by_satnum": sgof_high_by_sn,
        "three_phase_by_satnum": three_phase_by_sn,
        "jfunc_by_satnum": jfunc_by_sn,
        "satnum_metadata": meta_by_sn,
        "endpoints_df": pd.DataFrame(endpoint_rows),
        "ift_cos_ow": ift_cos_ow,
        "ift_cos_og": ift_cos_og,
        "has_imbibition": has_imbibition,
        "hysteresis_land_c": hysteresis_land_c,
        "scal_basis_status": scal_status,
        "scal_basis_notes": scal_notes,
    }


def build_equil_and_contacts_table(
    ctx: DeliverablesContext,
    endpoints_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build compartmentalized Fluid Contacts & Pressure Gradient Table (`EQUIL` keyword).

    Explicitly separates FWL ($P_c = 0$ datum) from log-observed OWC/GWC by the
    entry-pressure height $\\Delta h_d = P_d / (g_w - g_{hc})$.
    """
    # Gather all MDT/RFT pressure tests across wells (normalized to positive-down depth_unit & pressure_unit)
    fpt_records: List[Dict[str, Any]] = []
    for w in ctx.wells:
        if w.pressure_tests.empty or "pressure" not in w.pressure_tests.columns:
            continue
        p_df = w.pressure_tests.copy()
        # Prepare sorted formation tops for resolving fault_block / pressure_system per pressure station
        tops_rows: List[Tuple[float, str, Optional[str], Optional[str]]] = []
        top_meta_by_zone: Dict[str, Tuple[Optional[str], Optional[str]]] = {}
        if isinstance(w.formation_tops, pd.DataFrame) and not w.formation_tops.empty:
            t_df = w.formation_tops.copy()
            if "depth" in t_df.columns:
                t_df = t_df.dropna(subset=["depth"]).sort_values("depth")
            for _, trow in t_df.iterrows():
                t_name = str(trow.get("name") or "").strip()
                t_depth = _safe_float(trow.get("depth"))
                t_fb = str(trow.get("fault_block") or "").strip() or None
                t_ps = str(trow.get("pressure_system") or "").strip() or None
                if t_name:
                    top_meta_by_zone[t_name.upper()] = (t_fb, t_ps)
                if t_depth is not None:
                    tops_rows.append((t_depth, t_name, t_fb, t_ps))

        for _, row in p_df.iterrows():
            p_raw = _safe_float(row.get("pressure"))
            if p_raw is None:
                continue
            p_uom = str(row.get("pressure_uom") or "psi")
            p_psi = float(ctx.units.pressure_to_psi(p_raw, source_unit=p_uom) or p_raw)
            p_target = float(ctx.units.pressure_from_psi(p_psi) or p_psi)

            # Resolve positive-down TVDSS in well depth_uom, then convert to target depth_unit
            md_v = _safe_float(row.get("depth"))
            tvdss_pos = _safe_float(row.get("tvdss"))
            if tvdss_pos is None:
                if (
                    md_v is not None
                    and not w.df.empty
                    and "DEPTH" in w.df.columns
                    and "TVDSS" in w.df.columns
                ):
                    sub = w.df[["DEPTH", "TVDSS"]].dropna().sort_values("DEPTH")
                    if len(sub) >= 2:
                        tvdss_pos = float(np.interp(md_v, sub["DEPTH"], sub["TVDSS"]))
                if tvdss_pos is None and md_v is not None:
                    tvdss_pos = md_v - w.datum_elevation
            if tvdss_pos is None:
                continue

            raw_zone = str(row.get("zone") or "").strip()
            pt_fb: Optional[str] = None
            pt_ps: Optional[str] = None
            if md_v is not None and tops_rows:
                active_top = None
                for t_d, t_n, t_fb, t_ps in tops_rows:
                    if t_d <= md_v:
                        active_top = (t_n, t_fb, t_ps)
                    else:
                        break
                if active_top is not None:
                    if not raw_zone and active_top[0]:
                        raw_zone = active_top[0]
                    pt_fb, pt_ps = active_top[1], active_top[2]
            if (pt_fb is None and pt_ps is None) and raw_zone:
                pt_fb, pt_ps = top_meta_by_zone.get(raw_zone.upper(), (None, None))

            z_target_pos = float(
                ctx.units.convert_depth(tvdss_pos, source_uom=w.depth_uom) or tvdss_pos
            )
            fpt_records.append(
                {
                    "WELL_NAME": w.name,
                    "ZONE": raw_zone or "ALL",
                    "FAULT_BLOCK": pt_fb,
                    "PRESSURE_SYSTEM": pt_ps,
                    "TVDSS": z_target_pos,
                    "PRESSURE": p_target,
                    "FLUID_TYPE": str(row.get("fluid_type") or "UNASSIGNED")
                    .strip()
                    .upper(),
                    "TEST_QUALITY": str(row.get("test_quality") or "VALID")
                    .strip()
                    .upper(),
                    "MOBILITY": _safe_float(row.get("mobility"), np.nan),
                }
            )

    # Collect committed fluid contacts (grouped by fault_block/zone)
    committed_contacts: List[Dict[str, Any]] = []
    for w in ctx.wells:
        if w.fluid_contacts.empty:
            continue
        for _, crow in w.fluid_contacts.iterrows():
            ctype = (
                str(crow.get("contact_type") or crow.get("name") or "").strip().upper()
            )
            tvdss_pos = _safe_float(crow.get("tvdss"))
            if tvdss_pos is None:
                md_v = _safe_float(crow.get("depth"))
                if md_v is not None:
                    if (
                        not w.df.empty
                        and "DEPTH" in w.df.columns
                        and "TVDSS" in w.df.columns
                    ):
                        sub = w.df[["DEPTH", "TVDSS"]].dropna().sort_values("DEPTH")
                        if len(sub) >= 2:
                            tvdss_pos = float(
                                np.interp(md_v, sub["DEPTH"], sub["TVDSS"])
                            )
                    if tvdss_pos is None:
                        tvdss_pos = md_v - w.datum_elevation
            if tvdss_pos is None:
                continue
            z_target_pos = float(
                ctx.units.convert_depth(tvdss_pos, source_uom=w.depth_uom) or tvdss_pos
            )
            committed_contacts.append(
                {
                    "WELL_NAME": w.name,
                    "COMPARTMENT": str(
                        crow.get("fault_block") or crow.get("zone") or "MAIN"
                    ).strip()
                    or "MAIN",
                    "ZONE": str(crow.get("zone") or "ALL").strip() or "ALL",
                    "CONTACT_TYPE": ctype,
                    "TVDSS_POS": z_target_pos,
                }
            )

    # Representative entry pressure Pd across SATNUMs for FWL <-> OWC distinction
    pd_median = (
        float(np.nanmedian(endpoints_df["PD_ENTRY"]))
        if not endpoints_df.empty
        and "PD_ENTRY" in endpoints_df.columns
        and endpoints_df["PD_ENTRY"].notna().any()
        else 0.0
    )

    fpt_df = pd.DataFrame(fpt_records)
    compartments: List[Tuple[str, List[str], pd.DataFrame]] = []

    saved_groups = (
        ctx.fpt_params.get("zone_groups") or ctx.fpt_params.get("zoneGroups") or []
    )
    saved_mode = (
        str(ctx.fpt_params.get("group_mode") or ctx.fpt_params.get("groupMode") or "")
        .strip()
        .lower()
    )
    use_custom_groups = (
        isinstance(saved_groups, list)
        and len(saved_groups) > 0
        and saved_mode in ("", "custom")
    )
    if use_custom_groups and not fpt_df.empty:
        for g in saved_groups:
            if not isinstance(g, dict):
                continue
            g_name = str(g.get("name") or "Compartment").strip()
            g_zones = [str(z).strip() for z in (g.get("zones") or []) if str(z).strip()]
            g_fb = str(g.get("fault_block") or g.get("faultBlock") or "").strip()
            g_wn = str(g.get("well_name") or g.get("wellName") or "").strip()
            mask = pd.Series(True, index=fpt_df.index)
            if g_zones:
                mask &= fpt_df["ZONE"].isin(g_zones)
            if g_fb and "FAULT_BLOCK" in fpt_df.columns:
                mask &= (
                    fpt_df["FAULT_BLOCK"].fillna("").astype(str).str.upper()
                    == g_fb.upper()
                )
            if g_wn and "WELL_NAME" in fpt_df.columns:
                mask &= (
                    fpt_df["WELL_NAME"].fillna("").astype(str).str.upper()
                    == g_wn.upper()
                )
            sub = fpt_df[mask]
            compartments.append((g_name, g_zones or ["ALL"], sub))
    elif not fpt_df.empty:
        has_tops_tags = (
            "FAULT_BLOCK" in fpt_df.columns and fpt_df["FAULT_BLOCK"].notna().any()
        ) or (
            "PRESSURE_SYSTEM" in fpt_df.columns
            and fpt_df["PRESSURE_SYSTEM"].notna().any()
        )
        if has_tops_tags and saved_mode not in ("zone", "none"):

            def _row_comp_key(r: pd.Series) -> str:
                fb = str(r.get("FAULT_BLOCK") or "").strip()
                ps = str(r.get("PRESSURE_SYSTEM") or "").strip()
                zn = str(r.get("ZONE") or "ALL").strip() or "ALL"
                if saved_mode == "pressure_system":
                    return ps or zn
                if saved_mode == "fault_block":
                    return fb or zn
                if fb and ps:
                    return f"{fb} · {ps}"
                return fb or ps or zn

            fpt_df = fpt_df.copy()
            fpt_df["_COMP_KEY"] = fpt_df.apply(_row_comp_key, axis=1)
            for cname, sub in fpt_df.groupby("_COMP_KEY", sort=True):
                z_list = sorted(
                    {str(z) for z in sub["ZONE"].dropna().unique() if str(z).strip()}
                ) or ["ALL"]
                compartments.append(
                    (str(cname), z_list, sub.drop(columns=["_COMP_KEY"]))
                )
        else:
            # Group by ZONE if multiple zones exist with >= 3 points, else single MAIN compartment
            z_counts = fpt_df["ZONE"].value_counts()
            multi_zones = [z for z, c in z_counts.items() if z != "ALL" and c >= 3]
            if len(multi_zones) >= 2:
                for z in multi_zones:
                    compartments.append((z, [z], fpt_df[fpt_df["ZONE"] == z]))
            else:
                compartments.append(
                    ("MAIN", sorted(fpt_df["ZONE"].unique().tolist()), fpt_df)
                )
    else:
        # No MDT data: synthesize compartment rows from committed contacts or SHF FWL
        comp_names = sorted({c["COMPARTMENT"] for c in committed_contacts}) or ["MAIN"]
        for cname in comp_names:
            z_list = sorted(
                {c["ZONE"] for c in committed_contacts if c["COMPARTMENT"] == cname}
            ) or ["ALL"]
            compartments.append((cname, z_list, pd.DataFrame()))

    shf_inner = (
        ctx.shf_params.get("shfParams")
        if isinstance(ctx.shf_params.get("shfParams"), dict)
        else ctx.shf_params
    ) or {}
    gw_raw_shf = _safe_float(shf_inner.get("gw"))
    ghc_raw_shf = _safe_float(shf_inner.get("ghc"))
    if gw_raw_shf is None:
        gw_psi_ft_def, go_psi_ft_def = 0.4335, 0.320
    elif 0.80 <= gw_raw_shf <= 1.35:
        gw_psi_ft_def = gw_raw_shf * 0.4335
        go_psi_ft_def = (ghc_raw_shf if ghc_raw_shf is not None else 0.75) * 0.4335
    elif gw_raw_shf > 1.35:
        gw_psi_ft_def = gw_raw_shf * 0.3048
        go_psi_ft_def = (ghc_raw_shf * 0.3048) if ghc_raw_shf is not None else 0.320
    else:
        gw_psi_ft_def = gw_raw_shf
        go_psi_ft_def = ghc_raw_shf if ghc_raw_shf is not None else 0.320
    default_gw = ctx.units.gradient_from_psi_per_ft(gw_psi_ft_def)
    default_go = ctx.units.gradient_from_psi_per_ft(go_psi_ft_def)
    default_gg = ctx.units.gradient_from_psi_per_ft(0.080)

    sign = -1.0 if ctx.units.tvdss_sign == "negative_down" else 1.0
    equil_rows: List[Dict[str, Any]] = []

    for idx, (comp_name, comp_zones, sub_fpt) in enumerate(compartments, start=1):
        gw_val = default_gw
        go_val = default_go
        gg_val = default_gg
        rho_w_gcc: Optional[float] = 1.00
        rho_o_gcc: Optional[float] = 0.74
        rho_g_gcc: Optional[float] = 0.18
        fwl_pos: Optional[float] = None
        owc_pos: Optional[float] = None
        goc_pos: Optional[float] = None
        gwc_pos: Optional[float] = None
        fwl_p10: Optional[float] = None
        fwl_p50: Optional[float] = None
        fwl_p90: Optional[float] = None
        datum_d_pos: Optional[float] = None
        datum_p: Optional[float] = None
        source_lbl = "FLUID_CONTACTS_AND_DEFAULTS"

        if not sub_fpt.empty and len(sub_fpt) >= 2:
            try:
                fpa = FormationPressureAnalyzer(
                    sub_fpt,
                    pressure_unit=ctx.units.pressure_unit,  # type: ignore[arg-type]
                    depth_unit=ctx.units.depth_unit,  # type: ignore[arg-type]
                )
                grads = fpa.fit_all(method="ols")
                contacts = fpa.estimate_contacts(n_simulations=500, random_state=42)
                source_lbl = "FPT_REGRESSION"

                if "WATER" in grads:
                    gw_val = float(grads["WATER"].gradient)
                    rho_w_gcc = float(grads["WATER"].density_gcc)
                if "OIL" in grads:
                    go_val = float(grads["OIL"].gradient)
                    rho_o_gcc = float(grads["OIL"].density_gcc)
                if "GAS" in grads:
                    gg_val = float(grads["GAS"].gradient)
                    rho_g_gcc = float(grads["GAS"].density_gcc)

                c_fwl = (
                    contacts.get("FWL") or contacts.get("OWC") or contacts.get("GWC")
                )
                if c_fwl is not None:
                    fwl_p50_v = float(
                        getattr(c_fwl, "tvdss_p50", getattr(c_fwl, "p50", np.nan))
                    )
                    fwl_p10_v = float(
                        getattr(c_fwl, "tvdss_p10", getattr(c_fwl, "p10", fwl_p50_v))
                    )
                    fwl_p90_v = float(
                        getattr(c_fwl, "tvdss_p90", getattr(c_fwl, "p90", fwl_p50_v))
                    )
                    fwl_pos = fwl_p50_v
                    fwl_p10 = fwl_p10_v
                    fwl_p50 = fwl_p50_v
                    fwl_p90 = fwl_p90_v
                    if (
                        getattr(c_fwl, "fluid_pair", "") == "GAS_WATER"
                        or "GWC" in contacts
                    ):
                        gwc_pos = fwl_p50_v
                if "GOC" in contacts:
                    c_goc = contacts["GOC"]
                    goc_pos = float(
                        getattr(
                            c_goc, "tvdss_p50", getattr(c_goc, "depth_tvdss", np.nan)
                        )
                    )

                valid_fpt = sub_fpt[sub_fpt["TEST_QUALITY"] == "VALID"]
                if valid_fpt.empty:
                    valid_fpt = sub_fpt
                datum_d_pos = float(np.median(valid_fpt["TVDSS"]))
                # Evaluate datum pressure on oil line if available, else water, else median
                if "OIL" in grads:
                    datum_p = float(
                        grads["OIL"].gradient * datum_d_pos + grads["OIL"].intercept
                    )
                elif "GAS" in grads:
                    datum_p = float(
                        grads["GAS"].gradient * datum_d_pos + grads["GAS"].intercept
                    )
                elif "WATER" in grads:
                    datum_p = float(
                        grads["WATER"].gradient * datum_d_pos + grads["WATER"].intercept
                    )
                else:
                    datum_p = float(np.median(valid_fpt["PRESSURE"]))
            except Exception as exc:
                logger.debug(
                    f"FPT analysis fallback for compartment '{comp_name}': {exc}"
                )

        # Merge committed FluidContact picks (explicitly respecting FWL vs OWC/GWC)
        comp_c = [
            c
            for c in committed_contacts
            if c["COMPARTMENT"] == comp_name
            or c["ZONE"] in comp_zones
            or comp_name == "MAIN"
        ]
        for c in comp_c:
            ct = c["CONTACT_TYPE"]
            if "FWL" in ct and fwl_pos is None:
                fwl_pos = c["TVDSS_POS"]
            elif "OWC" in ct and owc_pos is None:
                owc_pos = c["TVDSS_POS"]
            elif "GOC" in ct and goc_pos is None:
                goc_pos = c["TVDSS_POS"]
            elif "GWC" in ct and gwc_pos is None:
                gwc_pos = c["TVDSS_POS"]

        # Fallback FWL from SHF config if still absent
        if fwl_pos is None:
            shf_fwl_m = _safe_float(
                shf_inner.get("fwl")
                or shf_inner.get("fwlTvdss")
                or ctx.shf_params.get("fwl_depth")
            )
            if shf_fwl_m is not None:
                fwl_pos = float(
                    ctx.units.convert_depth(shf_fwl_m, source_uom="m") or shf_fwl_m
                )

        # Compute entry-pressure height delta_h = Pd / (gw - ghc) separating FWL from log OWC
        delta_g = (
            (gw_val - go_val)
            if (gw_val is not None and go_val is not None and gw_val > go_val)
            else (gw_val - gg_val)
            if (gw_val is not None and gg_val is not None and gw_val > gg_val)
            else None
        )
        entry_height = (
            round(float(pd_median / delta_g), 3)
            if delta_g is not None and delta_g > 1e-6 and pd_median > 0
            else 0.0
        )
        if fwl_pos is not None and owc_pos is None:
            # Log OWC sits shallower (smaller positive-down TVDSS) than FWL by entry-pressure height
            owc_pos = fwl_pos - entry_height
        elif owc_pos is not None and fwl_pos is None:
            fwl_pos = owc_pos + entry_height

        if datum_d_pos is None:
            # Median reservoir TVDSS across wells
            z_all: List[float] = []
            for w in ctx.wells:
                if "TVDSS" in w.df.columns and w.df["TVDSS"].notna().any():
                    z_med = float(
                        np.nanmedian(pd.to_numeric(w.df["TVDSS"], errors="coerce"))
                    )
                    z_all.append(
                        float(
                            ctx.units.convert_depth(z_med, source_uom=w.depth_uom)
                            or z_med
                        )
                    )
            datum_d_pos = float(np.median(z_all)) if z_all else (fwl_pos or 0.0)
        if datum_p is None and gw_val is not None:
            datum_p = round(
                float(
                    max(
                        datum_d_pos * gw_val,
                        14.7 if ctx.units.pressure_unit == "psi" else 1.0,
                    )
                ),
                2,
            )

        def _fmt_z(z_pos: Optional[float]) -> Optional[float]:
            return (
                round(float(z_pos * sign), 3)
                if z_pos is not None and np.isfinite(z_pos)
                else None
            )

        equil_rows.append(
            {
                "EQLNUM": idx,
                "COMPARTMENT": comp_name,
                "ZONES": ", ".join(comp_zones),
                "DATUM_DEPTH_TVDSS": _fmt_z(datum_d_pos),
                "DATUM_PRESSURE": round(float(datum_p), 2)
                if datum_p is not None
                else None,
                "FWL_TVDSS": _fmt_z(fwl_pos),
                "OWC_TVDSS": _fmt_z(owc_pos),
                "GOC_TVDSS": _fmt_z(goc_pos),
                "GWC_TVDSS": _fmt_z(gwc_pos),
                "ENTRY_HEIGHT_OWC": entry_height,
                "WATER_GRADIENT": round(float(gw_val), 5)
                if gw_val is not None
                else None,
                "OIL_GRADIENT": round(float(go_val), 5) if go_val is not None else None,
                "GAS_GRADIENT": round(float(gg_val), 5) if gg_val is not None else None,
                "WATER_DENSITY": round(
                    float(ctx.units.density_from_gcc(rho_w_gcc) or 0.0), 4
                ),
                "OIL_DENSITY": round(
                    float(ctx.units.density_from_gcc(rho_o_gcc) or 0.0), 4
                ),
                "GAS_DENSITY": round(
                    float(ctx.units.density_from_gcc(rho_g_gcc) or 0.0), 4
                ),
                "FWL_P10_TVDSS": _fmt_z(fwl_p10),
                "FWL_P50_TVDSS": _fmt_z(fwl_p50),
                "FWL_P90_TVDSS": _fmt_z(fwl_p90),
                "SOURCE": source_lbl,
                "DEPTH_UOM": ctx.units.depth_unit,
                "PRESSURE_UOM": ctx.units.pressure_unit,
                "GRADIENT_UOM": ctx.units.gradient_unit,
                "DENSITY_UOM": ctx.units.density_unit,
                "TVDSS_SIGN": ctx.units.tvdss_sign,
            }
        )

    return pd.DataFrame(equil_rows)


def build_k_phi_and_rock_comp(
    ctx: DeliverablesContext,
    satnum_map: Dict[int, int],
    rt_satnum_df: pd.DataFrame,
    equil_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-RT `k-phi` transform table (with R², stress factor, kv/kh) and `ROCK` compressibility table."""
    eq_type = (
        str(
            ctx.perm_transform_params.get("permTransformEquationType")
            or ctx.perm_transform_params.get("modelType")
            or "power_law"
        )
        .strip()
        .lower()
    )
    if eq_type in ("semilog", "exponential"):
        eq_type = "semilog_exp"
    elif eq_type not in ("semilog_exp", "power_law"):
        eq_type = "power_law"

    # Compute ambient-to-NOBP stress correction ratio from core lineage (CPERM / CPERM_AIR)
    stress_ratios: List[float] = []
    for w in ctx.wells:
        if "CPERM" in w.df.columns and "CPERM_AIR" in w.df.columns:
            c_res = pd.to_numeric(w.df["CPERM"], errors="coerce").to_numpy(dtype=float)
            c_air = pd.to_numeric(w.df["CPERM_AIR"], errors="coerce").to_numpy(
                dtype=float
            )
            m = np.isfinite(c_res) & np.isfinite(c_air) & (c_res > 0) & (c_air > 0)
            if np.any(m):
                stress_ratios.extend((c_res[m] / c_air[m]).tolist())
    stress_factor = (
        round(float(np.clip(np.nanmedian(stress_ratios), 0.1, 1.0)), 4)
        if stress_ratios
        else None
    )

    # Check for persisted per-RT permeability transform fits before refitting from raw plugs
    saved_rt_fits: Dict[int, Dict[str, Any]] = {}
    pt_params = ctx.perm_transform_params or {}
    for fits_key in ("fits", "transforms", "rt_fits", "poroperm_fits", "fits_by_rt"):
        blob = pt_params.get(fits_key)
        if isinstance(blob, dict) and blob:
            for rk, rv in blob.items():
                if not isinstance(rv, dict):
                    continue
                a_s = _safe_float(rv.get("a"))
                b_s = _safe_float(rv.get("b"))
                if a_s is None or b_s is None:
                    continue
                try:
                    rk_i = int(float(rk))
                except (TypeError, ValueError):
                    continue
                saved_rt_fits[rk_i] = rv
            if saved_rt_fits:
                break

    # Build exclusion depth map per well so fallback core fitting honors manual core exclusions
    excl_by_well: Dict[str, List[Tuple[float, float]]] = {}
    for ex in ctx.core_exclusions:
        if isinstance(ex, dict) and ex.get("well_name") and ex.get("depth") is not None:
            ex_d = _safe_float(ex.get("depth"))
            ex_tol = _safe_float(ex.get("tol"), 0.05) or 0.05
            if ex_d is not None:
                excl_by_well.setdefault(
                    str(ex["well_name"]).strip().lower(), []
                ).append((ex_d, ex_tol))

    # Collect paired (porosity, permeability, rt) preferring core (CPORE, CPERM), else log (poro_col, perm_col)
    pairs_by_rt: Dict[int, Tuple[List[float], List[float], str]] = {}
    for w in ctx.wells:
        if w.df.empty:
            continue
        has_core = (
            "CPORE" in w.df.columns
            and "CPERM" in w.df.columns
            and w.df["CPORE"].notna().sum() >= 3
            and w.df["CPERM"].notna().sum() >= 3
        )
        p_c = "CPORE" if has_core else w.poro_col
        k_c = "CPERM" if has_core else w.perm_col
        src_lbl = "CORE_PLUGS" if has_core else "LOG_CALIBRATED"
        if not p_c or not k_c or p_c not in w.df.columns or k_c not in w.df.columns:
            continue

        p_arr = pd.to_numeric(w.df[p_c], errors="coerce").to_numpy(dtype=float)
        p_arr = np.where(p_arr > 1.0, p_arr / 100.0, p_arr)
        k_arr = pd.to_numeric(w.df[k_c], errors="coerce").to_numpy(dtype=float)
        rt_arr = (
            pd.to_numeric(w.df[w.rock_flag_col], errors="coerce")
            .round()
            .to_numpy(dtype=float)
            if w.rock_flag_col and w.rock_flag_col in w.df.columns
            else np.ones(len(w.df), dtype=float)
        )
        valid = (
            np.isfinite(p_arr)
            & np.isfinite(k_arr)
            & (p_arr > 0.005)
            & (k_arr > 0)
            & np.isfinite(rt_arr)
        )
        # Apply core plug exclusions when fitting from core plugs
        w_excls = excl_by_well.get(w.name.strip().lower(), [])
        if has_core and w_excls and "DEPTH" in w.df.columns:
            d_arr = pd.to_numeric(w.df["DEPTH"], errors="coerce").to_numpy(dtype=float)
            for ex_d, ex_tol in w_excls:
                valid = valid & (
                    ~(np.isfinite(d_arr) & (np.abs(d_arr - ex_d) <= ex_tol))
                )

        for pv, kv, rtv in zip(p_arr[valid], k_arr[valid], rt_arr[valid], strict=False):
            rti = int(rtv)
            if rti <= 0:
                continue
            if rti not in pairs_by_rt:
                pairs_by_rt[rti] = ([], [], src_lbl)
            pairs_by_rt[rti][0].append(float(pv))
            pairs_by_rt[rti][1].append(float(kv))

    k_phi_rows: List[Dict[str, Any]] = []
    for _, rrow in rt_satnum_df.iterrows():
        rt = int(rrow["STATIC_RT"])
        sn = int(rrow["SATNUM"])
        kv_kh = _safe_float(rrow.get("KV_KH_RATIO"))

        p_list, k_list, fit_src = pairs_by_rt.get(rt, ([], [], "UNSPECIFIED"))
        a_val: Optional[float] = None
        b_val: Optional[float] = None
        r2_val: Optional[float] = None
        rmse_val: Optional[float] = None
        rt_eq_type = eq_type
        n_fit_samples = int(len(p_list))

        if rt in saved_rt_fits:
            sf = saved_rt_fits[rt]
            a_val = _safe_float(sf.get("a"))
            b_val = _safe_float(sf.get("b"))
            r2_val = _safe_float(sf.get("r2") or sf.get("r_squared"))
            rmse_val = _safe_float(sf.get("rmse") or sf.get("rmse_log10"))
            n_saved = sf.get("n") or sf.get("n_samples")
            if n_saved is not None:
                try:
                    n_fit_samples = int(n_saved)
                except (TypeError, ValueError):
                    pass
            sf_eq = str(sf.get("equation_type") or eq_type).strip().lower()
            if sf_eq in ("semilog", "exponential", "semilog_exp"):
                rt_eq_type = "semilog_exp"
            else:
                rt_eq_type = "power_law"
            fit_src = "SAVED_PERM_TRANSFORM"
        elif len(p_list) >= 3:
            try:
                p_np = np.asarray(p_list, dtype=float)
                k_np = np.asarray(k_list, dtype=float)
                a_f, b_f = fit_poroperm_curve(p_np, k_np, equation_type=rt_eq_type)
                a_val, b_val = float(a_f), float(b_f)
                log_k = np.log10(k_np)
                if rt_eq_type == "semilog_exp":
                    k_pred = np.maximum(a_val * np.power(10.0, b_val * p_np), 1e-9)
                else:
                    k_pred = np.maximum(a_val * np.power(p_np, b_val), 1e-9)
                log_p = np.log10(k_pred)
                ss_res = float(np.sum((log_k - log_p) ** 2))
                ss_tot = float(np.sum((log_k - np.mean(log_k)) ** 2))
                r2_val = (
                    round(float(1.0 - ss_res / ss_tot), 4) if ss_tot > 1e-12 else None
                )
                rmse_val = round(float(np.sqrt(np.mean((log_k - log_p) ** 2))), 4)
            except Exception as exc:
                logger.debug(f"k-phi fit skipped for RT {rt}: {exc}")

        if rt_eq_type == "semilog_exp":
            formula = (
                f"k = {a_val:.4g} * 10^({b_val:.4g} * {ctx.primary_poro_name})"
                if a_val is not None and b_val is not None
                else f"k = a * 10^(b * {ctx.primary_poro_name})"
            )
        else:
            formula = (
                f"k = {a_val:.4g} * {ctx.primary_poro_name}^({b_val:.4g})"
                if a_val is not None and b_val is not None
                else f"k = a * {ctx.primary_poro_name}^b"
            )

        k_phi_rows.append(
            {
                "STATIC_RT": rt,
                "SATNUM": sn,
                "EQUATION_TYPE": rt_eq_type,
                "FORMULA": formula,
                "A": round(a_val, 6) if a_val is not None else None,
                "B": round(b_val, 6) if b_val is not None else None,
                "R2": round(r2_val, 4) if r2_val is not None else None,
                "RMSE_LOG10": round(rmse_val, 4) if rmse_val is not None else None,
                "N_SAMPLES": n_fit_samples,
                "DATA_SOURCE": fit_src,
                "STRESS_CORRECTION_FACTOR": stress_factor,
                "KLINKENBERG_LINEAGE": bool(stress_ratios),
                "KV_KH_RATIO": round(kv_kh, 4) if kv_kh is not None else None,
                "PORO_BASIS": ctx.primary_poro_name,
            }
        )

    # Build ROCK compressibility table (user config > SCAL compaction_coeff > Hall/Newman correlation)
    p_ref_default = (
        float(np.nanmedian(equil_df["DATUM_PRESSURE"]))
        if not equil_df.empty
        and "DATUM_PRESSURE" in equil_df.columns
        and equil_df["DATUM_PRESSURE"].notna().any()
        else float(ctx.units.pressure_from_psi(3000.0) or 3000.0)
    )
    user_rock = ctx.deliverables_config.get("rock_compressibility")
    rock_rows: List[Dict[str, Any]] = []
    if isinstance(user_rock, list) and user_rock:
        for idx, rec in enumerate(user_rock, start=1):
            if not isinstance(rec, dict):
                continue
            cr_in = (
                _safe_float(rec.get("cr") or rec.get("cr_inv_psi"), 4.5e-6) or 4.5e-6
            )
            cr_uom = str(rec.get("cr_uom") or "1/psi").strip().lower()
            cr_inv_psi = cr_in * PSI_TO_BAR if "bar" in cr_uom else cr_in
            cr_out = float(
                ctx.units.compressibility_from_inv_psi(cr_inv_psi) or cr_inv_psi
            )

            pref_in = _safe_float(rec.get("p_ref"))
            pref_uom = str(rec.get("p_ref_uom") or ctx.units.pressure_unit)
            if pref_in is not None:
                pref_psi = float(
                    ctx.units.pressure_to_psi(pref_in, source_unit=pref_uom) or pref_in
                )
                pref_out = float(ctx.units.pressure_from_psi(pref_psi) or pref_psi)
            else:
                pref_out = p_ref_default

            rock_rows.append(
                {
                    "ROCKNUM": int(rec.get("rocknum") or idx),
                    "ROCK_LABEL": str(rec.get("label") or f"ROCKNUM_{idx}"),
                    "P_REF": round(pref_out, 2),
                    "CR": float(f"{cr_out:.6E}"),
                    "SOURCE": str(rec.get("source") or "USER_LAB_CORE"),
                    "METHOD": str(rec.get("method") or "Triaxial / Hydrostatic Core"),
                    "PRESSURE_UOM": ctx.units.pressure_unit,
                    "CR_UOM": ctx.units.compressibility_unit,
                }
            )
    else:
        # Check if any well config persisted a SCAL compaction_coeff
        saved_cr = None
        for w in ctx.wells:
            cand = _safe_float(w.config.get("compaction_coeff"))
            if cand is not None and cand > 0:
                saved_cr = cand
                break

        poro_col_rt = f"MEAN_{ctx.primary_poro_name}"
        mean_phi_all = (
            float(np.nanmean(rt_satnum_df[poro_col_rt]))
            if poro_col_rt in rt_satnum_df.columns
            and rt_satnum_df[poro_col_rt].notna().any()
            else 0.18
        )
        if saved_cr is not None:
            cr_out = float(ctx.units.compressibility_from_inv_psi(saved_cr) or saved_cr)
            rock_rows.append(
                {
                    "ROCKNUM": 1,
                    "ROCK_LABEL": "FIELD_DEFAULT",
                    "P_REF": round(p_ref_default, 2),
                    "CR": float(f"{cr_out:.6E}"),
                    "SOURCE": "SCAL_COMPACTION_COEFF",
                    "METHOD": "Well SCAL overburden compaction_coeff",
                    "PRESSURE_UOM": ctx.units.pressure_unit,
                    "CR_UOM": ctx.units.compressibility_unit,
                }
            )
        else:
            est = estimate_rock_compressibility(
                mean_phi_all, lithology="sandstone", method="newman"
            )
            cr_out = float(
                ctx.units.compressibility_from_inv_psi(est["cr_inv_psi"])
                or est["cr_inv_psi"]
            )
            rock_rows.append(
                {
                    "ROCKNUM": 1,
                    "ROCK_LABEL": "FIELD_DEFAULT",
                    "P_REF": round(p_ref_default, 2),
                    "CR": float(f"{cr_out:.6E}"),
                    "SOURCE": est["source"],
                    "METHOD": est["method"],
                    "PRESSURE_UOM": ctx.units.pressure_unit,
                    "CR_UOM": ctx.units.compressibility_unit,
                }
            )

    return pd.DataFrame(k_phi_rows), pd.DataFrame(rock_rows)


def build_kh_reconciliation_table(
    ctx: DeliverablesContext,
) -> pd.DataFrame:
    """Reconcile `kh_Log`, `kh_Core` (matched over cored span), `kh_MDT`, and optional `kh_DST`."""
    user_dst = ctx.deliverables_config.get("dst_well_tests") or []
    dst_list = (
        [d for d in user_dst if isinstance(d, dict)]
        if isinstance(user_dst, list)
        else []
    )

    rows: List[Dict[str, Any]] = []

    def _diagnose_multiplier(mult: Optional[float]) -> str:
        if mult is None or not np.isfinite(mult):
            return "No DST/PTA kh provided; log vs. core/MDT check only."
        if mult > 2.0:
            return (
                f"kh_DST is {mult:.2f}x kh_Log (>2.0x): suggests open natural fractures, "
                "vugs, or thin super-k streaks not resolved by wireline logs."
            )
        if mult < 0.5:
            return (
                f"kh_DST is {mult:.2f}x kh_Log (<0.5x): suggests formation damage/skin, "
                "unresolved thin-bed laminations, overburden stress reduction, or relative-perm (kro < 1) effect."
            )
        return f"kh_DST / kh_Log = {mult:.2f}x: dynamically consistent within 0.5x-2.0x band."

    def _integrate_kh(
        depths: np.ndarray, tvd: Optional[np.ndarray], k_vals: np.ndarray, scale: float
    ) -> float:
        valid = np.isfinite(depths) & np.isfinite(k_vals) & (k_vals > 0)
        if np.sum(valid) < 2:
            return 0.0
        z_arr = (
            tvd[valid]
            if (tvd is not None and np.isfinite(tvd[valid]).all())
            else depths[valid]
        )
        dz = np.abs(np.diff(z_arr))
        step = float(np.median(dz[dz > 0])) if np.any(dz > 0) else 0.5
        h = np.empty_like(z_arr)
        h[0] = dz[0] if dz[0] > 0 else step
        h[1:] = np.where(dz > 0, dz, step)
        return float(np.sum(k_vals[valid] * h * scale))

    for w in ctx.wells:
        if w.df.empty or "DEPTH" not in w.df.columns or not w.perm_col:
            continue
        df = w.df.sort_values("DEPTH").reset_index(drop=True)
        scale = ctx.units.depth_scale_from(w.depth_uom)
        depths = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
        tvd = (
            pd.to_numeric(df["TVD"], errors="coerce").to_numpy(dtype=float)
            if "TVD" in df.columns and df["TVD"].notna().sum() >= 2
            else None
        )
        k_log = pd.to_numeric(df[w.perm_col], errors="coerce").to_numpy(dtype=float)
        zones = (
            df["ZONES"].fillna("UNZONED").astype(str).to_numpy()
            if "ZONES" in df.columns and df["ZONES"].notna().any()
            else np.array(["ALL"] * len(df))
        )

        # Core plugs (from CPORE/CPERM curve or core_data dict)
        c_depths_l: List[float] = []
        c_perms_l: List[float] = []
        if "CPERM" in df.columns and df["CPERM"].notna().sum() >= 2:
            cm = df["CPERM"].notna()
            c_depths_l = pd.to_numeric(df.loc[cm, "DEPTH"], errors="coerce").tolist()
            c_perms_l = pd.to_numeric(df.loc[cm, "CPERM"], errors="coerce").tolist()
        elif w.core_data:
            for _, s_info in w.core_data.items():
                sd = _safe_float(s_info.get("depth"))
                mdf = s_info.get("measurements")
                if sd is not None and isinstance(mdf, pd.DataFrame) and not mdf.empty:
                    pcol = "property" if "property" in mdf.columns else "property_name"
                    kr = mdf[
                        mdf[pcol].astype(str).str.upper().isin(["CPERM", "PERM", "K"])
                    ]
                    if not kr.empty:
                        kv = _safe_float(kr["value"].iloc[0])
                        if kv is not None and kv > 0:
                            c_depths_l.append(sd)
                            c_perms_l.append(kv)

        c_depths = np.asarray(c_depths_l, dtype=float)
        c_perms = np.asarray(c_perms_l, dtype=float)
        if c_depths.size > 1:
            ord_c = np.argsort(c_depths)
            c_depths, c_perms = c_depths[ord_c], c_perms[ord_c]

        # MDT permeability points
        mdt_df = w.pressure_tests
        has_mdt_k = (
            not mdt_df.empty
            and "depth" in mdt_df.columns
            and "permeability" in mdt_df.columns
            and mdt_df["permeability"].notna().any()
        )

        # 1. Zonal reconciliation rows
        for z_name in pd.unique(zones):
            zm = zones == z_name
            if np.sum(zm) < 2:
                continue
            z_top = float(np.nanmin(depths[zm]))
            z_bot = float(np.nanmax(depths[zm]))
            kh_log_tot = _integrate_kh(
                depths[zm], tvd[zm] if tvd is not None else None, k_log[zm], scale
            )

            # Apples-to-apples cored span inside this zone
            kh_core: Optional[float] = None
            kh_log_cored: Optional[float] = None
            c_in_z = (c_depths >= z_top) & (c_depths <= z_bot)
            if np.sum(c_in_z) >= 2:
                cd_z = c_depths[c_in_z]
                ck_z = c_perms[c_in_z]
                kh_core = _integrate_kh(cd_z, None, ck_z, scale)
                cm_log = zm & (depths >= cd_z.min()) & (depths <= cd_z.max())
                kh_log_cored = _integrate_kh(
                    depths[cm_log],
                    tvd[cm_log] if tvd is not None else None,
                    k_log[cm_log],
                    scale,
                )

            kh_mdt: Optional[float] = None
            if has_mdt_k:
                m_sub = mdt_df[
                    (pd.to_numeric(mdt_df["depth"], errors="coerce") >= z_top)
                    & (pd.to_numeric(mdt_df["depth"], errors="coerce") <= z_bot)
                ]
                m_k = pd.to_numeric(m_sub["permeability"], errors="coerce").dropna()
                if not m_k.empty:
                    z_thick = float(
                        (tvd[zm].max() - tvd[zm].min())
                        if tvd is not None
                        else (z_bot - z_top)
                    )
                    kh_mdt = float(
                        geom_upscale(m_k.to_numpy(dtype=float))
                        * max(z_thick, 0.0)
                        * scale
                    )

            # Match any user-entered DST overlapping this well & zone (deliverables_config)
            # or fall back to DB perforations with DST attributes (SSOT dst_calibration).
            kh_dst: Optional[float] = None
            dst_remark = ""
            for d_rec in dst_list:
                if str(d_rec.get("well_name") or "").strip().lower() != w.name.lower():
                    continue
                d_top = _safe_float(d_rec.get("top_md"))
                d_bot = _safe_float(d_rec.get("bottom_md"))
                d_int = str(d_rec.get("interval") or d_rec.get("zone") or "").strip()
                overlaps = (d_int and d_int.lower() == str(z_name).lower()) or (
                    d_top is not None
                    and d_bot is not None
                    and d_top <= z_bot
                    and d_bot >= z_top
                )
                if overlaps:
                    raw_kh = _safe_float(d_rec.get("kh_dst"))
                    if raw_kh is not None:
                        kh_uom = (
                            str(d_rec.get("kh_uom") or ctx.units.kh_unit)
                            .strip()
                            .lower()
                        )
                        if (
                            ctx.units.kh_unit == "mD.ft"
                            and "m" in kh_uom
                            and "ft" not in kh_uom
                        ):
                            raw_kh *= 1.0 / 0.3048
                        elif ctx.units.kh_unit == "mD.m" and "ft" in kh_uom:
                            raw_kh *= 0.3048
                        kh_dst = float(raw_kh)
                        dst_remark = str(d_rec.get("remarks") or "")
                        break

            if (
                kh_dst is None
                and isinstance(w.perforations, pd.DataFrame)
                and not w.perforations.empty
            ):
                from quick_pp.dst_calibration import (
                    EXCLUDED_QUALITIES,
                    _merge_group_dst_fields,
                    group_perf_tests,
                    resolve_dst_kh,
                )

                perf_groups = group_perf_tests(
                    w.perforations.to_dict(orient="records"),
                    require_dst_data=True,
                )
                for p_grp in perf_groups:
                    p_top = min(float(r["top"]) for r in p_grp)
                    p_bot = max(float(r["bottom"]) for r in p_grp)
                    if p_top <= z_bot and p_bot >= z_top:
                        merged_p, _ = _merge_group_dst_fields(p_grp)
                        qual = (
                            str(merged_p.get("test_quality") or "VALID").strip().upper()
                        )
                        if qual in EXCLUDED_QUALITIES:
                            continue
                        resolved = resolve_dst_kh(merged_p)
                        if resolved["kh_dst"] is not None:
                            raw_kh_m = float(resolved["kh_dst"])
                            kh_dst = (
                                raw_kh_m / 0.3048
                                if ctx.units.kh_unit == "mD.ft"
                                else raw_kh_m
                            )
                            src = resolved["kh_source"] or "DB_PERF"
                            dst_remark = f"From DB perforation test ({src}; absolute log k_abs vs effective DST kh)."
                            break

            mult = (
                round(kh_dst / kh_log_tot, 3)
                if kh_dst is not None and kh_log_tot > 1e-6
                else None
            )
            core_ratio = (
                round(kh_core / kh_log_cored, 3)
                if kh_core is not None
                and kh_log_cored is not None
                and kh_log_cored > 1e-6
                else None
            )

            rows.append(
                {
                    "WELL_NAME": w.name,
                    "INTERVAL": str(z_name),
                    "TOP_MD": round(z_top * scale, 2),
                    "BASE_MD": round(z_bot * scale, 2),
                    "KH_LOG": round(kh_log_tot, 2),
                    "KH_LOG_CORED_SPAN": round(kh_log_cored, 2)
                    if kh_log_cored is not None
                    else np.nan,
                    "KH_CORE": round(kh_core, 2) if kh_core is not None else np.nan,
                    "CORE_TO_LOG_RATIO": core_ratio
                    if core_ratio is not None
                    else np.nan,
                    "KH_MDT": round(kh_mdt, 2) if kh_mdt is not None else np.nan,
                    "KH_DST": round(kh_dst, 2) if kh_dst is not None else np.nan,
                    "DST_TO_LOG_MULTIPLIER": mult if mult is not None else np.nan,
                    "KH_UOM": ctx.units.kh_unit,
                    "DIAGNOSTIC_NOTE": dst_remark or _diagnose_multiplier(mult),
                }
            )

    return pd.DataFrame(rows)


def build_dynamic_model_deliverables(
    ctx: DeliverablesContext,
    shf_df: pd.DataFrame,
) -> DynamicDeliverablesBundle:
    """Orchestrate all Dynamic Model (Reservoir Engineer) deliverables from the SSOT context."""
    satnum_map, rt_satnum_df = build_rt_to_satnum_mapping(ctx)
    rf = build_rock_fluid_tables(ctx, satnum_map, rt_satnum_df, shf_df)
    equil_df = build_equil_and_contacts_table(ctx, rf["endpoints_df"])
    k_phi_df, rock_comp_df = build_k_phi_and_rock_comp(
        ctx, satnum_map, rt_satnum_df, equil_df
    )
    kh_recon_df = build_kh_reconciliation_table(ctx)

    banner = ctx.basis_contract_banner
    swof_inc = format_swof_inc(
        rf["swof_by_satnum"], ctx.units, banner, rf["satnum_metadata"]
    )
    sgof_inc = format_sgof_inc(
        rf["sgof_by_satnum"], ctx.units, banner, rf["satnum_metadata"]
    )
    three_p_inc = format_swfn_sgfn_sof3_inc(
        rf["three_phase_by_satnum"], ctx.units, banner
    )
    jfunc_inc = format_jfunc_inc(
        rf["jfunc_by_satnum"],
        rf["swof_by_satnum"],
        ift_ow=rf["ift_cos_ow"],
        ift_og=rf["ift_cos_og"],
        units=ctx.units,
        basis_banner=banner,
    )
    endscale_inc = format_endscale_inc(rf["endpoints_df"], ctx.units, banner)
    equil_inc = format_equil_inc(equil_df, ctx.units, banner)
    rock_inc = format_rock_inc(rock_comp_df, ctx.units, banner)
    swof_low_inc = (
        format_swof_inc(
            rf["swof_low_by_satnum"], ctx.units, banner, rf["satnum_metadata"]
        )
        if rf.get("swof_low_by_satnum")
        else ""
    )
    swof_high_inc = (
        format_swof_inc(
            rf["swof_high_by_satnum"], ctx.units, banner, rf["satnum_metadata"]
        )
        if rf.get("swof_high_by_satnum")
        else ""
    )
    sgof_low_inc = (
        format_sgof_inc(
            rf["sgof_low_by_satnum"], ctx.units, banner, rf["satnum_metadata"]
        )
        if rf.get("sgof_low_by_satnum")
        else ""
    )
    sgof_high_inc = (
        format_sgof_inc(
            rf["sgof_high_by_satnum"], ctx.units, banner, rf["satnum_metadata"]
        )
        if rf.get("sgof_high_by_satnum")
        else ""
    )
    ehystr_inc = (
        format_ehystr_inc(
            ctx.units, banner, land_c=float(rf.get("hysteresis_land_c", 1.5))
        )
        if rf["has_imbibition"]
        else ""
    )

    cmg_rf_inc = format_cmg_swt_slt(
        rf["swof_by_satnum"], rf["sgof_by_satnum"], ctx.units, banner
    )
    cmg_rock_inc = format_cmg_rock(rock_comp_df, ctx.units, banner)

    return DynamicDeliverablesBundle(
        satnum_map=satnum_map,
        rt_satnum_df=rt_satnum_df,
        swof_by_satnum=rf["swof_by_satnum"],
        sgof_by_satnum=rf["sgof_by_satnum"],
        three_phase_by_satnum=rf["three_phase_by_satnum"],
        jfunc_by_satnum=rf["jfunc_by_satnum"],
        satnum_metadata=rf["satnum_metadata"],
        endpoints_df=rf["endpoints_df"],
        equil_df=equil_df,
        k_phi_df=k_phi_df,
        rock_comp_df=rock_comp_df,
        kh_reconciliation_df=kh_recon_df,
        scal_basis_status=rf["scal_basis_status"],
        scal_basis_notes=rf["scal_basis_notes"],
        has_imbibition=rf["has_imbibition"],
        eclipse_swof_inc=swof_inc,
        eclipse_sgof_inc=sgof_inc,
        eclipse_swof_low_inc=swof_low_inc,
        eclipse_swof_high_inc=swof_high_inc,
        eclipse_sgof_low_inc=sgof_low_inc,
        eclipse_sgof_high_inc=sgof_high_inc,
        eclipse_three_phase_inc=three_p_inc,
        eclipse_jfunc_inc=jfunc_inc,
        eclipse_endscale_inc=endscale_inc,
        eclipse_equil_inc=equil_inc,
        eclipse_rock_inc=rock_inc,
        eclipse_ehystr_inc=ehystr_inc,
        cmg_rockfluid_inc=cmg_rf_inc,
        cmg_rock_inc=cmg_rock_inc,
    )
