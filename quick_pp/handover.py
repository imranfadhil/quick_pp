"""Petrophysical Handover Package Builder for Techlog, Geolog, IP, and Petrel.

Generates a structured, zero-friction `.zip` archive (or directory) containing:
- Continuous evaluated well logs in LAS 2.0 with embedded `~Parameter` CPI settings
- Multi-well Formation Tops & Fluid Contacts (with interpolated TVD where available)
- Multi-well Deviation Surveys
- Discrete Core RCA point tables (wide CSV, long CSV, and discrete `*_RCA.las` point-sets)
- Formation Pressure Tests (MDT/RFT)
- SCAL Capillary Pressure & Relative Permeability tables + Eclipse/Intersect `SWOF` `.inc` deck
- PRMS/SEC Zonal Reservoir Summary table & Multi-Tab Master Excel Workbook (`.xlsx`)
- Ready-to-run `import_to_techlog.py` and `import_to_geolog.tcl` automation scripts
"""

import concurrent.futures
import datetime
import io
import json
import os
import re
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from quick_pp import __version__ as quick_pp_version
from quick_pp import logger
from quick_pp.config import Config
from quick_pp.deliverables.context import (
    DeliverablesOptions,
    resolve_deliverables_context,
)
from quick_pp.deliverables.dynamic_model import (
    build_dynamic_model_deliverables,
    build_rt_to_satnum_mapping,
)
from quick_pp.deliverables.formats.excel import (
    build_dynamic_workbook_bytes,
    build_prms_workbook_bytes,
    build_static_workbook_bytes,
    build_styled_workbook_bytes,
)
from quick_pp.deliverables.formats.petrel import (
    format_petrel_well_heads_ascii,
    format_petrel_well_tops_ascii,
    generate_petrel_import_guide_md,
)
from quick_pp.deliverables.resource_assessment import (
    build_resource_assessment_deliverables,
)
from quick_pp.deliverables.static_model import (
    build_core_calibration_audit,
    build_static_model_deliverables,
    condition_curves_for_geomodel,
    select_clean_cpi_columns,
)
from quick_pp.deliverables.uncertainty_matrix import (
    build_petrophysical_uncertainty_matrix,
)
from quick_pp.deliverables.validators import run_preflight_validation
from quick_pp.las_handler import (
    _las_header_to_dataframe,
    _sanitize_json_value,
    export_to_las_string,
    extract_las_metadata,
    extract_well_df_elevation,
    fast_read_las,
)
from quick_pp.ressum import calc_reservoir_summary
from quick_pp.scal import generate_swof_table
from quick_pp.utils import interpolate_tvd_on_md, survey_tvd_stations


def build_osdu_provenance_manifest(
    manifest_data: Dict[str, Any],
    *,
    calc_runs: Optional[Sequence[Dict[str, Any]]] = None,
    artifact_hashes: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Build an OSDU-compatible provenance & SHA-256 checksum manifest block
    embedding ``CalcRun`` lineage IDs and parameter hashes for handover auditing.
    """
    import hashlib

    canonical_json = json.dumps(
        {k: v for k, v in manifest_data.items() if k != "osdu_provenance"},
        sort_keys=True,
        default=str,
    ).encode("utf-8")
    manifest_sha256 = hashlib.sha256(canonical_json).hexdigest()

    run_refs: List[Dict[str, Any]] = []
    for r in calc_runs or ():
        if not isinstance(r, dict):
            continue
        run_refs.append(
            {
                "run_id": r.get("run_id"),
                "module": r.get("module"),
                "method": r.get("method"),
                "triggered_by": r.get("triggered_by"),
                "ts_utc": r.get("ts_utc"),
                "code_version": r.get("code_version"),
                "git_sha": r.get("git_sha"),
                "input_curve_hashes": r.get("input_curve_hashes") or {},
                "output_curve_names": r.get("output_curve_names") or [],
            }
        )

    return {
        "schema_kind": "osdu:wks:dataset--File.Generic:1.0.0",
        "manifest_sha256": manifest_sha256,
        "calc_run_count": len(run_refs),
        "calc_runs": run_refs,
        "artifact_hashes": dict(artifact_hashes or {}),
    }


def _sanitize_name(name: str) -> str:
    """Sanitize a project or well name for safe filesystem paths."""
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", str(name or "export").strip())
    return cleaned or "export"


# Package types whose LAS curves are authoritative on re-import: a differing curve of the
# same name replaces the stored one instead of being appended as CURVE_1.
TYPED_PACKAGE_PROFILES = ("project_archive", "interpretation")

PACKAGE_ROOT_SUFFIX = {
    "static_model": "Static_Model",
    "dynamic_model": "Dynamic_Model",
    "resource_assessment": "PRMS_Resource_Assessment",
    "project_archive": "Project_Archive",
    "interpretation": "Interpretation",
}

# Acquired (raw) log measurements, by canonical mnemonic and vendor alias. Used to keep
# them out of the Interpretation Package. Anything not listed is treated as interpreted.
_INTERPRETATION_REFERENCE_CURVES = frozenset(
    {"DEPTH", "TVD", "TVDSS", "ZONES", "ZONE", "ZONE_ID"}
)
_RAW_LOG_MNEMONICS = frozenset(
    {
        m.upper()
        for target, aliases in Config.MNEMONIC_ALIASES.items()
        if target != "DEPTH"
        for m in (target, *aliases)
    }
    | {
        m.upper()
        for target in ("RM", "RS")
        for m in (target, *Config.CANONICAL_CURVE_ALIASES.get(target, ()))
    }
    | {
        "POTA",
        "THOR",
        "URAN",
        "SGR",
        "CGR",
        "TEN",
        "TENS",
        "TEMP",
        "MTEMP",
        "HTEN",
        "DEVI",
        "AZIM",
        "HAZI",
        "RB",
        "SPEED",
        "CS",
        "MRES",
        "MTEM",
        "DTST",
        "WELL_NAME",
        "UWI",
    }
)


def _is_raw_log_mnemonic(col: Any) -> bool:
    up = str(col).strip().upper()
    if up in _RAW_LOG_MNEMONICS:
        return True
    # Suffixed duplicates of raw curves (GR_1, RHOB:2) and merged ancillary point data
    base = re.sub(r"(_\d+|:\d+)$", "", up)
    return base in _RAW_LOG_MNEMONICS or up.startswith(("PRESSURE_", "CORE_"))


def select_interpretation_columns(df: pd.DataFrame) -> List[str]:
    """Return the interpreted (computed) curves of ``df`` plus depth/zone reference curves."""
    if df is None or df.empty:
        return []
    return [
        c
        for c in df.columns
        if str(c).strip().upper() in _INTERPRETATION_REFERENCE_CURVES
        or not _is_raw_log_mnemonic(c)
    ]


def _interpolate_tvd(
    md_values: np.ndarray,
    well_df: Optional[pd.DataFrame],
    surveys_df: Optional[pd.DataFrame],
) -> np.ndarray:
    """Interpolate TVD at given MD depths using the well's TVD curve or survey table."""
    if len(md_values) == 0:
        return np.array([], dtype=float)

    # 1. Try TVD curve from well_df
    if (
        well_df is not None
        and not well_df.empty
        and "DEPTH" in well_df.columns
        and "TVD" in well_df.columns
    ):
        sub = (
            well_df[["DEPTH", "TVD"]]
            .dropna()
            .sort_values("DEPTH")
            .drop_duplicates(subset=["DEPTH"], keep="last")
        )
        if len(sub) >= 2:
            return interpolate_tvd_on_md(
                md_values,
                sub["DEPTH"].to_numpy(dtype=float),
                sub["TVD"].to_numpy(dtype=float),
            )

    # 2. Minimum curvature on the survey table (shared rules in quick_pp.utils)
    if (
        surveys_df is not None
        and not surveys_df.empty
        and all(c in surveys_df.columns for c in ("md", "inc", "azim"))
        and len(surveys_df) >= 2
    ):
        try:
            mds, tvds, incs = survey_tvd_stations(
                surveys_df["md"], surveys_df["inc"], surveys_df["azim"]
            )
            if len(mds) >= 2:
                return interpolate_tvd_on_md(md_values, mds, tvds, incs)
        except Exception:
            pass

    # 3. Default fallback: assume vertical (TVD == MD)
    return np.asarray(md_values, dtype=float).copy()


def _assign_zones_from_tops(depths: np.ndarray, tops_df: pd.DataFrame) -> List[str]:
    """Assign formation top zone labels to a depth array (vectorized with np.searchsorted)."""
    if len(depths) == 0:
        return []
    if tops_df is None or tops_df.empty or "depth" not in tops_df.columns:
        return ["UNZONED"] * len(depths)

    sorted_tops = tops_df.dropna(subset=["depth"]).sort_values("depth")
    if sorted_tops.empty:
        return ["UNZONED"] * len(depths)

    top_depths = sorted_tops["depth"].to_numpy(dtype=float)
    top_names = sorted_tops["name"].astype(str).str.strip().to_numpy()
    idx_arr = np.searchsorted(top_depths, depths, side="right")
    names_with_unzoned = np.array(["UNZONED"] + list(top_names))
    return names_with_unzoned[idx_arr].tolist()


def _compute_well_zonal_summary(
    well_name: str,
    well_df: pd.DataFrame,
    tops_df: pd.DataFrame,
    cutoffs: Optional[Dict[str, float]] = None,
    poro_sat_basis: str = "auto",
) -> pd.DataFrame:
    """Compute zonal reservoir summary for a well if CPI curves are present.

    Honors TVD-based true vertical thickness (TVT) when `TVD` is available, prefers
    core-calibrated `PERM_TRANS` over empirical `PERM`, and aligns porosity/saturation
    pairs (`PHIE`/`SWE` vs. `PHIT`/`SWT`) to the active basis contract.
    """
    if well_df is None or well_df.empty or "DEPTH" not in well_df.columns:
        return pd.DataFrame()

    df = well_df.sort_values("DEPTH").reset_index(drop=True)
    depths = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
    # Prefer TVD over TVDSS for True Vertical Thickness (TVT) integration
    tvd_arr: Optional[np.ndarray] = None
    thickness_basis = "MD"
    for tvd_cand in ("TVD", "TVDSS"):
        if tvd_cand in df.columns:
            cand_arr = pd.to_numeric(df[tvd_cand], errors="coerce").to_numpy(
                dtype=float
            )
            finite_c = cand_arr[np.isfinite(cand_arr)]
            if finite_c.size >= 2 and float(finite_c.max() - finite_c.min()) > 0:
                tvd_arr = cand_arr
                thickness_basis = "TVT"
                break

    # Resolve VSHALE / VCLAY, PHIE/PHIT, SWE/SWT, PERM_TRANS/PERM
    vsh_col = next(
        (
            c
            for c in ("VSHALE", "VCLAY", "VSH_GR")
            if c in df.columns and df[c].notna().any()
        ),
        None,
    )
    basis_l = str(poro_sat_basis or "auto").strip().lower()
    has_tot_pair = (
        "PHIT" in df.columns
        and df["PHIT"].notna().any()
        and "SWT" in df.columns
        and df["SWT"].notna().any()
    )
    has_eff_pair = (
        "PHIE" in df.columns
        and df["PHIE"].notna().any()
        and "SWE" in df.columns
        and df["SWE"].notna().any()
    )
    use_eff = basis_l.startswith("eff") or (
        basis_l == "auto" and has_eff_pair and not has_tot_pair
    )

    if use_eff:
        phi_order = ("PHIE", "PHIT")
        sw_order = ("SWE", "SWT", "SW_WS", "SW_ARCHIE", "SHF")
    else:
        phi_order = ("PHIT", "PHIE")
        sw_order = ("SWT", "SWE", "SW_WS", "SW_ARCHIE", "SHF")

    phi_col = next(
        (c for c in phi_order if c in df.columns and df[c].notna().any()),
        None,
    )
    sw_col = next(
        (c for c in sw_order if c in df.columns and df[c].notna().any()),
        None,
    )
    perm_col = next(
        (
            c
            for c in ("PERM_TRANS", "PERM_TRANSFORM", "PERM")
            if c in df.columns and df[c].notna().any()
        ),
        None,
    )

    if not phi_col and not vsh_col and not sw_col:
        return pd.DataFrame()

    vsh = (
        pd.to_numeric(df[vsh_col], errors="coerce").to_numpy(dtype=float)
        if vsh_col
        else np.zeros(len(df), dtype=float)
    )
    phit = (
        pd.to_numeric(df[phi_col], errors="coerce").to_numpy(dtype=float)
        if phi_col
        else np.zeros(len(df), dtype=float)
    )
    swt = (
        pd.to_numeric(df[sw_col], errors="coerce").to_numpy(dtype=float)
        if sw_col
        else np.ones(len(df), dtype=float) * 0.5
    )
    perm = (
        pd.to_numeric(df[perm_col], errors="coerce").to_numpy(dtype=float)
        if perm_col
        else np.ones(len(df), dtype=float)
    )

    if "ZONES" in df.columns and df["ZONES"].notna().any():
        zones = (
            df["ZONES"]
            .fillna("UNZONED")
            .astype(str)
            .replace({"nan": "UNZONED", "None": "UNZONED", "": "UNZONED"})
            .to_numpy()
        )
    else:
        zones = np.asarray(_assign_zones_from_tops(depths, tops_df))

    active_cutoffs = dict(Config.RESSUM_CUTOFFS)
    if isinstance(cutoffs, dict):
        for k in ("VSHALE", "PHIT", "PHIE", "SWT", "SWE", "PERM"):
            if k in cutoffs and cutoffs[k] is not None:
                active_cutoffs[k] = float(cutoffs[k])

    try:
        res_df = calc_reservoir_summary(
            depth=depths,
            vshale=vsh,
            phit=phit,
            swt=swt,
            perm=perm,
            zones=zones,
            cutoffs=active_cutoffs,
            tvd=tvd_arr,
        )
        if not res_df.empty:
            phi_basis_name = phi_col or ("PHIE" if use_eff else "PHIT")
            sw_basis_name = sw_col or ("SWE" if use_eff else "SWT")
            basis_label = "effective" if use_eff else "total"
            vsh_cut_val = float(active_cutoffs.get("VSHALE", 0.4))
            phi_cut_val = float(
                active_cutoffs.get(phi_basis_name, active_cutoffs.get("PHIT", 0.01))
            )
            sw_cut_val = float(
                active_cutoffs.get(sw_basis_name, active_cutoffs.get("SWT", 0.9))
            )

            flag_norm = (
                res_df["flag"]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({"all": "ALL", "rock": "ROCK", "reservoir": "RES", "pay": "PAY"})
                .fillna(res_df["flag"].astype(str).str.upper())
            )
            res_df["flag"] = flag_norm
            res_df["_flag_rank"] = flag_norm.map(
                {"ALL": 0, "ROCK": 1, "RES": 2, "PAY": 3}
            ).fillna(99)
            if "top" in res_df.columns:
                res_df = res_df.sort_values(
                    ["top", "zones", "_flag_rank"],
                    kind="stable",
                ).reset_index(drop=True)
            else:
                res_df = res_df.sort_values(
                    ["zones", "_flag_rank"],
                    kind="stable",
                ).reset_index(drop=True)
            res_df = res_df.drop(columns=["_flag_rank"])

            # Null-safe zero-net handling: preserve NaN for intensive properties
            if "net" in res_df.columns:
                zero_net_mask = (
                    pd.to_numeric(res_df["net"], errors="coerce").fillna(0.0) <= 0
                )
                intensive_cols = [
                    c
                    for c in (
                        "av_phit",
                        "av_swt",
                        "av_vshale",
                        "av_perm_am",
                        "av_perm_gm",
                        "av_perm_hm",
                        "av_perm_pw",
                        "av_phit_pay",
                        "av_sw_pay",
                        "av_perm_arith_pay",
                        "av_perm_geom_pay",
                        "av_perm_harm_pay",
                        "av_perm_power_pay",
                        "kv_kh_ratio",
                    )
                    if c in res_df.columns
                ]
                if zero_net_mask.any() and intensive_cols:
                    res_df.loc[zero_net_mask, intensive_cols] = np.nan

            # Per-flag cutoffs & metadata columns (consistent with UI & CSV exports)
            vsh_cuts: List[Optional[float]] = []
            phi_cuts: List[Optional[float]] = []
            sw_cuts: List[Optional[float]] = []
            cutoffs_applied_list: List[str] = []
            for flg in res_df["flag"]:
                if flg == "ALL":
                    vsh_cuts.append(None)
                    phi_cuts.append(None)
                    sw_cuts.append(None)
                    cutoffs_applied_list.append("None")
                elif flg == "ROCK":
                    vsh_cuts.append(round(vsh_cut_val, 4))
                    phi_cuts.append(None)
                    sw_cuts.append(None)
                    cutoffs_applied_list.append(f"VSH <= {vsh_cut_val:.3g}")
                elif flg == "RES":
                    vsh_cuts.append(round(vsh_cut_val, 4))
                    phi_cuts.append(round(phi_cut_val, 4))
                    sw_cuts.append(None)
                    cutoffs_applied_list.append(
                        f"VSH <= {vsh_cut_val:.3g}, {phi_basis_name} >= {phi_cut_val:.3g}"
                    )
                elif flg == "PAY":
                    vsh_cuts.append(round(vsh_cut_val, 4))
                    phi_cuts.append(round(phi_cut_val, 4))
                    sw_cuts.append(round(sw_cut_val, 4))
                    cutoffs_applied_list.append(
                        f"VSH <= {vsh_cut_val:.3g}, "
                        f"{phi_basis_name} >= {phi_cut_val:.3g}, "
                        f"{sw_basis_name} <= {sw_cut_val:.3g}"
                    )
                else:
                    vsh_cuts.append(None)
                    phi_cuts.append(None)
                    sw_cuts.append(None)
                    cutoffs_applied_list.append("None")

            res_df["THICKNESS_BASIS"] = thickness_basis
            res_df["MD_FALLBACK"] = thickness_basis == "MD"
            res_df["PORO_SAT_BASIS"] = basis_label
            res_df["PHI_BASIS_COL"] = phi_basis_name
            res_df["SW_BASIS_COL"] = sw_basis_name
            res_df["VSH_CUT"] = vsh_cuts
            res_df["PHI_CUT"] = phi_cuts
            res_df["SW_CUT"] = sw_cuts
            res_df["CUTOFFS_APPLIED"] = cutoffs_applied_list

            # Reservoir capacity columns (PHI_H, KH)
            net_s = (
                pd.to_numeric(res_df["net"], errors="coerce").fillna(0.0)
                if "net" in res_df.columns
                else pd.Series(0.0, index=res_df.index)
            )
            phi_s = (
                pd.to_numeric(res_df["av_phit"], errors="coerce")
                if "av_phit" in res_df.columns
                else pd.Series(np.nan, index=res_df.index)
            )
            perm_s = (
                pd.to_numeric(res_df["av_perm_gm"], errors="coerce")
                if "av_perm_gm" in res_df.columns
                else pd.Series(np.nan, index=res_df.index)
            )
            res_df["PHI_H"] = (
                (net_s * phi_s).where((net_s > 0) & phi_s.notna(), 0.0).round(3)
            )
            res_df["KH"] = (
                (net_s * perm_s).where((net_s > 0) & perm_s.notna(), 0.0).round(2)
            )

            res_df.insert(0, "WELL_NAME", well_name)
        return res_df
    except Exception as e:
        logger.debug(f"Could not compute reservoir summary for well '{well_name}': {e}")
        return pd.DataFrame()


def _generate_techlog_loader_script(project_name: str, well_names: List[str]) -> str:
    """Generate a ready-to-run Techlog Python script for automatic project ingestion."""
    return f'''# -*- coding: utf-8 -*-
"""
Auto-generated Techlog Python Handover Loader for Project: {project_name}
Generated by quick_pp v{quick_pp_version}

Usage in Schlumberger / SLB Techlog:
1. Unzip the handover archive to a local folder.
2. Open Techlog -> Python Editor (or AWI Python console).
3. Run this script (or set HANDOVER_DIR below if running from outside the folder).
"""

import csv
import glob
import os

try:
    import TechlogDatabase as db
except ImportError:
    db = None
    print("Note: TechlogDatabase module not detected. Running in dry-run validation mode.")

HANDOVER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAS_DIR = os.path.join(HANDOVER_DIR, "01_well_logs_las")
TOPS_CSV = os.path.join(HANDOVER_DIR, "02_tops_and_contacts", "formation_tops.csv")
CONTACTS_CSV = os.path.join(HANDOVER_DIR, "02_tops_and_contacts", "fluid_contacts.csv")
PERFS_CSV = os.path.join(HANDOVER_DIR, "02_tops_and_contacts", "perforations.csv")
HOLE_SECTIONS_CSV = os.path.join(HANDOVER_DIR, "02_tops_and_contacts", "hole_sections.csv")
HEADERS_CSV = os.path.join(HANDOVER_DIR, "03_surveys", "well_headers_and_datum.csv")
SURVEYS_CSV = os.path.join(HANDOVER_DIR, "03_surveys", "well_surveys.csv")
RCA_LAS_DIR = os.path.join(HANDOVER_DIR, "04_core_and_pressure", "las_point_sets")
MDT_CSV = os.path.join(HANDOVER_DIR, "04_core_and_pressure", "pressure_tests_mdt.csv")

# Mapping from quick_pp curve mnemonics to standard Techlog Families & Units
TECHLOG_FAMILY_MAP = {{
    "DEPTH": ("Measured Depth", "m"),
    "TVD": ("True Vertical Depth", "m"),
    "TVDSS": ("True Vertical Depth Sub-Sea", "m"),
    "CALI": ("Caliper", "in"),
    "BS": ("Bit Size", "in"),
    "GR": ("Gamma Ray", "GAPI"),
    "GR_NORM": ("Gamma Ray", "GAPI"),
    "GR_ENV_CORR": ("Gamma Ray", "GAPI"),
    "RT": ("True Resistivity", "ohm.m"),
    "RT_ENV_CORR": ("True Resistivity", "ohm.m"),
    "NPHI": ("Neutron Porosity", "v/v"),
    "NPHI_NORM": ("Neutron Porosity", "v/v"),
    "NPHI_ENV_CORR": ("Neutron Porosity", "v/v"),
    "NPHI_NEU_CORR": ("Neutron Porosity", "v/v"),
    "RHOB": ("Bulk Density", "g/cc"),
    "RHOB_NORM": ("Bulk Density", "g/cc"),
    "RHOB_ENV_CORR": ("Bulk Density", "g/cc"),
    "RHOB_DEN_CORR": ("Bulk Density", "g/cc"),
    "DRHO": ("Bulk Density Correction", "g/cc"),
    "PEF": ("Photoelectric Factor", "b/e"),
    "DTC": ("Compressional Slowness", "us/ft"),
    "DTS": ("Shear Slowness", "us/ft"),
    "NPHI_HC": ("Neutron Porosity", "v/v"),
    "RHOB_HC": ("Bulk Density", "g/cc"),
    "HC_FLAG": ("Hydrocarbon Flag", "unitless"),
    "VSAND": ("Volume Sand", "v/v"),
    "VSILT": ("Volume Silt", "v/v"),
    "VCLAY": ("Volume Clay", "v/v"),
    "VSHALE": ("Shale Volume", "v/v"),
    "VSH_GR": ("Shale Volume", "v/v"),
    "VDL": ("Porosity Difference", "v/v"),
    "VCALC": ("Volume Calcite", "v/v"),
    "VDOLO": ("Volume Dolomite", "v/v"),
    "VKAOL": ("Volume Kaolinite", "v/v"),
    "VFELD": ("Volume Feldspar", "v/v"),
    "VANHY": ("Volume Anhydrite", "v/v"),
    "VGYPS": ("Volume Gypsum", "v/v"),
    "VHALI": ("Volume Halite", "v/v"),
    "VPYRI": ("Volume Pyrite", "v/v"),
    "VCOAL": ("Volume Coal", "v/v"),
    "VKERO": ("Kerogen Volume", "v/v"),
    "TOC": ("Total Organic Carbon", "wt%"),
    "SOURCE_ROCK_FLAG": ("Organic-Rich Source Rock Flag", "unitless"),
    "NON_RES_FLAG": ("Non-Reservoir Handover Flag", "unitless"),
    "PHIT_MOD": ("Geomodel-Conditioned Total Porosity", "v/v"),
    "PHIE_MOD": ("Geomodel-Conditioned Effective Porosity", "v/v"),
    "SWT_MOD": ("Geomodel-Conditioned Total Water Saturation", "v/v"),
    "SWE_MOD": ("Geomodel-Conditioned Effective Water Saturation", "v/v"),
    "PERM_MOD": ("Geomodel-Conditioned Permeability", "mD"),
    "RHOM": ("Matrix Density", "g/cc"),
    "PHIT": ("Total Porosity", "v/v"),
    "PHIE": ("Effective Porosity", "v/v"),
    "PHIT_COMP": ("Total Porosity", "v/v"),
    "PHIE_COMP": ("Effective Porosity", "v/v"),
    "PHIT_P10": ("Total Porosity", "v/v"),
    "PHIT_P50": ("Total Porosity", "v/v"),
    "PHIT_P90": ("Total Porosity", "v/v"),
    "SWT": ("Water Saturation", "v/v"),
    "SWE": ("Effective Water Saturation", "v/v"),
    "SWIRR": ("Irreducible Water Saturation", "v/v"),
    "SW_ARCHIE": ("Water Saturation", "v/v"),
    "SW_WS": ("Water Saturation", "v/v"),
    "SHF": ("Water Saturation", "v/v"),
    "SW_SHF": ("Water Saturation", "v/v"),
    "SWT_P10": ("Water Saturation", "v/v"),
    "SWT_P50": ("Water Saturation", "v/v"),
    "SWT_P90": ("Water Saturation", "v/v"),
    "HAFWL": ("Height Above Free Water Level", "m"),
    "PC_RES": ("Capillary Pressure", "psi"),
    "BVW": ("Bulk Volume Water", "v/v"),
    "BVHC": ("Bulk Volume Hydrocarbon", "v/v"),
    "BVHC_P10": ("Bulk Volume Hydrocarbon", "v/v"),
    "BVHC_P50": ("Bulk Volume Hydrocarbon", "v/v"),
    "BVHC_P90": ("Bulk Volume Hydrocarbon", "v/v"),
    "PERM": ("Permeability", "mD"),
    "PERM_TRANS": ("Permeability", "mD"),
    "PERM_COMP": ("Permeability", "mD"),
    "PERM_P10": ("Permeability", "mD"),
    "PERM_P50": ("Permeability", "mD"),
    "PERM_P90": ("Permeability", "mD"),
    "CPORE": ("Core Porosity", "v/v"),
    "CPERM": ("Core Permeability", "mD"),
    "CPORE_AMB": ("Core Porosity", "v/v"),
    "CPERM_AIR": ("Core Permeability", "mD"),
    "FZI": ("Flow Zone Indicator", "um"),
    "RQI": ("Reservoir Quality Index", "um"),
    "R35": ("Pore Throat Radius", "um"),
    "RFN": ("Rock Fabric Number", "unitless"),
    "GHE": ("Global Hydraulic Element", "unitless"),
    "ROCK_FLAG": ("Rock Type", "unitless"),
    "ROCK_FLAG_CORE": ("Rock Type", "unitless"),
    "ROCK_FLAG_PRED": ("Rock Type", "unitless"),
    "RES_FLAG": ("Net Reservoir Flag", "unitless"),
    "PAY_FLAG": ("Net Pay Flag", "unitless"),
    "BADHOLE": ("Bad Hole Flag", "unitless"),
    "VSH_LAM": ("Laminated Shale Volume", "v/v"),
    "VSH_DIS": ("Dispersed Shale Volume", "v/v"),
    "VSH_DISP": ("Dispersed Shale Volume", "v/v"),
    "VSH_STR": ("Structural Shale Volume", "v/v"),
    "PHIT_SAND": ("Sand Lamina Porosity", "v/v"),
    "PHISAND_TS": ("Sand Lamina Porosity", "v/v"),
    "PHIT_TS": ("Total Porosity", "v/v"),
    "PHIE_TS": ("Effective Porosity", "v/v"),
    "RSAND_TS": ("True Resistivity", "ohm.m"),
    "ZONE_ID": ("Zone Index", "unitless"),
    "PRESSURE": ("Formation Pressure", "psi"),
    "MOBILITY": ("Fluid Mobility", "mD/cP"),
    "PERMEABILITY": ("Permeability", "mD"),
    "TEMPERATURE": ("Temperature", "degC"),
}}


def apply_techlog_families(well_name, dataset_name):
    """Assign Techlog family names and units to curves in a dataset."""
    if db is None:
        return
    for var_name in db.variableList(well_name, dataset_name):
        fam_info = TECHLOG_FAMILY_MAP.get(var_name.upper())
        if fam_info:
            family_name, default_unit = fam_info
            try:
                db.variableFamilyChange(well_name, dataset_name, var_name, family_name)
                curr_unit = db.variableUnit(well_name, dataset_name, var_name)
                if not curr_unit:
                    db.variableUnitChange(well_name, dataset_name, var_name, default_unit)
            except Exception:
                pass


def import_zonation_csv(csv_path, dataset_name="ZONATION"):
    """Load formation tops or fluid contacts CSV into Techlog Zonation dataset."""
    if not os.path.exists(csv_path):
        return
    by_well = {{}}
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            wn = row.get("WELL_NAME", "").strip()
            name = (row.get("TOP_NAME") or row.get("CONTACT_NAME") or "").strip()
            md_str = row.get("MD", "")
            if wn and name and md_str != "":
                by_well.setdefault(wn, []).append((float(md_str), name))

    for wn, items in by_well.items():
        items.sort(key=lambda x: x[0])
        depths = [x[0] for x in items]
        names = [x[1] for x in items]
        print(f"[Techlog] Loading {{len(items)}} markers into {{wn}}.{{dataset_name}}")
        if db is not None:
            if not db.wellExists(wn):
                db.wellCreate(wn)
            db.datasetCreate(wn, dataset_name, "MD", "Measured Depth", "m", depths, "interval")
            db.variableSave(wn, dataset_name, "Zone_Name", "Zone Name", "unitless", names)


def import_perforations_csv(csv_path, dataset_name="PERFORATIONS"):
    """Load perforation intervals CSV into Techlog interval dataset."""
    if not os.path.exists(csv_path):
        return
    by_well = {{}}
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            wn = row.get("WELL_NAME", "").strip()
            name = row.get("PERF_NAME", "").strip() or "PERF"
            top_str = row.get("TOP_MD", "")
            bot_str = row.get("BOTTOM_MD", "")
            if wn and top_str != "" and bot_str != "":
                by_well.setdefault(wn, []).append((float(top_str), float(bot_str), name))

    for wn, items in by_well.items():
        items.sort(key=lambda x: x[0])
        tops = [x[0] for x in items]
        bots = [x[1] for x in items]
        names = [x[2] for x in items]
        print(f"[Techlog] Loading {{len(items)}} perforation intervals into {{wn}}.{{dataset_name}}")
        if db is not None:
            if not db.wellExists(wn):
                db.wellCreate(wn)
            db.datasetCreate(wn, dataset_name, "MD", "Measured Depth", "m", tops, "interval")
            db.variableSave(wn, dataset_name, "BOTTOM_MD", "Measured Depth", "m", bots)
            db.variableSave(wn, dataset_name, "PERF_NAME", "Zone Name", "unitless", names)


def import_hole_sections_csv(csv_path, dataset_name="HOLE_SECTIONS"):
    """Load wellbore hole sections & mud program CSV into Techlog interval dataset."""
    if not os.path.exists(csv_path):
        return
    by_well = {{}}
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            wn = row.get("WELL_NAME", "").strip()
            name = row.get("SECTION_NAME", "").strip() or "SECTION"
            top_str = row.get("TOP_MD", "")
            bot_str = row.get("BOTTOM_MD", "")
            if wn and top_str != "" and bot_str != "":
                def _num(v):
                    try:
                        return float(v) if v not in (None, "") else -999.25
                    except ValueError:
                        return -999.25

                by_well.setdefault(wn, []).append(
                    (
                        float(top_str),
                        float(bot_str),
                        name,
                        _num(row.get("BIT_SIZE")),
                        (row.get("MUD_TYPE") or "WBM").strip(),
                        _num(row.get("MUD_WEIGHT")),
                        _num(row.get("MUD_SALINITY")),
                        _num(row.get("RMF")),
                        _num(row.get("RMF_TEMP")),
                    )
                )

    for wn, items in by_well.items():
        items.sort(key=lambda x: x[0])
        tops = [x[0] for x in items]
        bots = [x[1] for x in items]
        names = [x[2] for x in items]
        bit_sizes = [x[3] for x in items]
        mud_types = [x[4] for x in items]
        mud_weights = [x[5] for x in items]
        mud_sals = [x[6] for x in items]
        rmfs = [x[7] for x in items]
        rmf_temps = [x[8] for x in items]
        print(f"[Techlog] Loading {{len(items)}} hole sections into {{wn}}.{{dataset_name}}")
        if db is not None:
            if not db.wellExists(wn):
                db.wellCreate(wn)
            db.datasetCreate(wn, dataset_name, "MD", "Measured Depth", "m", tops, "interval")
            db.variableSave(wn, dataset_name, "BOTTOM_MD", "Measured Depth", "m", bots)
            db.variableSave(wn, dataset_name, "SECTION_NAME", "Zone Name", "unitless", names)
            db.variableSave(wn, dataset_name, "BS", "Bit Size", "in", bit_sizes)
            db.variableSave(wn, dataset_name, "MUD_TYPE", "Mud Type", "unitless", mud_types)
            db.variableSave(wn, dataset_name, "MUD_WEIGHT", "Mud Weight", "ppg", mud_weights)
            db.variableSave(wn, dataset_name, "MUD_SALINITY", "Salinity", "ppm", mud_sals)
            db.variableSave(wn, dataset_name, "RMF", "Mud Filtrate Resistivity", "ohm.m", rmfs)
            db.variableSave(wn, dataset_name, "RMF_TEMP", "Temperature", "degC", rmf_temps)


def main():
    print("=== Starting quick_pp Handover Import for '{project_name}' ===")
    las_files = sorted(glob.glob(os.path.join(LAS_DIR, "*.las")))
    print(f"Found {{len(las_files)}} evaluated well log LAS files in {{LAS_DIR}}")
    for las_path in las_files:
        well_name = os.path.splitext(os.path.basename(las_path))[0]
        print(f"  -> Importing continuous CPI logs for well: {{well_name}}")
        if db is not None:
            if not db.wellExists(well_name):
                db.wellCreate(well_name)
            # Note: If using Techlog interactive import, drag 01_well_logs_las/*.las into Techlog
            # and run apply_techlog_families(well_name, 'QUICK_PP_CPI')
            for ds in db.datasetList(well_name):
                apply_techlog_families(well_name, ds)

    import_zonation_csv(TOPS_CSV, dataset_name="ZONATION")
    import_zonation_csv(CONTACTS_CSV, dataset_name="FLUID_CONTACTS")
    import_perforations_csv(PERFS_CSV, dataset_name="PERFORATIONS")
    import_hole_sections_csv(HOLE_SECTIONS_CSV, dataset_name="HOLE_SECTIONS")
    print("=== Handover Import Completed ===")


if __name__ == "__main__":
    main()
'''


def _generate_geolog_loader_script(project_name: str, well_names: List[str]) -> str:
    """Generate a ready-to-run Emerson/Paradigm Geolog Tcl loader script."""
    wells_tcl_list = " ".join(f'"{w}"' for w in well_names)
    return f"""# Auto-generated Geolog Tcl Handover Loader for Project: {project_name}
# Generated by quick_pp v{quick_pp_version}
#
# Usage in Emerson / AspenTech Geolog:
#   Run from Geolog Command Window: source import_to_geolog.tcl

set handover_dir [file dirname [file dirname [info script]]]
set las_dir [file join $handover_dir "01_well_logs_las"]
set rca_las_dir [file join $handover_dir "04_core_and_pressure" "las_point_sets"]
set tops_csv [file join $handover_dir "02_tops_and_contacts" "formation_tops.csv"]

puts "=== Starting quick_pp Geolog Handover Import for {project_name} ==="
set well_list [list {wells_tcl_list}]

foreach well_name $well_list {{
    set las_file [file join $las_dir "${{well_name}}.las"]
    if {{[file exists $las_file]}} {{
        puts "Loading continuous CPI LAS for well: $well_name"
        catch {{
            tp_in_las -file $las_file -well $well_name -set QUICK_PP_CPI -overwrite yes
        }}
    }}

    set rca_file [file join $rca_las_dir "${{well_name}}_RCA.las"]
    if {{[file exists $rca_file]}} {{
        puts "Loading discrete Core RCA point set for well: $well_name"
        catch {{
            tp_in_las -file $rca_file -well $well_name -set CORE_RCA -overwrite yes
        }}
    }}

    set mdt_file [file join $rca_las_dir "${{well_name}}_MDT.las"]
    if {{[file exists $mdt_file]}} {{
        puts "Loading discrete MDT Pressure point set for well: $well_name"
        catch {{
            tp_in_las -file $mdt_file -well $well_name -set MDT_PRESSURE -overwrite yes
        }}
    }}
}}

puts "=== Completed Geolog LAS & RCA Import. Load $tops_csv into TOPS set via ASCII Importer ==="
"""


def _generate_handover_readme(
    project_name: str,
    well_names: List[str],
    manifest: Dict[str, Any],
) -> str:
    """Generate a markdown README guide explaining how to load the artefacts into Techlog, Geolog, IP, and Petrel."""
    counts = manifest.get("inventory_counts", {})
    pkg_type = str(manifest.get("package_type") or "full_handover")
    scope = manifest.get("scope") or {}
    pkg_titles = {
        "project_archive": "Project Archive (raw + interpretation, round-trip backup)",
        "interpretation": "Interpretation Package (interpreted curves + parameters)",
        "static_model": "Static Model Deliverables",
        "dynamic_model": "Dynamic Model Deliverables",
        "resource_assessment": "SPE-PRMS Resource Assessment Deliverables",
        "full_handover": "Full Handover (data + interpretation + deliverables)",
    }
    scope_txt = (
        f"Selected wells ({len(scope.get('wells') or [])} of "
        f"{scope.get('project_well_count') or '?'})"
        if scope.get("type") == "wells"
        else "Whole project"
    )
    merge_note = ""
    if pkg_type in TYPED_PACKAGE_PROFILES:
        merge_note = (
            "\n## Re-importing into quick_pp\n"
            "Import into the project of the same name to merge. Wells are matched by name; curves in "
            "this package **replace** stored curves of the same name, and curves not in the package "
            "are left untouched. Import the Project Archive first, then any newer Interpretation "
            "Package on top of it.\n"
        )
        if scope.get("type") == "wells":
            merge_note += (
                "This is a selected-wells package: project-level settings only fill in values "
                "missing from the target project and never overwrite existing ones.\n"
            )
    return f"""# `{project_name}` — Petrophysical Handover Package

Generated by **quick_pp v{quick_pp_version}** on `{manifest.get("exported_at", "")}`.

- **Package Type**: {pkg_titles.get(pkg_type, pkg_type)}
- **Scope**: {scope_txt}
{merge_note}
## Package Inventory
- **Wells Exported ({len(well_names)})**: {", ".join(f"`{w}`" for w in well_names) if well_names else "None"}
- **Formation Tops**: {counts.get("formation_tops", 0)} markers
- **Fluid Contacts**: {counts.get("fluid_contacts", 0)} contacts
- **Fluid Systems**: {counts.get("fluid_systems", 0)} pressure systems
- **Electrical Zones**: {counts.get("electrical_zones", 0)} zones
- **Perforation Intervals & DST / Well Tests**: {counts.get("perforations", 0)} intervals
- **Hole Sections / Mud Program**: {counts.get("hole_sections", 0)} intervals
- **Mud Gas Peaks / Shows**: {counts.get("mud_gas_peaks", 0)} peaks
- **Well Deviation Surveys**: {counts.get("well_surveys", 0)} station points
- **Core RCA Plugs**: {counts.get("core_rca_samples", 0)} samples ({counts.get("core_measurements_long", 0)} measurements)
- **SCAL Capillary Pressure ($P_c$)**: {counts.get("scal_pc_points", 0)} pairs
- **SCAL Relative Permeability ($k_r$)**: {counts.get("scal_relperm_points", 0)} points ({counts.get("scal_relperm_conditions", 0)} test condition rows)
- **Formation Pressure Tests (MDT/RFT)**: {counts.get("pressure_tests", 0)} points
- **Zonal Reservoir Summary Rows**: {counts.get("reservoir_summary_rows", 0)} rows

---

## Directory Structure

| Folder / File | Contents & Purpose |
| :--- | :--- |
| `01_well_logs_las/*.las` | **Continuous Evaluated Well Logs (LAS 2.0)** — Raw logs + computed CPI logs (`VCLAY`, `VSHALE`, `PHIT`, `PHIE`, `SWT`, `SWIRR`, `PERM`, `ROCK_FLAG`, `RES_FLAG`, `PAY_FLAG`, `BADHOLE`, `TVD`, `TVDSS`). Each LAS file embeds the well's header datum/coordinates in `~Well` and petrophysical parameters (`m`, `n`, salinity, mineral endpoints, cutoffs) inside the `~Parameter` (`~P`) block. |
| `02_tops_and_contacts/formation_tops.csv` | **Multi-Well Formation Tops** (`WELL_NAME, UWI, TOP_NAME, MD, TVD, TVDSS, DEPTH_UOM, FAULT_BLOCK, PRESSURE_SYSTEM`) ready for batch Zonation import. |
| `02_tops_and_contacts/fluid_contacts.csv` | **Multi-Well Fluid Contacts** (`WELL_NAME, UWI, CONTACT_NAME, MD, TVD, TVDSS, TVDSS_OVERRIDE, CONTACT_TYPE, ZONE, FAULT_BLOCK, SOURCE, REMARKS, DEPTH_UOM`) such as OWC, GOC, FWL, ODT. |
| `02_tops_and_contacts/fluid_systems.csv` | **Project Fluid Systems** (`PRESSURE_SYSTEM, WATER_SALINITY_PPM, RW_REF, RW_REF_TEMP_C, SALINITY_SOURCE, OIL_API, GOR_SCF_STB, GAS_SG`). |
| `02_tops_and_contacts/electrical_zones.csv` | **Project Electrical Zones** (`ZONE, A, M_MODE, M, M_SLOPE, M_INTERCEPT, N, M_SOURCE, N_SOURCE, EXPONENT_BASIS, WETTABILITY, NET_STRESS_PSI, REMARKS`). |
| `02_tops_and_contacts/perforations.csv` | **Multi-Well Perforation Intervals & DST / Well Tests** (`WELL_NAME, UWI, PERF_NAME, TOP_MD, BOTTOM_MD, TOP_TVD, BOTTOM_TVD, TOP_TVDSS, BOTTOM_TVDSS, DESCRIPTION, DEPTH_UOM, TEST_TYPE, TEST_DATE, TEST_QUALITY, FLUID_TYPE, Q_OIL, Q_GAS, Q_WATER, PWF, P_AVG, VISCOSITY, FVF, RW, RE, SKIN, KH_REPORTED, K_REPORTED, H_REPORTED`). |
| `02_tops_and_contacts/hole_sections.csv` | **Multi-Well Hole Sections & Mud Program** (`WELL_NAME, UWI, SECTION_NAME, TOP_MD, BOTTOM_MD, TOP_TVD, BOTTOM_TVD, TOP_TVDSS, BOTTOM_TVDSS, BIT_SIZE, MUD_TYPE, MUD_WEIGHT, MUD_SALINITY, RMF, RMF_TEMP, BHT, BHT_DEPTH, RM, RM_TEMP, RMC, RMC_TEMP, FILTRATE_DENSITY, KCL_PCT, BARITE, DEPTH_UOM`). |
| `03_surveys/well_headers_and_datum.csv` | **Well Headers, Datum Elevations & Surface Coordinates** (`WELL_NAME, UWI, DEPTH_UOM, DATUM_TYPE, DATUM_ELEVATION, KB, DF, GL, WATER_DEPTH, TOTAL_DEPTH, X_COORD, Y_COORD, LAT, LON, CRS, FIELD, COMPANY, COUNTRY, LOCATION`). |
| `03_surveys/well_surveys.csv` | **Multi-Well Deviation Surveys** (`WELL_NAME, UWI, MD, INC, AZIM, TVD, TVDSS, DEPTH_UOM`). |
| `04_core_and_pressure/core_rca_points.csv` | **Discrete Core Plug RCA Table (Wide)** (`WELL_NAME, UWI, SAMPLE_NAME, DEPTH, RAW_DEPTH, SHIFT_M, TVD, TVDSS, CPORE, CPERM, CPORE_AMB, CPERM_AIR, FACIES, DRYING_METHOD, DESCRIPTION, REMARK`). |
| `04_core_and_pressure/las_point_sets/*_RCA.las` | **Discrete Core Plug LAS 2.0 Point-Sets** (`STEP = 0.0`) — Drag-and-drop directly into Techlog/Geolog to create a separate `CORE_RCA` point dataset without resampling onto the wireline depth grid. |
| `04_core_and_pressure/pressure_tests_mdt.csv` | **Formation Pressure Tests (MDT/RFT)** (`WELL_NAME, UWI, DEPTH, TVD, TVDSS, TVDSS_OVERRIDE, PRESSURE, PRESSURE_UOM, MOBILITY, PERMEABILITY, TEMPERATURE, TEMPERATURE_UOM, REMARKS, FLUID_TYPE, TEST_QUALITY, ZONE, QC_SOURCE, QC_REASON`). |
| `04_core_and_pressure/mud_gas_peaks.csv` | **Discrete Mud Gas Peaks / Shows** (`WELL_NAME, UWI, PEAK_NAME, DEPTH, DEPTH_BOTTOM, TVD, TVDSS, TGAS, C1, C2, C3, IC4, NC4, C4, IC5, NC5, C5, REMARKS, DEPTH_UOM`). |
| `04_core_and_pressure/las_point_sets/*_MDT.las` | **Discrete MDT/RFT Pressure LAS 2.0 Point-Sets** (`STEP = 0.0`) — Load directly into Techlog/Geolog as a `MDT_PRESSURE` point dataset. |
| `05_scal_and_sim/scal_capillary_pressure.csv` | **SCAL Capillary Pressure Curves** (`WELL_NAME, UWI, SAMPLE_NAME, DEPTH, POROSITY, PERMEABILITY, PC, SW, EXPERIMENT_TYPE, CYCLE`). |
| `05_scal_and_sim/scal_relperm_tables.csv` | **SCAL Relative Permeability Curves** (`WELL_NAME, UWI, SAMPLE_NAME, DEPTH, FLUID_SYSTEM, PROCESS, METHOD, SATURATION, ...`). |
| `05_scal_and_sim/scal_relperm_conditions.csv` | **SCAL RelPerm Test Conditions & Wettability** (`WELL_NAME, UWI, SAMPLE_NAME, DEPTH, FLUID_SYSTEM, BASE_PERM_MD, BASE_PERM_TYPE, MU_W_CP, MU_O_CP, MU_G_CP, SWC_TEST, TEMPERATURE_C, NET_STRESS_PSI, AMOTT_INDEX, USBM_INDEX, WETTABILITY, REMARKS`). |
| `05_scal_and_sim/eclipse_swof.inc` | **Simulator-Ready `SWOF` Deck** for Eclipse / Intersect / tNavigator. |
| `06_summaries_and_audit/{_sanitize_name(project_name)}_Master_Workbook.xlsx` | **Multi-Tab Master Excel Workbook** containing all tables (`Wells_Overview`, `Well_Headers`, `Reservoir_Summary`, `Formation_Tops`, `Fluid_Contacts`, `Perforations`, `Core_RCA`, `SCAL_Capillary_Pressure`, `SCAL_RelPerm`, `Pressure_Tests`, `Well_Surveys`, `CPI_Parameters`, `Project_Parameters`). |
| `06_summaries_and_audit/CPI_Parameters_Manifest.json` | **Machine-Readable Audit Manifest** of all single-well and multi-well project parameters, endpoints, Archie/Waxman-Smits parameters, FPT/SHF/Swirr settings, and cutoffs. |
| `import_scripts/import_to_techlog.py` | **Techlog Python Auto-Importer** — Assigns curve families/units and loads Zonation, Fluid Contacts, and Perforations automatically. |
| `import_scripts/import_to_geolog.tcl` | **Geolog Tcl Batch Loader** — Loads continuous CPI LAS, discrete `CORE_RCA`, and discrete `MDT_PRESSURE` sets into Geolog. |

---

## Quick-Start Import Guide

### 1. SLB Techlog
1. **Continuous Logs & Core Point Sets**: Select all `.las` files in `01_well_logs_las/` (and `04_core_and_pressure/las_point_sets/`) and drag them into Techlog.
2. **Zonation & Surveys**: Drag `02_tops_and_contacts/formation_tops.csv` and `03_surveys/well_surveys.csv` into Techlog's ASCII Importer (columns `WELL_NAME`, `TOP_NAME`, `MD`, `TVD` are pre-formatted).
3. **Auto-Assign Families & Zonation via Python**: Open **Techlog Python Editor** and run `import_scripts/import_to_techlog.py`.

### 2. Emerson / AspenTech Geolog
1. Open the Geolog Command Window in your project and run:
   ```tcl
   source import_scripts/import_to_geolog.tcl
   ```
2. Or use **Well -> Import -> LAS** to batch-load `01_well_logs_las/*.las` into set `QUICK_PP_CPI` and `04_core_and_pressure/las_point_sets/*_RCA.las` into set `CORE_RCA`.

### 3. Geoactive Interactive Petrophysics (IP) & SLB Petrel
1. Import `01_well_logs_las/*.las` as **Well Logs (LAS 2.0)**.
2. Import `02_tops_and_contacts/formation_tops.csv` as **Well Tops (ASCII)** matching on `WELL_NAME` and `MD`.
3. Import `03_surveys/well_surveys.csv` as **Well Path / Deviation Survey (MD, INC, AZIM)**.
"""


def _process_single_well_bundle(
    w: Dict[str, Any],
    include_las: bool,
    root_prefix: str,
    curve_set: str = "all",
    poro_sat_basis: str = "auto",
    tvdss_sign: str = "positive_down",
    unit_system: str = "FIELD",
    include_point_sets: bool = True,
) -> Dict[str, Any]:
    """Process an individual well bundle into standardized tabular rows and LAS files.

    ``include_point_sets=False`` skips the discrete RCA/MDT point-set LAS files.
    """
    w_name = str(w.get("name") or "UNKNOWN_WELL")
    w_uwi = str(w.get("uwi") or w_name)
    w_uom = str(w.get("depth_uom") or "m")
    w_hdr: Dict[str, Any] = dict(w.get("header") or {})
    w_cfg: Dict[str, Any] = dict(w.get("config") or {})
    w_df: pd.DataFrame = (
        w["data"].copy() if isinstance(w.get("data"), pd.DataFrame) else pd.DataFrame()
    )
    tops_df: pd.DataFrame = (
        w["formation_tops"].copy()
        if isinstance(w.get("formation_tops"), pd.DataFrame)
        else pd.DataFrame()
    )
    contacts_df: pd.DataFrame = (
        w["fluid_contacts"].copy()
        if isinstance(w.get("fluid_contacts"), pd.DataFrame)
        else pd.DataFrame()
    )
    perfs_df: pd.DataFrame = (
        w["perforations"].copy()
        if isinstance(w.get("perforations"), pd.DataFrame)
        else pd.DataFrame()
    )
    hole_sections_df: pd.DataFrame = (
        w["hole_sections"].copy()
        if isinstance(w.get("hole_sections"), pd.DataFrame)
        else pd.DataFrame()
    )
    surveys_df: pd.DataFrame = (
        w["well_surveys"].copy()
        if isinstance(w.get("well_surveys"), pd.DataFrame)
        else pd.DataFrame()
    )
    pressure_df: pd.DataFrame = (
        w["pressure_tests"].copy()
        if isinstance(w.get("pressure_tests"), pd.DataFrame)
        else pd.DataFrame()
    )
    mud_gas_df: pd.DataFrame = (
        w["mud_gas_peaks"].copy()
        if isinstance(w.get("mud_gas_peaks"), pd.DataFrame)
        else pd.DataFrame()
    )
    core_data: Dict[str, Any] = dict(w.get("core_data") or {})
    scal_pc_list: List[Dict[str, Any]] = list(w.get("scal_pc") or [])
    relperm_conds_list: List[Dict[str, Any]] = list(w.get("relperm_conditions") or [])
    curve_units: Dict[str, str] = dict(w.get("curve_units") or {})
    curve_descriptions: Dict[str, str] = dict(w.get("curve_descriptions") or {})
    curve_metadata: Dict[str, Dict[str, Any]] = dict(w.get("curve_metadata") or {})

    safe_well = _sanitize_name(w_name)
    files_to_write: List[tuple[str, str]] = []

    # Extract well header metadata and datum elevation (DF/KB) for TVDSS computation
    try:
        parsed_meta = dict(extract_las_metadata(w_hdr)) if w_hdr else {}
    except Exception:
        parsed_meta = {}
    ovr_meta = (
        w_hdr.get("header_overrides")
        if isinstance(w_hdr.get("header_overrides"), dict)
        else {}
    )
    merged_hdr = {**parsed_meta, **ovr_meta}
    datum_elev = extract_well_df_elevation(w_hdr, w_cfg, target_depth_uom=w_uom)
    datum_elev_f = float(datum_elev) if datum_elev is not None else 0.0
    datum_type = (
        "DF"
        if (
            merged_hdr.get("df_elev") is not None
            or merged_hdr.get("dfe_elevation") is not None
        )
        else "KB"
        if (
            merged_hdr.get("kb_elev") is not None
            or merged_hdr.get("kb_elevation") is not None
        )
        else "MSL"
    )

    def _calc_tvdss(tvd_v: Any) -> Optional[float]:
        try:
            f_tvd = float(tvd_v)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(f_tvd):
            return None
        return round(f_tvd - datum_elev_f, 4)

    # Ensure TVD and TVDSS columns exist on w_df if surveys or TVD exist
    if not w_df.empty and "DEPTH" in w_df.columns:
        if (
            ("TVD" not in w_df.columns or w_df["TVD"].isna().all())
            and not surveys_df.empty
            and "md" in surveys_df.columns
        ):
            w_df["TVD"] = _interpolate_tvd(
                pd.to_numeric(w_df["DEPTH"], errors="coerce").to_numpy(dtype=float),
                None,
                surveys_df,
            )
        if (
            "TVD" in w_df.columns
            and w_df["TVD"].notna().any()
            and ("TVDSS" not in w_df.columns or w_df["TVDSS"].isna().all())
        ):
            w_df["TVDSS"] = (
                pd.to_numeric(w_df["TVD"], errors="coerce") - datum_elev_f
            ).round(4)

    # Well Header & Datum row
    max_md_val = (
        round(float(w_df["DEPTH"].max()), 2)
        if not w_df.empty and "DEPTH" in w_df.columns
        else merged_hdr.get("stop_depth")
    )
    header_row = {
        "WELL_NAME": w_name,
        "UWI": w_uwi,
        "DEPTH_UOM": w_uom,
        "DATUM_TYPE": datum_type,
        "DATUM_ELEVATION": round(datum_elev_f, 4) if datum_elev is not None else 0.0,
        "KB": merged_hdr.get("kb_elev") or merged_hdr.get("kb_elevation"),
        "DF": merged_hdr.get("df_elev") or merged_hdr.get("dfe_elevation"),
        "GL": merged_hdr.get("gl_elev") or merged_hdr.get("ground_elevation"),
        "WATER_DEPTH": merged_hdr.get("water_depth"),
        "APD": merged_hdr.get("apd"),
        "DATUM_UNIT": merged_hdr.get("datum_unit") or w_uom,
        "TOTAL_DEPTH": max_md_val,
        "X_COORD": merged_hdr.get("x_coord"),
        "Y_COORD": merged_hdr.get("y_coord"),
        "LAT": merged_hdr.get("latitude"),
        "LON": merged_hdr.get("longitude"),
        "CRS": merged_hdr.get("crs") or "",
        "FIELD": merged_hdr.get("field") or merged_hdr.get("field_name") or "",
        "COMPANY": merged_hdr.get("company") or "",
        "SERVICE_COMPANY": merged_hdr.get("service_company") or "",
        "COUNTRY": merged_hdr.get("country") or "",
        "STATE": merged_hdr.get("state") or "",
        "COUNTY": merged_hdr.get("county") or "",
        "PROVINCE": merged_hdr.get("province") or "",
        "LOCATION": merged_hdr.get("location") or "",
        "API": merged_hdr.get("api") or "",
        "LICENSE": merged_hdr.get("license") or "",
        "SPUD_DATE": merged_hdr.get("spud_date") or "",
        "LOG_DATE": merged_hdr.get("log_date") or "",
    }

    # Ensure ZONES column is populated on w_df if formation tops exist
    if not w_df.empty and "DEPTH" in w_df.columns and not tops_df.empty:
        if "ZONES" not in w_df.columns or w_df["ZONES"].isna().all():
            w_df["ZONES"] = _assign_zones_from_tops(
                pd.to_numeric(w_df["DEPTH"], errors="coerce").to_numpy(dtype=float),
                tops_df,
            )

    # 1. Export continuous LAS 2.0 file
    if include_las and not w_df.empty and "DEPTH" in w_df.columns:
        try:
            las_df = w_df.copy()
            cs_norm = str(curve_set or "all").strip().lower()
            if cs_norm == "cpi_clean":
                las_df = condition_curves_for_geomodel(
                    las_df,
                    cutoffs=w_cfg.get("cutoffs") if isinstance(w_cfg, dict) else None,
                    poro_sat_basis=poro_sat_basis,
                    non_res_mode="clip",
                )
                clean_cols = select_clean_cpi_columns(
                    las_df, poro_sat_basis=poro_sat_basis, include_uncertainty=True
                )
                if clean_cols:
                    las_df = las_df[clean_cols].copy()
            elif cs_norm == "interpretation":
                interp_cols = select_interpretation_columns(las_df)
                if interp_cols:
                    las_df = las_df[interp_cols].copy()
            if tvdss_sign == "negative_down" and "TVDSS" in las_df.columns:
                las_df["TVDSS"] = -pd.to_numeric(las_df["TVDSS"], errors="coerce")

            las_params = dict(w_cfg)
            las_params.setdefault("PORO_SAT_BASIS", str(poro_sat_basis).upper())
            las_params.setdefault("UNIT_SYSTEM", str(unit_system).upper())
            las_params.setdefault("TVDSS_SIGN", str(tvdss_sign))

            las_str = export_to_las_string(
                well_data=las_df,
                well_name=w_name,
                vars_units=curve_units or None,
                vars_descr=curve_descriptions or None,
                uwi=w_uwi,
                depth_uom=w_uom,
                parameters=las_params,
                well_header=w_hdr,
            )
            files_to_write.append(
                (f"{root_prefix}/01_well_logs_las/{safe_well}.las", las_str)
            )
        except Exception as e:
            logger.warning(f"Failed to generate LAS for well '{w_name}': {e}")

    # 2. Collect Formation Tops (with interpolated TVD & TVDSS)
    tops_rows: List[Dict[str, Any]] = []
    if not tops_df.empty and "depth" in tops_df.columns:
        mds = pd.to_numeric(tops_df["depth"], errors="coerce").to_numpy(dtype=float)
        tvds = _interpolate_tvd(mds, w_df, surveys_df)
        for (_, row), tvd_val in zip(tops_df.iterrows(), tvds, strict=False):
            tvd_clean = round(float(tvd_val), 4) if np.isfinite(tvd_val) else None
            tops_rows.append(
                {
                    "WELL_NAME": w_name,
                    "UWI": w_uwi,
                    "TOP_NAME": str(row.get("name") or ""),
                    "MD": round(float(row["depth"]), 4),
                    "TVD": tvd_clean,
                    "TVDSS": _calc_tvdss(tvd_clean),
                    "DEPTH_UOM": w_uom,
                    "FAULT_BLOCK": str(row.get("fault_block") or "")
                    if pd.notna(row.get("fault_block"))
                    else "",
                    "PRESSURE_SYSTEM": str(row.get("pressure_system") or "")
                    if pd.notna(row.get("pressure_system"))
                    else "",
                }
            )

    # 3. Collect Fluid Contacts (with interpolated TVD & TVDSS + explicit TVDSS override + zone/fault-block/lineage attributes)
    contacts_rows: List[Dict[str, Any]] = []
    if not contacts_df.empty and "depth" in contacts_df.columns:
        mds = pd.to_numeric(contacts_df["depth"], errors="coerce").to_numpy(dtype=float)
        tvds = _interpolate_tvd(mds, w_df, surveys_df)

        def _opt_contact_float(v: Any, nd: int = 4) -> Optional[float]:
            if v is None or pd.isna(v):
                return None
            try:
                f = float(v)
            except (TypeError, ValueError):
                return None
            return round(f, nd) if np.isfinite(f) else None

        for (_, row), tvd_val in zip(contacts_df.iterrows(), tvds, strict=False):
            tvd_clean = round(float(tvd_val), 4) if np.isfinite(tvd_val) else None
            explicit_c_tvdss = _opt_contact_float(row.get("tvdss"))
            c_name_val = str(row.get("name") or "")
            contacts_rows.append(
                {
                    "WELL_NAME": w_name,
                    "UWI": w_uwi,
                    "CONTACT_NAME": c_name_val,
                    "MD": round(float(row["depth"]), 4),
                    "TVD": tvd_clean,
                    "TVDSS": explicit_c_tvdss
                    if explicit_c_tvdss is not None
                    else _calc_tvdss(tvd_clean),
                    "TVDSS_OVERRIDE": explicit_c_tvdss,
                    "CONTACT_TYPE": str(row.get("contact_type") or c_name_val or "")
                    if pd.notna(row.get("contact_type"))
                    else c_name_val,
                    "ZONE": str(row.get("zone") or "")
                    if pd.notna(row.get("zone"))
                    else "",
                    "FAULT_BLOCK": str(row.get("fault_block") or "")
                    if pd.notna(row.get("fault_block"))
                    else "",
                    "SOURCE": str(row.get("source") or "")
                    if pd.notna(row.get("source"))
                    else "",
                    "REMARKS": str(row.get("remarks") or "")
                    if pd.notna(row.get("remarks"))
                    else "",
                    "DEPTH_UOM": w_uom,
                }
            )

    # 3b. Collect Perforation Intervals & Optional DST / Well-Test Attributes (with interpolated TOP/BOTTOM TVD & TVDSS)
    from quick_pp.database.models import PERFORATION_TEST_COLUMNS

    perfs_rows: List[Dict[str, Any]] = []
    top_col = (
        "top"
        if "top" in perfs_df.columns
        else "top_depth"
        if "top_depth" in perfs_df.columns
        else None
    )
    bot_col = (
        "bottom"
        if "bottom" in perfs_df.columns
        else "bottom_depth"
        if "bottom_depth" in perfs_df.columns
        else None
    )
    if not perfs_df.empty and top_col and bot_col:
        top_mds = pd.to_numeric(perfs_df[top_col], errors="coerce").to_numpy(
            dtype=float
        )
        bot_mds = pd.to_numeric(perfs_df[bot_col], errors="coerce").to_numpy(
            dtype=float
        )
        top_tvds = _interpolate_tvd(top_mds, w_df, surveys_df)
        bot_tvds = _interpolate_tvd(bot_mds, w_df, surveys_df)

        def _opt_perf_float(v: Any, nd: int = 6) -> Optional[float]:
            if v is None or pd.isna(v):
                return None
            try:
                f = float(v)
            except (TypeError, ValueError):
                return None
            return round(f, nd) if np.isfinite(f) else None

        def _opt_perf_str(v: Any) -> str:
            if v is None or pd.isna(v):
                return ""
            s = str(v).strip()
            return "" if s.lower() in ("nan", "none") else s

        for (_, row), t_tvd, b_tvd in zip(
            perfs_df.iterrows(), top_tvds, bot_tvds, strict=False
        ):
            t_tvd_clean = round(float(t_tvd), 4) if np.isfinite(t_tvd) else None
            b_tvd_clean = round(float(b_tvd), 4) if np.isfinite(b_tvd) else None
            perf_entry: Dict[str, Any] = {
                "WELL_NAME": w_name,
                "UWI": w_uwi,
                "PERF_NAME": str(row.get("name") or "PERF"),
                "TOP_MD": round(float(row[top_col]), 4),
                "BOTTOM_MD": round(float(row[bot_col]), 4),
                "TOP_TVD": t_tvd_clean,
                "BOTTOM_TVD": b_tvd_clean,
                "TOP_TVDSS": _calc_tvdss(t_tvd_clean),
                "BOTTOM_TVDSS": _calc_tvdss(b_tvd_clean),
                "DESCRIPTION": _opt_perf_str(row.get("description")),
                "DEPTH_UOM": w_uom,
            }
            for col_name, _col_def, is_text in PERFORATION_TEST_COLUMNS:
                raw_v = row.get(col_name)
                perf_entry[col_name.upper()] = (
                    _opt_perf_str(raw_v) if is_text else _opt_perf_float(raw_v)
                )
            perfs_rows.append(perf_entry)

    # 3c. Collect Hole Sections & Mud Program Intervals (with interpolated TOP/BOTTOM TVD & TVDSS)
    hole_sections_rows: List[Dict[str, Any]] = []
    hs_top_col = (
        "top"
        if "top" in hole_sections_df.columns
        else "top_depth"
        if "top_depth" in hole_sections_df.columns
        else "top_md"
        if "top_md" in hole_sections_df.columns
        else None
    )
    hs_bot_col = (
        "bottom"
        if "bottom" in hole_sections_df.columns
        else "bottom_depth"
        if "bottom_depth" in hole_sections_df.columns
        else "bottom_md"
        if "bottom_md" in hole_sections_df.columns
        else None
    )
    if not hole_sections_df.empty and hs_top_col and hs_bot_col:
        hs_top_mds = pd.to_numeric(
            hole_sections_df[hs_top_col], errors="coerce"
        ).to_numpy(dtype=float)
        hs_bot_mds = pd.to_numeric(
            hole_sections_df[hs_bot_col], errors="coerce"
        ).to_numpy(dtype=float)
        hs_top_tvds = _interpolate_tvd(hs_top_mds, w_df, surveys_df)
        hs_bot_tvds = _interpolate_tvd(hs_bot_mds, w_df, surveys_df)

        def _opt_hs_float(v: Any, nd: int = 6) -> Optional[float]:
            if v is None or pd.isna(v):
                return None
            try:
                f = float(v)
            except (TypeError, ValueError):
                return None
            return round(f, nd) if np.isfinite(f) else None

        for (_, row), t_tvd, b_tvd in zip(
            hole_sections_df.iterrows(), hs_top_tvds, hs_bot_tvds, strict=False
        ):
            t_tvd_clean = round(float(t_tvd), 4) if np.isfinite(t_tvd) else None
            b_tvd_clean = round(float(b_tvd), 4) if np.isfinite(b_tvd) else None
            hole_sections_rows.append(
                {
                    "WELL_NAME": w_name,
                    "UWI": w_uwi,
                    "SECTION_NAME": str(row.get("name") or "Section"),
                    "TOP_MD": round(float(row[hs_top_col]), 4),
                    "BOTTOM_MD": round(float(row[hs_bot_col]), 4),
                    "TOP_TVD": t_tvd_clean,
                    "BOTTOM_TVD": b_tvd_clean,
                    "TOP_TVDSS": _calc_tvdss(t_tvd_clean),
                    "BOTTOM_TVDSS": _calc_tvdss(b_tvd_clean),
                    "BIT_SIZE": _opt_hs_float(row.get("bit_size"), 4),
                    "MUD_TYPE": str(row.get("mud_type") or "WBM").strip().upper(),
                    "MUD_WEIGHT": _opt_hs_float(row.get("mud_weight"), 4),
                    "MUD_SALINITY": _opt_hs_float(row.get("mud_salinity"), 2),
                    "RMF": _opt_hs_float(row.get("rmf"), 6),
                    "RMF_TEMP": _opt_hs_float(row.get("rmf_temp"), 2),
                    "BHT": _opt_hs_float(row.get("bht"), 2),
                    "BHT_DEPTH": _opt_hs_float(row.get("bht_depth"), 4),
                    "RM": _opt_hs_float(row.get("rm"), 6),
                    "RM_TEMP": _opt_hs_float(row.get("rm_temp"), 2),
                    "RMC": _opt_hs_float(row.get("rmc"), 6),
                    "RMC_TEMP": _opt_hs_float(row.get("rmc_temp"), 2),
                    "FILTRATE_DENSITY": _opt_hs_float(row.get("filtrate_density"), 4),
                    "KCL_PCT": _opt_hs_float(row.get("kcl_pct"), 3),
                    "BARITE": bool(row.get("barite"))
                    if row.get("barite") is not None and pd.notna(row.get("barite"))
                    else None,
                    "DEPTH_UOM": w_uom,
                }
            )

    # 3d. Collect Mud Gas Chromatograph Peaks (with interpolated TVD & TVDSS)
    mud_gas_rows: List[Dict[str, Any]] = []
    if not mud_gas_df.empty and "depth" in mud_gas_df.columns:
        mg_mds = pd.to_numeric(mud_gas_df["depth"], errors="coerce").to_numpy(
            dtype=float
        )
        mg_tvds = _interpolate_tvd(mg_mds, w_df, surveys_df)

        def _opt_mg(v: Any, nd: int = 4) -> Optional[float]:
            if v is None or pd.isna(v):
                return None
            try:
                f = float(v)
            except (TypeError, ValueError):
                return None
            return round(f, nd) if np.isfinite(f) else None

        for (_, row), tvd_val in zip(mud_gas_df.iterrows(), mg_tvds, strict=False):
            tvd_clean = round(float(tvd_val), 4) if np.isfinite(tvd_val) else None
            mud_gas_rows.append(
                {
                    "WELL_NAME": w_name,
                    "UWI": w_uwi,
                    "PEAK_NAME": str(row.get("name") or ""),
                    "DEPTH": round(float(row["depth"]), 4),
                    "DEPTH_BOTTOM": _opt_mg(row.get("depth_bottom"), 4),
                    "TVD": tvd_clean,
                    "TVDSS": _calc_tvdss(tvd_clean),
                    "TGAS": _opt_mg(row.get("tgas"), 4),
                    "C1": _opt_mg(row.get("c1"), 4),
                    "C2": _opt_mg(row.get("c2"), 4),
                    "C3": _opt_mg(row.get("c3"), 4),
                    "IC4": _opt_mg(row.get("ic4"), 4),
                    "NC4": _opt_mg(row.get("nc4"), 4),
                    "C4": _opt_mg(row.get("c4"), 4),
                    "IC5": _opt_mg(row.get("ic5"), 4),
                    "NC5": _opt_mg(row.get("nc5"), 4),
                    "C5": _opt_mg(row.get("c5"), 4),
                    "REMARKS": str(row.get("remarks") or ""),
                    "DEPTH_UOM": w_uom,
                }
            )

    # 4. Collect Well Surveys
    surveys_rows: List[Dict[str, Any]] = []
    if not surveys_df.empty and "md" in surveys_df.columns:
        mds = pd.to_numeric(surveys_df["md"], errors="coerce").to_numpy(dtype=float)
        tvds = _interpolate_tvd(mds, w_df, surveys_df)
        for (_, row), tvd_val in zip(surveys_df.iterrows(), tvds, strict=False):
            tvd_clean = round(float(tvd_val), 4) if np.isfinite(tvd_val) else None
            surveys_rows.append(
                {
                    "WELL_NAME": w_name,
                    "UWI": w_uwi,
                    "MD": round(float(row["md"]), 4),
                    "INC": round(float(row.get("inc") or 0.0), 4),
                    "AZIM": round(float(row.get("azim") or 0.0), 4),
                    "TVD": tvd_clean,
                    "TVDSS": _calc_tvdss(tvd_clean),
                    "DEPTH_UOM": w_uom,
                }
            )

    # 5. Collect Pressure Tests (MDT/RFT) & export discrete *_MDT.las point-set
    pressure_rows: List[Dict[str, Any]] = []
    if not pressure_df.empty and "depth" in pressure_df.columns:
        mds = pd.to_numeric(pressure_df["depth"], errors="coerce").to_numpy(dtype=float)
        tvds = _interpolate_tvd(mds, w_df, surveys_df)

        def _opt_round(v: Any, nd: int = 4) -> Optional[float]:
            try:
                f = float(v)
            except (TypeError, ValueError):
                return None
            return round(f, nd) if np.isfinite(f) else None

        for (_, row), tvd_val in zip(pressure_df.iterrows(), tvds, strict=False):
            tvd_clean = round(float(tvd_val), 4) if np.isfinite(tvd_val) else None
            explicit_tvdss = _opt_round(row.get("tvdss"))
            p_entry = {
                "WELL_NAME": w_name,
                "UWI": w_uwi,
                "DEPTH": round(float(row["depth"]), 4),
                "TVD": tvd_clean,
                "TVDSS": explicit_tvdss
                if explicit_tvdss is not None
                else _calc_tvdss(tvd_clean),
                "TVDSS_OVERRIDE": explicit_tvdss,
                "PRESSURE": round(float(row["pressure"]), 4)
                if pd.notna(row.get("pressure"))
                else None,
                "PRESSURE_UOM": str(row.get("pressure_uom") or "psi"),
                "MOBILITY": _opt_round(row.get("mobility")),
                "PERMEABILITY": _opt_round(row.get("permeability")),
                "TEMPERATURE": _opt_round(row.get("temperature"), 2),
                "TEMPERATURE_UOM": str(row.get("temperature_uom") or "degC"),
                "REMARKS": str(row.get("remarks") or ""),
                "FLUID_TYPE": str(row.get("fluid_type") or "UNASSIGNED"),
                "TEST_QUALITY": str(row.get("test_quality") or "VALID"),
                "ZONE": str(row.get("zone") or ""),
                "QC_SOURCE": str(row.get("qc_source") or "")
                if pd.notna(row.get("qc_source"))
                else "",
                "QC_REASON": str(row.get("qc_reason") or "")
                if pd.notna(row.get("qc_reason"))
                else "",
            }
            pressure_rows.append(p_entry)

        if include_las and include_point_sets and pressure_rows:
            try:
                mdt_las_df = pd.DataFrame(pressure_rows)
                mdt_las_str = export_to_las_string(
                    well_data=mdt_las_df,
                    well_name=w_name,
                    uwi=w_uwi,
                    depth_uom=w_uom,
                    vars_units={
                        "PRESSURE": str(pressure_rows[0].get("PRESSURE_UOM") or "psi"),
                        "MOBILITY": "mD/cP",
                        "PERMEABILITY": "mD",
                        "TEMPERATURE": str(
                            pressure_rows[0].get("TEMPERATURE_UOM") or "degC"
                        ),
                    },
                    parameters={"DATASET_TYPE": "DISCRETE_MDT_PRESSURE"},
                    well_header=w_hdr,
                )
                files_to_write.append(
                    (
                        f"{root_prefix}/04_core_and_pressure/las_point_sets/{safe_well}_MDT.las",
                        mdt_las_str,
                    )
                )
            except Exception as e:
                logger.debug(
                    f"Could not write discrete MDT LAS for well '{w_name}': {e}"
                )

    # 6. Collect Core RCA & SCAL RelPerm / Pc (pre-interpolate depths in bulk)
    rca_wide_rows: List[Dict[str, Any]] = []
    rca_long_rows: List[Dict[str, Any]] = []
    scal_relperm_rows: List[Dict[str, Any]] = []

    valid_samples = [
        (sname, s_info, round(float(s_info["depth"]), 4))
        for sname, s_info in core_data.items()
        if s_info.get("depth") is not None
    ]
    s_depth_tvd_map: Dict[str, Optional[float]] = {}
    if valid_samples:
        d_arr = np.array([v[2] for v in valid_samples], dtype=float)
        tvds_arr = _interpolate_tvd(d_arr, w_df, surveys_df)
        for (sname, _, _), tvd_v in zip(valid_samples, tvds_arr, strict=False):
            s_depth_tvd_map[sname] = (
                round(float(tvd_v), 4) if np.isfinite(tvd_v) else None
            )

    for sample_name, s_info in core_data.items():
        s_depth = s_info.get("depth")
        if s_depth is None:
            continue
        s_depth_f = round(float(s_depth), 4)
        s_tvd_f = s_depth_tvd_map.get(sample_name)
        real_sample_name = str(s_info.get("sample_name") or sample_name)
        wide_entry: Dict[str, Any] = {
            "WELL_NAME": w_name,
            "UWI": w_uwi,
            "SAMPLE_NAME": real_sample_name,
            "DEPTH": s_depth_f,
            "RAW_DEPTH": None,
            "SHIFT_M": None,
            "TVD": s_tvd_f,
            "TVDSS": _calc_tvdss(s_tvd_f),
            "CPORE": None,
            "CPERM": None,
            "CPORE_AMB": None,
            "CPERM_AIR": None,
            "FACIES": s_info.get("facies") or "",
            "DRYING_METHOD": s_info.get("drying_method") or "",
            "DESCRIPTION": s_info.get("description") or "",
            "REMARK": s_info.get("remark") or "",
        }

        meas_df = s_info.get("measurements")
        has_meas = False
        if isinstance(meas_df, pd.DataFrame) and not meas_df.empty:
            for _, m_row in meas_df.iterrows():
                prop_name = (
                    str(m_row.get("property") or m_row.get("property_name") or "")
                    .strip()
                    .upper()
                )
                val = m_row.get("value")
                unit = m_row.get("unit") or ""
                if prop_name and pd.notna(val):
                    has_meas = True
                    val_f = float(val)
                    if prop_name in ("POR", "PORO", "CPORE", "POROSITY"):
                        wide_entry["CPORE"] = val_f
                    elif prop_name in ("PERM", "K", "CPERM", "PERMEABILITY"):
                        wide_entry["CPERM"] = val_f
                    else:
                        wide_entry[prop_name] = val_f
                    rca_long_rows.append(
                        {
                            "WELL_NAME": w_name,
                            "UWI": w_uwi,
                            "SAMPLE_NAME": real_sample_name,
                            "DEPTH": s_depth_f,
                            "PROPERTY_NAME": prop_name,
                            "VALUE": val_f,
                            "UNIT": str(unit),
                        }
                    )

        if (
            has_meas
            or wide_entry["FACIES"]
            or wide_entry["DRYING_METHOD"]
            or wide_entry["DESCRIPTION"]
            or wide_entry["REMARK"]
        ):
            rca_wide_rows.append(wide_entry)

        # Relative permeability table per sample
        rp_df = s_info.get("relperm")
        if isinstance(rp_df, pd.DataFrame) and not rp_df.empty:
            for _, rp_row in rp_df.iterrows():
                rp_entry: Dict[str, Any] = {
                    "WELL_NAME": w_name,
                    "UWI": w_uwi,
                    "SAMPLE_NAME": real_sample_name,
                    "DEPTH": s_depth_f,
                }
                for col_k, col_v in rp_row.items():
                    col_u = str(col_k).upper()
                    if col_u in ("FLUID_SYSTEM", "PROCESS", "METHOD"):
                        rp_entry[col_u] = (
                            str(col_v).strip()
                            if pd.notna(col_v) and str(col_v).strip() != ""
                            else None
                        )
                        continue
                    try:
                        rp_entry[col_u] = float(col_v) if pd.notna(col_v) else None
                    except (TypeError, ValueError):
                        rp_entry[col_u] = str(col_v)
                scal_relperm_rows.append(rp_entry)

    # Check if CPORE/CPERM exist directly as curves on w_df
    if not rca_wide_rows and not w_df.empty and "DEPTH" in w_df.columns:
        has_cpore = "CPORE" in w_df.columns and w_df["CPORE"].notna().any()
        has_cperm = "CPERM" in w_df.columns and w_df["CPERM"].notna().any()
        if has_cpore or has_cperm:
            c_cols = ["DEPTH"] + [
                c
                for c in ("CPORE", "CPERM", "CPORE_AMB", "CPERM_AIR", "TVD", "TVDSS")
                if c in w_df.columns
            ]
            core_sub = w_df[c_cols].dropna(
                subset=[c for c in ("CPORE", "CPERM") if c in w_df.columns],
                how="all",
            )
            for idx_r, c_row in core_sub.iterrows():
                sname = f"PLUG-{idx_r + 1}"
                d_val = round(float(c_row["DEPTH"]), 4)
                tvd_v = (
                    round(float(c_row["TVD"]), 4)
                    if "TVD" in c_row and pd.notna(c_row["TVD"])
                    else None
                )
                tvdss_v = (
                    round(float(c_row["TVDSS"]), 4)
                    if "TVDSS" in c_row and pd.notna(c_row["TVDSS"])
                    else _calc_tvdss(tvd_v)
                )
                cpore_v = (
                    float(c_row["CPORE"])
                    if "CPORE" in c_row and pd.notna(c_row["CPORE"])
                    else None
                )
                cperm_v = (
                    float(c_row["CPERM"])
                    if "CPERM" in c_row and pd.notna(c_row["CPERM"])
                    else None
                )
                cpore_amb_v = (
                    float(c_row["CPORE_AMB"])
                    if "CPORE_AMB" in c_row and pd.notna(c_row["CPORE_AMB"])
                    else None
                )
                cperm_air_v = (
                    float(c_row["CPERM_AIR"])
                    if "CPERM_AIR" in c_row and pd.notna(c_row["CPERM_AIR"])
                    else None
                )
                w_entry = {
                    "WELL_NAME": w_name,
                    "UWI": w_uwi,
                    "SAMPLE_NAME": sname,
                    "DEPTH": d_val,
                    "RAW_DEPTH": None,
                    "SHIFT_M": None,
                    "TVD": tvd_v,
                    "TVDSS": tvdss_v,
                    "CPORE": cpore_v,
                    "CPERM": cperm_v,
                    "CPORE_AMB": cpore_amb_v,
                    "CPERM_AIR": cperm_air_v,
                    "FACIES": "",
                    "DRYING_METHOD": "",
                    "DESCRIPTION": "",
                    "REMARK": "Extracted from well log core curves",
                }
                rca_wide_rows.append(w_entry)

    # Export discrete LAS 2.0 point-set for RCA plugs (<well_name>_RCA.las)
    if include_las and include_point_sets and rca_wide_rows:
        try:
            rca_las_df = pd.DataFrame(rca_wide_rows)
            rca_las_str = export_to_las_string(
                well_data=rca_las_df,
                well_name=w_name,
                uwi=w_uwi,
                depth_uom=w_uom,
                parameters={"DATASET_TYPE": "DISCRETE_CORE_RCA"},
                well_header=w_hdr,
            )
            files_to_write.append(
                (
                    f"{root_prefix}/04_core_and_pressure/las_point_sets/{safe_well}_RCA.las",
                    rca_las_str,
                )
            )
        except Exception as e:
            logger.debug(f"Could not write discrete RCA LAS for well '{w_name}': {e}")

    # SCAL Pc rows
    scal_pc_rows: List[Dict[str, Any]] = []
    for pc_row in scal_pc_list:
        scal_pc_rows.append(
            {
                "WELL_NAME": w_name,
                "UWI": w_uwi,
                "SAMPLE_NAME": str(pc_row.get("sample_name") or ""),
                "DEPTH": round(float(pc_row["depth"]), 4)
                if pc_row.get("depth") is not None
                else None,
                "POROSITY": round(float(pc_row["porosity"]), 6)
                if pc_row.get("porosity") is not None
                and pd.notna(pc_row.get("porosity"))
                else None,
                "PERMEABILITY": round(float(pc_row["permeability"]), 6)
                if pc_row.get("permeability") is not None
                and pd.notna(pc_row.get("permeability"))
                else None,
                "PC": round(float(pc_row["pc"]), 6)
                if pc_row.get("pc") is not None
                else None,
                "SW": round(float(pc_row["sw"]), 6)
                if pc_row.get("sw") is not None
                else None,
                "EXPERIMENT_TYPE": str(pc_row.get("experiment_type") or "micp"),
                "CYCLE": str(pc_row.get("cycle") or "drainage"),
            }
        )

    # SCAL RelPerm Test Conditions & Wettability rows
    scal_rp_cond_rows: List[Dict[str, Any]] = []
    for cond_row in relperm_conds_list:
        if not isinstance(cond_row, dict):
            continue

        def _opt_rc_float(v: Any, nd: int = 6) -> Optional[float]:
            if v is None or pd.isna(v):
                return None
            try:
                f = float(v)
            except (TypeError, ValueError):
                return None
            return round(f, nd) if np.isfinite(f) else None

        def _opt_rc_str(v: Any) -> str:
            if v is None or pd.isna(v):
                return ""
            s = str(v).strip()
            return "" if s.lower() in ("nan", "none") else s

        scal_rp_cond_rows.append(
            {
                "WELL_NAME": w_name,
                "UWI": w_uwi,
                "SAMPLE_NAME": _opt_rc_str(cond_row.get("sample_name")),
                "DEPTH": _opt_rc_float(cond_row.get("depth"), 4),
                "FLUID_SYSTEM": _opt_rc_str(cond_row.get("fluid_system"))
                or "water_oil",
                "BASE_PERM_MD": _opt_rc_float(cond_row.get("base_perm_md"), 6),
                "BASE_PERM_TYPE": _opt_rc_str(cond_row.get("base_perm_type")),
                "MU_W_CP": _opt_rc_float(cond_row.get("mu_w_cp"), 6),
                "MU_O_CP": _opt_rc_float(cond_row.get("mu_o_cp"), 6),
                "MU_G_CP": _opt_rc_float(cond_row.get("mu_g_cp"), 6),
                "SWC_TEST": _opt_rc_float(cond_row.get("swc_test"), 6),
                "TEMPERATURE_C": _opt_rc_float(cond_row.get("temperature_c"), 4),
                "NET_STRESS_PSI": _opt_rc_float(cond_row.get("net_stress_psi"), 4),
                "AMOTT_INDEX": _opt_rc_float(cond_row.get("amott_index"), 6),
                "USBM_INDEX": _opt_rc_float(cond_row.get("usbm_index"), 6),
                "WETTABILITY": _opt_rc_str(cond_row.get("wettability")),
                "REMARKS": _opt_rc_str(cond_row.get("remarks")),
            }
        )

    # 7. Compute Zonal Reservoir Summary
    ressum_df = _compute_well_zonal_summary(
        well_name=w_name,
        well_df=w_df,
        tops_df=tops_df,
        cutoffs=w_cfg.get("ressum_cutoffs"),
        poro_sat_basis=poro_sat_basis,
    )

    # 8. Well Overview & Parameters Manifest
    min_d = (
        round(float(w_df["DEPTH"].min()), 2)
        if not w_df.empty and "DEPTH" in w_df.columns
        else None
    )
    max_d = (
        round(float(w_df["DEPTH"].max()), 2)
        if not w_df.empty and "DEPTH" in w_df.columns
        else None
    )
    curve_list = [
        str(c) for c in w_df.columns if str(c).upper() not in ("WELL_NAME", "UWI")
    ]
    overview_row = {
        "WELL_NAME": w_name,
        "UWI": w_uwi,
        "DEPTH_UOM": w_uom,
        "DATUM_ELEVATION": round(datum_elev_f, 4) if datum_elev is not None else 0.0,
        "MIN_DEPTH": min_d,
        "MAX_DEPTH": max_d,
        "ROW_COUNT": int(len(w_df)),
        "CURVE_COUNT": len(curve_list),
        "FORMATION_TOPS_COUNT": int(len(tops_df)),
        "FLUID_CONTACTS_COUNT": int(len(contacts_df)),
        "PERFORATIONS_COUNT": int(len(perfs_df)),
        "HOLE_SECTIONS_COUNT": int(len(hole_sections_df)),
        "MUD_GAS_PEAKS_COUNT": int(len(mud_gas_df)),
        "SURVEY_POINTS_COUNT": int(len(surveys_df)),
        "PRESSURE_TESTS_COUNT": int(len(pressure_df)),
        "CORE_RCA_SAMPLES_COUNT": int(len(rca_wide_rows)),
        "SCAL_PC_POINTS_COUNT": int(len(scal_pc_list)),
        "SCAL_RELPERM_POINTS_COUNT": int(len(scal_relperm_rows)),
        "SCAL_RELPERM_CONDITIONS_COUNT": int(len(scal_rp_cond_rows)),
        "CURVES": ", ".join(curve_list),
    }
    manifest_well = {
        "uwi": w_uwi,
        "depth_uom": w_uom,
        "datum_elevation": round(datum_elev_f, 4) if datum_elev is not None else 0.0,
        "min_depth": min_d,
        "max_depth": max_d,
        "row_count": int(len(w_df)),
        "curves": curve_list,
        "curve_metadata": _sanitize_json_value(curve_metadata),
        "header": header_row,
        "well_header_data": _sanitize_json_value(w_hdr),
        "parameters": _sanitize_json_value(w_cfg),
    }

    return {
        "well_name": w_name,
        "files_to_write": files_to_write,
        "header_row": header_row,
        "tops_rows": tops_rows,
        "contacts_rows": contacts_rows,
        "perfs_rows": perfs_rows,
        "hole_sections_rows": hole_sections_rows,
        "mud_gas_rows": mud_gas_rows,
        "surveys_rows": surveys_rows,
        "pressure_rows": pressure_rows,
        "rca_wide_rows": rca_wide_rows,
        "rca_long_rows": rca_long_rows,
        "scal_pc_rows": scal_pc_rows,
        "scal_relperm_rows": scal_relperm_rows,
        "scal_rp_cond_rows": scal_rp_cond_rows,
        "ressum_df": ressum_df,
        "overview_row": overview_row,
        "manifest_well": manifest_well,
    }


def _write_handover_archive(
    zip_target: Union[io.BytesIO, str, Path],
    *,
    project_name: str,
    project_description: str,
    wells_bundle: List[Dict[str, Any]],
    include_las: bool = True,
    include_excel: bool = True,
    project_config: Optional[Dict[str, Any]] = None,
    options: Optional[DeliverablesOptions] = None,
    fluid_systems: Optional[pd.DataFrame] = None,
    electrical_zones: Optional[pd.DataFrame] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> None:
    """Core streaming handover archive writer targeting either a disk path or BytesIO.

    Processes wells in a bounded sliding window (at most 2 wells in flight) and
    streams each well's LAS files directly into the zip archive before releasing
    their uncompressed strings, avoiding multi-hundred-MB RAM spikes on multi-well
    exports.
    """

    def _progress(pct: int, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, stage)

    def _check_cancel() -> None:
        if cancel_check is not None:
            cancel_check()

    _check_cancel()
    _progress(12, "Resolving deliverables context...")
    opts = options or DeliverablesOptions(
        include_las=include_las,
        include_excel=include_excel,
    )
    profile = opts.normalized_profile()
    effective_include_las = bool(include_las and opts.include_las)
    effective_include_excel = bool(include_excel and opts.include_excel)

    deliv_ctx = resolve_deliverables_context(
        project_name=project_name,
        project_description=project_description,
        wells_bundle=wells_bundle,
        project_config=project_config,
        options=opts,
    )

    # Precompute SATNUM map so SATNUM curve is embedded directly in exported LAS files & SHF table
    satnum_map: Dict[int, int] = {}
    try:
        satnum_map, _ = build_rt_to_satnum_mapping(deliv_ctx)
    except Exception as e:
        logger.debug(f"Could not precompute SATNUM map: {e}")

    # Propagate SATNUM curve onto a shallow copy of each bundle's data for LAS writing
    if satnum_map:
        satnum_by_well = {
            w_ctx.name: w_ctx.df["SATNUM"]
            for w_ctx in deliv_ctx.wells
            if "SATNUM" in w_ctx.df.columns
        }
        enriched_bundles: List[Dict[str, Any]] = []
        for b in wells_bundle:
            b_copy = dict(b)
            b_name = str(b.get("name") or "")
            if (
                b_name in satnum_by_well
                and isinstance(b.get("data"), pd.DataFrame)
                and len(b["data"]) == len(satnum_by_well[b_name])
                and "SATNUM" not in b["data"].columns
            ):
                df_c = b["data"].copy()
                df_c["SATNUM"] = satnum_by_well[b_name].to_numpy()
                b_copy["data"] = df_c
            enriched_bundles.append(b_copy)
    else:
        enriched_bundles = wells_bundle

    # Profile-specific LAS writing control: dynamic_model & resource_assessment focus on domain tables/decks
    # (raw logs are still written for them unless the user turns include_raw_logs off)
    write_well_las = effective_include_las and (
        profile not in ("dynamic_model", "resource_assessment") or opts.include_raw_logs
    )

    # Package content rules:
    # - interpretation: interpreted curves, parameters, headers, tops/contacts, zone
    #   summaries and core calibration audit. No raw acquisition tables or point-sets.
    # - project_archive: everything needed to rebuild the project; no deliverables.
    is_interpretation = profile == "interpretation"
    write_raw_tables = not is_interpretation
    write_legacy_swof = profile not in TYPED_PACKAGE_PROFILES
    effective_curve_set = opts.effective_curve_set()
    scope = "wells" if str(opts.scope or "").strip().lower() == "wells" else "project"

    safe_proj = _sanitize_name(project_name)
    root_suffix = PACKAGE_ROOT_SUFFIX.get(profile, "Handover")
    root_prefix = f"{safe_proj}_{root_suffix}"

    all_headers_rows: List[Dict[str, Any]] = []
    all_tops_rows: List[Dict[str, Any]] = []
    all_contacts_rows: List[Dict[str, Any]] = []
    all_perfs_rows: List[Dict[str, Any]] = []
    all_hole_sections_rows: List[Dict[str, Any]] = []
    all_mud_gas_rows: List[Dict[str, Any]] = []
    all_surveys_rows: List[Dict[str, Any]] = []
    all_pressure_rows: List[Dict[str, Any]] = []
    all_rca_wide_rows: List[Dict[str, Any]] = []
    all_rca_long_rows: List[Dict[str, Any]] = []
    all_scal_pc_rows: List[Dict[str, Any]] = []
    all_scal_relperm_rows: List[Dict[str, Any]] = []
    all_scal_rp_cond_rows: List[Dict[str, Any]] = []
    all_ressum_dfs: List[pd.DataFrame] = []
    wells_overview_rows: List[Dict[str, Any]] = []
    params_manifest_wells: Dict[str, Any] = {}

    with zipfile.ZipFile(
        zip_target, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as zf:
        well_names_exported: List[str] = []
        total_wells = len(enriched_bundles)

        def _consume_well_result(pw: Dict[str, Any], idx_done: int) -> None:
            w_label = str(pw["well_name"])
            well_names_exported.append(w_label)
            for fpath, fcontent in pw["files_to_write"]:
                zf.writestr(fpath, fcontent)
            # Release large uncompressed LAS strings immediately after writing to zip
            pw["files_to_write"].clear()
            all_headers_rows.append(pw["header_row"])
            all_tops_rows.extend(pw["tops_rows"])
            all_contacts_rows.extend(pw["contacts_rows"])
            all_perfs_rows.extend(pw["perfs_rows"])
            all_hole_sections_rows.extend(pw["hole_sections_rows"])
            all_mud_gas_rows.extend(pw.get("mud_gas_rows", []))
            all_surveys_rows.extend(pw["surveys_rows"])
            all_pressure_rows.extend(pw["pressure_rows"])
            all_rca_wide_rows.extend(pw["rca_wide_rows"])
            all_rca_long_rows.extend(pw["rca_long_rows"])
            all_scal_pc_rows.extend(pw["scal_pc_rows"])
            all_scal_relperm_rows.extend(pw["scal_relperm_rows"])
            all_scal_rp_cond_rows.extend(pw.get("scal_rp_cond_rows", []))
            if not pw["ressum_df"].empty:
                all_ressum_dfs.append(pw["ressum_df"])
            wells_overview_rows.append(pw["overview_row"])
            params_manifest_wells[w_label] = pw["manifest_well"]
            if total_wells > 0:
                pct = 15 + int(50 * idx_done / total_wells)
                _progress(pct, f"Packaged well {idx_done}/{total_wells} ({w_label})")

        # Bounded sliding-window well streaming: caps peak LAS RAM to <=2 wells at a time
        if total_wells > 1:
            max_w = max(1, min(2, os.cpu_count() or 1))
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as pool:
                pending: List[concurrent.futures.Future[Dict[str, Any]]] = []
                next_idx = 0
                done_count = 0
                while next_idx < total_wells and len(pending) < max_w:
                    _check_cancel()
                    pending.append(
                        pool.submit(
                            _process_single_well_bundle,
                            enriched_bundles[next_idx],
                            write_well_las,
                            root_prefix,
                            curve_set=effective_curve_set,
                            poro_sat_basis=deliv_ctx.poro_sat_basis,
                            tvdss_sign=deliv_ctx.units.tvdss_sign,
                            unit_system=deliv_ctx.units.unit_system,
                            include_point_sets=write_raw_tables,
                        )
                    )
                    next_idx += 1
                while pending:
                    _check_cancel()
                    fut = pending.pop(0)
                    pw = fut.result()
                    done_count += 1
                    _consume_well_result(pw, done_count)
                    if next_idx < total_wells:
                        _check_cancel()
                        pending.append(
                            pool.submit(
                                _process_single_well_bundle,
                                enriched_bundles[next_idx],
                                write_well_las,
                                root_prefix,
                                curve_set=effective_curve_set,
                                poro_sat_basis=deliv_ctx.poro_sat_basis,
                                tvdss_sign=deliv_ctx.units.tvdss_sign,
                                unit_system=deliv_ctx.units.unit_system,
                                include_point_sets=write_raw_tables,
                            )
                        )
                        next_idx += 1
        elif total_wells == 1:
            _check_cancel()
            pw0 = _process_single_well_bundle(
                enriched_bundles[0],
                write_well_las,
                root_prefix,
                curve_set=effective_curve_set,
                poro_sat_basis=deliv_ctx.poro_sat_basis,
                tvdss_sign=deliv_ctx.units.tvdss_sign,
                unit_system=deliv_ctx.units.unit_system,
                include_point_sets=write_raw_tables,
            )
            _consume_well_result(pw0, 1)

        _check_cancel()
        _progress(68, "Writing multi-well CSV tables...")

        # Convert collected lists to DataFrames with clean headers even when empty
        headers_out_df = (
            pd.DataFrame(all_headers_rows)
            if all_headers_rows
            else pd.DataFrame(
                columns=[
                    "WELL_NAME",
                    "UWI",
                    "DEPTH_UOM",
                    "DATUM_TYPE",
                    "DATUM_ELEVATION",
                    "KB",
                    "DF",
                    "GL",
                    "WATER_DEPTH",
                    "TOTAL_DEPTH",
                    "X_COORD",
                    "Y_COORD",
                    "LAT",
                    "LON",
                    "CRS",
                    "FIELD",
                    "COMPANY",
                    "COUNTRY",
                    "LOCATION",
                ]
            )
        )
        from quick_pp.database.models import PERFORATION_TEST_COLUMNS

        tops_out_df = (
            pd.DataFrame(all_tops_rows)
            if all_tops_rows
            else pd.DataFrame(
                columns=[
                    "WELL_NAME",
                    "UWI",
                    "TOP_NAME",
                    "MD",
                    "TVD",
                    "TVDSS",
                    "DEPTH_UOM",
                    "FAULT_BLOCK",
                    "PRESSURE_SYSTEM",
                ]
            )
        )
        contacts_out_df = (
            pd.DataFrame(all_contacts_rows)
            if all_contacts_rows
            else pd.DataFrame(
                columns=[
                    "WELL_NAME",
                    "UWI",
                    "CONTACT_NAME",
                    "MD",
                    "TVD",
                    "TVDSS",
                    "TVDSS_OVERRIDE",
                    "CONTACT_TYPE",
                    "ZONE",
                    "FAULT_BLOCK",
                    "SOURCE",
                    "REMARKS",
                    "DEPTH_UOM",
                ]
            )
        )
        perfs_out_df = (
            pd.DataFrame(all_perfs_rows)
            if all_perfs_rows
            else pd.DataFrame(
                columns=[
                    "WELL_NAME",
                    "UWI",
                    "PERF_NAME",
                    "TOP_MD",
                    "BOTTOM_MD",
                    "TOP_TVD",
                    "BOTTOM_TVD",
                    "TOP_TVDSS",
                    "BOTTOM_TVDSS",
                    "DESCRIPTION",
                    "DEPTH_UOM",
                    *[c[0].upper() for c in PERFORATION_TEST_COLUMNS],
                ]
            )
        )
        hole_sections_out_df = (
            pd.DataFrame(all_hole_sections_rows)
            if all_hole_sections_rows
            else pd.DataFrame(
                columns=[
                    "WELL_NAME",
                    "UWI",
                    "SECTION_NAME",
                    "TOP_MD",
                    "BOTTOM_MD",
                    "TOP_TVD",
                    "BOTTOM_TVD",
                    "TOP_TVDSS",
                    "BOTTOM_TVDSS",
                    "BIT_SIZE",
                    "MUD_TYPE",
                    "MUD_WEIGHT",
                    "MUD_SALINITY",
                    "RMF",
                    "RMF_TEMP",
                    "BHT",
                    "BHT_DEPTH",
                    "RM",
                    "RM_TEMP",
                    "RMC",
                    "RMC_TEMP",
                    "FILTRATE_DENSITY",
                    "KCL_PCT",
                    "BARITE",
                    "DEPTH_UOM",
                ]
            )
        )
        mud_gas_out_df = (
            pd.DataFrame(all_mud_gas_rows)
            if all_mud_gas_rows
            else pd.DataFrame(
                columns=[
                    "WELL_NAME",
                    "UWI",
                    "PEAK_NAME",
                    "DEPTH",
                    "DEPTH_BOTTOM",
                    "TVD",
                    "TVDSS",
                    "TGAS",
                    "C1",
                    "C2",
                    "C3",
                    "IC4",
                    "NC4",
                    "C4",
                    "IC5",
                    "NC5",
                    "C5",
                    "REMARKS",
                    "DEPTH_UOM",
                ]
            )
        )
        surveys_out_df = (
            pd.DataFrame(all_surveys_rows)
            if all_surveys_rows
            else pd.DataFrame(
                columns=[
                    "WELL_NAME",
                    "UWI",
                    "MD",
                    "INC",
                    "AZIM",
                    "TVD",
                    "TVDSS",
                    "DEPTH_UOM",
                ]
            )
        )
        rca_wide_out_df = (
            pd.DataFrame(all_rca_wide_rows)
            if all_rca_wide_rows
            else pd.DataFrame(
                columns=[
                    "WELL_NAME",
                    "UWI",
                    "SAMPLE_NAME",
                    "DEPTH",
                    "RAW_DEPTH",
                    "SHIFT_M",
                    "TVD",
                    "TVDSS",
                    "CPORE",
                    "CPERM",
                    "CPORE_AMB",
                    "CPERM_AIR",
                    "FACIES",
                    "DRYING_METHOD",
                    "DESCRIPTION",
                    "REMARK",
                ]
            )
        )
        rca_long_out_df = (
            pd.DataFrame(all_rca_long_rows)
            if all_rca_long_rows
            else pd.DataFrame(
                columns=[
                    "WELL_NAME",
                    "UWI",
                    "SAMPLE_NAME",
                    "DEPTH",
                    "PROPERTY_NAME",
                    "VALUE",
                    "UNIT",
                ]
            )
        )
        pressure_out_df = (
            pd.DataFrame(all_pressure_rows)
            if all_pressure_rows
            else pd.DataFrame(
                columns=[
                    "WELL_NAME",
                    "UWI",
                    "DEPTH",
                    "TVD",
                    "TVDSS",
                    "TVDSS_OVERRIDE",
                    "PRESSURE",
                    "PRESSURE_UOM",
                    "MOBILITY",
                    "PERMEABILITY",
                    "TEMPERATURE",
                    "TEMPERATURE_UOM",
                    "REMARKS",
                    "FLUID_TYPE",
                    "TEST_QUALITY",
                    "ZONE",
                    "QC_SOURCE",
                    "QC_REASON",
                ]
            )
        )
        scal_pc_out_df = (
            pd.DataFrame(all_scal_pc_rows)
            if all_scal_pc_rows
            else pd.DataFrame(
                columns=[
                    "WELL_NAME",
                    "UWI",
                    "SAMPLE_NAME",
                    "DEPTH",
                    "POROSITY",
                    "PERMEABILITY",
                    "PC",
                    "SW",
                    "EXPERIMENT_TYPE",
                    "CYCLE",
                ]
            )
        )
        scal_rp_out_df = (
            pd.DataFrame(all_scal_relperm_rows)
            if all_scal_relperm_rows
            else pd.DataFrame(
                columns=[
                    "WELL_NAME",
                    "UWI",
                    "SAMPLE_NAME",
                    "DEPTH",
                    "FLUID_SYSTEM",
                    "PROCESS",
                    "METHOD",
                    "SATURATION",
                    "KR_WATER",
                    "KR_OIL",
                ]
            )
        )
        scal_rp_cond_out_df = (
            pd.DataFrame(all_scal_rp_cond_rows)
            if all_scal_rp_cond_rows
            else pd.DataFrame(
                columns=[
                    "WELL_NAME",
                    "UWI",
                    "SAMPLE_NAME",
                    "DEPTH",
                    "FLUID_SYSTEM",
                    "BASE_PERM_MD",
                    "BASE_PERM_TYPE",
                    "MU_W_CP",
                    "MU_O_CP",
                    "MU_G_CP",
                    "SWC_TEST",
                    "TEMPERATURE_C",
                    "NET_STRESS_PSI",
                    "AMOTT_INDEX",
                    "USBM_INDEX",
                    "WETTABILITY",
                    "REMARKS",
                ]
            )
        )
        ressum_out_df = (
            pd.concat(all_ressum_dfs, ignore_index=True)
            if all_ressum_dfs
            else pd.DataFrame(
                columns=[
                    "WELL_NAME",
                    "zones",
                    "flag",
                    "top",
                    "bottom",
                    "gross",
                    "net",
                    "ntg",
                    "av_vshale",
                    "av_phit",
                    "av_swt",
                    "av_bvhc",
                    "av_perm_am",
                    "av_perm_gm",
                    "av_perm_hm",
                    "av_perm_pw",
                    "kv_kh_ratio",
                ]
            )
        )
        overview_out_df = pd.DataFrame(wells_overview_rows)

        # Write CSV tables into the archive
        zf.writestr(
            f"{root_prefix}/02_tops_and_contacts/formation_tops.csv",
            tops_out_df.to_csv(index=False),
        )
        zf.writestr(
            f"{root_prefix}/02_tops_and_contacts/fluid_contacts.csv",
            contacts_out_df.to_csv(index=False),
        )
        fluid_systems_out_df = (
            fluid_systems.rename(
                columns={
                    "name": "PRESSURE_SYSTEM",
                    "formation_water_salinity_ppm": "WATER_SALINITY_PPM",
                    "rw_ref": "RW_REF",
                    "rw_ref_temp_c": "RW_REF_TEMP_C",
                    "salinity_source": "SALINITY_SOURCE",
                    "oil_api": "OIL_API",
                    "gor_scf_stb": "GOR_SCF_STB",
                    "gas_sg": "GAS_SG",
                }
            )
            if isinstance(fluid_systems, pd.DataFrame) and not fluid_systems.empty
            else pd.DataFrame()
        )
        if not fluid_systems_out_df.empty:
            zf.writestr(
                f"{root_prefix}/02_tops_and_contacts/fluid_systems.csv",
                fluid_systems_out_df.to_csv(index=False),
            )
        electrical_zones_out_df = (
            electrical_zones.rename(
                columns={
                    "zone_name": "ZONE",
                    "a": "A",
                    "m_mode": "M_MODE",
                    "m": "M",
                    "m_slope": "M_SLOPE",
                    "m_intercept": "M_INTERCEPT",
                    "n": "N",
                    "m_source": "M_SOURCE",
                    "n_source": "N_SOURCE",
                    "exponent_basis": "EXPONENT_BASIS",
                    "wettability": "WETTABILITY",
                    "net_stress_psi": "NET_STRESS_PSI",
                    "remarks": "REMARKS",
                }
            )
            if isinstance(electrical_zones, pd.DataFrame) and not electrical_zones.empty
            else pd.DataFrame()
        )
        if not electrical_zones_out_df.empty:
            zf.writestr(
                f"{root_prefix}/02_tops_and_contacts/electrical_zones.csv",
                electrical_zones_out_df.to_csv(index=False),
            )
        zf.writestr(
            f"{root_prefix}/03_surveys/well_headers_and_datum.csv",
            headers_out_df.to_csv(index=False),
        )
        if write_raw_tables:
            zf.writestr(
                f"{root_prefix}/02_tops_and_contacts/perforations.csv",
                perfs_out_df.to_csv(index=False),
            )
            zf.writestr(
                f"{root_prefix}/02_tops_and_contacts/hole_sections.csv",
                hole_sections_out_df.to_csv(index=False),
            )
            zf.writestr(
                f"{root_prefix}/03_surveys/well_surveys.csv",
                surveys_out_df.to_csv(index=False),
            )
            zf.writestr(
                f"{root_prefix}/04_core_and_pressure/core_rca_points.csv",
                rca_wide_out_df.to_csv(index=False),
            )
            zf.writestr(
                f"{root_prefix}/04_core_and_pressure/core_measurements_long.csv",
                rca_long_out_df.to_csv(index=False),
            )
            zf.writestr(
                f"{root_prefix}/04_core_and_pressure/pressure_tests_mdt.csv",
                pressure_out_df.to_csv(index=False),
            )
            if not mud_gas_out_df.empty:
                zf.writestr(
                    f"{root_prefix}/04_core_and_pressure/mud_gas_peaks.csv",
                    mud_gas_out_df.to_csv(index=False),
                )
            zf.writestr(
                f"{root_prefix}/05_scal_and_sim/scal_capillary_pressure.csv",
                scal_pc_out_df.to_csv(index=False),
            )
            zf.writestr(
                f"{root_prefix}/05_scal_and_sim/scal_relperm_tables.csv",
                scal_rp_out_df.to_csv(index=False),
            )
            if not scal_rp_cond_out_df.empty:
                zf.writestr(
                    f"{root_prefix}/05_scal_and_sim/scal_relperm_conditions.csv",
                    scal_rp_cond_out_df.to_csv(index=False),
                )

        # Build Static, Dynamic, Uncertainty, PRMS Resource Assessment, Core Audit & Pre-Flight Validation Gates
        _check_cancel()
        _progress(74, "Building deliverables & audit tables...")
        static_bundle = None
        dynamic_bundle = None
        uncertainty_bundle = None
        resource_bundle = None
        validation_report = None
        core_audit_df = pd.DataFrame()

        try:
            core_audit_df = build_core_calibration_audit(deliv_ctx)
        except Exception as e:
            logger.debug(f"Could not compute core calibration audit: {e}")

        if profile in (
            "full_handover",
            "static_model",
            "dynamic_model",
            "resource_assessment",
        ):
            try:
                static_bundle = build_static_model_deliverables(
                    deliv_ctx, satnum_map=satnum_map
                )
            except Exception as e:
                logger.warning(f"Failed to build static model deliverables: {e}")

        if profile in (
            "full_handover",
            "dynamic_model",
            "static_model",
            "resource_assessment",
        ):
            try:
                shf_for_dyn = (
                    static_bundle.shf_table_df
                    if static_bundle is not None
                    else pd.DataFrame()
                )
                dynamic_bundle = build_dynamic_model_deliverables(
                    deliv_ctx, shf_df=shf_for_dyn
                )
            except Exception as e:
                logger.warning(f"Failed to build dynamic model deliverables: {e}")

        if static_bundle is not None and dynamic_bundle is not None:
            try:
                validation_report = run_preflight_validation(
                    deliv_ctx, static_bundle, dynamic_bundle
                )
            except Exception as e:
                logger.warning(f"Failed to run pre-flight validation gates: {e}")

        if (
            opts.include_uncertainty_scenarios
            and profile
            in ("full_handover", "static_model", "dynamic_model", "resource_assessment")
            and static_bundle is not None
        ):
            try:
                uncertainty_bundle = build_petrophysical_uncertainty_matrix(
                    deliv_ctx, static_bundle, dynamic_bundle
                )
            except Exception as e:
                logger.warning(f"Failed to build uncertainty matrix: {e}")

        if (
            profile == "resource_assessment"
            or (profile == "full_handover" and opts.include_resource_assessment)
        ) and static_bundle is not None:
            try:
                resource_bundle = build_resource_assessment_deliverables(
                    deliv_ctx, static_bundle, dynamic_bundle
                )
            except Exception as e:
                logger.warning(
                    f"Failed to build PRMS resource assessment deliverables: {e}"
                )

        # Write calibrated multi-SATNUM Eclipse SWOF deck into 05_scal_and_sim (replacing legacy default).
        # Archive/interpretation packages carry no simulator decks (they are deliverables).
        try:
            if not write_legacy_swof:
                pass
            elif dynamic_bundle is not None and dynamic_bundle.eclipse_swof_inc:
                zf.writestr(
                    f"{root_prefix}/05_scal_and_sim/eclipse_swof.inc",
                    dynamic_bundle.eclipse_swof_inc,
                )
            else:
                swof_res = generate_swof_table(n_points=21, model="corey")
                zf.writestr(
                    f"{root_prefix}/05_scal_and_sim/eclipse_swof.inc",
                    swof_res["swof_keyword"],
                )
        except Exception as e:
            logger.debug(f"Could not generate SWOF table: {e}")

        # Write Zonal Reservoir Summary CSV
        zf.writestr(
            f"{root_prefix}/06_summaries_and_audit/reservoir_summary_by_zone.csv",
            ressum_out_df.to_csv(index=False),
        )
        zf.writestr(
            f"{root_prefix}/06_summaries_and_audit/wells_overview.csv",
            overview_out_df.to_csv(index=False),
        )

        # Write 07_static_model/ deliverables
        if profile in ("full_handover", "static_model") and static_bundle is not None:
            zf.writestr(
                f"{root_prefix}/07_static_model/reservoir_summary_well_zone.csv",
                static_bundle.ressum_well_zone_df.to_csv(index=False),
            )
            zf.writestr(
                f"{root_prefix}/07_static_model/reservoir_summary_well_zone_rt.csv",
                static_bundle.ressum_well_zone_rt_df.to_csv(index=False),
            )
            zf.writestr(
                f"{root_prefix}/07_static_model/shf_parameters.csv",
                static_bundle.shf_table_df.to_csv(index=False),
            )
            if (
                hasattr(static_bundle, "shf_compartments_df")
                and not static_bundle.shf_compartments_df.empty
            ):
                zf.writestr(
                    f"{root_prefix}/07_static_model/shf_compartments_fwl.csv",
                    static_bundle.shf_compartments_df.to_csv(index=False),
                )
            zf.writestr(
                f"{root_prefix}/07_static_model/Upscaling_and_QC_Spec.md",
                static_bundle.upscaling_qc_spec_md,
            )
            if not static_bundle.blocked_logs_df.empty:
                zf.writestr(
                    f"{root_prefix}/07_static_model/blocked_well_logs.csv",
                    static_bundle.blocked_logs_df.to_csv(index=False),
                )
            if not static_bundle.upscaling_bias_qc_df.empty:
                zf.writestr(
                    f"{root_prefix}/07_static_model/upscaling_bias_qc.csv",
                    static_bundle.upscaling_bias_qc_df.to_csv(index=False),
                )
            if effective_include_las and static_bundle.blocked_by_well:
                for b_wname, b_df in static_bundle.blocked_by_well.items():
                    try:
                        safe_bw = _sanitize_name(b_wname)
                        b_las = export_to_las_string(
                            well_data=b_df,
                            well_name=b_wname,
                            parameters={
                                "DATASET_TYPE": "BLOCKED_STATIC_CPI",
                                "PORO_SAT_BASIS": deliv_ctx.poro_sat_basis,
                                "UNIT_SYSTEM": deliv_ctx.units.unit_system,
                                "CELL_SIZE": opts.cell_size or 2.0,
                            },
                        )
                        zf.writestr(
                            f"{root_prefix}/07_static_model/blocked_las/{safe_bw}_blocked.las",
                            b_las,
                        )
                    except Exception as b_exc:
                        logger.debug(
                            f"Could not write blocked LAS for well '{b_wname}': {b_exc}"
                        )
            for qc_wname, png_bytes in static_bundle.qc_plot_pngs.items():
                safe_qw = _sanitize_name(qc_wname)
                zf.writestr(
                    f"{root_prefix}/07_static_model/qc_plots/upscaling_qc_{safe_qw}.png",
                    png_bytes,
                )
            # Petrel-ready ASCII exports & guide
            zf.writestr(
                f"{root_prefix}/07_static_model/petrel/Well_Heads_Petrel.txt",
                format_petrel_well_heads_ascii(headers_out_df, deliv_ctx),
            )
            zf.writestr(
                f"{root_prefix}/07_static_model/petrel/Well_Tops_Petrel.txt",
                format_petrel_well_tops_ascii(tops_out_df, deliv_ctx),
            )
            zf.writestr(
                f"{root_prefix}/07_static_model/petrel/Petrel_Import_Guide.md",
                generate_petrel_import_guide_md(deliv_ctx),
            )

        # Write 08_dynamic_model/ deliverables
        if profile in ("full_handover", "dynamic_model") and dynamic_bundle is not None:
            zf.writestr(
                f"{root_prefix}/08_dynamic_model/RT_to_SATNUM_Mapping.csv",
                dynamic_bundle.rt_satnum_df.to_csv(index=False),
            )
            zf.writestr(
                f"{root_prefix}/08_dynamic_model/SATNUM_Endpoints_ENDSCALE.csv",
                dynamic_bundle.endpoints_df.to_csv(index=False),
            )
            zf.writestr(
                f"{root_prefix}/08_dynamic_model/Fluid_Contacts_EQUIL.csv",
                dynamic_bundle.equil_df.to_csv(index=False),
            )
            zf.writestr(
                f"{root_prefix}/08_dynamic_model/k_phi_Transforms_by_RT.csv",
                dynamic_bundle.k_phi_df.to_csv(index=False),
            )
            zf.writestr(
                f"{root_prefix}/08_dynamic_model/Rock_Compressibility.csv",
                dynamic_bundle.rock_comp_df.to_csv(index=False),
            )
            zf.writestr(
                f"{root_prefix}/08_dynamic_model/kh_Reconciliation.csv",
                dynamic_bundle.kh_reconciliation_df.to_csv(index=False),
            )
            # Eclipse / Intersect / tNavigator include decks
            zf.writestr(
                f"{root_prefix}/08_dynamic_model/eclipse/SWOF.inc",
                dynamic_bundle.eclipse_swof_inc,
            )
            zf.writestr(
                f"{root_prefix}/08_dynamic_model/eclipse/SGOF.inc",
                dynamic_bundle.eclipse_sgof_inc,
            )
            if dynamic_bundle.eclipse_swof_low_inc:
                zf.writestr(
                    f"{root_prefix}/08_dynamic_model/eclipse/SWOF_LOW.inc",
                    dynamic_bundle.eclipse_swof_low_inc,
                )
            if dynamic_bundle.eclipse_swof_high_inc:
                zf.writestr(
                    f"{root_prefix}/08_dynamic_model/eclipse/SWOF_HIGH.inc",
                    dynamic_bundle.eclipse_swof_high_inc,
                )
            if dynamic_bundle.eclipse_sgof_low_inc:
                zf.writestr(
                    f"{root_prefix}/08_dynamic_model/eclipse/SGOF_LOW.inc",
                    dynamic_bundle.eclipse_sgof_low_inc,
                )
            if dynamic_bundle.eclipse_sgof_high_inc:
                zf.writestr(
                    f"{root_prefix}/08_dynamic_model/eclipse/SGOF_HIGH.inc",
                    dynamic_bundle.eclipse_sgof_high_inc,
                )
            zf.writestr(
                f"{root_prefix}/08_dynamic_model/eclipse/SWFN_SGFN_SOF3.inc",
                dynamic_bundle.eclipse_three_phase_inc,
            )
            zf.writestr(
                f"{root_prefix}/08_dynamic_model/eclipse/JFUNC.inc",
                dynamic_bundle.eclipse_jfunc_inc,
            )
            zf.writestr(
                f"{root_prefix}/08_dynamic_model/eclipse/ENDSCALE.inc",
                dynamic_bundle.eclipse_endscale_inc,
            )
            zf.writestr(
                f"{root_prefix}/08_dynamic_model/eclipse/EQUIL.inc",
                dynamic_bundle.eclipse_equil_inc,
            )
            zf.writestr(
                f"{root_prefix}/08_dynamic_model/eclipse/ROCK.inc",
                dynamic_bundle.eclipse_rock_inc,
            )
            if dynamic_bundle.eclipse_ehystr_inc:
                zf.writestr(
                    f"{root_prefix}/08_dynamic_model/eclipse/EHYSTR.inc",
                    dynamic_bundle.eclipse_ehystr_inc,
                )
            # CMG IMEX / GEM decks
            zf.writestr(
                f"{root_prefix}/08_dynamic_model/cmg/rockfluid_swt_slt.inc",
                dynamic_bundle.cmg_rockfluid_inc,
            )
            zf.writestr(
                f"{root_prefix}/08_dynamic_model/cmg/rock_cpor.inc",
                dynamic_bundle.cmg_rock_inc,
            )

        if validation_report is not None:
            zf.writestr(
                f"{root_prefix}/06_summaries_and_audit/PreFlight_Gate_Checks.csv",
                validation_report.to_dataframe().to_csv(index=False),
            )
            if not validation_report.reconciliation_df.empty:
                zf.writestr(
                    f"{root_prefix}/06_summaries_and_audit/Static_Dynamic_Reconciliation.csv",
                    validation_report.reconciliation_df.to_csv(index=False),
                )
        if not core_audit_df.empty:
            zf.writestr(
                f"{root_prefix}/06_summaries_and_audit/Core_Calibration_Audit.csv",
                core_audit_df.to_csv(index=False),
            )

        # Write 09_uncertainty_and_scenarios/ deliverables
        if uncertainty_bundle is not None:
            zf.writestr(
                f"{root_prefix}/09_uncertainty_and_scenarios/Petrophysical_Uncertainty_Matrix.csv",
                uncertainty_bundle.matrix_df.to_csv(index=False),
            )
            if not uncertainty_bundle.log_matrix_df.empty:
                zf.writestr(
                    f"{root_prefix}/09_uncertainty_and_scenarios/Log_CPI_Uncertainty_Matrix.csv",
                    uncertainty_bundle.log_matrix_df.to_csv(index=False),
                )
            if not uncertainty_bundle.shf_matrix_df.empty:
                zf.writestr(
                    f"{root_prefix}/09_uncertainty_and_scenarios/SHF_Model_Uncertainty_Matrix.csv",
                    uncertainty_bundle.shf_matrix_df.to_csv(index=False),
                )
            zf.writestr(
                f"{root_prefix}/09_uncertainty_and_scenarios/Low_Base_High_Scenarios.csv",
                uncertainty_bundle.scenarios_df.to_csv(index=False),
            )
            if (
                hasattr(uncertainty_bundle, "handoff_3d_scenarios_df")
                and not uncertainty_bundle.handoff_3d_scenarios_df.empty
            ):
                zf.writestr(
                    f"{root_prefix}/09_uncertainty_and_scenarios/Static_Model_3D_Handoff_Scenarios.csv",
                    uncertainty_bundle.handoff_3d_scenarios_df.to_csv(index=False),
                )
            if (
                hasattr(uncertainty_bundle, "shf_diagnostics_df")
                and not uncertainty_bundle.shf_diagnostics_df.empty
            ):
                zf.writestr(
                    f"{root_prefix}/09_uncertainty_and_scenarios/SHF_Transition_Diagnostics.csv",
                    uncertainty_bundle.shf_diagnostics_df.to_csv(index=False),
                )
            if uncertainty_bundle.tornado_png:
                zf.writestr(
                    f"{root_prefix}/09_uncertainty_and_scenarios/tornado_sensitivity.png",
                    uncertainty_bundle.tornado_png,
                )

        # Write 10_resource_assessment_prms/ deliverables
        if resource_bundle is not None:
            zf.writestr(
                f"{root_prefix}/10_resource_assessment_prms/PRMS_Resource_Assessment_Summary.md",
                resource_bundle.prms_executive_brief_md,
            )
            if not resource_bundle.prms_summary_df.empty:
                zf.writestr(
                    f"{root_prefix}/10_resource_assessment_prms/PRMS_Resource_Summary.csv",
                    resource_bundle.prms_summary_df.to_csv(index=False),
                )
            if not resource_bundle.well_hcpt_audit_df.empty:
                zf.writestr(
                    f"{root_prefix}/10_resource_assessment_prms/PRMS_Well_Zone_HCPT_Inputs.csv",
                    resource_bundle.well_hcpt_audit_df.to_csv(index=False),
                )
            if not resource_bundle.contacts_lkh_df.empty:
                zf.writestr(
                    f"{root_prefix}/10_resource_assessment_prms/PRMS_Contacts_and_LKH_Basis.csv",
                    resource_bundle.contacts_lkh_df.to_csv(index=False),
                )
            if not resource_bundle.input_distributions_df.empty:
                zf.writestr(
                    f"{root_prefix}/10_resource_assessment_prms/PRMS_Input_Distributions.csv",
                    resource_bundle.input_distributions_df.to_csv(index=False),
                )
            if not resource_bundle.cutoff_justification_df.empty:
                zf.writestr(
                    f"{root_prefix}/10_resource_assessment_prms/PRMS_Cutoff_Justification.csv",
                    resource_bundle.cutoff_justification_df.to_csv(index=False),
                )
            if resource_bundle.exceedance_png:
                zf.writestr(
                    f"{root_prefix}/10_resource_assessment_prms/plots/prms_exceedance_curve.png",
                    resource_bundle.exceedance_png,
                )
            if resource_bundle.volumetric_tornado_png:
                zf.writestr(
                    f"{root_prefix}/10_resource_assessment_prms/plots/prms_volumetric_tornado.png",
                    resource_bundle.volumetric_tornado_png,
                )
            if resource_bundle.cutoff_sensitivity_png:
                zf.writestr(
                    f"{root_prefix}/10_resource_assessment_prms/plots/prms_cutoff_sensitivity.png",
                    resource_bundle.cutoff_sensitivity_png,
                )

        # Build JSON Manifest
        exported_at = datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        raw_proj_cfg = dict(project_config or {})
        export_calc_runs = raw_proj_cfg.pop("calc_runs", None)
        export_param_sets = raw_proj_cfg.pop("parameter_sets", None)
        clean_calc_runs = (
            _sanitize_json_value(list(export_calc_runs))
            if isinstance(export_calc_runs, (list, tuple))
            else []
        )
        clean_param_sets = (
            _sanitize_json_value(list(export_param_sets))
            if isinstance(export_param_sets, (list, tuple))
            else []
        )
        manifest_data = {
            "project_name": project_name,
            "project_description": project_description or "",
            "exported_at": exported_at,
            "quick_pp_version": quick_pp_version,
            "export_profile": profile,
            # Read by import_handover_archive to merge packages into one project
            "package_type": profile,
            "scope": {
                "type": scope,
                "wells": list(well_names_exported),
                "project_well_count": opts.project_well_count,
            },
            "curve_set": effective_curve_set,
            "merge_policy": {
                "curves": "replace" if profile in TYPED_PACKAGE_PROFILES else "suffix",
                "project_parameters": "fill_missing" if scope == "wells" else "update",
            },
            "unit_system": deliv_ctx.units.unit_system,
            "tvdss_sign": deliv_ctx.units.tvdss_sign,
            "poro_sat_basis": deliv_ctx.poro_sat_basis,
            "basis_contract_banner": deliv_ctx.basis_contract_banner,
            "satnum_map": {str(k): int(v) for k, v in satnum_map.items()},
            "preflight_validation": validation_report.to_dict()
            if validation_report is not None
            else None,
            "prms_resource_assessment": resource_bundle.readiness_dict()
            if resource_bundle is not None
            else None,
            "inventory_counts": {
                "wells": len(well_names_exported),
                "formation_tops": int(len(tops_out_df)),
                "fluid_contacts": int(len(contacts_out_df)),
                "fluid_systems": int(len(fluid_systems_out_df)),
                "electrical_zones": int(len(electrical_zones_out_df)),
                "perforations": int(len(perfs_out_df)),
                "hole_sections": int(len(hole_sections_out_df)),
                "mud_gas_peaks": int(len(mud_gas_out_df)),
                "well_surveys": int(len(surveys_out_df)),
                "core_rca_samples": int(len(rca_wide_out_df)),
                "core_measurements_long": int(len(rca_long_out_df)),
                "pressure_tests": int(len(pressure_out_df)),
                "scal_pc_points": int(len(scal_pc_out_df)),
                "scal_relperm_points": int(len(scal_rp_out_df)),
                "scal_relperm_conditions": int(len(scal_rp_cond_out_df)),
                "reservoir_summary_rows": int(len(ressum_out_df)),
                "static_ressum_well_zone_rows": int(
                    len(static_bundle.ressum_well_zone_df)
                )
                if static_bundle is not None
                else 0,
                "shf_parameter_rows": int(len(static_bundle.shf_table_df))
                if static_bundle is not None
                else 0,
                "blocked_cells": int(len(static_bundle.blocked_logs_df))
                if static_bundle is not None
                else 0,
                "calc_runs": int(len(clean_calc_runs)),
                "parameter_sets": int(len(clean_param_sets)),
            },
            "project_parameters": _sanitize_json_value(raw_proj_cfg),
            "wells": params_manifest_wells,
            "provenance_ledger": {
                "calc_runs": clean_calc_runs,
                "parameter_sets": clean_param_sets,
            },
        }
        manifest_data["osdu_provenance"] = build_osdu_provenance_manifest(
            manifest_data,
            calc_runs=clean_calc_runs or None,
        )
        zf.writestr(
            f"{root_prefix}/06_summaries_and_audit/CPI_Parameters_Manifest.json",
            json.dumps(manifest_data, indent=2, default=str),
        )

        # Build Styled Multi-Tab Excel Workbooks (.xlsx) if openpyxl is available
        if effective_include_excel:
            _check_cancel()
            _progress(86, "Generating Excel workbooks...")
            try:
                params_rows = []
                for wn, wmeta in params_manifest_wells.items():
                    flat_p = {
                        "WELL_NAME": wn,
                        "UWI": wmeta["uwi"],
                        "DEPTH_UOM": wmeta["depth_uom"],
                    }
                    for pk, pv in (wmeta.get("parameters") or {}).items():
                        flat_p[str(pk).upper()] = (
                            json.dumps(pv)
                            if isinstance(pv, (dict, list, tuple))
                            else pv
                        )
                    params_rows.append(flat_p)
                params_df = pd.DataFrame(params_rows)

                proj_params_rows = [
                    {
                        "SECTION": str(sec_k),
                        "PARAMETERS_JSON": json.dumps(sec_v, default=str)
                        if isinstance(sec_v, (dict, list, tuple))
                        else str(sec_v),
                    }
                    for sec_k, sec_v in (project_config or {}).items()
                ]
                proj_params_df = (
                    pd.DataFrame(proj_params_rows)
                    if proj_params_rows
                    else pd.DataFrame(columns=["SECTION", "PARAMETERS_JSON"])
                )

                # 1a. Interpretation Workbook: parameters, zones and summaries only
                if is_interpretation:
                    interp_sheets = [
                        ("Wells_Overview", overview_out_df),
                        ("Well_Headers", headers_out_df),
                        ("Reservoir_Summary", ressum_out_df),
                        ("Formation_Tops", tops_out_df),
                        ("Fluid_Contacts", contacts_out_df),
                        ("CPI_Parameters", params_df),
                        ("Project_Parameters", proj_params_df),
                    ]
                    if not fluid_systems_out_df.empty:
                        interp_sheets.append(("Fluid_Systems", fluid_systems_out_df))
                    if not electrical_zones_out_df.empty:
                        interp_sheets.append(
                            ("Electrical_Zones", electrical_zones_out_df)
                        )
                    if not core_audit_df.empty:
                        interp_sheets.append(("Core_Calibration_Audit", core_audit_df))
                    interp_xlsx = build_styled_workbook_bytes(
                        title="Petrophysical Interpretation Workbook",
                        ctx=deliv_ctx,
                        sheets=interp_sheets,
                        validation_report=None,
                    )
                    if interp_xlsx:
                        zf.writestr(
                            f"{root_prefix}/06_summaries_and_audit/{safe_proj}_Interpretation_Workbook.xlsx",
                            interp_xlsx,
                        )

                # 1b. Master Workbook (full_handover & project_archive — all legacy sheets + styled cover)
                if profile in ("full_handover", "project_archive"):
                    master_sheets = [
                        ("Wells_Overview", overview_out_df),
                        ("Well_Headers", headers_out_df),
                        ("Reservoir_Summary", ressum_out_df),
                        ("Formation_Tops", tops_out_df),
                        ("Fluid_Contacts", contacts_out_df),
                        ("Perforations", perfs_out_df),
                        ("Hole_Sections", hole_sections_out_df),
                        ("Core_RCA", rca_wide_out_df),
                        ("Core_Measurements_Long", rca_long_out_df),
                        ("SCAL_Capillary_Pressure", scal_pc_out_df),
                        ("SCAL_RelPerm", scal_rp_out_df),
                        ("Pressure_Tests", pressure_out_df),
                        ("Well_Surveys", surveys_out_df),
                        ("CPI_Parameters", params_df),
                        ("Project_Parameters", proj_params_df),
                    ]
                    if not fluid_systems_out_df.empty:
                        master_sheets.append(("Fluid_Systems", fluid_systems_out_df))
                    if not electrical_zones_out_df.empty:
                        master_sheets.append(
                            ("Electrical_Zones", electrical_zones_out_df)
                        )
                    if not mud_gas_out_df.empty:
                        master_sheets.append(("Mud_Gas_Peaks", mud_gas_out_df))
                    if not scal_rp_cond_out_df.empty:
                        master_sheets.append(
                            ("SCAL_RelPerm_Conditions", scal_rp_cond_out_df)
                        )
                    if not core_audit_df.empty:
                        master_sheets.append(("Core_Calibration_Audit", core_audit_df))
                    if static_bundle is not None and profile == "full_handover":
                        master_sheets.extend(
                            [
                                ("Static_Ressum_WZ", static_bundle.ressum_well_zone_df),
                                (
                                    "Static_Ressum_RT",
                                    static_bundle.ressum_well_zone_rt_df,
                                ),
                                ("SHF_Parameters_by_RT", static_bundle.shf_table_df),
                            ]
                        )
                        if (
                            hasattr(static_bundle, "shf_compartments_df")
                            and not static_bundle.shf_compartments_df.empty
                        ):
                            master_sheets.append(
                                (
                                    "SHF_Compartments_FWL",
                                    static_bundle.shf_compartments_df,
                                )
                            )
                        if not static_bundle.upscaling_bias_qc_df.empty:
                            master_sheets.append(
                                (
                                    "Upscaling_Bias_QC",
                                    static_bundle.upscaling_bias_qc_df,
                                )
                            )
                    if dynamic_bundle is not None and profile == "full_handover":
                        master_sheets.extend(
                            [
                                ("RT_to_SATNUM", dynamic_bundle.rt_satnum_df),
                                ("SATNUM_Endpoints", dynamic_bundle.endpoints_df),
                                ("Fluid_Contacts_EQUIL", dynamic_bundle.equil_df),
                                ("k_phi_Transforms", dynamic_bundle.k_phi_df),
                                ("Rock_Compressibility", dynamic_bundle.rock_comp_df),
                                (
                                    "kh_Reconciliation",
                                    dynamic_bundle.kh_reconciliation_df,
                                ),
                            ]
                        )
                    if uncertainty_bundle is not None and profile == "full_handover":
                        master_sheets.extend(
                            [
                                ("Uncertainty_Matrix", uncertainty_bundle.matrix_df),
                                (
                                    "Low_Base_High_Scenarios",
                                    uncertainty_bundle.scenarios_df,
                                ),
                            ]
                        )
                        if (
                            hasattr(uncertainty_bundle, "handoff_3d_scenarios_df")
                            and not uncertainty_bundle.handoff_3d_scenarios_df.empty
                        ):
                            master_sheets.append(
                                (
                                    "3D_Model_Handoff_Scenarios",
                                    uncertainty_bundle.handoff_3d_scenarios_df,
                                )
                            )
                        if (
                            hasattr(uncertainty_bundle, "shf_diagnostics_df")
                            and not uncertainty_bundle.shf_diagnostics_df.empty
                        ):
                            master_sheets.append(
                                (
                                    "SHF_Transition_Diagnostics",
                                    uncertainty_bundle.shf_diagnostics_df,
                                )
                            )
                    if validation_report is not None and profile == "full_handover":
                        master_sheets.append(
                            ("PreFlight_Gate_Checks", validation_report.to_dataframe())
                        )
                        if not validation_report.reconciliation_df.empty:
                            master_sheets.append(
                                (
                                    "Static_Dynamic_Recon",
                                    validation_report.reconciliation_df,
                                )
                            )

                    master_xlsx = build_styled_workbook_bytes(
                        title="Master Petrophysical Handover Workbook",
                        ctx=deliv_ctx,
                        sheets=master_sheets,
                        validation_report=validation_report,
                    )
                    if master_xlsx:
                        zf.writestr(
                            f"{root_prefix}/06_summaries_and_audit/{safe_proj}_Master_Workbook.xlsx",
                            master_xlsx,
                        )

                # 2. Audience-specific Static Model Workbook
                if (
                    profile in ("full_handover", "static_model")
                    and static_bundle is not None
                ):
                    static_xlsx = build_static_workbook_bytes(
                        ctx=deliv_ctx,
                        static_bundle=static_bundle,
                        uncertainty_bundle=uncertainty_bundle,
                        validation_report=validation_report,
                        well_headers_df=headers_out_df,
                        tops_df=tops_out_df,
                        contacts_df=contacts_out_df,
                        core_audit_df=core_audit_df,
                    )
                    if static_xlsx:
                        zf.writestr(
                            f"{root_prefix}/07_static_model/{safe_proj}_Static_Model_Handover.xlsx",
                            static_xlsx,
                        )

                # 3. Audience-specific Dynamic Model Workbook
                if (
                    profile in ("full_handover", "dynamic_model")
                    and dynamic_bundle is not None
                ):
                    dynamic_xlsx = build_dynamic_workbook_bytes(
                        ctx=deliv_ctx,
                        dynamic_bundle=dynamic_bundle,
                        uncertainty_bundle=uncertainty_bundle,
                        validation_report=validation_report,
                    )
                    if dynamic_xlsx:
                        zf.writestr(
                            f"{root_prefix}/08_dynamic_model/{safe_proj}_Dynamic_Model_Handover.xlsx",
                            dynamic_xlsx,
                        )

                # 4. Audience-specific SPE-PRMS Resource Assessment Workbook
                if (
                    profile in ("full_handover", "resource_assessment")
                    and resource_bundle is not None
                ):
                    prms_xlsx = build_prms_workbook_bytes(
                        ctx=deliv_ctx,
                        resource_bundle=resource_bundle,
                        uncertainty_bundle=uncertainty_bundle,
                        validation_report=validation_report,
                    )
                    if prms_xlsx:
                        zf.writestr(
                            f"{root_prefix}/10_resource_assessment_prms/{safe_proj}_PRMS_Resource_Assessment.xlsx",
                            prms_xlsx,
                        )
            except Exception as e:
                logger.debug(
                    f"Skipping Master Excel Workbook generation (openpyxl optional): {e}"
                )

        # Write Techlog & Geolog automation scripts + README
        _progress(95, "Finalizing handover archive...")
        zf.writestr(
            f"{root_prefix}/import_scripts/import_to_techlog.py",
            _generate_techlog_loader_script(project_name, well_names_exported),
        )
        zf.writestr(
            f"{root_prefix}/import_scripts/import_to_geolog.tcl",
            _generate_geolog_loader_script(project_name, well_names_exported),
        )
        zf.writestr(
            f"{root_prefix}/README_HANDOVER.md",
            _generate_handover_readme(project_name, well_names_exported, manifest_data),
        )


def build_handover_archive_to_path(
    output_path: Union[str, Path],
    *,
    project_name: str,
    project_description: str,
    wells_bundle: List[Dict[str, Any]],
    include_las: bool = True,
    include_excel: bool = True,
    project_config: Optional[Dict[str, Any]] = None,
    options: Optional[DeliverablesOptions] = None,
    fluid_systems: Optional[pd.DataFrame] = None,
    electrical_zones: Optional[pd.DataFrame] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Path:
    """Stream a `.zip` handover archive directly to ``output_path`` on disk."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    _write_handover_archive(
        target,
        project_name=project_name,
        project_description=project_description,
        wells_bundle=wells_bundle,
        include_las=include_las,
        include_excel=include_excel,
        project_config=project_config,
        options=options,
        fluid_systems=fluid_systems,
        electrical_zones=electrical_zones,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
    )
    return target


def build_handover_archive_bytes(
    project_name: str,
    project_description: str,
    wells_bundle: List[Dict[str, Any]],
    include_las: bool = True,
    include_excel: bool = True,
    project_config: Optional[Dict[str, Any]] = None,
    options: Optional[DeliverablesOptions] = None,
    fluid_systems: Optional[pd.DataFrame] = None,
    electrical_zones: Optional[pd.DataFrame] = None,
) -> bytes:
    """Build an in-memory `.zip` handover archive from a list of well bundles."""
    zip_buffer = io.BytesIO()
    _write_handover_archive(
        zip_buffer,
        project_name=project_name,
        project_description=project_description,
        wells_bundle=wells_bundle,
        include_las=include_las,
        include_excel=include_excel,
        project_config=project_config,
        options=options,
        fluid_systems=fluid_systems,
        electrical_zones=electrical_zones,
    )
    return zip_buffer.getvalue()


def collect_well_handover_dict(
    well_obj: Any,
    override_df: Optional[pd.DataFrame] = None,
    override_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract a well bundle dictionary from a `quick_pp.database.objects.Well` instance.

    Args:
        well_obj (Any): Instance of `quick_pp.database.objects.Well`.
        override_df (Optional[pd.DataFrame]): Optional merged/live DataFrame to use in place of
            querying the database.
        override_config (Optional[Dict[str, Any]]): Optional configuration parameter overrides to
            merge on top of `well_obj.config`.

    Returns:
        Dict[str, Any]: Standardized dictionary suitable for passing in `wells_bundle` to
        `build_handover_archive_bytes`.
    """
    try:
        well_df = (
            override_df.copy()
            if override_df is not None and not override_df.empty
            else well_obj.get_data_optimized()
        )
    except Exception:
        well_df = well_obj.get_data()

    cfg_dict = dict(getattr(well_obj.config, "__dict__", {}) or {})
    orm_cfg = getattr(getattr(well_obj, "_orm_well", None), "config_data", None)
    if isinstance(orm_cfg, dict):
        cfg_dict.update(orm_cfg)
    if override_config:
        cfg_dict.update(override_config)

    raw_hdr = getattr(well_obj, "header_data", None) or getattr(
        getattr(well_obj, "_orm_well", None), "header_data", None
    )
    hdr_dict = dict(raw_hdr) if isinstance(raw_hdr, dict) else {}

    from quick_pp.database.models import PERFORATION_TEST_COLUMNS

    perfs_df = (
        well_obj.get_perforations()
        if hasattr(well_obj, "get_perforations")
        else pd.DataFrame(
            columns=["name", "top", "bottom", "description"]
            + [c[0] for c in PERFORATION_TEST_COLUMNS]
        )
    )
    hole_sections_df = (
        well_obj.get_hole_sections()
        if hasattr(well_obj, "get_hole_sections")
        else pd.DataFrame(
            columns=[
                "name",
                "top",
                "bottom",
                "bit_size",
                "mud_type",
                "mud_weight",
                "mud_salinity",
                "rmf",
                "rmf_temp",
                "bht",
                "bht_depth",
                "rm",
                "rm_temp",
                "rmc",
                "rmc_temp",
                "filtrate_density",
                "kcl_pct",
                "barite",
            ]
        )
    )
    mud_gas_df = (
        well_obj.get_mud_gas_peaks()
        if hasattr(well_obj, "get_mud_gas_peaks")
        else pd.DataFrame(
            columns=[
                "name",
                "depth",
                "depth_bottom",
                "tgas",
                "c1",
                "c2",
                "c3",
                "ic4",
                "nc4",
                "c4",
                "ic5",
                "nc5",
                "c5",
                "remarks",
            ]
        )
    )

    curve_units: Dict[str, str] = {}
    curve_descriptions: Dict[str, str] = {}
    curve_metadata: Dict[str, Dict[str, Any]] = {}
    for orm_c in getattr(getattr(well_obj, "_orm_well", None), "curves", []) or []:
        mnem = str(getattr(orm_c, "mnemonic", "") or "").strip().upper()
        if not mnem:
            continue
        c_unit = getattr(orm_c, "unit", None)
        c_desc = getattr(orm_c, "description", None)
        c_dtype = getattr(orm_c, "data_type", "numeric")
        if c_unit:
            curve_units[mnem] = str(c_unit)
        if c_desc:
            curve_descriptions[mnem] = str(c_desc)
        curve_metadata[mnem] = {
            "unit": c_unit,
            "description": c_desc,
            "data_type": c_dtype,
        }

    return {
        "name": well_obj.name,
        "uwi": well_obj.uwi or well_obj.name,
        "depth_uom": getattr(well_obj._orm_well, "depth_uom", None) or "m",
        "header": hdr_dict,
        "config": cfg_dict,
        "data": well_df,
        "curve_units": curve_units,
        "curve_descriptions": curve_descriptions,
        "curve_metadata": curve_metadata,
        "formation_tops": well_obj.get_formation_tops(),
        "fluid_contacts": well_obj.get_fluid_contacts(),
        "perforations": perfs_df,
        "hole_sections": hole_sections_df,
        "mud_gas_peaks": mud_gas_df,
        "well_surveys": well_obj.get_well_surveys(),
        "pressure_tests": well_obj.get_pressure_tests(),
        "core_data": well_obj.get_core_data(),
        "scal_pc": well_obj.get_scal_pc_data(),
        "relperm_conditions": (
            well_obj.get_relperm_conditions()
            if hasattr(well_obj, "get_relperm_conditions")
            else []
        ),
    }


# ==============================================================================
# Handover Archive Ingestion & Project Re-Hydration
# ==============================================================================


def inspect_handover_archive(zip_source: Any) -> Dict[str, Any]:
    """Inspect a Petrophysical Handover Package (.zip) and return a metadata preview.

    Args:
        zip_source: File path, file-like object, or bytes of the zip archive.

    Returns:
        Dict[str, Any]: Preview containing project_name, project_description,
            quick_pp_version, exported_at, wells_count, well_names, inventory_counts,
            and whether a manifest was detected.
    """
    if isinstance(zip_source, (bytes, bytearray)):
        zip_source = io.BytesIO(zip_source)

    with zipfile.ZipFile(zip_source, "r") as zf:
        namelist = zf.namelist()
        manifest_name = next(
            (
                n
                for n in namelist
                if n.endswith("CPI_Parameters_Manifest.json")
                or n.endswith("manifest.json")
            ),
            None,
        )
        manifest_data: Dict[str, Any] = {}
        if manifest_name:
            try:
                manifest_data = json.loads(zf.read(manifest_name).decode("utf-8"))
            except Exception as e:
                logger.warning(f"Failed to parse manifest in handover archive: {e}")

        las_files = [
            n
            for n in namelist
            if n.endswith(".las")
            and not n.endswith("_RCA.las")
            and not n.endswith("_MDT.las")
            and not n.endswith("_blocked.las")
        ]
        well_names = (
            list(manifest_data.get("wells", {}).keys())
            if manifest_data.get("wells")
            else [os.path.splitext(os.path.basename(f))[0] for f in las_files]
        )
        well_names = sorted(dict.fromkeys(well_names))

        inv = manifest_data.get("inventory_counts", {})
        counts = {
            "wells": len(well_names),
            "formation_tops": inv.get("formation_tops", 0),
            "fluid_contacts": inv.get("fluid_contacts", 0),
            "fluid_systems": inv.get("fluid_systems", 0),
            "electrical_zones": inv.get("electrical_zones", 0),
            "perforations": inv.get("perforations", 0),
            "hole_sections": inv.get("hole_sections", 0),
            "mud_gas_peaks": inv.get("mud_gas_peaks", 0),
            "well_surveys": inv.get("well_surveys", 0),
            "core_rca_samples": inv.get("core_rca_samples", 0),
            "core_measurements_long": inv.get("core_measurements_long", 0),
            "pressure_tests": inv.get("pressure_tests", 0),
            "scal_pc_points": inv.get("scal_pc_points", 0),
            "scal_relperm_points": inv.get("scal_relperm_points", 0),
            "scal_relperm_conditions": inv.get("scal_relperm_conditions", 0),
            "reservoir_summary_rows": inv.get("reservoir_summary_rows", 0),
        }

        def _csv_row_count(suffix: str) -> int:
            entry = next((n for n in namelist if n.endswith(suffix)), None)
            if not entry:
                return 0
            try:
                return int(len(pd.read_csv(io.BytesIO(zf.read(entry)))))
            except Exception:
                return 0

        # If manifest was missing or counts are 0, check CSV file presences directly
        for key, csv_suffix in (
            ("formation_tops", "formation_tops.csv"),
            ("fluid_contacts", "fluid_contacts.csv"),
            ("fluid_systems", "fluid_systems.csv"),
            ("electrical_zones", "electrical_zones.csv"),
            ("perforations", "perforations.csv"),
            ("hole_sections", "hole_sections.csv"),
            ("mud_gas_peaks", "mud_gas_peaks.csv"),
            ("well_surveys", "well_surveys.csv"),
            ("pressure_tests", "pressure_tests_mdt.csv"),
            ("core_rca_samples", "core_rca_points.csv"),
            ("core_measurements_long", "core_measurements_long.csv"),
            ("scal_pc_points", "scal_capillary_pressure.csv"),
            ("scal_relperm_points", "scal_relperm_tables.csv"),
            ("scal_relperm_conditions", "scal_relperm_conditions.csv"),
            ("reservoir_summary_rows", "reservoir_summary_by_zone.csv"),
        ):
            if counts[key] == 0:
                counts[key] = _csv_row_count(csv_suffix)

        project_name = manifest_data.get("project_name") or "Imported_Project"
        project_description = manifest_data.get("project_description", "")
        quick_pp_ver = manifest_data.get("quick_pp_version", "")
        exported_at = manifest_data.get("exported_at", "")

        return {
            "project_name": project_name,
            "description": project_description,
            "project_description": project_description,
            "quick_pp_version": quick_pp_ver,
            "export_timestamp": exported_at,
            "exported_at": exported_at,
            "has_manifest": bool(manifest_name),
            "wells_count": len(well_names),
            "well_names": well_names,
            "inventory_counts": counts,
            "has_las_logs": bool(las_files),
            "has_tops": counts["formation_tops"] > 0,
            "has_contacts": counts["fluid_contacts"] > 0,
            "has_fluid_systems": counts["fluid_systems"] > 0,
            "has_electrical_zones": counts["electrical_zones"] > 0,
            "has_perforations": counts["perforations"] > 0,
            "has_hole_sections": counts["hole_sections"] > 0,
            "has_mud_gas_peaks": counts["mud_gas_peaks"] > 0,
            "has_surveys": counts["well_surveys"] > 0,
            "has_core": counts["core_rca_samples"] > 0
            or counts["core_measurements_long"] > 0,
            "has_pressure": counts["pressure_tests"] > 0,
            "has_scal": (
                counts["scal_pc_points"]
                + counts["scal_relperm_points"]
                + counts["scal_relperm_conditions"]
            )
            > 0,
            "has_summaries": counts["reservoir_summary_rows"] > 0,
            "has_project_parameters": bool(manifest_data.get("project_parameters")),
            "package_type": (
                "project_archive"
                if (
                    manifest_data.get("package_type")
                    or manifest_data.get("export_profile")
                )
                == "petrophysics_archive"
                else str(
                    manifest_data.get("package_type")
                    or manifest_data.get("export_profile")
                    or "full_handover"
                )
            ),
            "scope": (manifest_data.get("scope") or {}).get("type", "project")
            if isinstance(manifest_data.get("scope"), dict)
            else "project",
        }


def import_handover_archive(
    db_session: Any,
    zip_source: Any,
    target_project_name: Optional[str] = None,
    target_project_id: Optional[int] = None,
    created_by_user_id: Optional[int] = None,
    overwrite_existing_wells: bool = True,
) -> Dict[str, Any]:
    """Import a complete Petrophysical Handover Package (.zip) into the quick_pp database.

    Args:
        db_session: Active SQLAlchemy session.
        zip_source: File path, file-like object, or bytes of the zip archive.
        target_project_name: Optional target project name override.
        target_project_id: Optional existing project ID to merge wells into.
        created_by_user_id: Optional user ID for ownership.
        overwrite_existing_wells: Whether to update data if a well already exists in the project.

    Returns:
        Dict[str, Any]: Summary of imported project, wells, curves, and ancillary records.
    """
    from sqlalchemy import func
    from sqlalchemy.orm.attributes import flag_modified

    from quick_pp.app.backend.services.database import invalidate_well_cache
    from quick_pp.database import models as db_models
    from quick_pp.database import objects as db_objects

    if isinstance(zip_source, (bytes, bytearray)):
        zip_source = io.BytesIO(zip_source)

    warnings: List[str] = []

    with zipfile.ZipFile(zip_source, "r") as zf:
        namelist = zf.namelist()
        manifest_name = next(
            (
                n
                for n in namelist
                if n.endswith("CPI_Parameters_Manifest.json")
                or n.endswith("manifest.json")
            ),
            None,
        )
        manifest_data: Dict[str, Any] = {}
        if manifest_name:
            try:
                manifest_data = json.loads(zf.read(manifest_name).decode("utf-8"))
            except Exception as e:
                logger.warning(f"Could not parse manifest: {e}")
                warnings.append(f"Could not parse manifest: {e}")

        # 1. Resolve Target Project
        if target_project_id is not None:
            proj = db_objects.Project.load(db_session, project_id=target_project_id)
            if target_project_name and str(target_project_name).strip():
                desired_name = str(target_project_name).strip()
                conflict = (
                    db_session.query(db_models.Project)
                    .filter(
                        func.lower(db_models.Project.name) == desired_name.lower(),
                        db_models.Project.project_id != proj.project_id,
                    )
                    .first()
                )
                if not conflict:
                    proj._orm_project.name = desired_name
                    db_session.add(proj._orm_project)
                    db_session.flush()
        else:
            p_name = (
                str(
                    target_project_name
                    or manifest_data.get("project_name")
                    or "Imported_Project"
                ).strip()
                or "Imported_Project"
            )
            p_desc = (
                manifest_data.get("project_description")
                or "Imported from handover package"
            )
            existing_proj_orm = (
                db_session.query(db_models.Project)
                .filter(func.lower(db_models.Project.name) == p_name.lower())
                .first()
            )
            if existing_proj_orm:
                proj = db_objects.Project.load(
                    db_session, project_id=existing_proj_orm.project_id
                )
            else:
                proj = db_objects.Project(
                    db_session=db_session,
                    name=p_name,
                    description=p_desc,
                    created_by_user_id=created_by_user_id,
                )
                proj.save()
                db_session.flush()

        # Ensure the importing user always has admin membership on the target project
        # (even when merging into an existing project or a project with created_by=NULL)
        if created_by_user_id is not None and proj.project_id is not None:
            uid = int(created_by_user_id)
            existing_member = db_session.get(
                db_models.ProjectMember,
                (proj.project_id, uid),
            )
            if not existing_member:
                db_session.add(
                    db_models.ProjectMember(
                        project_id=proj.project_id,
                        user_id=uid,
                        role="admin",
                    )
                )
                db_session.flush()

        # Package type & scope drive how this package merges into the target project
        package_type = str(
            manifest_data.get("package_type")
            or manifest_data.get("export_profile")
            or "full_handover"
        )
        if package_type == "petrophysics_archive":
            package_type = "project_archive"
        scope_info = manifest_data.get("scope")
        scope_type = (
            str(scope_info.get("type") or "project")
            if isinstance(scope_info, dict)
            else "project"
        )
        curve_conflict = (
            "replace"
            if overwrite_existing_wells and package_type in TYPED_PACKAGE_PROFILES
            else "suffix"
        )
        replaced_curves_by_well: Dict[str, List[str]] = {}

        # Restore project parameters / config_data if present in manifest.
        # A selected-wells package only fills missing keys so it never clobbers
        # project-wide settings that cover wells outside the package.
        proj_cfg = manifest_data.get("project_parameters")
        if proj_cfg and isinstance(proj_cfg, dict):
            cur_cfg = dict(proj._orm_project.config_data or {})
            clean_cfg = _sanitize_json_value(proj_cfg)
            if scope_type == "wells":
                for k, v in clean_cfg.items():
                    cur_cfg.setdefault(k, v)
            else:
                cur_cfg.update(clean_cfg)
            proj._orm_project.config_data = cur_cfg
            flag_modified(proj._orm_project, "config_data")
            db_session.flush()

        # Build canonical well-name resolver from manifest so LAS-sanitized names
        # (e.g. '15-9-19-A' from '15/9-19 A' or 'Well-1' from 'Well 1') always match
        # their manifest entry and keep their original canonical well name.
        _manifest_wells_raw = (
            manifest_data.get("wells")
            if isinstance(manifest_data.get("wells"), dict)
            else {}
        )
        _manifest_alias_to_canonical: Dict[str, str] = {}
        for _mk in _manifest_wells_raw:
            _mk_str = str(_mk).strip()
            if not _mk_str:
                continue
            for _alias in (
                _mk_str,
                _mk_str.replace("/", "-").replace(" ", "-").strip(),
                _sanitize_name(_mk_str),
                _mk_str.lower(),
                _mk_str.replace("/", "-").replace(" ", "-").strip().lower(),
                _sanitize_name(_mk_str).lower(),
            ):
                if _alias and _alias not in _manifest_alias_to_canonical:
                    _manifest_alias_to_canonical[_alias] = _mk_str

        def _resolve_manifest_well(
            *candidates: Optional[str],
        ) -> tuple[str, Dict[str, Any]]:
            for cand in candidates:
                c_str = str(cand or "").strip()
                if not c_str:
                    continue
                for probe in (
                    c_str,
                    c_str.replace("/", "-").replace(" ", "-").strip(),
                    _sanitize_name(c_str),
                    c_str.lower(),
                    c_str.replace("/", "-").replace(" ", "-").strip().lower(),
                    _sanitize_name(c_str).lower(),
                ):
                    canon = _manifest_alias_to_canonical.get(probe)
                    if canon is not None:
                        entry = _manifest_wells_raw.get(canon)
                        return canon, (entry if isinstance(entry, dict) else {})
            fallback = next(
                (str(c).strip() for c in candidates if str(c or "").strip()),
                "UNKNOWN_WELL",
            )
            return fallback, {}

        # 2. Ingest Continuous Well Logs from LAS files
        las_entries = [
            n
            for n in namelist
            if n.endswith(".las")
            and not n.endswith("_RCA.las")
            and not n.endswith("_MDT.las")
            and not n.endswith("_blocked.las")
        ]
        imported_wells: Dict[str, Any] = {}
        for las_entry in las_entries:
            try:
                with db_session.begin_nested():
                    las_bytes = zf.read(las_entry)
                    header_las, df = fast_read_las(
                        io.BytesIO(las_bytes), filename=os.path.basename(las_entry)
                    )
                    meta = extract_las_metadata(header_las)
                    las_stem = os.path.splitext(os.path.basename(las_entry))[0]
                    raw_las_well = (
                        (meta.raw_well_header or {}).get("WELL")
                        if isinstance(meta.raw_well_header, dict)
                        else None
                    )
                    w_name, w_manifest = _resolve_manifest_well(
                        raw_las_well, meta.well_name, las_stem
                    )
                    uwi = str(w_manifest.get("uwi") or meta.uwi or w_name)
                    depth_uom = str(
                        w_manifest.get("depth_uom") or meta.depth_unit or "m"
                    )

                    existing_names = set(proj.get_well_names())
                    if w_name in existing_names:
                        well_obj = proj.get_well(w_name)
                        if not overwrite_existing_wells:
                            imported_wells[w_name] = well_obj
                            continue
                        if not well_obj.depth_uom:
                            well_obj.depth_uom = depth_uom
                    else:
                        well_obj = db_objects.Well(
                            db_session,
                            project_id=proj.project_id,
                            name=w_name,
                            uwi=uwi,
                            depth_uom=depth_uom,
                            header_data=_sanitize_json_value(
                                meta.raw_well_header or {}
                            ),
                        )
                        db_session.add(well_obj._orm_well)
                        db_session.flush()

                    primary_header_df = _las_header_to_dataframe(header_las)
                    # Reconstruct categorical ZONES column if ZONE_ID + ZONE_1..N exist in LAS ~Parameter
                    if (
                        "ZONE_ID" in df.columns
                        and "ZONES" not in df.columns
                        and meta.raw_parameters
                    ):
                        zone_id_map: Dict[int, str] = {}
                        for pk, pv in meta.raw_parameters.items():
                            m_z = re.match(
                                r"^ZONE_(\d+)$", str(pk).strip(), re.IGNORECASE
                            )
                            if m_z and pv is not None:
                                zone_id_map[int(m_z.group(1))] = str(pv).strip()
                        if zone_id_map:
                            df = df.copy()
                            df["ZONES"] = (
                                pd.to_numeric(df["ZONE_ID"], errors="coerce")
                                .round()
                                .map(zone_id_map)
                            )

                    merge_res = well_obj.update_data_from_las_parse(
                        df,
                        primary_header_df,
                        metadata_override=meta.raw_well_header,
                        curve_conflict=curve_conflict,
                    )
                    replaced = list((merge_res or {}).get("replaced_curves") or [])
                    if replaced:
                        replaced_curves_by_well[w_name] = replaced

                    # Restore full well header metadata & curve units/descriptions from manifest when present
                    manifest_hdr_full = w_manifest.get("well_header_data")
                    if isinstance(manifest_hdr_full, dict) and manifest_hdr_full:
                        merged_full_hdr = dict(well_obj.header_data or {})
                        merged_full_hdr.update(_sanitize_json_value(manifest_hdr_full))
                        well_obj.header_data = _sanitize_json_value(merged_full_hdr)
                        flag_modified(well_obj._orm_well, "header_data")

                    c_meta_map = w_manifest.get("curve_metadata")
                    if isinstance(c_meta_map, dict) and c_meta_map:
                        for orm_c in getattr(well_obj._orm_well, "curves", []) or []:
                            c_info = c_meta_map.get(str(orm_c.mnemonic).upper())
                            if isinstance(c_info, dict):
                                if c_info.get("unit") and not orm_c.unit:
                                    orm_c.unit = str(c_info["unit"])
                                if c_info.get("description") and not orm_c.description:
                                    orm_c.description = str(c_info["description"])

                    # Check manifest for well CPI parameters and sync both _config_instance and config_data
                    w_params = dict(w_manifest.get("parameters") or {})
                    has_manifest_module_params = isinstance(
                        w_params.get("module_params"), dict
                    )
                    if meta.raw_parameters:
                        for pk, pv in meta.raw_parameters.items():
                            pk_low = str(pk).strip().lower()
                            if (
                                re.match(r"^zone_\d+$", pk_low)
                                or pk_low == "dataset_type"
                                or (
                                    has_manifest_module_params
                                    and pk_low.startswith("module_params_")
                                )
                            ):
                                continue
                            if pk_low not in w_params:
                                w_params[pk_low] = pv
                    if w_params:
                        sanitized_params = _sanitize_json_value(w_params)
                        cur_w_cfg = dict(well_obj._orm_well.config_data or {})
                        if isinstance(sanitized_params, dict):
                            cur_w_cfg.update(sanitized_params)
                        well_obj._config_instance.update(cur_w_cfg)
                        well_obj._orm_well.config_data = dict(
                            well_obj._config_instance.__dict__
                        )
                        flag_modified(well_obj._orm_well, "config_data")

                    db_session.flush()
                    invalidate_well_cache(project_id=proj.project_id, well_name=w_name)
                    imported_wells[w_name] = well_obj
            except Exception as e:
                msg = f"Failed to ingest LAS file '{las_entry}': {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 2b. Ensure any wells listed in manifest or well_headers_and_datum.csv without a LAS file
        #     (e.g. ancillary-only wells or exports with include_las=False) are still created and hydrated.
        headers_entry = next(
            (n for n in namelist if n.endswith("well_headers_and_datum.csv")), None
        )
        header_rows_by_well: Dict[str, Dict[str, Any]] = {}
        if headers_entry:
            try:
                _pre_hdr_df = pd.read_csv(io.BytesIO(zf.read(headers_entry)))
                for _, _hr in _pre_hdr_df.iterrows():
                    _wn = str(
                        _hr.get("WELL_NAME") or _hr.get("well_name") or ""
                    ).strip()
                    if _wn and _wn.lower() not in ("nan", "none"):
                        header_rows_by_well[_wn] = dict(_hr)
            except Exception:
                pass

        manifest_wells_map = (
            manifest_data.get("wells")
            if isinstance(manifest_data.get("wells"), dict)
            else {}
        )
        candidate_well_names = list(
            dict.fromkeys(
                list(manifest_wells_map.keys()) + list(header_rows_by_well.keys())
            )
        )
        for cand_wn in candidate_well_names:
            wn_clean = str(cand_wn or "").strip()
            if not wn_clean or wn_clean in imported_wells:
                continue
            try:
                with db_session.begin_nested():
                    w_manifest = (
                        manifest_wells_map.get(wn_clean)
                        if isinstance(manifest_wells_map.get(wn_clean), dict)
                        else {}
                    )
                    hdr_row_d = header_rows_by_well.get(wn_clean, {})
                    raw_uwi = w_manifest.get("uwi") or hdr_row_d.get("UWI") or wn_clean
                    uwi_val = (
                        str(raw_uwi).strip()
                        if pd.notna(raw_uwi) and str(raw_uwi).strip()
                        else wn_clean
                    )
                    raw_uom = (
                        w_manifest.get("depth_uom") or hdr_row_d.get("DEPTH_UOM") or "m"
                    )
                    uom_val = (
                        str(raw_uom).strip()
                        if pd.notna(raw_uom) and str(raw_uom).strip()
                        else "m"
                    )
                    existing_names = set(proj.get_well_names())
                    if wn_clean in existing_names:
                        well_obj = proj.get_well(wn_clean)
                        if not overwrite_existing_wells:
                            imported_wells[wn_clean] = well_obj
                            continue
                        if not well_obj.depth_uom:
                            well_obj.depth_uom = uom_val
                    else:
                        manifest_hdr_full = (
                            w_manifest.get("well_header_data")
                            if isinstance(w_manifest.get("well_header_data"), dict)
                            else {}
                        )
                        well_obj = db_objects.Well(
                            db_session,
                            project_id=proj.project_id,
                            name=wn_clean,
                            uwi=uwi_val,
                            depth_uom=uom_val,
                            header_data=_sanitize_json_value(manifest_hdr_full),
                        )
                        db_session.add(well_obj._orm_well)
                        db_session.flush()

                    manifest_hdr_full = w_manifest.get("well_header_data")
                    if isinstance(manifest_hdr_full, dict) and manifest_hdr_full:
                        merged_full_hdr = dict(well_obj.header_data or {})
                        merged_full_hdr.update(_sanitize_json_value(manifest_hdr_full))
                        well_obj.header_data = _sanitize_json_value(merged_full_hdr)
                        flag_modified(well_obj._orm_well, "header_data")

                    w_params = dict(w_manifest.get("parameters") or {})
                    if w_params:
                        sanitized_params = _sanitize_json_value(w_params)
                        cur_w_cfg = dict(well_obj._orm_well.config_data or {})
                        if isinstance(sanitized_params, dict):
                            cur_w_cfg.update(sanitized_params)
                        well_obj._config_instance.update(cur_w_cfg)
                        well_obj._orm_well.config_data = dict(
                            well_obj._config_instance.__dict__
                        )
                        flag_modified(well_obj._orm_well, "config_data")

                    db_session.flush()
                    invalidate_well_cache(
                        project_id=proj.project_id, well_name=wn_clean
                    )
                    imported_wells[wn_clean] = well_obj
            except Exception as e:
                msg = f"Failed to hydrate non-LAS well '{wn_clean}': {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 3. Ingest Well Headers & Datum
        if headers_entry:
            try:
                with db_session.begin_nested():
                    hdr_df = pd.read_csv(io.BytesIO(zf.read(headers_entry)))
                    hdr_alias_map = {
                        "KB": "kb_elev",
                        "DF": "df_elev",
                        "GL": "gl_elev",
                        "LAT": "latitude",
                        "LON": "longitude",
                    }
                    for _, row in hdr_df.iterrows():
                        wn = str(
                            row.get("WELL_NAME") or row.get("well_name") or ""
                        ).strip()
                        w_obj = imported_wells.get(wn) or (
                            proj.get_well(wn)
                            if wn in set(proj.get_well_names())
                            else None
                        )
                        if w_obj:
                            preserved_cfg = dict(w_obj._orm_well.config_data or {})
                            cur_hdr = dict(w_obj.header_data or {})
                            for col in hdr_df.columns:
                                val = row[col]
                                col_up = str(col).strip().upper()
                                if pd.notna(val) and col_up not in (
                                    "WELL_NAME",
                                    "PROJECT_NAME",
                                ):
                                    clean_v = _sanitize_json_value(val)
                                    cur_hdr[col.lower()] = clean_v
                                    canon_k = hdr_alias_map.get(col_up)
                                    if canon_k and cur_hdr.get(canon_k) is None:
                                        cur_hdr[canon_k] = clean_v
                            w_obj.header_data = _sanitize_json_value(cur_hdr)
                            if "UWI" in hdr_df.columns and pd.notna(row["UWI"]):
                                w_obj.uwi = str(row["UWI"])
                            if "DEPTH_UOM" in hdr_df.columns and pd.notna(
                                row["DEPTH_UOM"]
                            ):
                                w_obj.depth_uom = str(row["DEPTH_UOM"]).strip()
                            if preserved_cfg:
                                w_obj._config_instance.update(preserved_cfg)
                            w_obj.save()
                            flag_modified(w_obj._orm_well, "header_data")
                            flag_modified(w_obj._orm_well, "config_data")
                            db_session.flush()
            except Exception as e:
                msg = f"Error importing well headers: {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 4. Ingest Well Surveys
        surveys_entry = next(
            (n for n in namelist if n.endswith("well_surveys.csv")), None
        )
        total_surveys = 0
        if surveys_entry:
            try:
                with db_session.begin_nested():
                    surv_df = pd.read_csv(io.BytesIO(zf.read(surveys_entry)))
                    wn_col = next(
                        (c for c in surv_df.columns if c.upper() == "WELL_NAME"),
                        "WELL_NAME",
                    )
                    md_col = next(
                        (c for c in surv_df.columns if c.upper() == "MD"), "MD"
                    )
                    inc_col = next(
                        (c for c in surv_df.columns if c.upper() == "INC"), "INC"
                    )
                    azim_col = next(
                        (c for c in surv_df.columns if c.upper() == "AZIM"), "AZIM"
                    )
                    for wn, group in surv_df.groupby(wn_col):
                        wn_str = str(wn).strip()
                        w_obj = imported_wells.get(wn_str) or (
                            proj.get_well(wn_str)
                            if wn_str in set(proj.get_well_names())
                            else None
                        )
                        if w_obj:
                            s_list = []
                            for _, r in group.iterrows():
                                if (
                                    pd.notna(r[md_col])
                                    and pd.notna(r[inc_col])
                                    and pd.notna(r[azim_col])
                                ):
                                    s_list.append(
                                        {
                                            "md": float(r[md_col]),
                                            "inc": float(r[inc_col]),
                                            "azim": float(r[azim_col]),
                                        }
                                    )
                            if s_list:
                                w_obj.add_well_surveys(
                                    s_list, replace=overwrite_existing_wells
                                )
                                total_surveys += len(s_list)
                    db_session.flush()
            except Exception as e:
                msg = f"Error importing surveys: {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 5. Ingest Formation Tops
        tops_entry = next(
            (n for n in namelist if n.endswith("formation_tops.csv")), None
        )
        total_tops = 0
        if tops_entry:
            try:
                with db_session.begin_nested():
                    tops_df = pd.read_csv(io.BytesIO(zf.read(tops_entry)))
                    wn_col = next(
                        (c for c in tops_df.columns if c.upper() == "WELL_NAME"),
                        "WELL_NAME",
                    )
                    top_col = next(
                        (
                            c
                            for c in tops_df.columns
                            if c.upper() in ("TOP_NAME", "NAME", "FORMATION")
                        ),
                        "TOP_NAME",
                    )
                    d_col = next(
                        (
                            c
                            for c in tops_df.columns
                            if c.upper() in ("MD", "DEPTH", "TOP_DEPTH")
                        ),
                        tops_df.columns[3] if len(tops_df.columns) > 3 else "MD",
                    )
                    fb_col = next(
                        (
                            c
                            for c in tops_df.columns
                            if c.upper()
                            in ("FAULT_BLOCK", "FAULTBLOCK", "BLOCK", "COMPARTMENT")
                        ),
                        None,
                    )
                    ps_col = next(
                        (
                            c
                            for c in tops_df.columns
                            if c.upper()
                            in (
                                "PRESSURE_SYSTEM",
                                "SYSTEM",
                                "HYDRAULIC_SYSTEM",
                                "RESERVOIR_SYSTEM",
                            )
                        ),
                        None,
                    )
                    for wn, group in tops_df.groupby(wn_col):
                        wn_str = str(wn).strip()
                        w_obj = imported_wells.get(wn_str) or (
                            proj.get_well(wn_str)
                            if wn_str in set(proj.get_well_names())
                            else None
                        )
                        if w_obj:
                            t_list = []
                            for _, r in group.iterrows():
                                if pd.notna(r[top_col]) and pd.notna(r[d_col]):
                                    t_item: Dict[str, Any] = {
                                        "name": str(r[top_col]).strip(),
                                        "depth": float(r[d_col]),
                                    }
                                    if fb_col and pd.notna(r[fb_col]):
                                        fb_s = str(r[fb_col]).strip()
                                        if fb_s and fb_s.lower() not in (
                                            "nan",
                                            "none",
                                        ):
                                            t_item["fault_block"] = fb_s
                                    if ps_col and pd.notna(r[ps_col]):
                                        ps_s = str(r[ps_col]).strip()
                                        if ps_s and ps_s.lower() not in (
                                            "nan",
                                            "none",
                                        ):
                                            t_item["pressure_system"] = ps_s
                                    t_list.append(t_item)
                            if t_list:
                                w_obj.add_formation_tops(
                                    t_list, replace=overwrite_existing_wells
                                )
                                total_tops += len(t_list)
                    db_session.flush()
            except Exception as e:
                msg = f"Error importing tops: {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 5b. Ingest project-level Fluid Systems (properties per pressure system)
        fluid_sys_entry = next(
            (n for n in namelist if n.endswith("fluid_systems.csv")), None
        )
        total_fluid_systems = 0
        if fluid_sys_entry:
            try:
                with db_session.begin_nested():
                    fs_df = pd.read_csv(io.BytesIO(zf.read(fluid_sys_entry)))
                    fs_df.columns = [str(c).strip().upper() for c in fs_df.columns]
                    fs_col_map = {
                        "PRESSURE_SYSTEM": "name",
                        "WATER_SALINITY_PPM": "formation_water_salinity_ppm",
                        "RW_REF": "rw_ref",
                        "RW_REF_TEMP_C": "rw_ref_temp_c",
                        "SALINITY_SOURCE": "salinity_source",
                        "OIL_API": "oil_api",
                        "GOR_SCF_STB": "gor_scf_stb",
                        "GAS_SG": "gas_sg",
                    }
                    fs_rows = [
                        {
                            dst: (None if pd.isna(r.get(src)) else r.get(src))
                            for src, dst in fs_col_map.items()
                        }
                        for r in fs_df.to_dict(orient="records")
                    ]
                    if fs_rows:
                        proj.add_fluid_systems(fs_rows, replace=False)
                        total_fluid_systems = len(fs_rows)
                    db_session.flush()
            except Exception as e:
                msg = f"Error importing fluid systems: {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 5c. Ingest project-level Electrical Zones (a, m_mode, m, n per stratigraphic zone)
        elec_zone_entry = next(
            (n for n in namelist if n.endswith("electrical_zones.csv")), None
        )
        total_electrical_zones = 0
        if elec_zone_entry:
            try:
                with db_session.begin_nested():
                    ez_df = pd.read_csv(io.BytesIO(zf.read(elec_zone_entry)))
                    ez_df.columns = [str(c).strip().upper() for c in ez_df.columns]
                    ez_col_map = {
                        "ZONE": "zone_name",
                        "ZONE_NAME": "zone_name",
                        "A": "a",
                        "M_MODE": "m_mode",
                        "M": "m",
                        "M_SLOPE": "m_slope",
                        "M_INTERCEPT": "m_intercept",
                        "N": "n",
                        "M_SOURCE": "m_source",
                        "N_SOURCE": "n_source",
                        "EXPONENT_BASIS": "exponent_basis",
                        "WETTABILITY": "wettability",
                        "NET_STRESS_PSI": "net_stress_psi",
                        "REMARKS": "remarks",
                    }
                    ez_rows = []
                    for r in ez_df.to_dict(orient="records"):
                        row_out = {}
                        for src, dst in ez_col_map.items():
                            if src in r and not pd.isna(r.get(src)):
                                row_out[dst] = r.get(src)
                        if row_out.get("zone_name"):
                            ez_rows.append(row_out)
                    if ez_rows:
                        proj.add_electrical_zones(ez_rows, replace=False)
                        total_electrical_zones = len(ez_rows)
                    db_session.flush()
            except Exception as e:
                msg = f"Error importing electrical zones: {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 6. Ingest Fluid Contacts (including tvdss override, contact_type, zone, fault_block, source, remarks)
        contacts_entry = next(
            (n for n in namelist if n.endswith("fluid_contacts.csv")), None
        )
        total_contacts = 0
        if contacts_entry:
            try:
                with db_session.begin_nested():
                    contacts_df = pd.read_csv(io.BytesIO(zf.read(contacts_entry)))
                    wn_col = next(
                        (c for c in contacts_df.columns if c.upper() == "WELL_NAME"),
                        "WELL_NAME",
                    )
                    c_col = next(
                        (
                            c
                            for c in contacts_df.columns
                            if c.upper() in ("CONTACT_NAME", "NAME", "CONTACT_TYPE")
                        ),
                        "CONTACT_NAME",
                    )
                    d_col = next(
                        (
                            c
                            for c in contacts_df.columns
                            if c.upper() in ("MD", "DEPTH", "CONTACT_DEPTH")
                        ),
                        contacts_df.columns[3]
                        if len(contacts_df.columns) > 3
                        else "MD",
                    )
                    tvdss_ovr_col = next(
                        (
                            c
                            for c in contacts_df.columns
                            if c.upper() == "TVDSS_OVERRIDE"
                        ),
                        None,
                    )
                    ct_col = next(
                        (c for c in contacts_df.columns if c.upper() == "CONTACT_TYPE"),
                        None,
                    )
                    z_col = next(
                        (c for c in contacts_df.columns if c.upper() == "ZONE"), None
                    )
                    fb_col = next(
                        (c for c in contacts_df.columns if c.upper() == "FAULT_BLOCK"),
                        None,
                    )
                    src_col = next(
                        (c for c in contacts_df.columns if c.upper() == "SOURCE"), None
                    )
                    rem_col = next(
                        (
                            c
                            for c in contacts_df.columns
                            if c.upper() in ("REMARKS", "REMARK")
                        ),
                        None,
                    )

                    def _opt_str(
                        row_obj: Any, col_name: Optional[str]
                    ) -> Optional[str]:
                        if not col_name or pd.isna(row_obj.get(col_name)):
                            return None
                        s = str(row_obj.get(col_name)).strip()
                        return s if s and s.lower() not in ("nan", "none") else None

                    for wn, group in contacts_df.groupby(wn_col):
                        wn_str = str(wn).strip()
                        w_obj = imported_wells.get(wn_str) or (
                            proj.get_well(wn_str)
                            if wn_str in set(proj.get_well_names())
                            else None
                        )
                        if w_obj:
                            c_list = []
                            for _, r in group.iterrows():
                                if pd.notna(r[c_col]) and pd.notna(r[d_col]):
                                    c_item: Dict[str, Any] = {
                                        "name": str(r[c_col]).strip(),
                                        "depth": float(r[d_col]),
                                    }
                                    if tvdss_ovr_col and pd.notna(r.get(tvdss_ovr_col)):
                                        try:
                                            tv_f = float(r[tvdss_ovr_col])
                                            if np.isfinite(tv_f):
                                                c_item["tvdss"] = tv_f
                                        except (TypeError, ValueError):
                                            pass
                                    if _opt_str(r, ct_col):
                                        c_item["contact_type"] = _opt_str(r, ct_col)
                                    if _opt_str(r, z_col):
                                        c_item["zone"] = _opt_str(r, z_col)
                                    if _opt_str(r, fb_col):
                                        c_item["fault_block"] = _opt_str(r, fb_col)
                                    if _opt_str(r, src_col):
                                        c_item["source"] = _opt_str(r, src_col)
                                    if _opt_str(r, rem_col):
                                        c_item["remarks"] = _opt_str(r, rem_col)
                                    c_list.append(c_item)
                            if c_list:
                                w_obj.add_fluid_contacts(
                                    c_list, replace=overwrite_existing_wells
                                )
                                total_contacts += len(c_list)
                    db_session.flush()
            except Exception as e:
                msg = f"Error importing contacts: {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 7. Ingest Perforations & DST / Well-Test Attributes
        perfs_entry = next(
            (n for n in namelist if n.endswith("perforations.csv")), None
        )
        total_perfs = 0
        if perfs_entry:
            try:
                with db_session.begin_nested():
                    perfs_df = pd.read_csv(
                        io.BytesIO(zf.read(perfs_entry)),
                        dtype={"TEST_DATE": str, "test_date": str},
                    )
                    wn_col = next(
                        (c for c in perfs_df.columns if c.upper() == "WELL_NAME"),
                        "WELL_NAME",
                    )
                    name_col = next(
                        (
                            c
                            for c in perfs_df.columns
                            if c.upper() in ("PERF_NAME", "NAME")
                        ),
                        "PERF_NAME",
                    )
                    top_col = next(
                        (
                            c
                            for c in perfs_df.columns
                            if c.upper()
                            in ("TOP_MD", "TOP_DEPTH", "MD_TOP", "TOP", "DEPTH")
                        ),
                        "TOP_MD",
                    )
                    bot_col = next(
                        (
                            c
                            for c in perfs_df.columns
                            if c.upper()
                            in ("BOTTOM_MD", "BOTTOM_DEPTH", "MD_BOTTOM", "BOTTOM")
                        ),
                        "BOTTOM_MD",
                    )
                    desc_col = next(
                        (c for c in perfs_df.columns if c.upper() == "DESCRIPTION"),
                        None,
                    )
                    perfs_cols_by_upper = {
                        str(c).strip().upper(): c for c in perfs_df.columns
                    }
                    dst_col_lookup: List[tuple[str, Optional[str], bool]] = [
                        (
                            col_name,
                            perfs_cols_by_upper.get(col_name.upper()),
                            is_text,
                        )
                        for col_name, _col_def, is_text in db_models.PERFORATION_TEST_COLUMNS
                    ]
                    for wn, group in perfs_df.groupby(wn_col):
                        wn_str = str(wn).strip()
                        w_obj = imported_wells.get(wn_str) or (
                            proj.get_well(wn_str)
                            if wn_str in set(proj.get_well_names())
                            else None
                        )
                        if w_obj and hasattr(w_obj, "add_perforations"):
                            p_list = []
                            for _, r in group.iterrows():
                                if (
                                    pd.notna(r.get(name_col))
                                    and pd.notna(r.get(top_col))
                                    and pd.notna(r.get(bot_col))
                                ):
                                    desc_val = (
                                        str(r[desc_col]).strip()
                                        if desc_col and pd.notna(r.get(desc_col))
                                        else ""
                                    )
                                    p_item: Dict[str, Any] = {
                                        "name": str(r[name_col]).strip(),
                                        "top": float(r[top_col]),
                                        "bottom": float(r[bot_col]),
                                        "description": desc_val,
                                    }
                                    for dst_field, csv_col, is_text in dst_col_lookup:
                                        if not csv_col or pd.isna(r.get(csv_col)):
                                            continue
                                        raw_v = r.get(csv_col)
                                        if is_text:
                                            s_v = str(raw_v).strip()
                                            if s_v and s_v.lower() not in (
                                                "nan",
                                                "none",
                                            ):
                                                p_item[dst_field] = s_v
                                        else:
                                            try:
                                                f_v = float(raw_v)
                                                if np.isfinite(f_v):
                                                    p_item[dst_field] = f_v
                                            except (TypeError, ValueError):
                                                pass
                                    p_list.append(p_item)
                            if p_list:
                                w_obj.add_perforations(
                                    p_list, replace=overwrite_existing_wells
                                )
                                total_perfs += len(p_list)
                    db_session.flush()
            except Exception as e:
                msg = f"Error importing perforations: {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 7b. Ingest Hole Sections & Mud Program (including extended BHT / Rm / Rmc / KCl / Barite columns)
        hole_secs_entry = next(
            (n for n in namelist if n.endswith("hole_sections.csv")), None
        )
        total_hole_sections = 0
        if hole_secs_entry:
            try:
                with db_session.begin_nested():
                    hs_df = pd.read_csv(io.BytesIO(zf.read(hole_secs_entry)))
                    wn_col = next(
                        (c for c in hs_df.columns if c.upper() == "WELL_NAME"),
                        "WELL_NAME",
                    )
                    name_col = next(
                        (
                            c
                            for c in hs_df.columns
                            if c.upper() in ("SECTION_NAME", "NAME")
                        ),
                        None,
                    )
                    top_col = next(
                        (
                            c
                            for c in hs_df.columns
                            if c.upper()
                            in ("TOP_MD", "TOP_DEPTH", "MD_TOP", "TOP", "DEPTH")
                        ),
                        "TOP_MD",
                    )
                    bot_col = next(
                        (
                            c
                            for c in hs_df.columns
                            if c.upper()
                            in ("BOTTOM_MD", "BOTTOM_DEPTH", "MD_BOTTOM", "BOTTOM")
                        ),
                        "BOTTOM_MD",
                    )
                    bs_col = next(
                        (
                            c
                            for c in hs_df.columns
                            if c.upper() in ("BIT_SIZE", "BS", "BIT_SIZE_IN")
                        ),
                        None,
                    )
                    mt_col = next(
                        (c for c in hs_df.columns if c.upper() == "MUD_TYPE"), None
                    )
                    mw_col = next(
                        (
                            c
                            for c in hs_df.columns
                            if c.upper() in ("MUD_WEIGHT", "MUD_WEIGHT_PPG")
                        ),
                        None,
                    )
                    sal_col = next(
                        (
                            c
                            for c in hs_df.columns
                            if c.upper() in ("MUD_SALINITY", "SALINITY_PPM", "SALINITY")
                        ),
                        None,
                    )
                    rmf_col = next(
                        (c for c in hs_df.columns if c.upper() == "RMF"), None
                    )
                    rmft_col = next(
                        (
                            c
                            for c in hs_df.columns
                            if c.upper() in ("RMF_TEMP", "RMF_TEMP_C")
                        ),
                        None,
                    )
                    bht_col = next(
                        (c for c in hs_df.columns if c.upper() in ("BHT", "BHT_C")),
                        None,
                    )
                    bhtd_col = next(
                        (c for c in hs_df.columns if c.upper() == "BHT_DEPTH"), None
                    )
                    rm_col = next((c for c in hs_df.columns if c.upper() == "RM"), None)
                    rmt_col = next(
                        (
                            c
                            for c in hs_df.columns
                            if c.upper() in ("RM_TEMP", "RM_TEMP_C")
                        ),
                        None,
                    )
                    rmc_col = next(
                        (c for c in hs_df.columns if c.upper() == "RMC"), None
                    )
                    rmct_col = next(
                        (
                            c
                            for c in hs_df.columns
                            if c.upper() in ("RMC_TEMP", "RMC_TEMP_C")
                        ),
                        None,
                    )
                    fden_col = next(
                        (
                            c
                            for c in hs_df.columns
                            if c.upper()
                            in (
                                "FILTRATE_DENSITY",
                                "OBM_BASE_DENSITY",
                                "MUD_FILTRATE_DENSITY",
                            )
                        ),
                        None,
                    )
                    kcl_col = next(
                        (
                            c
                            for c in hs_df.columns
                            if c.upper() in ("KCL_PCT", "MUD_POTASSIUM_PCT", "KCL")
                        ),
                        None,
                    )
                    barite_col = next(
                        (
                            c
                            for c in hs_df.columns
                            if c.upper() in ("BARITE", "HAS_BARITE")
                        ),
                        None,
                    )

                    for wn, group in hs_df.groupby(wn_col):
                        wn_str = str(wn).strip()
                        w_obj = imported_wells.get(wn_str) or (
                            proj.get_well(wn_str)
                            if wn_str in set(proj.get_well_names())
                            else None
                        )
                        if w_obj and hasattr(w_obj, "add_hole_sections"):
                            hs_list = []
                            for _, r in group.iterrows():
                                if pd.notna(r.get(top_col)) and pd.notna(
                                    r.get(bot_col)
                                ):
                                    sec_item: Dict[str, Any] = {
                                        "top": float(r[top_col]),
                                        "bottom": float(r[bot_col]),
                                    }
                                    if name_col and pd.notna(r.get(name_col)):
                                        sec_item["name"] = str(r[name_col]).strip()
                                    if mt_col and pd.notna(r.get(mt_col)):
                                        sec_item["mud_type"] = (
                                            str(r[mt_col]).strip().upper()
                                        )
                                    for field_k, col_k in (
                                        ("bit_size", bs_col),
                                        ("mud_weight", mw_col),
                                        ("mud_salinity", sal_col),
                                        ("rmf", rmf_col),
                                        ("rmf_temp", rmft_col),
                                        ("bht", bht_col),
                                        ("bht_depth", bhtd_col),
                                        ("rm", rm_col),
                                        ("rm_temp", rmt_col),
                                        ("rmc", rmc_col),
                                        ("rmc_temp", rmct_col),
                                        ("filtrate_density", fden_col),
                                        ("kcl_pct", kcl_col),
                                    ):
                                        if col_k and pd.notna(r.get(col_k)):
                                            try:
                                                fv = float(r[col_k])
                                                if np.isfinite(fv):
                                                    sec_item[field_k] = fv
                                            except (TypeError, ValueError):
                                                pass
                                    if barite_col and pd.notna(r.get(barite_col)):
                                        raw_b = r[barite_col]
                                        if isinstance(raw_b, (bool, np.bool_)):
                                            sec_item["barite"] = bool(raw_b)
                                        else:
                                            sb = str(raw_b).strip().lower()
                                            if sb in ("true", "1", "yes", "y", "t"):
                                                sec_item["barite"] = True
                                            elif sb in ("false", "0", "no", "n", "f"):
                                                sec_item["barite"] = False
                                    hs_list.append(sec_item)
                            if hs_list:
                                w_obj.add_hole_sections(
                                    hs_list, replace=overwrite_existing_wells
                                )
                                total_hole_sections += len(hs_list)
                    db_session.flush()
            except Exception as e:
                msg = f"Error importing hole sections: {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 7c. Ingest Mud Gas Chromatograph Peaks / Shows
        mud_gas_entry = next(
            (n for n in namelist if n.endswith("mud_gas_peaks.csv")), None
        )
        total_mud_gas_peaks = 0
        if mud_gas_entry:
            try:
                with db_session.begin_nested():
                    mg_df = pd.read_csv(io.BytesIO(zf.read(mud_gas_entry)))
                    if not mg_df.empty:
                        mg_cols = {str(c).strip().upper(): c for c in mg_df.columns}
                        wn_col = mg_cols.get("WELL_NAME", "WELL_NAME")
                        name_col = (
                            mg_cols.get("PEAK_NAME")
                            or mg_cols.get("NAME")
                            or mg_cols.get("SHOW_NAME")
                        )
                        d_col = mg_cols.get("DEPTH") or mg_cols.get("TOP") or "DEPTH"
                        bot_col = mg_cols.get("DEPTH_BOTTOM") or mg_cols.get("BOTTOM")
                        rem_col = mg_cols.get("REMARKS") or mg_cols.get("REMARK")
                        gas_field_cols = [
                            ("tgas", mg_cols.get("TGAS") or mg_cols.get("TG")),
                            ("c1", mg_cols.get("C1")),
                            ("c2", mg_cols.get("C2")),
                            ("c3", mg_cols.get("C3")),
                            ("ic4", mg_cols.get("IC4")),
                            ("nc4", mg_cols.get("NC4")),
                            ("c4", mg_cols.get("C4")),
                            ("ic5", mg_cols.get("IC5")),
                            ("nc5", mg_cols.get("NC5")),
                            ("c5", mg_cols.get("C5")),
                        ]
                        for wn, group in mg_df.groupby(wn_col):
                            wn_str = str(wn).strip()
                            w_obj = imported_wells.get(wn_str) or (
                                proj.get_well(wn_str)
                                if wn_str in set(proj.get_well_names())
                                else None
                            )
                            if w_obj and hasattr(w_obj, "add_mud_gas_peaks"):
                                mg_list = []
                                for _, r in group.iterrows():
                                    if pd.isna(r.get(d_col)):
                                        continue
                                    mg_item: Dict[str, Any] = {
                                        "depth": float(r[d_col]),
                                    }
                                    if name_col and pd.notna(r.get(name_col)):
                                        nm_s = str(r[name_col]).strip()
                                        if nm_s and nm_s.lower() not in ("nan", "none"):
                                            mg_item["name"] = nm_s
                                    if bot_col and pd.notna(r.get(bot_col)):
                                        try:
                                            bv = float(r[bot_col])
                                            if np.isfinite(bv):
                                                mg_item["depth_bottom"] = bv
                                        except (TypeError, ValueError):
                                            pass
                                    for g_field, g_col in gas_field_cols:
                                        if g_col and pd.notna(r.get(g_col)):
                                            try:
                                                gv = float(r[g_col])
                                                if np.isfinite(gv):
                                                    mg_item[g_field] = gv
                                            except (TypeError, ValueError):
                                                pass
                                    if rem_col and pd.notna(r.get(rem_col)):
                                        rm_s = str(r[rem_col]).strip()
                                        if rm_s and rm_s.lower() not in ("nan", "none"):
                                            mg_item["remarks"] = rm_s
                                    mg_list.append(mg_item)
                                if mg_list:
                                    w_obj.add_mud_gas_peaks(
                                        mg_list, replace=overwrite_existing_wells
                                    )
                                    total_mud_gas_peaks += len(mg_list)
                    db_session.flush()
            except Exception as e:
                msg = f"Error importing mud gas peaks: {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 8. Ingest Pressure Tests (MDT/RFT)
        mdt_entry = next(
            (n for n in namelist if n.endswith("pressure_tests_mdt.csv")), None
        )
        total_mdt = 0
        if mdt_entry:
            try:
                with db_session.begin_nested():
                    mdt_df = pd.read_csv(io.BytesIO(zf.read(mdt_entry)))
                    wn_col = next(
                        (c for c in mdt_df.columns if c.upper() == "WELL_NAME"),
                        "WELL_NAME",
                    )
                    d_col = next(
                        (c for c in mdt_df.columns if c.upper() == "DEPTH"), "DEPTH"
                    )
                    p_col = next(
                        (c for c in mdt_df.columns if c.upper() == "PRESSURE"),
                        "PRESSURE",
                    )
                    for wn, group in mdt_df.groupby(wn_col):
                        wn_str = str(wn).strip()
                        w_obj = imported_wells.get(wn_str) or (
                            proj.get_well(wn_str)
                            if wn_str in set(proj.get_well_names())
                            else None
                        )
                        if w_obj:
                            m_list = []
                            for _, r in group.iterrows():
                                if pd.notna(r[d_col]) and pd.notna(r[p_col]):
                                    p_item: Dict[str, Any] = {
                                        "depth": float(r[d_col]),
                                        "pressure": float(r[p_col]),
                                        "pressure_uom": str(
                                            r.get("PRESSURE_UOM")
                                            if pd.notna(r.get("PRESSURE_UOM"))
                                            else r.get("pressure_uom")
                                            if pd.notna(r.get("pressure_uom"))
                                            else "psi"
                                        ),
                                        "mobility": (
                                            float(r["MOBILITY"])
                                            if pd.notna(r.get("MOBILITY"))
                                            else None
                                        ),
                                        "permeability": (
                                            float(r["PERMEABILITY"])
                                            if pd.notna(r.get("PERMEABILITY"))
                                            else None
                                        ),
                                        "temperature": (
                                            float(r["TEMPERATURE"])
                                            if pd.notna(r.get("TEMPERATURE"))
                                            else None
                                        ),
                                        "temperature_uom": str(
                                            r.get("TEMPERATURE_UOM")
                                            if pd.notna(r.get("TEMPERATURE_UOM"))
                                            else r.get("temperature_uom")
                                            if pd.notna(r.get("temperature_uom"))
                                            else "degC"
                                        ),
                                        "fluid_type": str(
                                            r.get("FLUID_TYPE")
                                            if pd.notna(r.get("FLUID_TYPE"))
                                            else r.get("fluid_type")
                                            if pd.notna(r.get("fluid_type"))
                                            else "UNASSIGNED"
                                        ),
                                        "test_quality": str(
                                            r.get("TEST_QUALITY")
                                            if pd.notna(r.get("TEST_QUALITY"))
                                            else r.get("test_quality")
                                            if pd.notna(r.get("test_quality"))
                                            else "VALID"
                                        ),
                                        "zone": str(
                                            r.get("ZONE")
                                            if pd.notna(r.get("ZONE"))
                                            else r.get("zone")
                                            if pd.notna(r.get("zone"))
                                            else ""
                                        ),
                                        "remarks": str(
                                            r.get("REMARKS")
                                            if pd.notna(r.get("REMARKS"))
                                            else r.get("remarks")
                                            if pd.notna(r.get("remarks"))
                                            else ""
                                        ),
                                    }
                                    if pd.notna(r.get("TVDSS_OVERRIDE")):
                                        p_item["tvdss"] = float(r["TVDSS_OVERRIDE"])
                                    qc_src_raw = (
                                        r.get("QC_SOURCE")
                                        if pd.notna(r.get("QC_SOURCE"))
                                        else r.get("qc_source")
                                        if pd.notna(r.get("qc_source"))
                                        else None
                                    )
                                    if qc_src_raw is not None:
                                        qc_src_s = str(qc_src_raw).strip()
                                        if qc_src_s and qc_src_s.lower() not in (
                                            "nan",
                                            "none",
                                        ):
                                            p_item["qc_source"] = qc_src_s
                                    qc_rsn_raw = (
                                        r.get("QC_REASON")
                                        if pd.notna(r.get("QC_REASON"))
                                        else r.get("qc_reason")
                                        if pd.notna(r.get("qc_reason"))
                                        else None
                                    )
                                    if qc_rsn_raw is not None:
                                        qc_rsn_s = str(qc_rsn_raw).strip()
                                        if qc_rsn_s and qc_rsn_s.lower() not in (
                                            "nan",
                                            "none",
                                        ):
                                            p_item["qc_reason"] = qc_rsn_s
                                    m_list.append(p_item)
                            if m_list:
                                w_obj.add_pressure_tests(
                                    m_list, replace=overwrite_existing_wells
                                )
                                total_mdt += len(m_list)
                    db_session.flush()
            except Exception as e:
                msg = f"Error importing pressure tests: {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 9. Ingest Core RCA Samples & Full Point Measurements (wide + long tables)
        core_entry = next(
            (n for n in namelist if n.endswith("core_rca_points.csv")), None
        )
        core_long_entry = next(
            (n for n in namelist if n.endswith("core_measurements_long.csv")), None
        )
        total_core = 0
        if core_entry or core_long_entry:
            try:
                with db_session.begin_nested():
                    long_by_well_sample_depth: Dict[tuple, List[Dict[str, Any]]] = {}
                    long_by_well_sample: Dict[tuple, List[Dict[str, Any]]] = {}
                    long_depth_by_well_sample: Dict[tuple, float] = {}
                    if core_long_entry:
                        long_df = pd.read_csv(io.BytesIO(zf.read(core_long_entry)))
                        l_wn_col = next(
                            (c for c in long_df.columns if c.upper() == "WELL_NAME"),
                            "WELL_NAME",
                        )
                        l_sn_col = next(
                            (c for c in long_df.columns if c.upper() == "SAMPLE_NAME"),
                            "SAMPLE_NAME",
                        )
                        l_d_col = next(
                            (c for c in long_df.columns if c.upper() == "DEPTH"),
                            "DEPTH",
                        )
                        l_p_col = next(
                            (
                                c
                                for c in long_df.columns
                                if c.upper() == "PROPERTY_NAME"
                            ),
                            "PROPERTY_NAME",
                        )
                        l_v_col = next(
                            (c for c in long_df.columns if c.upper() == "VALUE"),
                            "VALUE",
                        )
                        l_u_col = next(
                            (c for c in long_df.columns if c.upper() == "UNIT"), None
                        )
                        for _, lr in long_df.iterrows():
                            if (
                                pd.notna(lr.get(l_wn_col))
                                and pd.notna(lr.get(l_sn_col))
                                and pd.notna(lr.get(l_p_col))
                                and pd.notna(lr.get(l_v_col))
                            ):
                                wn_k = str(lr[l_wn_col]).strip()
                                sn_k = str(lr[l_sn_col]).strip()
                                key_ws = (wn_k, sn_k)
                                meas_rec = {
                                    "property_name": str(lr[l_p_col]).strip(),
                                    "value": float(lr[l_v_col]),
                                    "unit": str(lr[l_u_col]).strip()
                                    if l_u_col and pd.notna(lr.get(l_u_col))
                                    else None,
                                }
                                if pd.notna(lr.get(l_d_col)):
                                    d_k = round(float(lr[l_d_col]), 4)
                                    long_depth_by_well_sample[key_ws] = d_k
                                    long_by_well_sample_depth.setdefault(
                                        (wn_k, sn_k, d_k), []
                                    ).append(meas_rec)
                                else:
                                    long_by_well_sample.setdefault(key_ws, []).append(
                                        meas_rec
                                    )

                    samples_by_well: Dict[str, List[Dict[str, Any]]] = {}
                    seen_wsd: set = set()
                    seen_ws: set = set()
                    if core_entry:
                        core_df = pd.read_csv(io.BytesIO(zf.read(core_entry)))
                        wn_col = next(
                            (c for c in core_df.columns if c.upper() == "WELL_NAME"),
                            "WELL_NAME",
                        )
                        d_col = next(
                            (c for c in core_df.columns if c.upper() == "DEPTH"),
                            "DEPTH",
                        )
                        reserved_wide_cols = {
                            "WELL_NAME",
                            "UWI",
                            "SAMPLE_NAME",
                            "DEPTH",
                            "TVD",
                            "TVDSS",
                            "FACIES",
                            "DRYING_METHOD",
                            "DESCRIPTION",
                            "REMARK",
                            "CPORE",
                            "CPERM",
                            "CPORE_AMB",
                            "CPERM_AIR",
                            "RAW_DEPTH",
                            "SHIFT_M",
                        }
                        for wn, group in core_df.groupby(wn_col):
                            wn_str = str(wn).strip()
                            for idx, r in group.iterrows():
                                if pd.notna(r.get(d_col)):
                                    s_name = str(
                                        r.get("SAMPLE_NAME")
                                        if pd.notna(r.get("SAMPLE_NAME"))
                                        else r.get("sample_name")
                                        if pd.notna(r.get("sample_name"))
                                        else f"RCA-{idx + 1}"
                                    ).strip()
                                    d_f = round(float(r[d_col]), 4)
                                    key_ws = (wn_str, s_name)
                                    key_wsd = (wn_str, s_name, d_f)
                                    seen_ws.add(key_ws)
                                    seen_wsd.add(key_wsd)
                                    extra_meas = list(
                                        long_by_well_sample_depth.get(key_wsd)
                                        or long_by_well_sample.get(key_ws, [])
                                    )
                                    known_props = {
                                        m["property_name"].upper() for m in extra_meas
                                    }
                                    for c_name in core_df.columns:
                                        c_up = str(c_name).strip().upper()
                                        if (
                                            c_up not in reserved_wide_cols
                                            and c_up not in known_props
                                            and pd.notna(r.get(c_name))
                                        ):
                                            try:
                                                extra_meas.append(
                                                    {
                                                        "property_name": c_up,
                                                        "value": float(r[c_name]),
                                                        "unit": None,
                                                    }
                                                )
                                                known_props.add(c_up)
                                            except (TypeError, ValueError):
                                                pass

                                    s_entry: Dict[str, Any] = {
                                        "sample_name": s_name,
                                        "depth": float(r[d_col]),
                                        "facies": str(
                                            r.get("FACIES")
                                            if pd.notna(r.get("FACIES"))
                                            else r.get("facies")
                                            if pd.notna(r.get("facies"))
                                            else ""
                                        ).strip()
                                        or None,
                                        "drying_method": str(
                                            r.get("DRYING_METHOD")
                                            if pd.notna(r.get("DRYING_METHOD"))
                                            else r.get("drying_method")
                                            if pd.notna(r.get("drying_method"))
                                            else ""
                                        ).strip()
                                        or None,
                                        "description": str(
                                            r.get("DESCRIPTION")
                                            if pd.notna(r.get("DESCRIPTION"))
                                            else r.get("description")
                                            if pd.notna(r.get("description"))
                                            else ""
                                        ),
                                        "remark": str(
                                            r.get("REMARK")
                                            if pd.notna(r.get("REMARK"))
                                            else r.get("remark")
                                            if pd.notna(r.get("remark"))
                                            else ""
                                        ),
                                        "measurements": extra_meas,
                                    }
                                    if pd.notna(r.get("CPORE")) and not (
                                        known_props
                                        & {"CPORE", "POR", "PORO", "POROSITY"}
                                    ):
                                        s_entry["porosity"] = float(r["CPORE"])
                                    if pd.notna(r.get("CPERM")) and not (
                                        known_props
                                        & {"CPERM", "PERM", "K", "PERMEABILITY"}
                                    ):
                                        s_entry["permeability"] = float(r["CPERM"])
                                    if (
                                        pd.notna(r.get("CPORE_AMB"))
                                        and "CPORE_AMB" not in known_props
                                    ):
                                        s_entry["porosity_amb"] = float(r["CPORE_AMB"])
                                    if (
                                        pd.notna(r.get("CPERM_AIR"))
                                        and "CPERM_AIR" not in known_props
                                    ):
                                        s_entry["perm_air"] = float(r["CPERM_AIR"])
                                    if (
                                        pd.notna(r.get("RAW_DEPTH"))
                                        and "RAW_DEPTH" not in known_props
                                    ):
                                        s_entry["raw_depth"] = float(r["RAW_DEPTH"])
                                    if (
                                        pd.notna(r.get("SHIFT_M"))
                                        and "SHIFT_M" not in known_props
                                    ):
                                        s_entry["shift_m"] = float(r["SHIFT_M"])
                                    samples_by_well.setdefault(wn_str, []).append(
                                        s_entry
                                    )

                    for (
                        wn_str,
                        s_name,
                        d_k,
                    ), m_items in long_by_well_sample_depth.items():
                        if (wn_str, s_name, d_k) not in seen_wsd:
                            samples_by_well.setdefault(wn_str, []).append(
                                {
                                    "sample_name": s_name,
                                    "depth": d_k,
                                    "measurements": m_items,
                                }
                            )
                    for (wn_str, s_name), m_items in long_by_well_sample.items():
                        if (wn_str, s_name) not in seen_ws and (
                            wn_str,
                            s_name,
                        ) in long_depth_by_well_sample:
                            samples_by_well.setdefault(wn_str, []).append(
                                {
                                    "sample_name": s_name,
                                    "depth": long_depth_by_well_sample[
                                        (wn_str, s_name)
                                    ],
                                    "measurements": m_items,
                                }
                            )

                    for wn_str, samples_list in samples_by_well.items():
                        w_obj = imported_wells.get(wn_str) or (
                            proj.get_well(wn_str)
                            if wn_str in set(proj.get_well_names())
                            else None
                        )
                        if w_obj and samples_list:
                            w_obj.replace_rca_samples(
                                samples_list, append=not overwrite_existing_wells
                            )
                            total_core += len(samples_list)
                    db_session.flush()
            except Exception as e:
                msg = f"Error importing core RCA samples: {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 10. Ingest SCAL Capillary Pressure Curves
        scal_pc_entry = next(
            (n for n in namelist if n.endswith("scal_capillary_pressure.csv")), None
        )
        total_scal_pc = 0
        if scal_pc_entry:
            try:
                with db_session.begin_nested():
                    pc_df = pd.read_csv(io.BytesIO(zf.read(scal_pc_entry)))
                    if not pc_df.empty:
                        wn_col = next(
                            (c for c in pc_df.columns if c.upper() == "WELL_NAME"),
                            "WELL_NAME",
                        )
                        sn_col = next(
                            (c for c in pc_df.columns if c.upper() == "SAMPLE_NAME"),
                            "SAMPLE_NAME",
                        )
                        d_col = next(
                            (c for c in pc_df.columns if c.upper() == "DEPTH"), "DEPTH"
                        )
                        pc_col = next(
                            (
                                c
                                for c in pc_df.columns
                                if c.upper() in ("PC", "PRESSURE")
                            ),
                            "PC",
                        )
                        sw_col = next(
                            (
                                c
                                for c in pc_df.columns
                                if c.upper() in ("SW", "SATURATION")
                            ),
                            "SW",
                        )
                        exp_col = next(
                            (
                                c
                                for c in pc_df.columns
                                if c.upper() == "EXPERIMENT_TYPE"
                            ),
                            None,
                        )
                        cyc_col = next(
                            (c for c in pc_df.columns if c.upper() == "CYCLE"), None
                        )
                        por_col = next(
                            (
                                c
                                for c in pc_df.columns
                                if c.upper() in ("POROSITY", "CPORE")
                            ),
                            None,
                        )
                        perm_col = next(
                            (
                                c
                                for c in pc_df.columns
                                if c.upper() in ("PERMEABILITY", "CPERM")
                            ),
                            None,
                        )

                        for wn, group in pc_df.groupby(wn_col):
                            wn_str = str(wn).strip()
                            w_obj = imported_wells.get(wn_str) or (
                                proj.get_well(wn_str)
                                if wn_str in set(proj.get_well_names())
                                else None
                            )
                            if w_obj and hasattr(w_obj, "replace_scal_pc_data"):
                                pc_rows_in = []
                                for _, r in group.iterrows():
                                    if pd.notna(r.get(pc_col)) and pd.notna(
                                        r.get(sw_col)
                                    ):
                                        row_d: Dict[str, Any] = {
                                            "sample_name": str(
                                                r.get(sn_col) or ""
                                            ).strip(),
                                            "depth": float(r[d_col])
                                            if pd.notna(r.get(d_col))
                                            else 0.0,
                                            "pc": float(r[pc_col]),
                                            "sw": float(r[sw_col]),
                                            "experiment_type": str(r[exp_col]).strip()
                                            if exp_col and pd.notna(r.get(exp_col))
                                            else "micp",
                                            "cycle": str(r[cyc_col]).strip()
                                            if cyc_col and pd.notna(r.get(cyc_col))
                                            else "drainage",
                                        }
                                        if por_col and pd.notna(r.get(por_col)):
                                            row_d["porosity"] = float(r[por_col])
                                        if perm_col and pd.notna(r.get(perm_col)):
                                            row_d["permeability"] = float(r[perm_col])
                                        pc_rows_in.append(row_d)
                                if pc_rows_in:
                                    w_obj.replace_scal_pc_data(
                                        pc_rows_in, append=not overwrite_existing_wells
                                    )
                                    total_scal_pc += len(pc_rows_in)
                    db_session.flush()
            except Exception as e:
                msg = f"Error importing SCAL capillary pressure: {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 11. Ingest SCAL Relative Permeability Curves (preserving fluid_system, process & method)
        scal_rp_entry = next(
            (n for n in namelist if n.endswith("scal_relperm_tables.csv")), None
        )
        total_scal_rp = 0
        if scal_rp_entry:
            try:
                with db_session.begin_nested():
                    rp_df = pd.read_csv(io.BytesIO(zf.read(scal_rp_entry)))
                    if not rp_df.empty:
                        wn_col = next(
                            (c for c in rp_df.columns if c.upper() == "WELL_NAME"),
                            "WELL_NAME",
                        )
                        sn_col = next(
                            (c for c in rp_df.columns if c.upper() == "SAMPLE_NAME"),
                            "SAMPLE_NAME",
                        )
                        d_col = next(
                            (c for c in rp_df.columns if c.upper() == "DEPTH"), "DEPTH"
                        )
                        sat_col = next(
                            (
                                c
                                for c in rp_df.columns
                                if c.upper() in ("SATURATION", "SW")
                            ),
                            "SATURATION",
                        )
                        kr_phase_cols = [
                            (c, c[3:].strip().lower())
                            for c in rp_df.columns
                            if str(c).upper().startswith("KR_") and len(str(c)) > 3
                        ]
                        phase_col = next(
                            (c for c in rp_df.columns if c.upper() == "PHASE"), None
                        )
                        kr_col = next(
                            (c for c in rp_df.columns if c.upper() == "KR"), None
                        )
                        fs_col = next(
                            (c for c in rp_df.columns if c.upper() == "FLUID_SYSTEM"),
                            None,
                        )
                        process_col = next(
                            (
                                c
                                for c in rp_df.columns
                                if c.upper() in ("PROCESS", "CYCLE")
                            ),
                            None,
                        )
                        method_col = next(
                            (c for c in rp_df.columns if c.upper() == "METHOD"),
                            None,
                        )

                        for wn, w_group in rp_df.groupby(wn_col):
                            wn_str = str(wn).strip()
                            w_obj = imported_wells.get(wn_str) or (
                                proj.get_well(wn_str)
                                if wn_str in set(proj.get_well_names())
                                else None
                            )
                            if not w_obj:
                                continue
                            if overwrite_existing_wells:
                                for orm_s in (
                                    db_session.query(db_models.CoreSample)
                                    .filter_by(well_id=w_obj.well_id)
                                    .all()
                                ):
                                    orm_s.relperm_data.clear()
                                db_session.flush()
                            w_group_c = w_group.copy()
                            w_group_c["_DEPTH_KEY"] = (
                                pd.to_numeric(w_group_c[d_col], errors="coerce")
                                .fillna(0.0)
                                .round(4)
                                if d_col in w_group_c.columns
                                else 0.0
                            )
                            for (sname, depth_k), s_group in w_group_c.groupby(
                                [sn_col, "_DEPTH_KEY"]
                            ):
                                sname_str = str(sname).strip()
                                depth_v = float(depth_k)
                                rp_points: List[Dict[str, Any]] = []
                                for _, r in s_group.iterrows():
                                    if pd.isna(r.get(sat_col)):
                                        continue
                                    sat_v = float(r[sat_col])
                                    fs_v = (
                                        str(r.get(fs_col)).strip()
                                        if fs_col
                                        and pd.notna(r.get(fs_col))
                                        and str(r.get(fs_col)).strip().lower()
                                        not in ("", "nan", "none")
                                        else None
                                    )
                                    proc_v = (
                                        str(r.get(process_col)).strip()
                                        if process_col
                                        and pd.notna(r.get(process_col))
                                        and str(r.get(process_col)).strip().lower()
                                        not in ("", "nan", "none")
                                        else "drainage"
                                    )
                                    meth_v = (
                                        str(r.get(method_col)).strip()
                                        if method_col
                                        and pd.notna(r.get(method_col))
                                        and str(r.get(method_col)).strip().lower()
                                        not in ("", "nan", "none")
                                        else None
                                    )
                                    for col_k, ph_name in kr_phase_cols:
                                        if pd.notna(r.get(col_k)):
                                            pt_d: Dict[str, Any] = {
                                                "saturation": sat_v,
                                                "kr": float(r[col_k]),
                                                "phase": ph_name,
                                                "process": proc_v,
                                            }
                                            if fs_v is not None:
                                                pt_d["fluid_system"] = fs_v
                                            if meth_v is not None:
                                                pt_d["method"] = meth_v
                                            rp_points.append(pt_d)
                                    if (
                                        phase_col
                                        and kr_col
                                        and pd.notna(r.get(phase_col))
                                        and pd.notna(r.get(kr_col))
                                    ):
                                        pt_d = {
                                            "saturation": sat_v,
                                            "kr": float(r[kr_col]),
                                            "phase": str(r[phase_col]).strip().lower(),
                                            "process": proc_v,
                                        }
                                        if fs_v is not None:
                                            pt_d["fluid_system"] = fs_v
                                        if meth_v is not None:
                                            pt_d["method"] = meth_v
                                        rp_points.append(pt_d)
                                if rp_points:
                                    w_obj.add_core_sample_with_measurements(
                                        sample_name=sname_str,
                                        depth=depth_v,
                                        measurements=None,
                                        relperm_data=rp_points,
                                        pc_data=None,
                                    )
                                    total_scal_rp += len(s_group)
                    db_session.flush()
            except Exception as e:
                msg = f"Error importing SCAL relative permeability: {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 11b. Ingest SCAL RelPerm Test Conditions & Wettability
        scal_rp_cond_entry = next(
            (n for n in namelist if n.endswith("scal_relperm_conditions.csv")), None
        )
        total_scal_rp_cond = 0
        if scal_rp_cond_entry:
            try:
                with db_session.begin_nested():
                    rc_df = pd.read_csv(io.BytesIO(zf.read(scal_rp_cond_entry)))
                    if not rc_df.empty:
                        rc_cols = {str(c).strip().upper(): c for c in rc_df.columns}
                        wn_col = rc_cols.get("WELL_NAME", "WELL_NAME")
                        sn_col = rc_cols.get("SAMPLE_NAME", "SAMPLE_NAME")
                        d_col = rc_cols.get("DEPTH", "DEPTH")
                        cond_field_map = [
                            ("fluid_system", rc_cols.get("FLUID_SYSTEM"), True),
                            ("base_perm_md", rc_cols.get("BASE_PERM_MD"), False),
                            ("base_perm_type", rc_cols.get("BASE_PERM_TYPE"), True),
                            ("mu_w_cp", rc_cols.get("MU_W_CP"), False),
                            ("mu_o_cp", rc_cols.get("MU_O_CP"), False),
                            ("mu_g_cp", rc_cols.get("MU_G_CP"), False),
                            ("swc_test", rc_cols.get("SWC_TEST"), False),
                            ("temperature_c", rc_cols.get("TEMPERATURE_C"), False),
                            ("net_stress_psi", rc_cols.get("NET_STRESS_PSI"), False),
                            ("amott_index", rc_cols.get("AMOTT_INDEX"), False),
                            ("usbm_index", rc_cols.get("USBM_INDEX"), False),
                            ("wettability", rc_cols.get("WETTABILITY"), True),
                            (
                                "remarks",
                                rc_cols.get("REMARKS") or rc_cols.get("REMARK"),
                                True,
                            ),
                        ]
                        for wn, group in rc_df.groupby(wn_col):
                            wn_str = str(wn).strip()
                            w_obj = imported_wells.get(wn_str) or (
                                proj.get_well(wn_str)
                                if wn_str in set(proj.get_well_names())
                                else None
                            )
                            if not w_obj or not hasattr(
                                w_obj, "replace_relperm_conditions"
                            ):
                                continue
                            if overwrite_existing_wells:
                                for orm_s in (
                                    db_session.query(db_models.CoreSample)
                                    .filter_by(well_id=w_obj.well_id)
                                    .all()
                                ):
                                    orm_s.relperm_conditions.clear()
                                db_session.flush()
                            cond_rows: List[Dict[str, Any]] = []
                            for _, r in group.iterrows():
                                if pd.isna(r.get(sn_col)) or pd.isna(r.get(d_col)):
                                    continue
                                item: Dict[str, Any] = {
                                    "sample_name": str(r[sn_col]).strip(),
                                    "depth": float(r[d_col]),
                                }
                                for f_name, c_name, is_txt in cond_field_map:
                                    if not c_name or pd.isna(r.get(c_name)):
                                        continue
                                    raw_v = r.get(c_name)
                                    if is_txt:
                                        s_v = str(raw_v).strip()
                                        if s_v and s_v.lower() not in ("nan", "none"):
                                            item[f_name] = s_v
                                    else:
                                        try:
                                            f_v = float(raw_v)
                                            if np.isfinite(f_v):
                                                item[f_name] = f_v
                                        except (TypeError, ValueError):
                                            pass
                                cond_rows.append(item)
                            if cond_rows:
                                w_obj.replace_relperm_conditions(cond_rows)
                                total_scal_rp_cond += len(cond_rows)
                    db_session.flush()
            except Exception as e:
                msg = f"Error importing SCAL relperm conditions: {e}"
                logger.warning(msg)
                warnings.append(msg)

        # 12. Restore CalcRun & ParameterSet provenance ledger when present in manifest
        total_calc_runs = 0
        total_parameter_sets = 0
        prov_ledger = manifest_data.get("provenance_ledger")
        if isinstance(prov_ledger, dict):
            import uuid as _uuid

            valid_triggers = {"ui", "api", "cli", "mcp_agent"}

            def _parse_ts(ts_val: Any) -> datetime.datetime:
                if isinstance(ts_val, datetime.datetime):
                    return (
                        ts_val
                        if ts_val.tzinfo is not None
                        else ts_val.replace(tzinfo=datetime.timezone.utc)
                    )
                if isinstance(ts_val, str) and ts_val.strip():
                    try:
                        s_ts = ts_val.strip().replace("Z", "+00:00")
                        dt = datetime.datetime.fromisoformat(s_ts)
                        return (
                            dt
                            if dt.tzinfo is not None
                            else dt.replace(tzinfo=datetime.timezone.utc)
                        )
                    except ValueError:
                        pass
                return datetime.datetime.now(datetime.timezone.utc)

            def _resolve_target_well_obj(raw_wn: Any) -> Optional[Any]:
                if raw_wn is None or not str(raw_wn).strip():
                    return None
                canon_wn, _ = _resolve_manifest_well(str(raw_wn))
                if canon_wn in imported_wells:
                    return imported_wells[canon_wn]
                if str(raw_wn).strip() in imported_wells:
                    return imported_wells[str(raw_wn).strip()]
                if canon_wn in set(proj.get_well_names()):
                    return proj.get_well(canon_wn)
                return None

            run_id_map: Dict[str, str] = {}
            raw_runs = prov_ledger.get("calc_runs")
            if isinstance(raw_runs, list) and raw_runs:
                try:
                    with db_session.begin_nested():
                        for r_item in raw_runs:
                            if not isinstance(r_item, dict):
                                continue
                            mod = str(r_item.get("module") or "").strip()
                            meth = str(r_item.get("method") or "").strip()
                            if not mod or not meth:
                                continue
                            raw_wn = r_item.get("well_name")
                            target_w = _resolve_target_well_obj(raw_wn)
                            if raw_wn and target_w is None:
                                continue
                            target_wid = (
                                int(target_w.well_id) if target_w is not None else None
                            )

                            orig_rid = str(r_item.get("run_id") or "").strip()
                            final_rid = orig_rid or str(_uuid.uuid4())
                            existing_run = (
                                db_session.query(db_models.CalcRun)
                                .filter(db_models.CalcRun.run_id == final_rid)
                                .first()
                            )
                            if existing_run is not None:
                                if existing_run.project_id == proj.project_id:
                                    run_id_map[orig_rid] = final_rid
                                    continue
                                final_rid = str(_uuid.uuid4())
                            if orig_rid:
                                run_id_map[orig_rid] = final_rid

                            trig = str(r_item.get("triggered_by") or "api").strip()
                            if trig not in valid_triggers:
                                trig = "api"
                            out_names = [
                                str(c).strip().upper()
                                for c in (r_item.get("output_curve_names") or [])
                                if str(c).strip()
                            ]
                            out_cids: List[int] = []
                            if target_w is not None and out_names:
                                by_mnem = {
                                    str(c.mnemonic).strip().upper(): c
                                    for c in (
                                        getattr(target_w._orm_well, "curves", []) or []
                                    )
                                }
                                for mnem in out_names:
                                    c_obj = by_mnem.get(mnem)
                                    if c_obj is not None:
                                        c_obj.last_calc_run_id = final_rid
                                        c_obj.is_stale = False
                                        out_cids.append(int(c_obj.curve_id))

                            db_session.add(
                                db_models.CalcRun(
                                    run_id=final_rid,
                                    project_id=proj.project_id,
                                    well_id=target_wid,
                                    user_id=created_by_user_id,
                                    triggered_by=trig,
                                    agent_tool_call_id=r_item.get("agent_tool_call_id"),
                                    ts_utc=_parse_ts(r_item.get("ts_utc")),
                                    module=mod,
                                    method=meth,
                                    ssot_anchor=r_item.get("ssot_anchor"),
                                    params_resolved=_sanitize_json_value(
                                        r_item.get("params_resolved") or {}
                                    ),
                                    input_curve_hashes=_sanitize_json_value(
                                        r_item.get("input_curve_hashes") or {}
                                    ),
                                    output_curve_names=out_names,
                                    output_curve_ids=out_cids,
                                    seed=r_item.get("seed"),
                                    code_version=str(
                                        r_item.get("code_version") or quick_pp_version
                                    )[:32],
                                    git_sha=r_item.get("git_sha"),
                                    qc_summary=_sanitize_json_value(
                                        r_item.get("qc_summary") or {}
                                    ),
                                    warnings=list(r_item.get("warnings") or []),
                                    override_metadata=_sanitize_json_value(
                                        r_item.get("override_metadata")
                                    )
                                    if r_item.get("override_metadata") is not None
                                    else None,
                                )
                            )
                            total_calc_runs += 1
                        db_session.flush()
                except Exception as e:
                    msg = f"Error importing CalcRun provenance ledger: {e}"
                    logger.warning(msg)
                    warnings.append(msg)

            raw_psets = prov_ledger.get("parameter_sets")
            if isinstance(raw_psets, list) and raw_psets:
                try:
                    with db_session.begin_nested():
                        for ps_item in raw_psets:
                            if not isinstance(ps_item, dict):
                                continue
                            mod = str(ps_item.get("module") or "").strip()
                            params_j = ps_item.get("params_json")
                            if not mod or not isinstance(params_j, dict):
                                continue
                            raw_wn = ps_item.get("well_name")
                            target_w = _resolve_target_well_obj(raw_wn)
                            if raw_wn and target_w is None:
                                continue
                            target_wid = (
                                int(target_w.well_id) if target_w is not None else None
                            )
                            orig_crid = str(ps_item.get("calc_run_id") or "").strip()
                            mapped_crid = (
                                run_id_map.get(orig_crid) if orig_crid else None
                            )
                            ver = int(ps_item.get("version") or 1)
                            if mapped_crid:
                                dup = (
                                    db_session.query(db_models.ParameterSet)
                                    .filter(
                                        db_models.ParameterSet.project_id
                                        == proj.project_id,
                                        db_models.ParameterSet.well_id == target_wid,
                                        db_models.ParameterSet.module == mod,
                                        db_models.ParameterSet.calc_run_id
                                        == mapped_crid,
                                    )
                                    .first()
                                )
                                if dup is not None:
                                    continue
                            trig = str(ps_item.get("triggered_by") or "api").strip()
                            if trig not in valid_triggers:
                                trig = "api"
                            db_session.add(
                                db_models.ParameterSet(
                                    project_id=proj.project_id,
                                    well_id=target_wid,
                                    module=mod,
                                    version=ver,
                                    params_json=_sanitize_json_value(params_j),
                                    origin=str(ps_item.get("origin") or "user")[:32],
                                    user_id=created_by_user_id,
                                    triggered_by=trig,
                                    calc_run_id=mapped_crid,
                                    ts_utc=_parse_ts(ps_item.get("ts_utc")),
                                    comment=ps_item.get("comment"),
                                )
                            )
                            total_parameter_sets += 1
                        db_session.flush()
                except Exception as e:
                    msg = f"Error importing ParameterSet history: {e}"
                    logger.warning(msg)
                    warnings.append(msg)

        db_session.flush()
        db_session.commit()

        # Invalidate caches across project and imported wells
        invalidate_well_cache(project_id=proj.project_id)
        for wn in imported_wells:
            invalidate_well_cache(project_id=proj.project_id, well_name=wn)

        counts_dict = {
            "wells": len(imported_wells),
            "formation_tops": total_tops,
            "fluid_contacts": total_contacts,
            "fluid_systems": total_fluid_systems,
            "electrical_zones": total_electrical_zones,
            "perforations": total_perfs,
            "hole_sections": total_hole_sections,
            "mud_gas_peaks": total_mud_gas_peaks,
            "well_surveys": total_surveys,
            "pressure_tests": total_mdt,
            "core_samples": total_core,
            "core_rca_samples": total_core,
            "scal_pc_points": total_scal_pc,
            "scal_relperm_points": total_scal_rp,
            "scal_relperm_conditions": total_scal_rp_cond,
            "calc_runs": total_calc_runs,
            "parameter_sets": total_parameter_sets,
        }

        return {
            "success": True,
            "project_id": proj.project_id,
            "project_name": proj.name,
            "wells_imported": len(imported_wells),
            "well_names": list(imported_wells.keys()),
            "counts": counts_dict,
            "summary": counts_dict,
            "warnings": warnings,
            "package_type": package_type,
            "scope": scope_type,
            "curve_conflict": curve_conflict,
            "replaced_curves": replaced_curves_by_well,
        }
