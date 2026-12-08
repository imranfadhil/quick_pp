"""Single Source of Truth (SSOT) context resolver for Static & Dynamic deliverables.

Centralizes resolution of:
- Standardized Porosity / Saturation basis contract (``EFFECTIVE``: ``PHIE``/``SWE`` vs. ``TOTAL``: ``PHIT``/``SWT``)
- Curve priority (``PERM_TRANS`` > ``PERM``, TVD/TVDSS interpolation, ``ROCK_FLAG``)
- Persisted project ``module_params`` (``shf``, ``fpt``, ``rock-typing``, ``perm-transform``, ``swirr-corr``, ``grain_density``, ``relperm``)
- Persisted deliverable settings in ``projects.config_data["deliverables"]`` (``satnum_mapping``,
  ``rock_compressibility``, ``dst_well_tests``, ``unit_system``, ``tvdss_sign``)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from quick_pp.basis import (
    DEFAULT_PORO_SAT_BASIS,
    get_basis_contract,
    parse_explicit_basis,
)
from quick_pp.config import Config
from quick_pp.deliverables.units import UnitSpec, get_unit_spec
from quick_pp.las_handler import extract_well_df_elevation
from quick_pp.utils import interpolate_tvd_on_md, survey_tvd_stations


@dataclass
class DeliverablesOptions:
    """User-configurable options for Static, Dynamic, and Full Handover exports."""

    # full_handover | static_model | dynamic_model | resource_assessment
    # | project_archive (raw + interpretation, round-trip backup)
    # | interpretation (interpreted curves + parameters only, overlays an existing project)
    profile: str = "full_handover"
    # "project" when every project well is exported, "wells" for a subset. Wells-scope
    # packages never overwrite project-level settings when imported.
    scope: str = "project"
    project_well_count: Optional[int] = None
    unit_system: str = "FIELD"  # FIELD (default) | METRIC
    tvdss_sign: str = "positive_down"  # positive_down (default) | negative_down
    simulator: str = "eclipse"  # eclipse | cmg
    # auto (interpretation curves for the interpretation profile, all otherwise)
    # | all | cpi_clean | interpretation
    curve_set: str = "auto"
    poro_sat_basis: str = "auto"  # auto | effective | total
    include_las: bool = True
    # Write per-well LAS (raw + interpreted curves) even for the dynamic_model and
    # resource_assessment profiles, since downstream consumers need the raw logs.
    include_raw_logs: bool = True
    include_excel: bool = True
    include_blocked_logs: bool = True
    include_qc_plots: bool = True
    include_uncertainty_scenarios: bool = True
    include_resource_assessment: bool = True
    prms_classification: str = "CONTINGENT"  # RESERVES | CONTINGENT | PROSPECTIVE
    prms_subclass: str = "Development Pending"
    cell_size: Optional[float] = 2.0  # In target depth units (or well native if None)
    perm_upscale_method: str = "geometric"
    perm_omega: float = 0.33
    satnum_mapping: Optional[Dict[int, int]] = None
    rock_compressibility: Optional[List[Dict[str, Any]]] = None
    dst_well_tests: Optional[List[Dict[str, Any]]] = None
    target_zones: Optional[List[str]] = None

    def normalized_profile(self) -> str:
        p = str(self.profile or "full_handover").strip().lower()
        if p in ("static", "static_model", "geomodel"):
            return "static_model"
        if p in ("dynamic", "dynamic_model", "simulation", "sim"):
            return "dynamic_model"
        if p in (
            "resource_assessment",
            "prms",
            "prms_resource_assessment",
            "volumetrics",
            "resources",
            "reserves",
        ):
            return "resource_assessment"
        if p in (
            "project_archive",
            "archive",
            "backup",
            "petrophysics",
            "petrophysics_archive",
            "legacy",
        ):
            return "project_archive"
        if p in ("interpretation", "interpretation_package", "cpi"):
            return "interpretation"
        return "full_handover"

    def effective_curve_set(self) -> str:
        """Resolve ``curve_set='auto'`` against the export profile."""
        cs = str(self.curve_set or "auto").strip().lower()
        if cs == "auto":
            return (
                "interpretation"
                if self.normalized_profile() == "interpretation"
                else "all"
            )
        return cs

    def is_project_level_profile(self) -> bool:
        """Profiles whose outputs are multi-well (zone rollups, grids, volumes)."""
        return self.normalized_profile() in (
            "full_handover",
            "static_model",
            "dynamic_model",
            "resource_assessment",
        )


@dataclass
class ResolvedWellContext:
    """Normalized per-well data and column mappings used across all deliverable builders."""

    name: str
    uwi: str
    depth_uom: str
    datum_elevation: float
    header: Dict[str, Any]
    config: Dict[str, Any]
    df: pd.DataFrame
    formation_tops: pd.DataFrame
    fluid_contacts: pd.DataFrame
    perforations: pd.DataFrame
    hole_sections: pd.DataFrame
    well_surveys: pd.DataFrame
    pressure_tests: pd.DataFrame
    mud_gas_peaks: pd.DataFrame
    core_data: Dict[str, Any]
    scal_pc: List[Dict[str, Any]]
    curve_units: Dict[str, str]
    curve_descriptions: Dict[str, str]
    curve_metadata: Dict[str, Dict[str, Any]]
    vsh_col: Optional[str] = None
    poro_col: Optional[str] = None
    sw_col: Optional[str] = None
    perm_col: Optional[str] = None
    rock_flag_col: Optional[str] = None
    cutoffs: Dict[str, float] = field(default_factory=dict)
    has_unsaved_edits: bool = False  # live parameter/header edits not yet persisted
    updated_at: Optional[str] = None  # last persisted modification of the well record


@dataclass
class DeliverablesContext:
    """Shared SSOT context consumed by Static, Dynamic, Uncertainty, and Validator modules."""

    project_name: str
    project_description: str
    options: DeliverablesOptions
    units: UnitSpec
    poro_sat_basis: str  # "EFFECTIVE" | "TOTAL"
    wells: List[ResolvedWellContext]
    project_config: Dict[str, Any]
    module_params: Dict[str, Any]
    deliverables_config: Dict[str, Any]
    shf_params: Dict[str, Any] = field(default_factory=dict)
    fpt_params: Dict[str, Any] = field(default_factory=dict)
    rock_typing_params: Dict[str, Any] = field(default_factory=dict)
    perm_transform_params: Dict[str, Any] = field(default_factory=dict)
    swirr_params: Dict[str, Any] = field(default_factory=dict)
    grain_density_params: Dict[str, Any] = field(default_factory=dict)
    relperm_params: Dict[str, Any] = field(default_factory=dict)
    core_exclusions: List[Dict[str, Any]] = field(default_factory=list)
    volumetric_params: Dict[str, Any] = field(default_factory=dict)
    volumetric_summary: Dict[str, Any] = field(default_factory=dict)

    @property
    def poro_sat_basis_lower(self) -> str:
        return "total" if self.poro_sat_basis == "TOTAL" else "effective"

    @property
    def primary_poro_name(self) -> str:
        return "PHIT" if self.poro_sat_basis == "TOTAL" else "PHIE"

    @property
    def primary_sw_name(self) -> str:
        return "SWT" if self.poro_sat_basis == "TOTAL" else "SWE"

    @property
    def basis_contract_banner(self) -> str:
        return get_basis_contract(self.poro_sat_basis).banner

    def resolve_well_cutoffs(
        self, well: Optional[ResolvedWellContext] = None
    ) -> Tuple[float, float, float, Optional[float]]:
        """Return ``(vsh_cut, phi_cut, sw_cut, perm_cut)`` strictly honoring the active SSOT basis."""
        cuts = (
            well.cutoffs
            if well is not None
            else (self.wells[0].cutoffs if self.wells else dict(Config.RESSUM_CUTOFFS))
        )
        vsh_cut = float(cuts.get("VSHALE", 0.40))
        if self.poro_sat_basis == "TOTAL":
            phi_raw = cuts.get("PHIT", cuts.get("PHIE", 0.08))
            sw_raw = cuts.get("SWT", cuts.get("SWE", 0.65))
        else:
            phi_raw = cuts.get("PHIE", cuts.get("PHIT", 0.08))
            sw_raw = cuts.get("SWE", cuts.get("SWT", 0.65))
        perm_raw = cuts.get("PERM")
        perm_cut = float(perm_raw) if perm_raw is not None else None
        return vsh_cut, float(phi_raw), float(sw_raw), perm_cut


def _interpolate_tvd_series(
    md_values: np.ndarray,
    well_df: Optional[pd.DataFrame],
    surveys_df: Optional[pd.DataFrame],
) -> Tuple[np.ndarray, bool]:
    """Return ``(tvd_array, has_true_tvd)`` from existing TVD curve or minimum-curvature survey."""
    if len(md_values) == 0:
        return np.array([], dtype=float), False

    if (
        well_df is not None
        and not well_df.empty
        and "DEPTH" in well_df.columns
        and "TVD" in well_df.columns
        and well_df["TVD"].notna().sum() >= 2
    ):
        sub = (
            well_df[["DEPTH", "TVD"]]
            .dropna()
            .sort_values("DEPTH")
            .drop_duplicates(subset=["DEPTH"], keep="last")
        )
        if len(sub) >= 2:
            return (
                interpolate_tvd_on_md(
                    md_values,
                    sub["DEPTH"].to_numpy(dtype=float),
                    sub["TVD"].to_numpy(dtype=float),
                ),
                True,
            )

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
                return interpolate_tvd_on_md(md_values, mds, tvds, incs), True
        except Exception:
            pass

    return np.asarray(md_values, dtype=float).copy(), False


def _assign_zones_from_tops(depths: np.ndarray, tops_df: pd.DataFrame) -> List[str]:
    """Assign formation top zone labels to a depth array."""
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


def _select_saved_module_entry(
    module_params: Dict[str, Any],
    module_name: str,
    target_zones: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Resolve the best matching entry from ``projects.config_data['module_params'][module_name]``."""
    mod_map = module_params.get(module_name)
    if not isinstance(mod_map, dict) or not mod_map:
        return {}

    zones = [str(z).strip() for z in (target_zones or []) if str(z).strip()]
    candidates: List[str] = []
    if zones:
        candidates.append("zone:" + "+".join(sorted(set(zones))))
        for z in zones:
            candidates.extend([z, f"zone:{z}"])
    candidates.extend(["all", "ALL", "default"])

    for cand in candidates:
        entry = mod_map.get(cand)
        if isinstance(entry, dict):
            params = (
                entry.get("params") if isinstance(entry.get("params"), dict) else entry
            )
            return dict(params)

    # If mod_map itself is already a direct params payload (not keyed by scope), return it intact
    if any(
        k in mod_map
        for k in (
            "shfParams",
            "fits",
            "jFits",
            "zone_groups",
            "zoneGroups",
            "permTransformEquationType",
        )
    ):
        return dict(mod_map)

    first_val = next(iter(mod_map.values()))
    if isinstance(first_val, dict):
        params = (
            first_val.get("params")
            if isinstance(first_val.get("params"), dict)
            else first_val
        )
        return dict(params)
    return {}


def _resolve_poro_sat_basis(
    requested: str,
    wells_bundle: List[Dict[str, Any]],
    shf_params: Dict[str, Any],
    deliverables_cfg: Dict[str, Any],
    project_config: Optional[Dict[str, Any]] = None,
) -> str:
    """Determine standardized Porosity/Saturation contract ('TOTAL' default, or 'EFFECTIVE')."""
    explicit_req = parse_explicit_basis(requested)
    if explicit_req is not None:
        return get_basis_contract(explicit_req).label

    # 1. Canonical project-level SSOT setting
    if isinstance(project_config, dict):
        proj_b = parse_explicit_basis(project_config.get("poro_sat_basis"))
        if proj_b is not None:
            return get_basis_contract(proj_b).label

    # 2. Persisted deliverables config (backward compatibility)
    saved_basis = parse_explicit_basis(deliverables_cfg.get("poro_sat_basis"))
    if saved_basis is not None:
        return get_basis_contract(saved_basis).label

    # 3. Saved SHF calibration pair if present
    shf_inner = (
        shf_params.get("shfParams")
        if isinstance(shf_params.get("shfParams"), dict)
        else shf_params
    )
    pj_pair = (
        str(shf_inner.get("pseudoJPair") or shf_params.get("pseudo_j_pair") or "")
        .strip()
        .lower()
    )
    if pj_pair == "phit_swt":
        return "TOTAL"
    if pj_pair == "phie_swe":
        return "EFFECTIVE"

    # 4. Well curves fallback: prefer TOTAL (PHIT/SWT, global default) if present, else EFFECTIVE (PHIE/SWE)
    has_phie = False
    has_swe = False
    has_phit = False
    has_swt = False
    for w in wells_bundle:
        df = w.get("data")
        if isinstance(df, pd.DataFrame) and not df.empty:
            if "PHIE" in df.columns and df["PHIE"].notna().any():
                has_phie = True
            if "SWE" in df.columns and df["SWE"].notna().any():
                has_swe = True
            if "PHIT" in df.columns and df["PHIT"].notna().any():
                has_phit = True
            if "SWT" in df.columns and df["SWT"].notna().any():
                has_swt = True

    if has_phit and has_swt:
        return "TOTAL"
    if has_phie and has_swe and not (has_phit and has_swt):
        return "EFFECTIVE"
    return get_basis_contract(DEFAULT_PORO_SAT_BASIS).label


def _resolve_well_columns(
    df: pd.DataFrame, basis: str
) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Resolve ``(vsh_col, poro_col, sw_col, perm_col, rock_flag_col)`` honoring basis & PERM_TRANS."""
    if df is None or df.empty:
        return None, None, None, None, None

    def _first_present(candidates: Tuple[str, ...]) -> Optional[str]:
        for c in candidates:
            if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().any():
                return c
        return None

    vsh_col = _first_present(("VSHALE", "VCLAY", "VSH_GR", "VSH_DN", "VSH"))
    if basis == "TOTAL":
        poro_col = _first_present(("PHIT", "PHIE", "PHI"))
        sw_col = _first_present(("SWT", "SWE", "SW_WS", "SW_ARCHIE", "SHF", "SW_SHF"))
    else:
        poro_col = _first_present(("PHIE", "PHIT", "PHI"))
        sw_col = _first_present(("SWE", "SWT", "SW_WS", "SW_ARCHIE", "SHF", "SW_SHF"))

    # Always prefer core-calibrated PERM_TRANS over empirical log PERM
    perm_col = _first_present(("PERM_TRANS", "PERM_TRANSFORM", "PERM", "KLOGH", "K"))
    rock_flag_col = _first_present(
        ("ROCK_FLAG", "ROCK_FLAG_PRED", "ROCK_FLAG_CORE", "ROCK_TYPE", "FZI_RT")
    )
    return vsh_col, poro_col, sw_col, perm_col, rock_flag_col


def resolve_deliverables_context(
    project_name: str,
    project_description: str,
    wells_bundle: List[Dict[str, Any]],
    project_config: Optional[Dict[str, Any]] = None,
    options: Optional[DeliverablesOptions] = None,
) -> DeliverablesContext:
    """Build a normalized :class:`DeliverablesContext` from well bundles and project config."""
    proj_cfg = dict(project_config or {})
    module_params = (
        dict(proj_cfg.get("module_params"))
        if isinstance(proj_cfg.get("module_params"), dict)
        else {}
    )
    persisted_deliv = (
        dict(proj_cfg.get("deliverables"))
        if isinstance(proj_cfg.get("deliverables"), dict)
        else {}
    )

    opts = options or DeliverablesOptions(
        unit_system=str(persisted_deliv.get("unit_system") or "FIELD"),
        tvdss_sign=str(persisted_deliv.get("tvdss_sign") or "positive_down"),
        simulator=str(persisted_deliv.get("simulator") or "eclipse"),
        poro_sat_basis=str(
            proj_cfg.get("poro_sat_basis")
            or persisted_deliv.get("poro_sat_basis")
            or "auto"
        ),
    )

    # Merge explicit option overrides on top of persisted deliverables config
    merged_deliv = dict(persisted_deliv)
    if opts.satnum_mapping is not None:
        merged_deliv["satnum_mapping"] = {
            int(k): int(v) for k, v in opts.satnum_mapping.items()
        }
    if opts.rock_compressibility is not None:
        merged_deliv["rock_compressibility"] = list(opts.rock_compressibility)
    if opts.dst_well_tests is not None:
        merged_deliv["dst_well_tests"] = list(opts.dst_well_tests)

    shf_params = _select_saved_module_entry(module_params, "shf", opts.target_zones)
    if not shf_params and isinstance(proj_cfg.get("shf"), dict):
        shf_params = dict(proj_cfg["shf"])

    fpt_params = _select_saved_module_entry(module_params, "fpt", opts.target_zones)
    if not fpt_params and isinstance(proj_cfg.get("fpt"), dict):
        fpt_params = dict(proj_cfg["fpt"])

    rt_params = _select_saved_module_entry(
        module_params, "rock-typing", opts.target_zones
    )
    perm_params = _select_saved_module_entry(
        module_params, "perm-transform", opts.target_zones
    )
    swirr_params = _select_saved_module_entry(
        module_params, "swirr-corr", opts.target_zones
    )
    gd_params = _select_saved_module_entry(
        module_params, "grain_density", opts.target_zones
    )
    relperm_params = _select_saved_module_entry(
        module_params, "relperm", opts.target_zones
    )

    units = get_unit_spec(unit_system=opts.unit_system, tvdss_sign=opts.tvdss_sign)
    basis = _resolve_poro_sat_basis(
        opts.poro_sat_basis, wells_bundle, shf_params, merged_deliv, proj_cfg
    )

    resolved_wells: List[ResolvedWellContext] = []
    for w in wells_bundle:
        w_name = str(w.get("name") or "UNKNOWN_WELL")
        w_uwi = str(w.get("uwi") or w_name)
        w_uom = str(w.get("depth_uom") or "m")
        w_hdr = dict(w.get("header") or {})
        w_cfg = dict(w.get("config") or {})
        w_df = (
            w["data"].copy()
            if isinstance(w.get("data"), pd.DataFrame)
            else pd.DataFrame()
        )
        tops_df = (
            w["formation_tops"].copy()
            if isinstance(w.get("formation_tops"), pd.DataFrame)
            else pd.DataFrame()
        )
        contacts_df = (
            w["fluid_contacts"].copy()
            if isinstance(w.get("fluid_contacts"), pd.DataFrame)
            else pd.DataFrame()
        )
        perfs_df = (
            w["perforations"].copy()
            if isinstance(w.get("perforations"), pd.DataFrame)
            else pd.DataFrame()
        )
        hole_sections_df = (
            w["hole_sections"].copy()
            if isinstance(w.get("hole_sections"), pd.DataFrame)
            else pd.DataFrame()
        )
        surveys_df = (
            w["well_surveys"].copy()
            if isinstance(w.get("well_surveys"), pd.DataFrame)
            else pd.DataFrame()
        )
        pressure_df = (
            w["pressure_tests"].copy()
            if isinstance(w.get("pressure_tests"), pd.DataFrame)
            else pd.DataFrame()
        )
        mud_gas_df = (
            w["mud_gas_peaks"].copy()
            if isinstance(w.get("mud_gas_peaks"), pd.DataFrame)
            else pd.DataFrame()
        )

        datum_elev = extract_well_df_elevation(w_hdr, w_cfg, target_depth_uom=w_uom)
        datum_elev_f = float(datum_elev) if datum_elev is not None else 0.0

        # Ensure TVD, TVDSS (positive-down internally), and ZONES are populated on w_df copy
        if not w_df.empty and "DEPTH" in w_df.columns:
            depths = pd.to_numeric(w_df["DEPTH"], errors="coerce").to_numpy(dtype=float)
            if "TVD" not in w_df.columns or w_df["TVD"].isna().all():
                tvd_arr, has_true_tvd = _interpolate_tvd_series(
                    depths, None, surveys_df
                )
                if has_true_tvd:
                    w_df["TVD"] = tvd_arr
            if (
                "TVD" in w_df.columns
                and w_df["TVD"].notna().any()
                and ("TVDSS" not in w_df.columns or w_df["TVDSS"].isna().all())
            ):
                w_df["TVDSS"] = (
                    pd.to_numeric(w_df["TVD"], errors="coerce") - datum_elev_f
                ).round(4)
            if (
                "ZONES" not in w_df.columns or w_df["ZONES"].isna().all()
            ) and not tops_df.empty:
                w_df["ZONES"] = _assign_zones_from_tops(depths, tops_df)

        vsh_c, poro_c, sw_c, perm_c, rf_c = _resolve_well_columns(w_df, basis)

        active_cutoffs = dict(Config.RESSUM_CUTOFFS)
        raw_cutoffs = w_cfg.get("ressum_cutoffs") or merged_deliv.get("cutoffs")
        if isinstance(raw_cutoffs, dict):
            for k in ("VSHALE", "PHIT", "PHIE", "SWT", "SWE", "PERM"):
                if k in raw_cutoffs and raw_cutoffs[k] is not None:
                    active_cutoffs[k] = float(raw_cutoffs[k])

        resolved_wells.append(
            ResolvedWellContext(
                name=w_name,
                uwi=w_uwi,
                depth_uom=w_uom,
                datum_elevation=datum_elev_f,
                header=w_hdr,
                config=w_cfg,
                df=w_df,
                formation_tops=tops_df,
                fluid_contacts=contacts_df,
                perforations=perfs_df,
                hole_sections=hole_sections_df,
                well_surveys=surveys_df,
                pressure_tests=pressure_df,
                mud_gas_peaks=mud_gas_df,
                core_data=dict(w.get("core_data") or {}),
                scal_pc=list(w.get("scal_pc") or []),
                curve_units=dict(w.get("curve_units") or {}),
                curve_descriptions=dict(w.get("curve_descriptions") or {}),
                curve_metadata=dict(w.get("curve_metadata") or {}),
                vsh_col=vsh_c,
                poro_col=poro_c,
                sw_col=sw_c,
                perm_col=perm_c,
                rock_flag_col=rf_c,
                cutoffs=active_cutoffs,
                has_unsaved_edits=bool(w.get("has_unsaved_edits", False)),
                updated_at=str(w["updated_at"]) if w.get("updated_at") else None,
            )
        )

    raw_exclusions = proj_cfg.get("core_exclusions")
    core_exclusions = list(raw_exclusions) if isinstance(raw_exclusions, list) else []

    vol_params = (
        dict(proj_cfg.get("volumetric_params"))
        if isinstance(proj_cfg.get("volumetric_params"), dict)
        else {}
    )
    vol_summary = (
        dict(proj_cfg.get("volumetric_summary"))
        if isinstance(proj_cfg.get("volumetric_summary"), dict)
        else {}
    )

    return DeliverablesContext(
        project_name=project_name,
        project_description=project_description or "",
        options=opts,
        units=units,
        poro_sat_basis=basis,
        wells=resolved_wells,
        project_config=proj_cfg,
        module_params=module_params,
        deliverables_config=merged_deliv,
        shf_params=shf_params,
        fpt_params=fpt_params,
        rock_typing_params=rt_params,
        perm_transform_params=perm_params,
        swirr_params=swirr_params,
        grain_density_params=gd_params,
        relperm_params=relperm_params,
        core_exclusions=core_exclusions,
        volumetric_params=vol_params,
        volumetric_summary=vol_summary,
    )
