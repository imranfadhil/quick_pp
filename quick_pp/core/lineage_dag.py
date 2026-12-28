"""Petrophysical Curve Dependency Lineage DAG & Automatic Stale Detection.

Models the canonical subsurface evaluation dependency graph:

    RAW
      -> ENV_CORR / RECON
      -> VSH / LITHO
      -> PHIT / PHIE
      -> TVD / TEMP / RW
      -> SW
      -> PERM
      -> RESSUM / UPSCALING / DECK

Whenever an upstream curve, directional survey, or zone parameter set is updated,
all transitive downstream stages and curves are deterministically flagged
``is_stale = True`` with exact upstream trigger metadata.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, Iterable, List, Set, Tuple

# ---------------------------------------------------------------------------
# Canonical Petrophysical Evaluation Stages & Directed Edges
# ---------------------------------------------------------------------------
STAGE_ORDER: Tuple[str, ...] = (
    "RAW",
    "ENV_CORR",
    "RECON",
    "VSH",
    "LITHO",
    "POROSITY",
    "TRAJECTORY",
    "ENVIRONMENT",
    "SATURATION",
    "PERMEABILITY",
    "ROCK_TYPING",
    "RESSUM",
    "UPSCALING",
    "DECK",
)

# Directed edges: upstream_stage -> downstream dependent stages (strictly acyclic DAG)
STAGE_EDGES: Dict[str, Tuple[str, ...]] = {
    "RAW": ("ENV_CORR", "RECON", "VSH", "LITHO", "POROSITY", "SATURATION"),
    "ENV_CORR": ("RECON", "VSH", "LITHO", "POROSITY", "SATURATION"),
    "RECON": ("VSH", "LITHO", "POROSITY", "SATURATION"),
    "VSH": ("LITHO", "POROSITY", "SATURATION", "PERMEABILITY", "RESSUM"),
    "LITHO": ("POROSITY", "SATURATION", "PERMEABILITY", "ROCK_TYPING", "RESSUM"),
    "POROSITY": ("SATURATION", "PERMEABILITY", "ROCK_TYPING", "RESSUM", "UPSCALING"),
    "TRAJECTORY": ("ENVIRONMENT", "SATURATION", "RESSUM", "UPSCALING"),
    "ENVIRONMENT": ("SATURATION", "DECK"),
    "SATURATION": ("PERMEABILITY", "ROCK_TYPING", "RESSUM", "UPSCALING", "DECK"),
    "PERMEABILITY": ("ROCK_TYPING", "RESSUM", "UPSCALING", "DECK"),
    "ROCK_TYPING": ("RESSUM", "UPSCALING", "DECK"),
    "RESSUM": ("UPSCALING", "DECK"),
    "UPSCALING": ("DECK",),
    "DECK": (),
}

# Canonical curve mnemonic -> stage mapping (case-insensitive via .upper())
CURVE_TO_STAGE: Dict[str, str] = {
    # Raw wireline/LWD inputs
    "GR": "RAW",
    "CGR": "RAW",
    "SGR": "RAW",
    "RHOB": "RAW",
    "NPHI": "RAW",
    "RT": "RAW",
    "RM": "RAW",
    "RS": "RAW",
    "RXO": "RAW",
    "DTC": "RAW",
    "DTS": "RAW",
    "DT": "RAW",
    "PEF": "RAW",
    "CALI": "RAW",
    "BS": "RAW",
    "DRHO": "RAW",
    "SP": "RAW",
    # Environmental correction & badhole reconstruction / HC correction
    "GR_ENV_CORR": "ENV_CORR",
    "RT_ENV_CORR": "ENV_CORR",
    "NPHI_ENV_CORR": "ENV_CORR",
    "RHOB_ENV_CORR": "ENV_CORR",
    "GR_NORM": "ENV_CORR",
    "RHOB_NORM": "ENV_CORR",
    "NPHI_NORM": "ENV_CORR",
    "BADHOLE": "RECON",
    "BADHOLE_DEWEIGHTED": "LITHO",
    "COAL_FLAG": "RECON",
    "COAL_FLAG_BASE": "RECON",
    "TIGHT_FLAG": "RECON",
    "TIGHT_FLAG_BASE": "RECON",
    "RHOB_RECON": "RECON",
    "NPHI_RECON": "RECON",
    "DTC_RECON": "RECON",
    "RHOB_HC": "RECON",
    "NPHI_HC": "RECON",
    "RHOB_ENH": "RECON",
    "NPHI_ENH": "RECON",
    "RT_ENH": "RECON",
    # Shale volume & lithology
    "VSHALE": "VSH",
    "VSH_GR": "VSH",
    "VSH_ND": "VSH",
    "IGR": "VSH",
    "GR_CLEAN_LINE": "VSH",
    "GR_SHALE_LINE": "VSH",
    "VCLAY": "LITHO",
    "VSAND": "LITHO",
    "VSILT": "LITHO",
    "VCALC": "LITHO",
    "VDOLO": "LITHO",
    "VSH_LAM": "LITHO",
    "VSH_DIS": "LITHO",
    "VSH_STR": "LITHO",
    "VCOAL": "LITHO",
    "VSH_SAND": "LITHO",
    "VCL_SAND": "LITHO",
    "AVG_ERROR": "LITHO",
    "CHI2_ERROR": "LITHO",
    "MISFIT_RMS": "LITHO",
    "MM_LOW_CONF": "LITHO",
    "BVW_MM": "LITHO",
    "N_LOGS_USED": "LITHO",
    "OPTIMIZER_SUCCESS": "LITHO",
    # Porosity
    "RHOM": "POROSITY",
    "PHID": "POROSITY",
    "PHIN": "POROSITY",
    "PHIS": "POROSITY",
    "PHIT": "POROSITY",
    "PHIE": "POROSITY",
    "PHIT_SH": "POROSITY",
    "PHIT_SAND": "POROSITY",
    "PHI_VUG": "POROSITY",
    "PHI_MATRIX": "POROSITY",
    "RHO_FL": "POROSITY",
    "RHOB_DEN_CORR": "RECON",
    "BVW_CBW": "POROSITY",
    "TOC": "LITHO",
    "TOC_PASSEY": "LITHO",
    "DELTA_LOG_R": "LITHO",
    "SOURCE_ROCK_FLAG": "LITHO",
    "VKERO": "LITHO",
    "RSAND_TS": "LITHO",
    # Trajectory & Temperature/Rw environment
    "TVD": "TRAJECTORY",
    "TVDSS": "TRAJECTORY",
    "TEMP": "ENVIRONMENT",
    "TEMP_C": "ENVIRONMENT",
    "ENV_TEMP_C": "ENVIRONMENT",
    "RW": "ENVIRONMENT",
    "ENV_RW": "ENVIRONMENT",
    "RMF": "ENVIRONMENT",
    "ENV_RMF": "ENVIRONMENT",
    # Saturation & bulk volumes
    "SW": "SATURATION",
    "SWT": "SATURATION",
    "SWE": "SATURATION",
    "SWB": "SATURATION",
    "RWB": "SATURATION",
    "RSH_TREND": "SATURATION",
    "SW_UNCLIPPED": "SATURATION",
    "SWT_ARCHIE": "SATURATION",
    "SWT_WAXMAN": "SATURATION",
    "SWT_INDONESIAN": "SATURATION",
    "SWT_SIMANDOUX": "SATURATION",
    "SWT_DUAL_WATER": "SATURATION",
    "SXO": "SATURATION",
    "SXOT": "SATURATION",
    "SXOE": "SATURATION",
    "SXO_TIER": "SATURATION",
    "SWIRR": "SATURATION",
    "BVW": "SATURATION",
    "BVWE": "SATURATION",
    "BVHC": "SATURATION",
    "BVH_RES": "SATURATION",
    "BVH_MOV": "SATURATION",
    "CBW": "SATURATION",
    "M_CALC": "SATURATION",
    "N_CALC": "SATURATION",
    "A_CALC": "SATURATION",
    "M_STAR": "SATURATION",
    "RWA": "SATURATION",
    "RW_SAL": "SATURATION",
    "RHO_HC": "SATURATION",
    "CWA": "SATURATION",
    "VCL_OVER_PHI": "SATURATION",
    "FLUID_TYPE": "SATURATION",
    "HC_FLAG": "SATURATION",
    "GAS_FLAG": "SATURATION",
    "OIL_FLAG": "SATURATION",
    "UNC_FLAG": "SATURATION",
    "VOIL": "SATURATION",
    "VGAS": "SATURATION",
    "VUNC": "SATURATION",
    # Rock typing & permeability
    "ROCK_FLAG": "ROCK_TYPING",
    "ROCK_FLAG_ML": "ROCK_TYPING",
    "DRT": "ROCK_TYPING",
    "FZI": "ROCK_TYPING",
    "PERM": "PERMEABILITY",
    "PERM_CHOO": "PERMEABILITY",
    "PERM_TIMUR": "PERMEABILITY",
    "PERM_COATES": "PERMEABILITY",
    "PERM_TRANSFORM": "PERMEABILITY",
    "SWIRR_BUCKLES": "PERMEABILITY",
    # Reservoir summary, upscaling & simulation deck
    "ROCK_NET_FLAG": "RESSUM",
    "RESERVOIR_FLAG": "RESSUM",
    "RES_FLAG": "RESSUM",
    "NET_FLAG": "RESSUM",
    "GROSS_FLAG": "RESSUM",
    "PAY_FLAG": "RESSUM",
    "PAY_FLAGS": "RESSUM",
    "PAY_PROB": "RESSUM",
    "DZ_CELL": "RESSUM",
    "CELL_ID": "UPSCALING",
    "SATNUM": "UPSCALING",
    "ZONE_ID": "RESSUM",
    "TOP_FAULT_BLOCK": "RESSUM",
    "TOP_PRESSURE_SYSTEM": "RESSUM",
    "PHIT_UPSCALED": "UPSCALING",
    "SW_UPSCALED": "UPSCALING",
    "PERM_KH_UPSCALED": "UPSCALING",
    "PERM_KV_UPSCALED": "UPSCALING",
    "SWOF": "DECK",
    "SGOF": "DECK",
}

MODULE_TO_STAGE: Dict[str, str] = {
    "las_ingest": "RAW",
    "qaqc": "ENV_CORR",
    "qaqc-env": "ENV_CORR",
    "qaqc-align": "ENV_CORR",
    "qaqc-recon": "RECON",
    "qaqc-badhole": "RECON",
    "qaqc-rhob-recon": "RECON",
    "qaqc-enhance": "RECON",
    "qaqc-hc": "RECON",
    "hc_correction": "RECON",
    "vshale": "VSH",
    "lithology": "LITHO",
    "source_rock": "LITHO",
    "toc": "LITHO",
    "litho-poro": "POROSITY",
    "porosity": "POROSITY",
    "survey": "TRAJECTORY",
    "trajectory": "TRAJECTORY",
    "environment": "ENVIRONMENT",
    "fpt": "ENVIRONMENT",
    "saturation": "SATURATION",
    "shf": "SATURATION",
    "rock_typing": "ROCK_TYPING",
    "perm": "PERMEABILITY",
    "permeability": "PERMEABILITY",
    "perm_transform": "PERMEABILITY",
    "ressum": "RESSUM",
    "volumetrics": "RESSUM",
    "upscaling": "UPSCALING",
    "scal": "DECK",
    "core_prep": "RAW",
    "deliverables": "DECK",
}


def get_stage_for_curve(curve_name: str) -> str:
    """Resolve the canonical DAG stage for a curve mnemonic."""
    key = str(curve_name or "").strip().upper()
    if key in CURVE_TO_STAGE:
        return CURVE_TO_STAGE[key]
    if key.endswith(("_UPSCALED", "_BLK")):
        return "UPSCALING"
    if key.endswith(("_P10", "_P50", "_P90")):
        return "RESSUM"
    if key.endswith(("_ENV_CORR", "_NORM")):
        return "ENV_CORR"
    if key.endswith(("_RECON", "_RECONSTRUCTED", "_HC", "_ENH", "_IMP")):
        return "RECON"
    if key.endswith(("_FLAG_BASE", "_FLAG_RAW")):
        return "RECON"
    if key.startswith("HI_"):
        return "POROSITY"
    if key.startswith("RESID_"):
        return "LITHO"
    if key.startswith("VSH") or key.startswith("VCL"):
        return "VSH"
    if key.startswith("PHI"):
        return "POROSITY"
    if key.startswith(("SW", "SXO", "BV")):
        return "SATURATION"
    if key.startswith(("PERM", "KLOG", "KH", "KV")):
        return "PERMEABILITY"
    return "RAW"


def get_stage_for_module(module_name: str) -> str:
    """Resolve the canonical DAG stage for a backend compute module name."""
    key = str(module_name or "").strip().lower()
    return MODULE_TO_STAGE.get(key, "RAW")


# Stages legitimately owned/produced by multi-stage modules
_MODULE_ALLOWED_STAGES: Dict[str, Tuple[str, ...]] = {
    "qaqc": ("ENV_CORR", "RECON"),
    "lithology": ("VSH", "LITHO"),
    "litho-poro": ("VSH", "LITHO", "POROSITY"),
    "ressum": ("RESSUM", "UPSCALING"),
}


def resolve_run_stages_and_curves(
    module_name: str,
    output_curve_names: Iterable[str],
) -> Tuple[Set[str], List[str]]:
    """Return ``(stages_touched, owned_output_curves)`` for a ``CalcRun``.

    For known modules in ``MODULE_TO_STAGE``, filters out pass-through upstream
    curves (e.g. ``PHIT``/``VCLAY`` saved alongside ``permeability``, or
    ``RHOB_RECON`` saved alongside ``porosity``) and unmapped helper curves that
    would otherwise default to ``RAW`` and falsely invalidate upstream stages.
    For generic/override modules (e.g. ``manual_override``), infers stages from
    the explicitly modified output curves.
    """
    mod_key = str(module_name or "").strip().lower()
    outputs = [
        str(c).strip().upper() for c in (output_curve_names or ()) if str(c).strip()
    ]
    if mod_key in MODULE_TO_STAGE:
        mod_stage = MODULE_TO_STAGE[mod_key]
        allowed = set(_MODULE_ALLOWED_STAGES.get(mod_key, (mod_stage,)))
        owned = [c for c in outputs if get_stage_for_curve(c) in allowed]
        stages = {get_stage_for_curve(c) for c in owned} if owned else {mod_stage}
        return stages, owned
    stages = {get_stage_for_curve(c) for c in outputs} if outputs else {"RAW"}
    return stages, outputs


def get_downstream_stages(changed_stages: Iterable[str]) -> List[str]:
    """Return all strictly downstream stages reachable from ``changed_stages`` in topological order."""
    seeds = {str(s).strip().upper() for s in changed_stages if str(s).strip()}
    visited: Set[str] = set()
    queue: deque[str] = deque()

    for seed in seeds:
        for nxt in STAGE_EDGES.get(seed, ()):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    while queue:
        curr = queue.popleft()
        for nxt in STAGE_EDGES.get(curr, ()):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    # Exclude seed stages themselves unless reachable through a true cycle (e.g. ROCK_TYPING <-> PERM)
    ordered = [s for s in STAGE_ORDER if s in visited and s not in seeds]
    return ordered


# Targeted downstream routing for RAW / ENV_CORR / RECON curves so editing a
# specific physical measurement (e.g. RT) only flags curves that physically
# depend on it, rather than invalidating unrelated stages (e.g. VSH/PHIT).
#
# Each entry maps a canonical upstream curve -> (direct_downstream_stages,
# extra_specific_downstream_curves). Transitive downstream stages of each
# listed stage are automatically expanded via STAGE_EDGES.
_RESISTIVITY_DOWNSTREAM_STAGES: Tuple[str, ...] = ("SATURATION",)
_RESISTIVITY_EXTRA_CURVES: Tuple[str, ...] = (
    "RT_ENV_CORR",
    "RT_ENH",
    "RHOB_HC",
    "NPHI_HC",
    "RHO_FL",
    "TOC",
    "TOC_PASSEY",
    "DELTA_LOG_R",
    "SOURCE_ROCK_FLAG",
    "VKERO",
)

_GR_DOWNSTREAM_STAGES: Tuple[str, ...] = ("VSH", "LITHO", "POROSITY", "SATURATION")
_GR_EXTRA_CURVES: Tuple[str, ...] = (
    "GR_ENV_CORR",
    "GR_NORM",
    "COAL_FLAG",
    "TIGHT_FLAG",
    "RHOB_RECON",
    "NPHI_RECON",
    "DTC_RECON",
)

_NUCLEAR_DOWNSTREAM_STAGES: Tuple[str, ...] = ("VSH", "LITHO", "POROSITY", "SATURATION")
_NUCLEAR_EXTRA_CURVES: Tuple[str, ...] = (
    "RHOB_ENV_CORR",
    "NPHI_ENV_CORR",
    "RHOB_NORM",
    "NPHI_NORM",
    "RHOB_DEN_CORR",
    "BADHOLE",
    "COAL_FLAG",
    "TIGHT_FLAG",
    "RHOB_RECON",
    "NPHI_RECON",
    "RHOB_HC",
    "NPHI_HC",
    "RHOB_ENH",
    "NPHI_ENH",
)

_SONIC_DOWNSTREAM_STAGES: Tuple[str, ...] = ("POROSITY", "SATURATION")
_SONIC_EXTRA_CURVES: Tuple[str, ...] = (
    "DTC_RECON",
    "TIGHT_FLAG",
    "TOC",
    "TOC_PASSEY",
    "DELTA_LOG_R",
    "SOURCE_ROCK_FLAG",
    "VKERO",
)

_CALIPER_DOWNSTREAM_STAGES: Tuple[str, ...] = ()
_CALIPER_EXTRA_CURVES: Tuple[str, ...] = (
    "BADHOLE",
    "GR_ENV_CORR",
    "RHOB_ENV_CORR",
    "NPHI_ENV_CORR",
    "RT_ENV_CORR",
    "RHOB_DEN_CORR",
    "RHOB_RECON",
    "NPHI_RECON",
    "DTC_RECON",
)

_CORE_RAW_DOWNSTREAM_STAGES: Tuple[str, ...] = (
    "ROCK_TYPING",
    "PERMEABILITY",
    "SATURATION",
)

RAW_CURVE_DEPENDENCY_RULES: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    # Resistivity
    "RT": (_RESISTIVITY_DOWNSTREAM_STAGES, _RESISTIVITY_EXTRA_CURVES),
    "RM": (_RESISTIVITY_DOWNSTREAM_STAGES, _RESISTIVITY_EXTRA_CURVES),
    "RS": (_RESISTIVITY_DOWNSTREAM_STAGES, _RESISTIVITY_EXTRA_CURVES),
    "RXO": (_RESISTIVITY_DOWNSTREAM_STAGES, _RESISTIVITY_EXTRA_CURVES),
    "RT_ENV_CORR": (_RESISTIVITY_DOWNSTREAM_STAGES, _RESISTIVITY_EXTRA_CURVES),
    "RT_ENH": (_RESISTIVITY_DOWNSTREAM_STAGES, _RESISTIVITY_EXTRA_CURVES),
    # Gamma Ray / SP
    "GR": (_GR_DOWNSTREAM_STAGES, _GR_EXTRA_CURVES),
    "CGR": (_GR_DOWNSTREAM_STAGES, _GR_EXTRA_CURVES),
    "SGR": (_GR_DOWNSTREAM_STAGES, _GR_EXTRA_CURVES),
    "SP": (_GR_DOWNSTREAM_STAGES, ("GR_ENV_CORR", "RW", "ENV_RW")),
    "GR_ENV_CORR": (_GR_DOWNSTREAM_STAGES, _GR_EXTRA_CURVES),
    "GR_NORM": (_GR_DOWNSTREAM_STAGES, _GR_EXTRA_CURVES),
    # Nuclear / Density / Neutron / PEF
    "RHOB": (_NUCLEAR_DOWNSTREAM_STAGES, _NUCLEAR_EXTRA_CURVES),
    "NPHI": (_NUCLEAR_DOWNSTREAM_STAGES, _NUCLEAR_EXTRA_CURVES),
    "PEF": (("LITHO", "POROSITY"), ("COAL_FLAG", "TIGHT_FLAG")),
    "DRHO": ((), ("BADHOLE", "RHOB_DEN_CORR", "RHOB_RECON")),
    "RHOB_ENV_CORR": (_NUCLEAR_DOWNSTREAM_STAGES, _NUCLEAR_EXTRA_CURVES),
    "NPHI_ENV_CORR": (_NUCLEAR_DOWNSTREAM_STAGES, _NUCLEAR_EXTRA_CURVES),
    "RHOB_NORM": (_NUCLEAR_DOWNSTREAM_STAGES, _NUCLEAR_EXTRA_CURVES),
    "NPHI_NORM": (_NUCLEAR_DOWNSTREAM_STAGES, _NUCLEAR_EXTRA_CURVES),
    "RHOB_RECON": (_NUCLEAR_DOWNSTREAM_STAGES, ("RHOB_HC", "RHOB_ENH")),
    "NPHI_RECON": (_NUCLEAR_DOWNSTREAM_STAGES, ("NPHI_HC", "NPHI_ENH")),
    "RHOB_DEN_CORR": (_NUCLEAR_DOWNSTREAM_STAGES, ("RHOB_HC", "RHOB_ENH")),
    "RHOB_HC": (("POROSITY", "SATURATION"), ()),
    "NPHI_HC": (("POROSITY", "SATURATION"), ()),
    "RHOB_ENH": (_NUCLEAR_DOWNSTREAM_STAGES, ()),
    "NPHI_ENH": (_NUCLEAR_DOWNSTREAM_STAGES, ()),
    # Sonic
    "DTC": (_SONIC_DOWNSTREAM_STAGES, _SONIC_EXTRA_CURVES),
    "DT": (_SONIC_DOWNSTREAM_STAGES, _SONIC_EXTRA_CURVES),
    "DTS": (("POROSITY",), ("TIGHT_FLAG",)),
    "DTC_RECON": (_SONIC_DOWNSTREAM_STAGES, ("TIGHT_FLAG",)),
    # Borehole geometry / Caliper
    "CALI": (_CALIPER_DOWNSTREAM_STAGES, _CALIPER_EXTRA_CURVES),
    "BS": (_CALIPER_DOWNSTREAM_STAGES, _CALIPER_EXTRA_CURVES),
    # Core curves
    "CPORE": (_CORE_RAW_DOWNSTREAM_STAGES, ()),
    "CPERM": (_CORE_RAW_DOWNSTREAM_STAGES, ()),
    "CPOR": (_CORE_RAW_DOWNSTREAM_STAGES, ()),
    "CKHA": (_CORE_RAW_DOWNSTREAM_STAGES, ()),
    "CKVA": (_CORE_RAW_DOWNSTREAM_STAGES, ()),
}


def get_downstream_curves(
    changed_curves: Iterable[str],
    available_curves: Iterable[str],
) -> Dict[str, Dict[str, Any]]:
    """Return all curves in ``available_curves`` invalidated by changes to ``changed_curves``.

    Uses targeted physical dependency routing for canonical raw/conditioned curves
    (so editing ``RT`` invalidates saturation/HC/TOC/ressum curves rather than
    unrelated lithology/porosity curves), and ignores unmapped vendor/scratch
    raw curves that no standard downstream stage consumes directly.
    """
    changed_list = [str(c).strip().upper() for c in changed_curves if str(c).strip()]
    changed_set = set(changed_list)
    if not changed_set:
        return {}

    downstream_stages: Set[str] = set()
    extra_curves: Set[str] = set()
    triggers_by_stage: Dict[str, Set[str]] = {}
    triggers_by_curve: Dict[str, Set[str]] = {}

    for c in changed_list:
        c_stage = get_stage_for_curve(c)
        if c in RAW_CURVE_DEPENDENCY_RULES:
            direct_stages, direct_curves = RAW_CURVE_DEPENDENCY_RULES[c]
            expanded = set(direct_stages) | set(get_downstream_stages(direct_stages))
            for st in expanded:
                downstream_stages.add(st)
                triggers_by_stage.setdefault(st, set()).add(c)
            for dc in direct_curves:
                if dc not in changed_set:
                    extra_curves.add(dc)
                    triggers_by_curve.setdefault(dc, set()).add(c)
        elif c_stage == "RAW":
            # Non-canonical raw/vendor/scratch curves (e.g. LLD, ILD, GR_COPY,
            # RT_ORI) are not directly consumed by downstream stages until mapped
            # to a canonical mnemonic, so editing them should not falsely stale
            # computed curves.
            continue
        else:
            for st in get_downstream_stages([c_stage]):
                downstream_stages.add(st)
                triggers_by_stage.setdefault(st, set()).add(c)

    stale: Dict[str, Dict[str, Any]] = {}
    for curve in available_curves:
        c_up = str(curve).strip().upper()
        if not c_up or c_up in changed_set:
            continue
        c_stage = get_stage_for_curve(c_up)
        # Never mark raw/backup curves stale when another curve changes
        if c_stage == "RAW" or c_up.endswith("_ORI"):
            continue
        matched_triggers: Set[str] = set()
        if c_stage in downstream_stages:
            matched_triggers.update(triggers_by_stage.get(c_stage, set()))
        if c_up in extra_curves:
            matched_triggers.update(triggers_by_curve.get(c_up, set()))
        if matched_triggers:
            stale[c_up] = {
                "curve": c_up,
                "stage": c_stage,
                "is_stale": True,
                "upstream_triggers": sorted(matched_triggers),
                "upstream_stages": sorted(
                    {get_stage_for_curve(t) for t in matched_triggers}
                ),
            }
    return stale


def compute_staleness_from_runs(
    calc_runs: Iterable[Dict[str, Any]],
    available_curves: Iterable[str],
) -> Dict[str, Any]:
    """Compute per-curve ``is_stale`` status from a chronological list of ``CalcRun`` dicts.

    Each run dict should include ``run_id``, ``ts_utc`` (ISO string or sortable value),
    ``module``, and ``output_curve_names`` (list of curve mnemonics). A downstream
    curve is stale whenever an upstream stage ran *strictly after* the curve's own
    most recent producing run.
    """
    runs_sorted = sorted(
        calc_runs or (),
        key=lambda r: (str(r.get("ts_utc") or ""), str(r.get("run_id") or "")),
    )

    latest_stage_run: Dict[str, Dict[str, Any]] = {}
    latest_curve_run: Dict[str, Dict[str, Any]] = {}

    for run in runs_sorted:
        mod_name = str(run.get("module") or "")
        outputs = [
            str(c).strip().upper()
            for c in (run.get("output_curve_names") or [])
            if str(c).strip()
        ]
        stages_touched, owned_outputs = resolve_run_stages_and_curves(mod_name, outputs)
        for st in stages_touched:
            latest_stage_run[st] = run
        for c in owned_outputs:
            latest_curve_run[c] = run

    avail_list = sorted(
        {str(c).strip().upper() for c in available_curves if str(c).strip()}
    )
    stale_curves: Dict[str, Dict[str, Any]] = {}

    # Build reverse reachability: stage -> all upstream stages
    upstream_of: Dict[str, Set[str]] = {s: set() for s in STAGE_ORDER}
    for src in STAGE_ORDER:
        for dst in get_downstream_stages([src]):
            upstream_of.setdefault(dst, set()).add(src)

    for curve in avail_list:
        c_stage = get_stage_for_curve(curve)
        c_run = latest_curve_run.get(curve) or latest_stage_run.get(c_stage)
        c_ts = str(c_run.get("ts_utc") or "") if c_run else ""

        triggers: List[Dict[str, Any]] = []
        seen_trigger_keys: Set[Tuple[str, str]] = set()
        for up_stage in sorted(upstream_of.get(c_stage, set())):
            up_run = latest_stage_run.get(up_stage)
            if not up_run:
                continue
            up_ts = str(up_run.get("ts_utc") or "")
            if up_run.get("run_id") != (c_run.get("run_id") if c_run else None) and (
                not c_ts or up_ts > c_ts
            ):
                dedup_key = (
                    str(up_run.get("run_id") or up_stage),
                    str(up_run.get("module") or up_stage),
                )
                if dedup_key in seen_trigger_keys:
                    continue
                seen_trigger_keys.add(dedup_key)
                triggers.append(
                    {
                        "stage": up_stage,
                        "run_id": up_run.get("run_id"),
                        "module": up_run.get("module"),
                        "ts_utc": up_ts,
                    }
                )
        if triggers:
            stale_curves[curve] = {
                "curve": curve,
                "stage": c_stage,
                "is_stale": True,
                "last_run_id": c_run.get("run_id") if c_run else None,
                "last_ts_utc": c_ts or None,
                "stale_reasons": triggers,
            }

    return {
        "stale_count": len(stale_curves),
        "stale_curves": stale_curves,
        "stale_curve_names": sorted(stale_curves.keys()),
        "dag_stages": list(STAGE_ORDER),
    }


__all__ = [
    "STAGE_ORDER",
    "STAGE_EDGES",
    "CURVE_TO_STAGE",
    "MODULE_TO_STAGE",
    "RAW_CURVE_DEPENDENCY_RULES",
    "get_stage_for_curve",
    "get_stage_for_module",
    "get_downstream_stages",
    "get_downstream_curves",
    "resolve_run_stages_and_curves",
    "compute_staleness_from_runs",
]
