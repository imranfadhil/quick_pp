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

# Directed edges: upstream_stage -> downstream dependent stages
STAGE_EDGES: Dict[str, Tuple[str, ...]] = {
    "RAW": ("ENV_CORR", "RECON", "VSH", "LITHO", "POROSITY", "SATURATION"),
    "ENV_CORR": ("RECON", "VSH", "LITHO", "POROSITY", "SATURATION"),
    "RECON": ("VSH", "LITHO", "POROSITY", "SATURATION"),
    "VSH": ("LITHO", "POROSITY", "SATURATION", "PERMEABILITY", "RESSUM"),
    "LITHO": ("POROSITY", "SATURATION", "PERMEABILITY", "ROCK_TYPING", "RESSUM"),
    "POROSITY": ("SATURATION", "PERMEABILITY", "ROCK_TYPING", "RESSUM", "UPSCALING"),
    "TRAJECTORY": ("ENVIRONMENT", "SATURATION", "RESSUM", "UPSCALING"),
    "ENVIRONMENT": ("SATURATION", "DECK"),
    "SATURATION": ("PERMEABILITY", "RESSUM", "UPSCALING", "DECK"),
    "ROCK_TYPING": ("PERMEABILITY", "SATURATION", "UPSCALING", "DECK"),
    "PERMEABILITY": ("ROCK_TYPING", "RESSUM", "UPSCALING", "DECK"),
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
    "COAL_FLAG": "RECON",
    "TIGHT_FLAG": "RECON",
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
    "VCLAY": "LITHO",
    "VSAND": "LITHO",
    "VSILT": "LITHO",
    "VCALC": "LITHO",
    "VDOLO": "LITHO",
    "VSH_LAM": "LITHO",
    "VSH_DIS": "LITHO",
    "VSH_STR": "LITHO",
    "RHOM": "LITHO",
    # Porosity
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
    "SW_UNCLIPPED": "SATURATION",
    "SWT_ARCHIE": "SATURATION",
    "SWT_WAXMAN": "SATURATION",
    "SWT_INDONESIAN": "SATURATION",
    "SWT_SIMANDOUX": "SATURATION",
    "SWT_DUAL_WATER": "SATURATION",
    "SXO": "SATURATION",
    "SXOT": "SATURATION",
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
    "FLUID_TYPE": "SATURATION",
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
    # Reservoir summary, upscaling & simulation deck
    "ROCK_NET_FLAG": "RESSUM",
    "RESERVOIR_FLAG": "RESSUM",
    "PAY_FLAG": "RESSUM",
    "DZ_CELL": "RESSUM",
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
    if key.endswith(("_ENV_CORR", "_NORM")):
        return "ENV_CORR"
    if key.endswith(("_RECON", "_HC", "_ENH", "_IMP")):
        return "RECON"
    if key.startswith("VSH") or key.startswith("VCL"):
        return "VSH"
    if key.startswith("PHI"):
        return "POROSITY"
    if key.startswith(("SW", "SXO", "BV")):
        return "SATURATION"
    if key.startswith(("PERM", "KLOG", "KH", "KV")):
        return "PERMEABILITY"
    if key.endswith("_UPSCALED"):
        return "UPSCALING"
    return "RAW"


def get_stage_for_module(module_name: str) -> str:
    """Resolve the canonical DAG stage for a backend compute module name."""
    key = str(module_name or "").strip().lower()
    return MODULE_TO_STAGE.get(key, "RAW")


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


def get_downstream_curves(
    changed_curves: Iterable[str],
    available_curves: Iterable[str],
) -> Dict[str, Dict[str, Any]]:
    """Return all curves in ``available_curves`` invalidated by changes to ``changed_curves``."""
    changed_list = [str(c).strip().upper() for c in changed_curves if str(c).strip()]
    changed_set = set(changed_list)
    seed_stages = {get_stage_for_curve(c) for c in changed_list}
    downstream_stages = set(get_downstream_stages(seed_stages))

    stale: Dict[str, Dict[str, Any]] = {}
    for curve in available_curves:
        c_up = str(curve).strip().upper()
        if not c_up or c_up in changed_set:
            continue
        c_stage = get_stage_for_curve(c_up)
        if c_stage in downstream_stages:
            stale[c_up] = {
                "curve": c_up,
                "stage": c_stage,
                "is_stale": True,
                "upstream_triggers": sorted(changed_set),
                "upstream_stages": sorted(seed_stages),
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
        stage = get_stage_for_module(str(run.get("module") or ""))
        outputs = [
            str(c).strip().upper()
            for c in (run.get("output_curve_names") or [])
            if str(c).strip()
        ]
        # Prefer curve-inferred stages when explicit output curves exist
        stages_touched = (
            {get_stage_for_curve(c) for c in outputs} if outputs else {stage}
        )
        for st in stages_touched:
            latest_stage_run[st] = run
        for c in outputs:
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
        for up_stage in sorted(upstream_of.get(c_stage, set())):
            up_run = latest_stage_run.get(up_stage)
            if not up_run:
                continue
            up_ts = str(up_run.get("ts_utc") or "")
            if up_run.get("run_id") != (c_run.get("run_id") if c_run else None) and (
                not c_ts or up_ts > c_ts
            ):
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
    "get_stage_for_curve",
    "get_stage_for_module",
    "get_downstream_stages",
    "get_downstream_curves",
    "compute_staleness_from_runs",
]
