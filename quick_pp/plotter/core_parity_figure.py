"""Publication-grade 4-panel Core-to-Log Parity SVG figure renderer.

Generates a two-row, four-panel vector SVG suitable for peer-reviewed journals
(e.g. *Petroleum Geoscience* double-column 170 mm layout):

- (a) Porosity Well x Zone status/bias matrix (p.u.)
- (b) Core vs. log porosity 1:1 parity crossplot with +/-2 p.u. envelope
- (c) Permeability Well x Zone status/log10 RMSE matrix (dec)
- (d) Core vs. log permeability log-log 1:1 parity crossplot with +/-0.5 dec
      envelope and optional data-driven floor/tight-rock annotations

All SVG text uses clean Unicode strings with ``svg.fonttype = 'none'`` so every
label is emitted as a single editable ``<text>`` element without mathtext
sub-element overlap across browsers, Inkscape, and Illustrator.
"""

from __future__ import annotations

import io
import math
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

# Colorblind-conscious publication palette (Okabe-Ito inspired) covering all
# canonical diagnosis codes emitted by quick_pp.core_parity.
_DIAGNOSIS_COLORS: Dict[str, str] = {
    "ALIGNED": "#009E73",
    "DEPTH_MISMATCH": "#7C3AED",
    "MULTI_RUN_SHIFT": "#6D28D9",
    "OVERESTIMATE": "#DC2626",
    "SYSTEMATIC_OVERESTIMATE": "#DC2626",
    "UNDERESTIMATE": "#0072B2",
    "SYSTEMATIC_UNDERESTIMATE": "#0072B2",
    "BADHOLE_CONTAMINATED": "#E69F00",
    "BADHOLE_CONTAMINATION": "#E69F00",
    "SLOPE_ENDPOINT": "#CC79A7",
    "SLOPE_ENDPOINT_ERROR": "#CC79A7",
    "RESOLUTION_HETEROGENEITY": "#D55E00",
    "THIN_BED_HETEROGENEITY": "#D55E00",
    "SHOULDER_BED_AVERAGING": "#D97706",
    "COAL_CONTAMINATION": "#334155",
    "BASIS_MISMATCH_PHIE": "#0891B2",
    "BASIS_MISMATCH_PHIT": "#0891B2",
    "GRAIN_DENSITY_MISMATCH": "#A21CAF",
    "OVERBURDEN_UNCORRECTED": "#B45309",
    "HIGH_SCATTER": "#64748B",
    "LOW_N": "#64748B",
    "LOW_SAMPLE_COUNT": "#64748B",
    "NO_DATA": "#94A3B8",
    "NO_CORE_OVERLAP": "#94A3B8",
}

_DIAGNOSIS_SHORT_LABELS: Dict[str, str] = {
    "ALIGNED": "Aligned",
    "DEPTH_MISMATCH": "Depth shift",
    "MULTI_RUN_SHIFT": "Multi-run shift",
    "OVERESTIMATE": "Overestimate",
    "SYSTEMATIC_OVERESTIMATE": "Overestimate",
    "UNDERESTIMATE": "Underestimate",
    "SYSTEMATIC_UNDERESTIMATE": "Underestimate",
    "BADHOLE_CONTAMINATED": "Badhole",
    "BADHOLE_CONTAMINATION": "Badhole",
    "SLOPE_ENDPOINT": "Slope / endpoint",
    "SLOPE_ENDPOINT_ERROR": "Slope / endpoint",
    "RESOLUTION_HETEROGENEITY": "Thin-bed / het.",
    "THIN_BED_HETEROGENEITY": "Thin-bed / het.",
    "SHOULDER_BED_AVERAGING": "Shoulder bed",
    "COAL_CONTAMINATION": "Coal",
    "BASIS_MISMATCH_PHIE": "PHIE basis",
    "BASIS_MISMATCH_PHIT": "PHIT basis",
    "GRAIN_DENSITY_MISMATCH": "Grain density",
    "OVERBURDEN_UNCORRECTED": "Overburden",
    "HIGH_SCATTER": "High scatter",
    "LOW_N": "Low n",
    "LOW_SAMPLE_COUNT": "Low n",
    "NO_DATA": "No data",
    "NO_CORE_OVERLAP": "No overlap",
}

_DIAGNOSIS_MARKERS: Dict[str, str] = {
    "ALIGNED": "o",
    "DEPTH_MISMATCH": "D",
    "MULTI_RUN_SHIFT": "D",
    "OVERESTIMATE": "^",
    "SYSTEMATIC_OVERESTIMATE": "^",
    "UNDERESTIMATE": "v",
    "SYSTEMATIC_UNDERESTIMATE": "v",
    "BADHOLE_CONTAMINATED": "X",
    "BADHOLE_CONTAMINATION": "X",
    "SLOPE_ENDPOINT": "s",
    "SLOPE_ENDPOINT_ERROR": "s",
    "RESOLUTION_HETEROGENEITY": "o",
    "THIN_BED_HETEROGENEITY": "o",
    "SHOULDER_BED_AVERAGING": "^",
    "COAL_CONTAMINATION": "s",
    "BASIS_MISMATCH_PHIE": "P",
    "BASIS_MISMATCH_PHIT": "P",
    "GRAIN_DENSITY_MISMATCH": "h",
    "OVERBURDEN_UNCORRECTED": "v",
    "HIGH_SCATTER": "o",
    "LOW_N": ".",
    "LOW_SAMPLE_COUNT": ".",
}

# Preferred legend ordering for failure-mode diagnoses
_DIAGNOSIS_ORDER: Tuple[str, ...] = (
    "ALIGNED",
    "DEPTH_MISMATCH",
    "UNDERESTIMATE",
    "OVERESTIMATE",
    "SLOPE_ENDPOINT",
    "RESOLUTION_HETEROGENEITY",
    "BADHOLE_CONTAMINATED",
    "LOW_N",
)

_CATEGORICAL_PALETTE: Tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#7C3AED",
    "#334155",
    "#B45309",
    "#0891B2",
)

_CATEGORICAL_MARKERS: Tuple[str, ...] = (
    "o",
    "s",
    "D",
    "^",
    "v",
    "P",
    "X",
    "*",
    "h",
    "p",
)

_STATUS_CELL_BG: Dict[str, str] = {
    "ALIGNED": "#D1FAE5",
    "REVIEW": "#FEF3C7",
    "MISALIGNED": "#FEE2E2",
    "SHIFT": "#EDE9FE",
    "LOW_N": "#F1F5F9",
    "NO_DATA": "#F8FAFC",
}

_STATUS_CELL_EDGE: Dict[str, str] = {
    "ALIGNED": "#34D399",
    "REVIEW": "#F59E0B",
    "MISALIGNED": "#F87171",
    "SHIFT": "#A78BFA",
    "LOW_N": "#CBD5E1",
    "NO_DATA": "#E2E8F0",
}

_UKCS_WELL_RE = re.compile(r"^(\d+)-(\d{1,2})-(.+)$")


def format_well_name(
    well_name: str,
    style: Literal["raw", "ukcs"] = "raw",
) -> str:
    """Format a well identifier according to house style.

    With ``style="ukcs"``, converts quadrant-block-well strings such as
    ``2-5-1`` or ``2-5-H2`` into ``2/05-1`` and ``2/05-H2``. Non-matching
    identifiers are returned unchanged.
    """
    raw = str(well_name or "").strip()
    if style != "ukcs" or not raw:
        return raw
    match = _UKCS_WELL_RE.match(raw)
    if not match:
        return raw
    quadrant, block, suffix = match.groups()
    return f"{quadrant}/{int(block):02d}-{suffix}"


def _poro_label(curve: str, notation: Literal["publication", "las"]) -> str:
    upper = str(curve or "PHIT").strip().upper()
    if notation == "las":
        return upper
    return "φe" if upper == "PHIE" else "φt"


def _perm_label(curve: str, notation: Literal["publication", "las"]) -> str:
    upper = str(curve or "AUTO").strip().upper()
    if notation == "las":
        return "PERM" if upper == "AUTO" else upper
    return "k log"


def _cell_bg_key(status: str, primary_diagnosis: str, count: int) -> str:
    if count <= 0:
        return "NO_DATA"
    if primary_diagnosis in ("DEPTH_MISMATCH", "MULTI_RUN_SHIFT") and status in (
        "REVIEW",
        "MISALIGNED",
    ):
        return "SHIFT"
    return status if status in _STATUS_CELL_BG else "NO_DATA"


def _draw_matrix_panel(
    ax: Any,
    *,
    wells: Sequence[str],
    zones: Sequence[str],
    cell_map: Dict[Tuple[str, str], Dict[str, Any]],
    mode: Literal["poro", "perm"],
    well_name_style: Literal["raw", "ukcs"],
    panel_title: str,
) -> None:
    """Draw a Well x Zone status/metric matrix onto a Matplotlib axis."""
    from matplotlib.patches import FancyBboxPatch

    n_rows = max(len(wells), 1)
    n_cols = max(len(zones), 1)

    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_xticks(range(len(zones)))
    rotate_zones = len(zones) >= 6 or any(len(z) >= 8 for z in zones)
    if rotate_zones:
        ax.set_xticklabels(
            zones,
            fontsize=6.5,
            fontweight="medium",
            rotation=28,
            ha="left",
            rotation_mode="anchor",
        )
    else:
        ax.set_xticklabels(zones, fontsize=6.8, fontweight="medium")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(wells)))
    ax.set_yticklabels(
        [format_well_name(w, well_name_style) for w in wells],
        fontsize=6.8,
        fontweight="medium",
    )
    ax.tick_params(axis="both", which="both", length=0, pad=2.5)
    for spine in ax.spines.values():
        spine.set_visible(False)

    if not wells or not zones:
        ax.text(
            0.5,
            0.5,
            "No cored well-zone data",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7.5,
            color="#64748B",
        )
        return

    for r_idx, wn in enumerate(wells):
        for c_idx, zn in enumerate(zones):
            cell = cell_map.get((wn, zn))
            if cell is None:
                rect = FancyBboxPatch(
                    (c_idx - 0.44, r_idx - 0.40),
                    0.88,
                    0.80,
                    boxstyle="round,pad=0.02,rounding_size=0.08",
                    facecolor="#F8FAFC",
                    edgecolor="#E2E8F0",
                    linewidth=0.4,
                    linestyle="--",
                )
                ax.add_patch(rect)
                ax.text(
                    c_idx,
                    r_idx,
                    "—",
                    ha="center",
                    va="center",
                    fontsize=6.2,
                    color="#CBD5E1",
                )
                continue

            if mode == "poro":
                diag = cell.get("diagnosis") or {}
                stats = cell.get("poro") or {}
                count = int(stats.get("count") or 0)
                bias = stats.get("bias")
                primary_text = (
                    f"{bias * 100.0:+.1f}"
                    if (count > 0 and bias is not None and math.isfinite(float(bias)))
                    else "—"
                )
            else:
                diag = cell.get("perm_diagnosis") or {}
                stats = cell.get("perm") or {}
                count = int(stats.get("count") or 0)
                lrmse = stats.get("log10_rmse")
                primary_text = (
                    f"{float(lrmse):.2f}"
                    if (count > 0 and lrmse is not None and math.isfinite(float(lrmse)))
                    else "—"
                )

            status = str(diag.get("status") or "NO_DATA")
            pdiag = str(diag.get("primary_diagnosis") or "NO_CORE_OVERLAP")
            bg_key = _cell_bg_key(status, pdiag, count)

            rect = FancyBboxPatch(
                (c_idx - 0.44, r_idx - 0.40),
                0.88,
                0.80,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=_STATUS_CELL_BG[bg_key],
                edgecolor=_STATUS_CELL_EDGE[bg_key],
                linewidth=0.55 if count > 0 else 0.4,
                linestyle="-" if count > 0 else "--",
            )
            ax.add_patch(rect)

            if count <= 0:
                ax.text(
                    c_idx,
                    r_idx,
                    "—",
                    ha="center",
                    va="center",
                    fontsize=6.2,
                    color="#94A3B8",
                )
                continue

            ax.text(
                c_idx,
                r_idx - 0.11,
                primary_text,
                ha="center",
                va="center",
                fontsize=6.6,
                fontweight="bold",
                color="#0F172A",
            )
            ax.text(
                c_idx,
                r_idx + 0.19,
                f"n={count}",
                ha="center",
                va="center",
                fontsize=5.4,
                color="#475569",
            )


def _plot_parity_scatter(
    ax: Any,
    *,
    points: Sequence[Dict[str, Any]],
    mode: Literal["poro", "perm"],
    color_by: Literal["diagnosis", "well", "zone", "zone-well", "well-zone"],
    well_name_style: Literal["raw", "ukcs"],
    xlabel: str,
    ylabel: str,
    panel_title: str,
    summary_stats: Dict[str, Any],
    annotate_perm_floor: bool,
) -> List[Tuple[str, Any]]:
    """Draw a 1:1 parity scatter panel and return ``(label, handle)`` legend items."""
    legend_items: List[Tuple[str, Any]] = []

    valid_pts = [
        p
        for p in points
        if not p.get("excluded")
        and p.get("core") is not None
        and p.get("log") is not None
        and math.isfinite(float(p["core"]))
        and math.isfinite(float(p["log"]))
        and (mode == "poro" or (float(p["core"]) > 0.0 and float(p["log"]) > 0.0))
    ]

    if mode == "poro":
        max_p = 0.35
        if valid_pts:
            max_val = max(max(float(p["core"]), float(p["log"])) for p in valid_pts)
            # Round cleanly to next 0.05 increment so upper-right whitespace stays compact
            max_p = min(0.50, max(0.30, math.ceil(max_val * 1.06 * 20.0) / 20.0))
        grid = np.linspace(0.0, max_p, 100)
        ax.fill_between(
            grid,
            np.clip(grid - 0.02, 0.0, max_p),
            np.clip(grid + 0.02, 0.0, max_p),
            color="#E2E8F0",
            alpha=0.55,
            zorder=1,
        )
        ax.plot(grid, grid, linestyle="--", color="#0F172A", linewidth=0.9, zorder=2)
        ax.plot(
            grid,
            np.clip(grid + 0.02, 0.0, max_p),
            linestyle=":",
            color="#64748B",
            linewidth=0.6,
            zorder=2,
        )
        ax.plot(
            grid,
            np.clip(grid - 0.02, 0.0, max_p),
            linestyle=":",
            color="#64748B",
            linewidth=0.6,
            zorder=2,
        )
        ax.set_xlim(0.0, max_p)
        ax.set_ylim(0.0, max_p)
        ax.set_aspect("equal", adjustable="box")
    else:
        if valid_pts:
            all_k = [float(p["core"]) for p in valid_pts] + [
                float(p["log"]) for p in valid_pts
            ]
            min_e = min(-3, math.floor(math.log10(min(all_k))))
            max_e = max(3, math.ceil(math.log10(max(all_k))))
        else:
            min_e, max_e = -3, 4
        lo, hi = 10.0**min_e, 10.0**max_e
        grid = np.logspace(min_e, max_e, 120)
        factor = 10.0**0.5
        ax.fill_between(
            grid,
            grid / factor,
            grid * factor,
            color="#E2E8F0",
            alpha=0.55,
            zorder=1,
        )
        ax.plot(
            [lo, hi], [lo, hi], linestyle="--", color="#0F172A", linewidth=0.9, zorder=2
        )
        ax.plot(
            [lo, hi],
            [lo * factor, hi * factor],
            linestyle=":",
            color="#64748B",
            linewidth=0.6,
            zorder=2,
        )
        ax.plot(
            [lo, hi],
            [lo / factor, hi / factor],
            linestyle=":",
            color="#64748B",
            linewidth=0.6,
            zorder=2,
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")

    if valid_pts:
        is_dual = color_by in ("zone-well", "well-zone")
        if color_by == "diagnosis":
            groups: Dict[str, List[Dict[str, Any]]] = {}
            for p in valid_pts:
                dg = str(p.get("diagnosis") or "HIGH_SCATTER")
                groups.setdefault(dg, []).append(p)
            ordered_keys = sorted(
                groups.keys(),
                key=lambda k: (
                    _DIAGNOSIS_ORDER.index(k) if k in _DIAGNOSIS_ORDER else 99,
                    k,
                ),
            )
            for dg in ordered_keys:
                gpts = groups[dg]
                lbl = _DIAGNOSIS_SHORT_LABELS.get(dg, dg.replace("_", " ").title())
                sc = ax.scatter(
                    [float(p["core"]) for p in gpts],
                    [float(p["log"]) for p in gpts],
                    s=14,
                    alpha=0.78,
                    color=_DIAGNOSIS_COLORS.get(dg, "#64748B"),
                    marker=_DIAGNOSIS_MARKERS.get(dg, "o"),
                    edgecolors="#FFFFFF",
                    linewidths=0.3,
                    label=lbl,
                    zorder=3,
                )
                legend_items.append((lbl, sc))
        elif not is_dual:
            groups = {}
            for p in valid_pts:
                key = (
                    format_well_name(str(p.get("well_name") or ""), well_name_style)
                    if color_by == "well"
                    else str(p.get("zone") or "ALL")
                )
                groups.setdefault(key, []).append(p)
            for idx, (key, gpts) in enumerate(groups.items()):
                sc = ax.scatter(
                    [float(p["core"]) for p in gpts],
                    [float(p["log"]) for p in gpts],
                    s=14,
                    alpha=0.78,
                    color=_CATEGORICAL_PALETTE[idx % len(_CATEGORICAL_PALETTE)],
                    marker=_CATEGORICAL_MARKERS[idx % len(_CATEGORICAL_MARKERS)],
                    edgecolors="#FFFFFF",
                    linewidths=0.3,
                    label=key,
                    zorder=3,
                )
                legend_items.append((key, sc))
        else:
            primary_keys: List[str] = []
            secondary_keys: List[str] = []
            for p in valid_pts:
                wn_fmt = format_well_name(
                    str(p.get("well_name") or ""), well_name_style
                )
                zn = str(p.get("zone") or "ALL")
                pk, sk = (zn, wn_fmt) if color_by == "zone-well" else (wn_fmt, zn)
                if pk not in primary_keys:
                    primary_keys.append(pk)
                if sk not in secondary_keys:
                    secondary_keys.append(sk)
            color_map = {
                k: _CATEGORICAL_PALETTE[i % len(_CATEGORICAL_PALETTE)]
                for i, k in enumerate(primary_keys)
            }
            marker_map = {
                k: _CATEGORICAL_MARKERS[i % len(_CATEGORICAL_MARKERS)]
                for i, k in enumerate(secondary_keys)
            }
            seen_primary: set[str] = set()
            for pk in primary_keys:
                for sk in secondary_keys:
                    sub = [
                        p
                        for p in valid_pts
                        if (
                            (
                                str(p.get("zone") or "ALL") == pk
                                and format_well_name(
                                    str(p.get("well_name") or ""), well_name_style
                                )
                                == sk
                            )
                            if color_by == "zone-well"
                            else (
                                format_well_name(
                                    str(p.get("well_name") or ""), well_name_style
                                )
                                == pk
                                and str(p.get("zone") or "ALL") == sk
                            )
                        )
                    ]
                    if not sub:
                        continue
                    lbl = pk if pk not in seen_primary else None
                    seen_primary.add(pk)
                    sc = ax.scatter(
                        [float(p["core"]) for p in sub],
                        [float(p["log"]) for p in sub],
                        s=15,
                        alpha=0.80,
                        color=color_map[pk],
                        marker=marker_map[sk],
                        edgecolors="#FFFFFF",
                        linewidths=0.3,
                        label=lbl,
                        zorder=3,
                    )
                    if lbl is not None:
                        legend_items.append((lbl, sc))

        # Data-driven permeability annotations (legend sits outside axes, so no collision)
        if mode == "perm" and annotate_perm_floor:
            floor_pts = [
                p
                for p in valid_pts
                if float(p["log"]) <= 0.002 or float(p["core"]) <= 0.002
            ]
            if len(floor_pts) >= 3:
                fx = float(np.median([float(p["core"]) for p in floor_pts]))
                fy = float(np.median([float(p["log"]) for p in floor_pts]))
                ax.annotate(
                    f"0.001 mD floor\n(n={len(floor_pts)})",
                    xy=(fx, fy),
                    xytext=(0.56, 0.14),
                    textcoords="axes fraction",
                    fontsize=6.1,
                    color="#334155",
                    bbox={
                        "boxstyle": "round,pad=0.22",
                        "facecolor": "#FFFFFF",
                        "edgecolor": "#94A3B8",
                        "linewidth": 0.55,
                    },
                    arrowprops={
                        "arrowstyle": "->",
                        "color": "#475569",
                        "linewidth": 0.65,
                        "connectionstyle": "arc3,rad=0.18",
                    },
                    zorder=5,
                )

            tight_over = [
                p
                for p in valid_pts
                if float(p["core"]) < 0.1
                and float(p["log"]) >= 10.0 * float(p["core"])
                and float(p["log"]) > 0.002
            ]
            if len(tight_over) >= 3:
                tx = float(np.median([float(p["core"]) for p in tight_over]))
                ty = float(np.median([float(p["log"]) for p in tight_over]))
                ax.annotate(
                    f"Tight-rock overpred.\n(n={len(tight_over)})",
                    xy=(tx, ty),
                    xytext=(0.04, 0.57),
                    textcoords="axes fraction",
                    fontsize=6.1,
                    color="#991B1B",
                    bbox={
                        "boxstyle": "round,pad=0.22",
                        "facecolor": "#FEF2F2",
                        "edgecolor": "#FCA5A5",
                        "linewidth": 0.55,
                    },
                    arrowprops={
                        "arrowstyle": "->",
                        "color": "#B91C1C",
                        "linewidth": 0.65,
                        "connectionstyle": "arc3,rad=-0.15",
                    },
                    zorder=5,
                )

    # Compact summary statistics box (plain Unicode, no mathtext collisions)
    n_tot = int(summary_stats.get("count") or len(valid_pts))
    if mode == "poro":
        bias = summary_stats.get("bias")
        rmse = summary_stats.get("rmse")
        ccc = summary_stats.get("ccc")
        stat_lines = [f"n = {n_tot}"]
        if bias is not None and math.isfinite(float(bias)):
            stat_lines.append(f"Bias = {float(bias) * 100.0:+.1f} p.u.")
        if rmse is not None and math.isfinite(float(rmse)):
            stat_lines.append(f"RMSE = {float(rmse) * 100.0:.1f} p.u.")
        if ccc is not None and math.isfinite(float(ccc)):
            stat_lines.append(f"CCC = {float(ccc):.2f}")
        stat_lines.append("Band: ±2 p.u.")
    else:
        lrmse = summary_stats.get("log10_rmse")
        ferr = summary_stats.get("factor_error")
        ccc = summary_stats.get("ccc")
        stat_lines = [f"n = {n_tot}"]
        if lrmse is not None and math.isfinite(float(lrmse)):
            stat_lines.append(f"log₁₀ RMSE = {float(lrmse):.2f}")
        if ferr is not None and math.isfinite(float(ferr)):
            stat_lines.append(f"Factor = {float(ferr):.1f}×")
        if ccc is not None and math.isfinite(float(ccc)):
            stat_lines.append(f"CCC = {float(ccc):.2f}")
        stat_lines.append("Band: ±0.5 dec")

    ax.text(
        0.04,
        0.96,
        "\n".join(stat_lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.1,
        color="#0F172A",
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "#FFFFFF",
            "edgecolor": "#CBD5E1",
            "alpha": 0.94,
            "linewidth": 0.5,
        },
        zorder=6,
    )

    ax.set_xlabel(xlabel, fontsize=7.5, labelpad=4)
    ax.set_ylabel(ylabel, fontsize=7.5, labelpad=4)
    ax.tick_params(
        axis="both", which="major", labelsize=6.8, direction="out", length=3, width=0.6
    )
    ax.tick_params(axis="both", which="minor", direction="out", length=1.8, width=0.4)
    ax.grid(
        True, which="major", linestyle=":", linewidth=0.45, color="#CBD5E1", zorder=0
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_linewidth(0.65)
        ax.spines[spine].set_color("#334155")

    return legend_items


def render_core_parity_publication_svg(
    parity_result: Dict[str, Any],
    *,
    width_mm: float = 170.0,
    notation_style: Literal["publication", "las"] = "publication",
    well_name_style: Literal["raw", "ukcs"] = "raw",
    color_by: Literal[
        "diagnosis", "well", "zone", "zone-well", "well-zone"
    ] = "diagnosis",
    annotate_perm_floor: bool = True,
    title: Optional[str] = None,
) -> bytes:
    """Render a 4-panel (a)-(d) publication-grade Core Parity SVG figure.

    Parameters
    ----------
    parity_result : dict
        Payload returned by ``evaluate_well_zone_core_parity``.
    width_mm : float, default 170.0
        Target figure width in millimetres (170 mm = double-column Petroleum Geoscience).
    notation_style : {"publication", "las"}, default "publication"
        Use standard Unicode symbols (``φt``, ``k log``) or raw LAS mnemonics.
    well_name_style : {"raw", "ukcs"}, default "raw"
        Keep raw well names or format UKCS quadrant-block names (``2-5-1`` -> ``2/05-1``).
    color_by : str, default "diagnosis"
        Point encoding for 1:1 crossplots.
    annotate_perm_floor : bool, default True
        Add data-driven callouts for 0.001 mD floor artifacts and tight-rock overprediction.
    title : str, optional
        Optional figure suptitle.

    Returns
    -------
    bytes
        UTF-8 encoded vector SVG bytes with editable text elements.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Patch

    wells: List[str] = list(parity_result.get("wells") or [])
    zones: List[str] = list(parity_result.get("zones") or [])
    cells: List[Dict[str, Any]] = list(parity_result.get("cells") or [])
    poro_pts: List[Dict[str, Any]] = list(parity_result.get("scatter_points") or [])
    perm_pts: List[Dict[str, Any]] = list(
        parity_result.get("perm_scatter_points") or []
    )
    field_summary = parity_result.get("field_summary") or {}

    poro_curve = str(parity_result.get("poro_curve") or "PHIT")
    perm_curve = str(parity_result.get("perm_curve") or "AUTO")
    poro_sym = _poro_label(poro_curve, notation_style)
    perm_sym = _perm_label(perm_curve, notation_style)
    cpore_sym = "CPORE" if notation_style == "las" else "φ core"
    cperm_sym = "CPERM" if notation_style == "las" else "k core"

    cell_map: Dict[Tuple[str, str], Dict[str, Any]] = {
        (str(c.get("well_name") or ""), str(c.get("zone") or "")): c for c in cells
    }

    w_in = max(80.0, min(260.0, float(width_mm))) / 25.4
    row_h_in = max(2.65, min(3.85, 1.45 + 0.22 * max(len(wells), 4)))
    h_in = 2.0 * row_h_in + (0.85 if title else 0.65)

    rc_overrides = {
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.65,
    }

    with plt.rc_context(rc_overrides):
        fig = plt.figure(figsize=(w_in, h_in), facecolor="#FFFFFF")
        top_margin = 0.85 if title else 0.88
        gs = GridSpec(
            2,
            2,
            figure=fig,
            width_ratios=[1.30, 1.0],
            height_ratios=[1.0, 1.0],
            left=0.085,
            right=0.97,
            bottom=0.14,
            top=top_margin,
            wspace=0.26,
            hspace=0.44,
        )

        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, 0])
        ax_d = fig.add_subplot(gs[1, 1])

        title_a = f"(a) Porosity matrix ({cpore_sym} vs. {poro_sym}, bias p.u.)"
        title_b = "(b) Porosity 1:1 parity"
        title_c = f"(c) Permeability matrix ({cperm_sym} vs. {perm_sym}, log₁₀ RMSE)"
        title_d = "(d) Permeability 1:1 parity"

        _draw_matrix_panel(
            ax_a,
            wells=wells,
            zones=zones,
            cell_map=cell_map,
            mode="poro",
            well_name_style=well_name_style,
            panel_title=title_a,
        )
        poro_legend = _plot_parity_scatter(
            ax_b,
            points=poro_pts,
            mode="poro",
            color_by=color_by,
            well_name_style=well_name_style,
            xlabel=f"{cpore_sym} (v/v)",
            ylabel=f"{poro_sym} (v/v)",
            panel_title=title_b,
            summary_stats=field_summary.get("poro") or {},
            annotate_perm_floor=False,
        )
        _draw_matrix_panel(
            ax_c,
            wells=wells,
            zones=zones,
            cell_map=cell_map,
            mode="perm",
            well_name_style=well_name_style,
            panel_title=title_c,
        )
        perm_legend = _plot_parity_scatter(
            ax_d,
            points=perm_pts,
            mode="perm",
            color_by=color_by,
            well_name_style=well_name_style,
            xlabel=f"{cperm_sym} (mD)",
            ylabel=f"{perm_sym} (mD)",
            panel_title=title_d,
            summary_stats=field_summary.get("perm") or {},
            annotate_perm_floor=annotate_perm_floor,
        )

        # Compute exact post-layout positions so (a)/(b) and (c)/(d) titles share identical baselines
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inv_fig = fig.transFigure.inverted()

        def _top_y_with_ticks(ax: Any) -> float:
            bbox = ax.get_tightbbox(renderer)
            if bbox is None:
                return float(ax.get_position().y1)
            return float(inv_fig.transform((0.0, bbox.y1))[1])

        pos_a, pos_b = ax_a.get_position(), ax_b.get_position()
        pos_c, pos_d = ax_c.get_position(), ax_d.get_position()
        y_row1 = max(_top_y_with_ticks(ax_a), float(pos_b.y1)) + 0.012
        y_row2 = max(_top_y_with_ticks(ax_c), float(pos_d.y1)) + 0.012

        for x0, y0, txt in (
            (float(pos_a.x0), y_row1, title_a),
            (float(pos_b.x0), y_row1, title_b),
            (float(pos_c.x0), y_row2, title_c),
            (float(pos_d.x0), y_row2, title_d),
        ):
            fig.text(
                x0,
                y0,
                txt,
                ha="left",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
                color="#0F172A",
            )

        # Bottom-left: Matrix status legend
        status_handles = [
            Patch(
                facecolor=_STATUS_CELL_BG["ALIGNED"],
                edgecolor=_STATUS_CELL_EDGE["ALIGNED"],
                linewidth=0.6,
                label="Aligned",
            ),
            Patch(
                facecolor=_STATUS_CELL_BG["REVIEW"],
                edgecolor=_STATUS_CELL_EDGE["REVIEW"],
                linewidth=0.6,
                label="Review",
            ),
            Patch(
                facecolor=_STATUS_CELL_BG["MISALIGNED"],
                edgecolor=_STATUS_CELL_EDGE["MISALIGNED"],
                linewidth=0.6,
                label="Misaligned",
            ),
            Patch(
                facecolor=_STATUS_CELL_BG["SHIFT"],
                edgecolor=_STATUS_CELL_EDGE["SHIFT"],
                linewidth=0.6,
                label="Depth shift",
            ),
            Patch(
                facecolor=_STATUS_CELL_BG["LOW_N"],
                edgecolor=_STATUS_CELL_EDGE["LOW_N"],
                linewidth=0.6,
                label="Low n",
            ),
        ]
        fig.legend(
            handles=status_handles,
            title="Matrix status",
            title_fontsize=6.4,
            loc="lower left",
            bbox_to_anchor=(0.06, 0.012),
            ncol=3,
            fontsize=6.2,
            frameon=False,
            handlelength=1.1,
            columnspacing=1.25,
            labelspacing=0.28,
        )

        # Bottom-right: Shared scatter diagnosis/color legend (outside axes, zero overlap)
        merged_legend: Dict[str, Any] = {}
        for lbl, h in poro_legend + perm_legend:
            if lbl not in merged_legend:
                merged_legend[lbl] = h
        if merged_legend:
            legend_title = {
                "diagnosis": "Parity diagnosis",
                "well": "Well",
                "zone": "Zone",
                "zone-well": "Zone (color) · Well (shape)",
                "well-zone": "Well (color) · Zone (shape)",
            }.get(color_by, "Series")
            fig.legend(
                handles=list(merged_legend.values())[:9],
                labels=list(merged_legend.keys())[:9],
                title=legend_title,
                title_fontsize=6.4,
                loc="lower left",
                bbox_to_anchor=(0.50, 0.012),
                ncol=3,
                fontsize=6.1,
                frameon=False,
                handletextpad=0.35,
                columnspacing=1.1,
                labelspacing=0.28,
                markerscale=1.05,
            )

        if title:
            fig.suptitle(title, fontsize=9.2, fontweight="bold", y=0.98)

        buf = io.BytesIO()
        fig.savefig(
            buf, format="svg", facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.10
        )
        plt.close(fig)
        return buf.getvalue()


def _render_core_parity_svg_worker(
    parity_result: Dict[str, Any],
    width_mm: float,
    notation_style: Literal["publication", "las"],
    well_name_style: Literal["raw", "ukcs"],
    color_by: Literal["diagnosis", "well", "zone", "zone-well", "well-zone"],
    annotate_perm_floor: bool,
    title: Optional[str],
) -> bytes:
    """Top-level picklable worker wrapper for ``async_run_in_report_pool``."""
    return render_core_parity_publication_svg(
        parity_result,
        width_mm=width_mm,
        notation_style=notation_style,
        well_name_style=well_name_style,
        color_by=color_by,
        annotate_perm_floor=annotate_perm_floor,
        title=title,
    )
