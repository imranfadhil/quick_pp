"""Headless publication-grade plot exporters for FDP Petrophysical Reports.

Generates deterministic high-DPI PNG figures for all 10 FDP report sections using
thread-safe Matplotlib `FigureCanvasAgg` rendering so FastAPI backend threads
never conflict with interactive GUI backends.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import matplotlib
import matplotlib.lines
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

from quick_pp import logger
from quick_pp.config import Config
from quick_pp.utils import line_intersection

matplotlib.use("Agg", force=False)

# Publication color palette
PALETTE = [
    "#1d4ed8",  # royal blue
    "#059669",  # emerald
    "#d97706",  # amber
    "#dc2626",  # crimson
    "#7c3aed",  # violet
    "#0891b2",  # cyan
    "#be185d",  # pink
    "#4b5563",  # slate
]


def _resolve_output_dir(output_dir: Optional[Union[str, Path]] = None) -> Path:
    if output_dir is not None:
        p = Path(output_dir)
    else:
        p = (
            Path(__file__).resolve().parent.parent
            / "app"
            / "backend"
            / "static"
            / "reports"
            / "default"
        )
    p.mkdir(parents=True, exist_ok=True)
    return p


def _format_return_path(file_path: Path, url_prefix: Optional[str] = None) -> str:
    if url_prefix:
        return f"{url_prefix.rstrip('/')}/{file_path.name}"
    return str(file_path)


# Workbench look: Inter on a slate palette with the app's blue accent (see frontend layout.css).
_FRONTEND_RC = {
    "font.family": ["Inter", "Segoe UI", "DejaVu Sans"],
    "axes.edgecolor": "#94a3b8",
    "axes.labelcolor": "#0f172a",
    "axes.titlecolor": "#0f172a",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
    "grid.color": "#cbd5e1",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#cbd5e1",
}

# Figure titles keyed by output filename; used for the standard header band.
_FIGURE_TITLES = {
    "fig_2_1_inventory_heatmap.png": "Figure 2.1 · Multi-Well Data Inventory Matrix",
    "fig_3_1_qaqc_norm_plot.png": "Figure 3.1 · QA/QC and Normalization Audit",
    "fig_3_2_env_corr_qc_plot.png": "Figure 3.2 · Borehole Environment, Sensor Corrections and Radial Invasion QC",
    "fig_3_3_depth_alignment_qc_plot.png": "Figure 3.3 · Inter-Log Depth Alignment, Correlogram and Run Tie-In QC",
    "fig_3_4_badhole_rhob_qc_plot.png": "Figure 3.4 · Bad-Hole Density Reconstruction QC (Good-Hole Parity and Washout Repair)",
    "fig_4_1_nd_crossplot.png": "Figure 4.1 · Neutron-Density Crossplot and Core-to-Log Calibration",
    "fig_4_2_hc_corr_qc_plot.png": "Figure 4.2 · NPHI-RHOB Hydrocarbon Correction QC and Displacement Audit",
    "fig_4_2_core_calibration.png": "Figure 4.2 · Core Overburden Calibration",
    "fig_5_1_perm_crossplot.png": "Figure 5.1 · Rock Typing, Core Permeability Parity and Lorenz Plot",
    "fig_5_2_facies_drt_qc_plot.png": "Figure 5.2 · Geological Core Facies vs Estimated DRT Concordance QC",
    "fig_6_1_pickett_shf_plot.png": "Figure 6.1 · Pickett, Hingle and Saturation Profile",
    "fig_6_2_fpt_pressure_plot.png": "Figure 6.2 · Formation Pressure and Fluid Gradients",
    "fig_6_3_mud_gas_plot.png": "Figure 6.3 · Mud-Gas Chromatograph Haworth and Pixler Fluid Typing",
    "fig_7_1_shf_scal_plot.png": "Figure 7.1 · Saturation-Height J-Function and Relative Permeability",
    "fig_8_1_uncertainty_plot.png": "Figure 8.1 · Cut-off Sensitivity and HCPT Distribution",
    "fig_9_1_upscaling_plot.png": "Figure 9.1 · Fine-Scale vs Blocked Logs",
}

_SINGLE_WELL_FIGURE_TITLES = {
    "fig_3_1_qaqc_norm_plot.png": "Figure 2.1 · Well Curve Distributions and Borehole Washout Audit",
    "fig_3_2_env_corr_qc_plot.png": "Figure 2.2 · Borehole Environment, Sensor Corrections and Radial Invasion QC",
    "fig_3_3_depth_alignment_qc_plot.png": "Figure 2.3 · Inter-Log Depth Alignment, Correlogram and Run Tie-In QC",
    "fig_3_4_badhole_rhob_qc_plot.png": "Figure 2.4 · Bad-Hole Density Reconstruction QC",
    "fig_4_1_nd_crossplot.png": "Figure 3.1 · Neutron-Density Crossplot and Core-to-Log Calibration",
    "fig_4_2_hc_corr_qc_plot.png": "Figure 3.2 · NPHI-RHOB Hydrocarbon Correction QC and Displacement Audit",
    "fig_4_2_core_calibration.png": "Figure 3.2 · Core Overburden Calibration",
    "fig_6_1_pickett_shf_plot.png": "Figure 4.1 · Pickett, Hingle and Saturation Profile",
    "fig_6_2_fpt_pressure_plot.png": "Figure 4.2 · Formation Pressure and Fluid Gradients",
    "fig_6_3_mud_gas_plot.png": "Figure 4.3 · Mud-Gas Chromatograph Haworth and Pixler Fluid Typing",
    "fig_8_1_uncertainty_plot.png": "Figure 5.1 · Cut-off Sensitivity and HCPT Distribution",
}

_ACTIVE_REPORT_TYPE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "_ACTIVE_REPORT_TYPE", default="FDP_FULL"
)


@contextlib.contextmanager
def report_type_scope(report_type: str) -> Iterator[None]:
    """Scope the active report preset (`FDP_FULL`, `SINGLE_WELL_CPI`, etc.) for figure header numbering."""
    token = _ACTIVE_REPORT_TYPE.set(str(report_type or "FDP_FULL").strip().upper())
    try:
        yield
    finally:
        _ACTIVE_REPORT_TYPE.reset(token)


def _resolve_figure_header(
    filename: str, report_type: Optional[str] = None
) -> Optional[str]:
    eff_type = str(report_type or _ACTIVE_REPORT_TYPE.get() or "FDP_FULL").upper()
    if eff_type == "SINGLE_WELL_CPI":
        if filename in _SINGLE_WELL_FIGURE_TITLES:
            return _SINGLE_WELL_FIGURE_TITLES[filename]
        if filename.startswith("cpi_") and filename.endswith(".png"):
            return "Figure 6.1 · Composite Petrophysical Evaluation Log (CPI)"
    return _FIGURE_TITLES.get(filename)


def _save_fig(
    fig: Figure,
    filename: str,
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
    dpi: int = 140,
    report_type: Optional[str] = None,
    header_override: Optional[str] = None,
) -> str:
    out_dir = _resolve_output_dir(output_dir)
    out_path = out_dir / filename
    header = header_override or _resolve_figure_header(
        filename, report_type=report_type
    )
    if header:
        # Standard header band shared by all report figures (same wording style as the plotly CPI header).
        fig.text(
            0.01,
            1.0,
            header,
            ha="left",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#0f172a",
        )
        fig.add_artist(
            matplotlib.lines.Line2D(
                [0.01, 0.99],
                [0.995, 0.995],
                transform=fig.transFigure,
                color="#2563eb",
                lw=1.6,
                solid_capstyle="butt",
            )
        )
    canvas = FigureCanvasAgg(fig)
    with matplotlib.rc_context(_FRONTEND_RC):
        canvas.print_figure(
            str(out_path),
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
            edgecolor="none",
        )
    return _format_return_path(out_path, url_prefix=url_prefix)


def _trim_to_logged_interval(df: pd.DataFrame) -> pd.DataFrame:
    """Trim leading and trailing unlogged surface casing / post-TD intervals where all key log curves are NaN."""
    if df is None or df.empty or "DEPTH" not in df.columns:
        return df
    probe_cols = [
        c
        for c in (
            "GR",
            "RT",
            "RD",
            "NPHI",
            "RHOB",
            "DTC",
            "PHIT",
            "PHIE",
            "SWT",
            "SW",
            "PERM",
            "PERM_TRANS",
            "SHF",
            "CPORE",
            "CPERM",
        )
        if c in df.columns
    ]
    if not probe_cols:
        return df
    valid_mask = np.zeros(len(df), dtype=bool)
    for c in probe_cols:
        valid_mask |= pd.to_numeric(df[c], errors="coerce").notna().to_numpy()
    if not valid_mask.any():
        return df
    valid_indices = np.flatnonzero(valid_mask)
    start_idx = max(0, int(valid_indices[0]) - 10)
    end_idx = min(len(df), int(valid_indices[-1]) + 11)
    return df.iloc[start_idx:end_idx].copy()


def _ensure_df_well_filter(
    df: pd.DataFrame, well_names: Optional[Sequence[str]] = None
) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    if (
        well_names
        and "ALL" not in [str(w).upper() for w in well_names]
        and "WELL_NAME" in df.columns
    ):
        sub = df[df["WELL_NAME"].astype(str).isin([str(w) for w in well_names])]
        return sub.copy()
    return df.copy()


def _get_numeric_series(
    df: pd.DataFrame, *col_names: str, default: float = np.nan
) -> pd.Series:
    """Return the first matching non-empty numeric column from `df` as a Series aligned to `df.index`."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.Series(dtype=float)
    for col in col_names:
        if col and col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            if s.notna().any():
                return s.fillna(default) if not np.isnan(default) else s
    for col in col_names:
        if col and col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            return s.fillna(default) if not np.isnan(default) else s
    return pd.Series(default, index=df.index, dtype=float)


def _sat_basis_names(cutoffs: Optional[Dict[str, Any]]) -> Tuple[str, str, str]:
    """Return (basis, porosity curve, saturation curve) from a report cut-off dict.

    The dict may carry ``sat_basis`` ('total' default, or 'effective'). The pair is exact: PHIT/SWT for
    total, PHIE/SWE for effective. Plots must not substitute one basis for the other.
    """
    basis = str((cutoffs or {}).get("sat_basis") or "total").strip().lower()
    if basis == "effective":
        return "effective", "PHIE", "SWE"
    return "total", "PHIT", "SWT"


def _basis_cutoff_value(
    cutoffs: Optional[Dict[str, Any]], key: str, default: float
) -> float:
    """Read a generic cut-off ('vsh', 'phie', 'sw') as float, ignoring non-numeric metadata like sat_basis."""
    try:
        return float((cutoffs or {}).get(key, default))
    except (TypeError, ValueError):
        return float(default)


GENERIC_PLACEHOLDER_ZONES = {
    "MAIN RESERVOIR",
    "UNKNOWN",
    "ALL",
    "NAN",
    "NONE",
    "",
}


def _resolve_target_depth_window(
    df: pd.DataFrame,
    target_zones: Optional[Sequence[str]] = None,
    max_span: float = 480.0,
) -> tuple[float, float]:
    """Determine auto-zoomed [ymin, ymax] depth window focused on the evaluated reservoir succession (<= 500 m per CHK-06)."""
    if df is None or df.empty or "DEPTH" not in df.columns:
        return (0.0, 500.0)

    d_all = pd.to_numeric(df["DEPTH"], errors="coerce")
    d_valid = d_all.dropna()
    if d_valid.empty:
        return (0.0, 500.0)

    full_min = float(d_valid.min())
    full_max = float(d_valid.max())

    # 1. Identify rows with evaluated petrophysical curves (PHIE/PHIT & SWT/SW)
    phi_s = _get_numeric_series(df, "PHIE", "PHIT")
    sw_s = _get_numeric_series(df, "SWT", "SW")
    eval_mask = d_all.notna() & phi_s.notna() & sw_s.notna()

    # 2. Apply target_zones filter if available, or restrict to named formations over generic catch-all placeholders
    if "ZONES" in df.columns and df["ZONES"].notna().any():
        z_upper = df["ZONES"].astype(str).str.strip().str.upper()
        if target_zones:
            tz_set = {str(z).strip().upper() for z in target_zones if z}
            tz_mask = d_all.notna() & z_upper.isin(tz_set)
            if (tz_mask & eval_mask).any():
                eval_mask = tz_mask & eval_mask
            elif tz_mask.any():
                eval_mask = tz_mask
        else:
            named_zone_mask = ~z_upper.isin(GENERIC_PLACEHOLDER_ZONES)
            if (eval_mask & named_zone_mask).any():
                eval_mask = eval_mask & named_zone_mask
            elif named_zone_mask.any():
                eval_mask = d_all.notna() & named_zone_mask

    if eval_mask.any():
        d_target = d_all[eval_mask]
        t_min = float(d_target.min())
        t_max = float(d_target.max())
    else:
        t_min, t_max = full_min, full_max

    ymin = max(full_min, t_min - 30.0)
    ymax = min(full_max, t_max + 30.0)

    # Enforce CHK-06: vertical span <= max_span (<= 500.0 m)
    if (ymax - ymin) > max_span:
        # Center around highest hydrocarbon / porosity concentration within target window
        hc_weight = (
            (phi_s.fillna(0.0) * (1.0 - sw_s.fillna(1.0)).clip(lower=0.0))
            .where(eval_mask, 0.0)
            .to_numpy(dtype=float)
        )
        if np.nansum(hc_weight) > 0:
            center_d = float(
                np.nansum(d_all.fillna(0.0).to_numpy(dtype=float) * hc_weight)
                / np.nansum(hc_weight)
            )
        elif eval_mask.any():
            center_d = float(np.nanmedian(d_all[eval_mask]))
        else:
            center_d = 0.5 * (t_min + t_max)
        half = 0.5 * max_span
        ymin = max(full_min, center_d - half)
        ymax = ymin + max_span
        if ymax > full_max:
            ymax = full_max
            ymin = max(full_min, ymax - max_span)

    if ymax <= ymin + 5.0:
        ymax = ymin + 50.0
    return (round(ymin, 1), round(ymax, 1))


def generate_inventory_heatmap(
    project_id: Union[int, str],
    wells: List[Dict[str, Any]],
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
) -> str:
    """Generate Figure 2.1: Multi-Well Curve & Data Availability Matrix Heatmap.

    Args:
        project_id (Union[int, str]): Project identifier displayed in the figure title.
        wells (List[Dict[str, Any]]): List of well summary dictionaries containing curve and ancillary counts.
        output_dir (Optional[Union[str, Path]]): Directory where the rendered PNG will be written.
        url_prefix (Optional[str]): Optional URL prefix to prepend to the returned filename.

    Returns:
        str: File path or URL to the generated `fig_2_1_inventory_heatmap.png`.
    """
    target_curves = [
        "TVD",
        "TVDSS",
        "GR",
        "RT",
        "NPHI",
        "RHOB",
        "ENV CORR",
        "VCLAY",
        "PHIT",
        "PERM",
        "SWT",
        "ROCK_FLAG",
        "PERM_TRANS",
        "SHF",
        "HOLE SEC",
        "CORE",
        "MDT/PRESS",
        "TOPS",
    ]
    canonical_aliases = {k: set(v) for k, v in Config.CANONICAL_CURVE_ALIASES.items()}
    well_labels = [str(w.get("name", f"Well-{i + 1}")) for i, w in enumerate(wells)]
    if not well_labels:
        well_labels = ["No Wells"]

    matrix = np.zeros((len(well_labels), len(target_curves)), dtype=float)
    for r_idx, w in enumerate(wells):
        full_curve_list = (
            list(w.get("available_curves") or [])
            + list(w.get("edited_curves") or [])
            + list(w.get("curves") or [])
        )
        avail = {str(c).upper() for c in full_curve_list if c}

        # Canonical alias resolution matching Field Inventory (`get_project_summary`)
        for canon_key, aliases in canonical_aliases.items():
            if avail.intersection(aliases):
                avail.add(canon_key)
        if (
            bool(w.get("has_tvd"))
            or (w.get("survey_station_count") or 0) > 0
            or "TVD" in avail
        ):
            avail.add("TVD")
            avail.add("TVDSS")

        for c_idx, cname in enumerate(target_curves):
            if cname == "ENV CORR":
                has_env = bool(
                    w.get("has_env_corr")
                    or avail.intersection(
                        {
                            "GR_ENV_CORR",
                            "NPHI_ENV_CORR",
                            "RHOB_ENV_CORR",
                            "RT_ENV_CORR",
                            "DT_ENV_CORR",
                        }
                    )
                )
                matrix[r_idx, c_idx] = 1.0 if has_env else 0.0
            elif cname == "HOLE SEC":
                has_hs = bool(
                    (w.get("hole_section_count") or 0) > 0
                    or len(w.get("hole_sections") or []) > 0
                    or "ENV_BS" in avail
                )
                matrix[r_idx, c_idx] = 1.0 if has_hs else 0.0
            elif cname == "CORE":
                has_core = bool(
                    (w.get("core_sample_count") or 0) > 0
                    or w.get("has_core") not in (None, False, "No", "0", 0)
                    or avail.intersection({"CPORE", "CPERM"})
                )
                matrix[r_idx, c_idx] = 1.0 if has_core else 0.0
            elif cname == "MDT/PRESS":
                has_p = bool(
                    (w.get("pressure_test_count") or 0) > 0
                    or w.get("has_pressure") not in (None, False, "No", "0", 0)
                )
                matrix[r_idx, c_idx] = 1.0 if has_p else 0.0
            elif cname == "TOPS":
                has_t = bool(
                    (w.get("formation_top_count") or 0) > 0
                    or len(w.get("zones") or []) > 0
                )
                matrix[r_idx, c_idx] = 1.0 if has_t else 0.0
            else:
                matrix[r_idx, c_idx] = 1.0 if cname in avail else 0.0

    fig_h = max(3.4, 1.8 + 0.42 * len(well_labels))
    fig = Figure(figsize=(10.5, fig_h))
    ax = fig.add_subplot(111)

    cmap = matplotlib.colors.ListedColormap(["#f1f5f9", "#10b981"])
    ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0)

    ax.set_xticks(np.arange(len(target_curves)))
    ax.set_xticklabels(
        target_curves, rotation=35, ha="right", fontsize=8.5, fontweight="bold"
    )
    ax.set_yticks(np.arange(len(well_labels)))
    ax.set_yticklabels(well_labels, fontsize=9, fontweight="bold")

    # Grid lines and checkmarks
    for r in range(len(well_labels)):
        for c in range(len(target_curves)):
            val = matrix[r, c]
            txt = "✓" if val >= 0.5 else "—"
            color = "#ffffff" if val >= 0.5 else "#94a3b8"
            ax.text(
                c,
                r,
                txt,
                ha="center",
                va="center",
                color=color,
                fontsize=9.5,
                fontweight="bold",
            )

    ax.set_xticks(np.arange(-0.5, len(target_curves), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(well_labels), 1), minor=True)
    ax.grid(which="minor", color="#ffffff", linestyle="-", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_title(
        f"Multi-Well Petrophysical Log, Core & Ancillary Data Availability Matrix (Project #{project_id})",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
        color="#0f172a",
    )

    return _save_fig(fig, "fig_2_1_inventory_heatmap.png", output_dir, url_prefix)


def generate_qaqc_norm_plot(
    df: pd.DataFrame,
    well_names: Optional[List[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
) -> str:
    """Generate Figure 3.1: Multi-Well Curve Distribution & Bad-Hole QA/QC Summary.

    Args:
        df (pd.DataFrame): Multi-well log DataFrame.
        well_names (Optional[List[str]]): Optional subset of well names to include.
        output_dir (Optional[Union[str, Path]]): Directory where the rendered PNG will be written.
        url_prefix (Optional[str]): Optional URL prefix to prepend to the returned filename.

    Returns:
        str: File path or URL to the generated `fig_3_1_qaqc_norm_plot.png`.
    """
    sub = _ensure_df_well_filter(df, well_names)
    fig = Figure(figsize=(10.5, 4.4))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.35, 1.0], wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    if sub.empty:
        ax1.text(
            0.5, 0.5, "No log data available for QA/QC plot", ha="center", va="center"
        )
        ax2.axis("off")
        return _save_fig(fig, "fig_3_1_qaqc_norm_plot.png", output_dir, url_prefix)

    if "WELL_NAME" not in sub.columns:
        sub["WELL_NAME"] = well_names[0] if well_names else "Well-1"

    wells = [str(w) for w in sub["WELL_NAME"].dropna().unique()]
    curve_col = (
        "GR" if "GR" in sub.columns else ("NPHI" if "NPHI" in sub.columns else None)
    )

    if curve_col:
        box_data = []
        valid_wells = []
        for w in wells:
            w_s = pd.to_numeric(
                sub.loc[sub["WELL_NAME"].astype(str) == w, curve_col], errors="coerce"
            ).dropna()
            if not w_s.empty:
                box_data.append(w_s.to_numpy(dtype=float))
                valid_wells.append(w)
        if box_data:
            bp = ax1.boxplot(
                box_data,
                labels=valid_wells,
                patch_artist=True,
                vert=True,
                showfliers=False,
                widths=0.48,
            )
            for idx, patch in enumerate(bp["boxes"]):
                patch.set_facecolor(PALETTE[idx % len(PALETTE)])
                patch.set_alpha(0.65)
                patch.set_edgecolor("#1e293b")
            for med in bp["medians"]:
                med.set_color("#0f172a")
                med.set_linewidth(2.0)
            all_vals = np.concatenate(box_data)
            field_p50 = float(np.nanmedian(all_vals))
            is_sw_mode = (
                _ACTIVE_REPORT_TYPE.get() == "SINGLE_WELL_CPI" or len(valid_wells) == 1
            )
            ax1.axhline(
                field_p50,
                color="#dc2626",
                linestyle="--",
                linewidth=1.4,
                label=(
                    f"Well P50 ({field_p50:.2f})"
                    if is_sw_mode
                    else f"Field P50 Baseline ({field_p50:.2f})"
                ),
            )
            ax1.legend(loc="upper right", fontsize=8)
            ax1.tick_params(axis="x", rotation=22, labelsize=8.5)
            ax1.set_ylabel(f"{curve_col} Distribution", fontsize=9, fontweight="bold")
            ax1.set_title(
                (
                    f"Well {curve_col} Distribution & Median Baseline"
                    if is_sw_mode
                    else f"Multi-Well {curve_col} Distribution & Normalization Baseline"
                ),
                fontsize=9.5,
                fontweight="bold",
            )
            ax1.grid(True, linestyle=":", alpha=0.5)

    # Panel 2: Bad-hole, HC Flag & Env-QC Unreliable summary per well
    bh_pcts = []
    hc_pcts = []
    unrel_pcts = []
    has_env_status = any(
        f"{lg}_QC_STATUS" in sub.columns for lg in ("GR", "NPHI", "RHOB", "RT", "DT")
    )
    for w in wells:
        wdf = sub[sub["WELL_NAME"].astype(str) == w]
        if "BADHOLE" in wdf.columns:
            bh_s = _get_numeric_series(wdf, "BADHOLE", default=0.0) >= 1.0
        else:
            rhob_s = _get_numeric_series(wdf, "RHOB")
            nphi_s = _get_numeric_series(wdf, "NPHI")
            bh_s = ((rhob_s < 2.0) | (nphi_s > 0.42)).fillna(False)
        bh_pcts.append(100.0 * float(bh_s.mean()) if len(wdf) > 0 else 0.0)

        if "HC_FLAG" in wdf.columns:
            hc_s = pd.to_numeric(wdf["HC_FLAG"], errors="coerce").fillna(0.0) >= 1.0
            hc_pcts.append(100.0 * float(hc_s.mean()) if len(wdf) > 0 else 0.0)
        else:
            hc_pcts.append(0.0)

        w_unrel = 0.0
        if has_env_status and len(wdf) > 0:
            for lg in ("GR", "NPHI", "RHOB", "RT", "DT"):
                st_c = f"{lg}_QC_STATUS"
                if st_c in wdf.columns:
                    st_v = pd.to_numeric(wdf[st_c], errors="coerce")
                    nv = int((st_v >= 0).sum())
                    if nv > 0:
                        w_unrel = max(w_unrel, 100.0 * float((st_v == 2).sum()) / nv)
        unrel_pcts.append(w_unrel)

    x_pos = np.arange(len(wells))
    if has_env_status:
        width = 0.26
        ax2.bar(
            x_pos - width,
            bh_pcts,
            width=width,
            color="#ef4444",
            alpha=0.85,
            label="Bad-Hole / Washout (%)",
        )
        ax2.bar(
            x_pos,
            unrel_pcts,
            width=width,
            color="#7c3aed",
            alpha=0.85,
            label="Env QC Unreliable (%)",
        )
        ax2.bar(
            x_pos + width,
            hc_pcts,
            width=width,
            color="#f59e0b",
            alpha=0.85,
            label="HC-Corrected (%)",
        )
    else:
        width = 0.36
        ax2.bar(
            x_pos - width / 2,
            bh_pcts,
            width=width,
            color="#ef4444",
            alpha=0.85,
            label="Bad-Hole / Washout (%)",
        )
        ax2.bar(
            x_pos + width / 2,
            hc_pcts,
            width=width,
            color="#f59e0b",
            alpha=0.85,
            label="HC-Corrected (%)",
        )
    ax2.axhline(
        15.0,
        color="#991b1b",
        linestyle=":",
        linewidth=1.2,
        label="15% QC Alert Threshold",
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(wells, rotation=22, fontsize=8.5)
    ax2.set_ylabel("Flagged Interval (%)", fontsize=9, fontweight="bold")
    ax2.set_title(
        "Borehole Washout & Conditioning Audit", fontsize=9.5, fontweight="bold"
    )
    ax2.legend(loc="upper right", fontsize=7.5)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    return _save_fig(fig, "fig_3_1_qaqc_norm_plot.png", output_dir, url_prefix)


def generate_env_corr_qc_plot(
    df: pd.DataFrame,
    well_names: Optional[List[str]] = None,
    env_corr_summary: Optional[Dict[str, Any]] = None,
    target_zones: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
) -> str:
    """Generate Figure 3.2: Borehole Environment, Raw vs. *_ENV_CORR + ±1σ Band, Radial Invasion & Sensor Confidence."""
    sub_all = _ensure_df_well_filter(df, well_names)
    fig = Figure(figsize=(13.5, 5.1))
    gs = GridSpec(1, 4, figure=fig, width_ratios=[1.0, 1.05, 1.05, 1.15], wspace=0.28)
    ax_bh = fig.add_subplot(gs[0, 0])
    ax_nd = fig.add_subplot(gs[0, 1])
    ax_rt = fig.add_subplot(gs[0, 2])
    ax_cf = fig.add_subplot(gs[0, 3])

    if sub_all.empty or "DEPTH" not in sub_all.columns:
        ax_bh.text(
            0.5,
            0.5,
            "No borehole environmental data available",
            ha="center",
            va="center",
        )
        for a in (ax_nd, ax_rt, ax_cf):
            a.axis("off")
        return _save_fig(fig, "fig_3_2_env_corr_qc_plot.png", output_dir, url_prefix)

    if "WELL_NAME" not in sub_all.columns:
        sub_all["WELL_NAME"] = well_names[0] if well_names else "Well-1"

    # Pick representative focal well (preferring one that has *_ENV_CORR curves)
    avail_wells = [str(w) for w in sub_all["WELL_NAME"].dropna().unique()]
    focal_well = avail_wells[0] if avail_wells else "Well-1"
    for cand_w in avail_wells:
        w_chk = sub_all[sub_all["WELL_NAME"].astype(str) == cand_w]
        if any(
            f"{lg}_ENV_CORR" in w_chk.columns
            and pd.to_numeric(w_chk[f"{lg}_ENV_CORR"], errors="coerce").notna().any()
            for lg in ("GR", "NPHI", "RHOB", "RT")
        ):
            focal_well = cand_w
            break

    w_sub = (
        sub_all[sub_all["WELL_NAME"].astype(str) == focal_well]
        .dropna(subset=["DEPTH"])
        .sort_values("DEPTH")
        .reset_index(drop=True)
    )
    w_sub = _trim_to_logged_interval(w_sub)
    d_min, d_max = _resolve_target_depth_window(
        w_sub, target_zones=target_zones, max_span=480.0
    )
    d_col = pd.to_numeric(w_sub["DEPTH"], errors="coerce")
    win = w_sub[(d_col >= d_min) & (d_col <= d_max)].copy()
    if win.empty:
        win = w_sub.copy()
    if len(win) > 1500:
        win = win.iloc[:: max(1, len(win) // 1500)].copy()

    d = pd.to_numeric(win["DEPTH"], errors="coerce").to_numpy(dtype=float)

    # Panel 1: Borehole Caliper vs Bit Size + Washout/Mudcake Shading + ENV_TEMP_C
    bs = _get_numeric_series(win, "ENV_BS", "BS", default=8.5).to_numpy(dtype=float)
    cali = _get_numeric_series(win, "CALI").to_numpy(dtype=float)
    if not np.isfinite(cali).any():
        cali = bs.copy()
    ax_bh.plot(bs, d, color="#0f172a", linestyle="--", lw=1.2, label="Bit Size (in)")
    ax_bh.plot(cali, d, color="#b45309", lw=1.2, label="CALI (in)")
    ax_bh.fill_betweenx(
        d,
        bs,
        cali,
        where=(cali > bs),
        color="#fca5a5",
        alpha=0.65,
        label="Washout",
    )
    ax_bh.fill_betweenx(
        d,
        cali,
        bs,
        where=(cali < bs),
        color="#fde68a",
        alpha=0.65,
        label="Mudcake",
    )
    c_max = max(float(np.nanmax(cali)) + 1.5, float(np.nanmax(bs)) + 3.0, 14.0)
    ax_bh.set_xlim(4.0, min(c_max, 24.0))
    ax_bh.set_ylim(d_max, d_min)
    ax_bh.set_ylabel(f"{focal_well} Depth (m MD)", fontsize=8.5, fontweight="bold")
    ax_bh.set_xlabel("Hole / Bit Size (in)", fontsize=8.0, fontweight="bold")
    ax_bh.set_title("Borehole & Temp", fontsize=9.0, fontweight="bold")
    ax_bh.grid(True, linestyle=":", alpha=0.5)

    temp_c = _get_numeric_series(win, "ENV_TEMP_C").to_numpy(dtype=float)
    if np.isfinite(temp_c).any():
        ax_t = ax_bh.twiny()
        ax_t.plot(temp_c, d, color="#dc2626", linestyle=":", lw=1.3, label="Temp (°C)")
        ax_t.set_xlabel("ENV_TEMP_C (°C)", fontsize=7.5, color="#dc2626")
        ax_t.tick_params(axis="x", labelsize=7, colors="#dc2626")
        ax_t.spines["top"].set_visible(True)
        ax_t.spines["top"].set_edgecolor("#fca5a5")
    ax_bh.legend(loc="lower right", fontsize=6.8)

    # Panel 2: Nuclear Sensor Raw vs *_ENV_CORR + ±1σ Envelope
    nphi_raw = _get_numeric_series(win, "NPHI").to_numpy(dtype=float)
    nphi_corr = _get_numeric_series(win, "NPHI_ENV_CORR").to_numpy(dtype=float)
    nphi_sig = _get_numeric_series(win, "NPHI_SIGMA").to_numpy(dtype=float)
    gr_raw = _get_numeric_series(win, "GR").to_numpy(dtype=float)
    gr_corr = _get_numeric_series(win, "GR_ENV_CORR").to_numpy(dtype=float)
    gr_sig = _get_numeric_series(win, "GR_SIGMA").to_numpy(dtype=float)

    if np.isfinite(nphi_corr).any() or np.isfinite(nphi_raw).any():
        if np.isfinite(nphi_raw).any():
            ax_nd.plot(
                nphi_raw,
                d,
                color="#64748b",
                linestyle="--",
                lw=0.95,
                alpha=0.85,
                label="NPHI Raw",
            )
        if np.isfinite(nphi_corr).any():
            if np.isfinite(nphi_sig).any():
                ax_nd.fill_betweenx(
                    d,
                    nphi_corr - nphi_sig,
                    nphi_corr + nphi_sig,
                    color="#93c5fd",
                    alpha=0.45,
                    label="±1σ (NPHI_SIGMA)",
                )
            ax_nd.plot(
                nphi_corr,
                d,
                color="#1d4ed8",
                lw=1.3,
                label="NPHI_ENV_CORR",
            )
        ax_nd.set_xlim(0.45, -0.05)
        ax_nd.set_xlabel("NPHI (v/v)", fontsize=8.0, fontweight="bold")
        ax_nd.set_title("Neutron Env Corr (±1σ)", fontsize=9.0, fontweight="bold")
    elif np.isfinite(gr_corr).any() or np.isfinite(gr_raw).any():
        if np.isfinite(gr_raw).any():
            ax_nd.plot(
                gr_raw,
                d,
                color="#64748b",
                linestyle="--",
                lw=0.95,
                label="GR Raw",
            )
        if np.isfinite(gr_corr).any():
            if np.isfinite(gr_sig).any():
                ax_nd.fill_betweenx(
                    d,
                    np.maximum(0.0, gr_corr - gr_sig),
                    gr_corr + gr_sig,
                    color="#86efac",
                    alpha=0.45,
                    label="±1σ (GR_SIGMA)",
                )
            ax_nd.plot(gr_corr, d, color="#15803d", lw=1.3, label="GR_ENV_CORR")
        ax_nd.set_xlim(0.0, 150.0)
        ax_nd.set_xlabel("GR (gAPI)", fontsize=8.0, fontweight="bold")
        ax_nd.set_title("GR Env Corr (±1σ)", fontsize=9.0, fontweight="bold")
    else:
        ax_nd.text(0.5, 0.5, "No NPHI/GR curves", ha="center", va="center")
    ax_nd.set_ylim(d_max, d_min)
    ax_nd.tick_params(labelleft=False)
    ax_nd.grid(True, linestyle=":", alpha=0.5)
    ax_nd.legend(loc="lower right", fontsize=6.8)

    # Panel 3: 4-Channel Resistivity (RT, RM, RS, RXO) + RT_ENV_CORR + RXO_EST & Fluid Resistivities
    rt_raw = _get_numeric_series(win, "RT", "RD").clip(lower=0.05).to_numpy(dtype=float)
    rt_corr = (
        _get_numeric_series(win, "RT_ENV_CORR").clip(lower=0.05).to_numpy(dtype=float)
    )
    rt_sig = _get_numeric_series(win, "RT_SIGMA").to_numpy(dtype=float)
    rm_raw = (
        _get_numeric_series(win, "RM", "RMED", "ILM")
        .clip(lower=0.05)
        .to_numpy(dtype=float)
    )
    rs_raw = (
        _get_numeric_series(win, "RS", "RSHAL", "RSHA", "LLS", "SFL", "RLA1")
        .clip(lower=0.05)
        .to_numpy(dtype=float)
    )
    rxo_raw = (
        _get_numeric_series(win, "RXO", "RXOZ", "MSFL", "RMLL", "MLL", "MCFL")
        .clip(lower=0.05)
        .to_numpy(dtype=float)
    )
    rxo_est = _get_numeric_series(win, "RXO_EST").clip(lower=0.05).to_numpy(dtype=float)
    env_rw = _get_numeric_series(win, "ENV_RW").clip(lower=0.01).to_numpy(dtype=float)
    env_rmf = _get_numeric_series(win, "ENV_RMF").clip(lower=0.01).to_numpy(dtype=float)

    has_rt_any = False
    if np.isfinite(rt_raw).any():
        ax_rt.plot(
            rt_raw,
            d,
            color="#64748b",
            linestyle="--",
            lw=0.85,
            alpha=0.75,
            label="RT Raw",
        )
        has_rt_any = True
    if np.isfinite(rt_corr).any():
        if np.isfinite(rt_sig).any():
            lo_rt = 10.0 ** (np.log10(rt_corr) - np.clip(rt_sig, 0.0, 0.6))
            hi_rt = 10.0 ** (np.log10(rt_corr) + np.clip(rt_sig, 0.0, 0.6))
            ax_rt.fill_betweenx(
                d, lo_rt, hi_rt, color="#fecaca", alpha=0.45, label="±1σ (RT_SIGMA)"
            )
        ax_rt.plot(rt_corr, d, color="#dc2626", lw=1.3, label="RT_ENV_CORR")
        has_rt_any = True
    if np.isfinite(rm_raw).any():
        ax_rt.plot(
            rm_raw,
            d,
            color="#2563eb",
            linestyle="--",
            lw=0.85,
            alpha=0.8,
            label="RM (Med)",
        )
        has_rt_any = True
    if np.isfinite(rs_raw).any():
        ax_rt.plot(
            rs_raw,
            d,
            color="#0d9488",
            linestyle=":",
            lw=0.9,
            alpha=0.85,
            label="RS (Shal)",
        )
        has_rt_any = True
    if np.isfinite(rxo_raw).any():
        ax_rt.plot(
            rxo_raw,
            d,
            color="#d97706",
            linestyle="-.",
            lw=0.95,
            alpha=0.9,
            label="RXO (Micro)",
        )
        has_rt_any = True
    if np.isfinite(rxo_est).any():
        ax_rt.plot(
            rxo_est,
            d,
            color="#92400e",
            linestyle="--",
            lw=0.95,
            alpha=0.85,
            label="RXO_EST",
        )
        has_rt_any = True
    if np.isfinite(env_rw).any():
        ax_rt.plot(env_rw, d, color="#1d4ed8", linestyle=":", lw=0.95, label="ENV_RW")
    if np.isfinite(env_rmf).any():
        ax_rt.plot(env_rmf, d, color="#059669", linestyle=":", lw=0.95, label="ENV_RMF")
    if has_rt_any:
        ax_rt.set_xscale("log")
        ax_rt.set_xlim(0.02, 500.0)
        ax_rt.legend(loc="lower right", fontsize=6.0, ncol=2)
    else:
        ax_rt.text(
            0.5, 0.5, "No Resistivity / Invasion curves", ha="center", va="center"
        )
    ax_rt.set_ylim(d_max, d_min)
    ax_rt.tick_params(labelleft=False)
    ax_rt.set_xlabel("Resistivity (Ω·m)", fontsize=8.0, fontweight="bold")
    ax_rt.set_title("Rt / Rm / Rs / Rxo & Invasion", fontsize=9.0, fontweight="bold")
    ax_rt.grid(True, which="both", linestyle=":", alpha=0.5)

    # Panel 4: Per-Curve Sensor QC Status Breakdown & Mean Confidence + Invasion Box
    curve_rows: List[Dict[str, Any]] = list(
        (env_corr_summary or {}).get("curve_table") or []
    )
    if not curve_rows:
        for lg in ("GR", "NPHI", "RHOB", "PEF", "RT", "DT"):
            st_c, cf_c = f"{lg}_QC_STATUS", f"{lg}_QC_CONF"
            if st_c in sub_all.columns:
                st_s = pd.to_numeric(sub_all[st_c], errors="coerce")
                vm = st_s >= 0
                nv = int(vm.sum())
                if nv > 0:
                    cf_v = (
                        float(pd.to_numeric(sub_all[cf_c], errors="coerce")[vm].mean())
                        if cf_c in sub_all.columns
                        else None
                    )
                    curve_rows.append(
                        {
                            "curve": lg,
                            "good_pct": 100.0 * float((st_s == 0).sum()) / nv,
                            "corrected_pct": 100.0 * float((st_s == 1).sum()) / nv,
                            "unreliable_pct": 100.0 * float((st_s == 2).sum()) / nv,
                            "mean_conf": cf_v,
                        }
                    )

    if curve_rows:
        labels = [str(r["curve"]) for r in curve_rows]
        good_v = np.array([float(r.get("good_pct", 0.0)) for r in curve_rows])
        corr_v = np.array([float(r.get("corrected_pct", 0.0)) for r in curve_rows])
        unrel_v = np.array([float(r.get("unreliable_pct", 0.0)) for r in curve_rows])
        y_pos = np.arange(len(labels))

        ax_cf.barh(
            y_pos, good_v, height=0.52, color="#10b981", alpha=0.88, label="Unchanged"
        )
        ax_cf.barh(
            y_pos,
            corr_v,
            left=good_v,
            height=0.52,
            color="#3b82f6",
            alpha=0.88,
            label="Corrected",
        )
        ax_cf.barh(
            y_pos,
            unrel_v,
            left=good_v + corr_v,
            height=0.52,
            color="#ef4444",
            alpha=0.88,
            label="Unreliable",
        )
        for idx_r, r in enumerate(curve_rows):
            cf = r.get("mean_conf")
            cf_lbl = f"C={cf:.2f}" if isinstance(cf, (int, float)) else ""
            if cf_lbl:
                ax_cf.text(
                    102.0,
                    idx_r,
                    cf_lbl,
                    va="center",
                    ha="left",
                    fontsize=7.5,
                    fontweight="bold",
                    color="#0f172a",
                )
        ax_cf.set_yticks(y_pos)
        ax_cf.set_yticklabels(labels, fontsize=8.5, fontweight="bold")
        ax_cf.invert_yaxis()
        ax_cf.set_xlim(0.0, 126.0)
        ax_cf.set_xlabel("Evaluated Samples (%)", fontsize=8.0, fontweight="bold")
        ax_cf.set_title("Sensor Confidence & QC", fontsize=9.0, fontweight="bold")
        ax_cf.legend(loc="lower right", fontsize=6.8)
        ax_cf.grid(True, axis="x", linestyle=":", alpha=0.5)

        inv_roll = (env_corr_summary or {}).get("invasion_rollup") or {}
        if inv_roll:
            di_str = (
                f', med di={inv_roll["median_di_in"]:.0f}"'
                if inv_roll.get("median_di_in") is not None
                else ""
            )
            inv_note = (
                f"Invasion: HC-like {inv_roll.get('hc_like_pct', 0.0):.0f}% · "
                f"Water {inv_roll.get('water_like_pct', 0.0):.0f}%{di_str}"
            )
            ax_cf.text(
                0.02,
                0.03,
                inv_note,
                transform=ax_cf.transAxes,
                fontsize=7.0,
                fontweight="bold",
                color="#1e293b",
                bbox={
                    "facecolor": "#f8fafc",
                    "edgecolor": "#cbd5e1",
                    "alpha": 0.92,
                    "pad": 2.5,
                },
            )
    else:
        ax_cf.text(
            0.5,
            0.5,
            "Sensor QC Status (*_QC_STATUS)\nnot yet computed",
            ha="center",
            va="center",
            fontsize=8.5,
        )
        ax_cf.axis("off")

    return _save_fig(fig, "fig_3_2_env_corr_qc_plot.png", output_dir, url_prefix)


def generate_depth_alignment_qc_plot(
    df: pd.DataFrame,
    well_names: Optional[List[str]] = None,
    depth_alignment_summary: Optional[Dict[str, Any]] = None,
    target_zones: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
    fig_index: Optional[int] = None,
) -> Optional[str]:
    """Generate a 3-panel Inter-Log Depth Alignment & Run Tie-In QC composite figure.

    Left: Scaled Reference vs. Focal Curve overlay (with shifted preview when off-depth).
    Center: Sliding-window local drift profile ``Δz(z)`` along depth with aligned tolerance band.
    Right (top/bottom): Bed-boundary cross-correlograms ``NCC(Δz)`` and per-curve bulk shift bars.
    """
    if df is None or df.empty or "DEPTH" not in df.columns:
        return None

    sub_all = df.copy()
    if well_names and "WELL_NAME" in sub_all.columns:
        allowed_w = {str(w) for w in well_names}
        sub_all = sub_all[sub_all["WELL_NAME"].astype(str).isin(allowed_w)]
    if target_zones and "ZONES" in sub_all.columns:
        tz_up = {str(z).strip().upper() for z in target_zones if str(z).strip()}
        if tz_up:
            z_filt = sub_all[
                sub_all["ZONES"].astype(str).str.strip().str.upper().isin(tz_up)
            ]
            if len(z_filt) >= 30:
                sub_all = z_filt

    if sub_all.empty:
        return None

    # Pick focal well (well with worst shift from summary, else first well)
    focal_well = None
    da_sum = depth_alignment_summary or {}
    focal_rep = da_sum.get("focal_report")
    if "WELL_NAME" in sub_all.columns:
        avail_wells = [str(w) for w in sub_all["WELL_NAME"].dropna().unique()]
        focal_well = str(
            da_sum.get("focal_well") or (avail_wells[0] if avail_wells else "WELL")
        )
        w_sub = sub_all[sub_all["WELL_NAME"].astype(str) == focal_well].copy()
        if w_sub.empty and avail_wells:
            focal_well = avail_wells[0]
            w_sub = sub_all[sub_all["WELL_NAME"].astype(str) == focal_well].copy()
    else:
        focal_well = well_names[0] if well_names else "WELL"
        w_sub = sub_all.copy()

    w_sub["DEPTH"] = pd.to_numeric(w_sub["DEPTH"], errors="coerce")
    w_sub = w_sub.dropna(subset=["DEPTH"]).sort_values("DEPTH").reset_index(drop=True)
    if len(w_sub) < 20:
        return None

    if not focal_rep or not focal_rep.get("curves"):
        from quick_pp.depth_alignment import evaluate_depth_alignment

        ref_c = str(da_sum.get("reference_curve") or "GR")
        max_sh = float(da_sum.get("max_shift_m") or 3.0)
        win_sz = float(da_sum.get("window_size_m") or 40.0)
        focal_rep = evaluate_depth_alignment(
            w_sub,
            ref_curve=ref_c,
            max_shift=max_sh,
            window_size=win_sz,
            window_step=max(5.0, win_sz / 4.0),
            depth_unit="m",
        )

    curves_diag: List[Dict[str, Any]] = list(focal_rep.get("curves") or [])
    if not curves_diag:
        return None

    ref_curve = str(focal_rep.get("reference_curve") or "GR")
    step_m = float(focal_rep.get("step_m") or 0.1524)
    tol_m = max(0.55 * step_m, 0.08)
    off_m = max(1.50 * step_m, 0.23)

    # Pick focal curve to highlight on depth tracks (worst off-depth -> minor -> first)
    off_rows = [r for r in curves_diag if r.get("status") == "OFF_DEPTH"]
    min_rows = [r for r in curves_diag if r.get("status") == "MINOR"]
    if off_rows:
        focus_diag = max(
            off_rows, key=lambda r: abs(float(r.get("suggested_shift_m") or 0.0))
        )
    elif min_rows:
        focus_diag = max(
            min_rows, key=lambda r: abs(float(r.get("suggested_shift_m") or 0.0))
        )
    else:
        focus_diag = curves_diag[0]
    focus_curve = str(focus_diag["curve"])
    focus_shift_m = float(focus_diag.get("suggested_shift_m") or 0.0)

    curve_palette = {
        "GR": "#15803d",
        "RHOB": "#dc2626",
        "NPHI": "#2563eb",
        "PEF": "#9333ea",
        "RT": "#b91c1c",
        "RM": "#ea580c",
        "RXO": "#0d9488",
        "DTC": "#0284c7",
        "DT": "#0284c7",
        "DTS": "#4f46e5",
    }

    def _norm01(s: pd.Series, cname: str) -> np.ndarray:
        arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
        if cname.upper() in ("RT", "RD", "RDEP", "LLD", "RM", "RXO", "MSFL", "RS"):
            arr = np.where(arr > 0, np.log10(np.clip(arr, 1e-3, 1e5)), np.nan)
        fin = arr[np.isfinite(arr)]
        if fin.size < 4:
            return np.full_like(arr, np.nan)
        lo, hi = np.percentile(fin, [2.0, 98.0])
        span = max(float(hi - lo), 1e-9)
        return np.clip((arr - lo) / span, -0.08, 1.08)

    with matplotlib.rc_context(_FRONTEND_RC):
        fig = Figure(figsize=(12.2, 6.2))
        gs = fig.add_gridspec(
            2,
            3,
            width_ratios=[1.05, 1.05, 1.35],
            height_ratios=[1.05, 0.95],
            wspace=0.26,
            hspace=0.34,
            left=0.065,
            right=0.98,
            top=0.89,
            bottom=0.09,
        )
        ax_ov = fig.add_subplot(gs[:, 0])
        ax_dr = fig.add_subplot(gs[:, 1], sharey=ax_ov)
        ax_cc = fig.add_subplot(gs[0, 2])
        ax_bar = fig.add_subplot(gs[1, 2])

        z = w_sub["DEPTH"].to_numpy(dtype=float)
        z_min, z_max = float(z.min()), float(z.max())
        ref_col_c = curve_palette.get(ref_curve, "#15803d")
        foc_col_c = curve_palette.get(focus_curve, "#2563eb")

        # Panel 1: Scaled Curve Overlay (+ Shifted Preview)
        if ref_curve in w_sub.columns:
            ax_ov.plot(
                _norm01(w_sub[ref_curve], ref_curve),
                z,
                color=ref_col_c,
                lw=1.3,
                label=f"{ref_curve} (Ref)",
            )
        if focus_curve in w_sub.columns:
            foc_n = _norm01(w_sub[focus_curve], focus_curve)
            ax_ov.plot(
                foc_n,
                z,
                color=foc_col_c,
                lw=1.15,
                alpha=0.55 if abs(focus_shift_m) > 0.05 else 0.9,
                label=f"{focus_curve} (Raw)",
            )
            if abs(focus_shift_m) > 0.05:
                ax_ov.plot(
                    foc_n,
                    z + focus_shift_m,
                    color=foc_col_c,
                    lw=1.4,
                    ls="--",
                    label=f"{focus_curve} ({focus_shift_m:+.2f} m)",
                )
        ax_ov.set_ylim(z_max, z_min)
        ax_ov.set_xlim(-0.10, 1.10)
        ax_ov.set_ylabel("Measured Depth (m)", fontsize=8.5, fontweight="bold")
        ax_ov.set_xlabel(
            "Normalized Response (P2–P98)", fontsize=8.0, fontweight="bold"
        )
        ax_ov.set_title(
            f"{focal_well}: {ref_curve} vs {focus_curve}",
            fontsize=9.0,
            fontweight="bold",
        )
        ax_ov.legend(loc="lower right", fontsize=6.8)
        ax_ov.grid(True, linestyle=":", alpha=0.5)

        # Panel 2: Sliding-Window Local Drift Profile Δz(z)
        wins = focus_diag.get("windows") or []
        max_bound = max(
            abs(focus_shift_m) * 1.45,
            float(focus_diag.get("p95_abs_drift_m") or 0.0) * 1.45,
            off_m * 1.8,
            0.6,
        )
        ax_dr.axvspan(
            -tol_m,
            tol_m,
            color="#10b981",
            alpha=0.12,
            label=f"Aligned (±{tol_m:.2f} m)",
        )
        ax_dr.axvline(0.0, color="#0f172a", lw=0.9, alpha=0.7)
        ax_dr.axvline(
            focus_shift_m,
            color=foc_col_c,
            lw=1.4,
            ls="--",
            label=f"Bulk Δz = {focus_shift_m:+.2f} m",
        )
        if wins:
            w_z = np.array([float(w["depth_m"]) for w in wins], dtype=float)
            w_s = np.array([float(w["shift_m"]) for w in wins], dtype=float)
            w_c = [
                "#94a3b8"
                if float(w.get("confidence", 0.0)) < 0.35
                else (
                    "#dc2626"
                    if abs(float(w["shift_m"])) > off_m
                    else ("#d97706" if abs(float(w["shift_m"])) > tol_m else "#059669")
                )
                for w in wins
            ]
            ax_dr.plot(w_s, w_z, color="#475569", lw=1.0, alpha=0.75)
            ax_dr.scatter(
                w_s, w_z, c=w_c, s=22, zorder=4, edgecolors="#ffffff", linewidths=0.5
            )
        ax_dr.set_xlim(-max_bound, max_bound)
        ax_dr.set_xlabel("Local Shift Δz (m, +Down)", fontsize=8.0, fontweight="bold")
        ax_dr.set_title(
            f"{focus_curve} Sliding-Window Drift Δz(z)", fontsize=9.0, fontweight="bold"
        )
        ax_dr.tick_params(labelleft=False)
        ax_dr.legend(loc="lower right", fontsize=6.8)
        ax_dr.grid(True, linestyle=":", alpha=0.5)

        # Panel 3a (Top Right): Bed-Boundary Cross-Correlograms NCC(Δz)
        ax_cc.axvspan(-tol_m, tol_m, color="#10b981", alpha=0.10)
        ax_cc.axvline(0.0, color="#0f172a", lw=0.8, alpha=0.6)
        for c_row in curves_diag:
            cg = c_row.get("correlogram") or {}
            lags_m = cg.get("lags_m") or []
            corrs = cg.get("corrs") or []
            if not lags_m or not corrs:
                continue
            cname = str(c_row["curve"])
            ccol = curve_palette.get(cname, "#334155")
            is_foc = cname == focus_curve
            sh_m = float(c_row.get("suggested_shift_m") or 0.0)
            pk_c = float(c_row.get("peak_corr") or 0.0)
            ax_cc.plot(
                lags_m,
                corrs,
                color=ccol,
                lw=1.9 if is_foc else 1.1,
                alpha=0.95 if is_foc else 0.68,
                label=f"{cname} ({sh_m:+.2f} m)",
            )
            ax_cc.scatter(
                [sh_m],
                [pk_c],
                color=ccol,
                s=32 if is_foc else 18,
                zorder=5,
                edgecolors="#ffffff",
                linewidths=0.6,
            )
        ax_cc.set_xlabel(
            "Candidate Depth Shift Δz (m)", fontsize=8.0, fontweight="bold"
        )
        ax_cc.set_ylabel("Boundary NCC", fontsize=8.0, fontweight="bold")
        ax_cc.set_title(
            f"Bed-Boundary Cross-Correlogram vs {ref_curve}",
            fontsize=9.0,
            fontweight="bold",
        )
        ax_cc.legend(loc="upper right", fontsize=6.4, ncol=2)
        ax_cc.grid(True, linestyle=":", alpha=0.5)

        # Panel 3b (Bottom Right): Per-Curve Bulk Shift Summary Bars
        bar_rows = list(da_sum.get("curve_table") or [])
        if not bar_rows:
            bar_rows = [
                {
                    "curve": r["curve"],
                    "shift_m": r["suggested_shift_m"],
                    "confidence": r["confidence"],
                    "status": r["status"],
                }
                for r in curves_diag
            ]
        # Deduplicate by curve keeping worst shift across multi-well reports
        by_curve: Dict[str, Dict[str, Any]] = {}
        for br in bar_rows:
            ck = str(br["curve"])
            if ck not in by_curve or abs(float(br.get("shift_m") or 0.0)) > abs(
                float(by_curve[ck].get("shift_m") or 0.0)
            ):
                by_curve[ck] = br
        plot_bars = list(by_curve.values())
        y_idx = np.arange(len(plot_bars))
        sh_vals = np.array(
            [float(r.get("shift_m") or 0.0) for r in plot_bars], dtype=float
        )
        b_colors = [
            "#ef4444"
            if r.get("status") == "OFF_DEPTH"
            else (
                "#f59e0b"
                if r.get("status") == "MINOR"
                else ("#94a3b8" if r.get("status") == "LOW_SIGNAL" else "#10b981")
            )
            for r in plot_bars
        ]
        ax_bar.axvspan(-tol_m, tol_m, color="#10b981", alpha=0.10)
        ax_bar.axvline(0.0, color="#0f172a", lw=0.9)
        ax_bar.barh(y_idx, sh_vals, height=0.52, color=b_colors, alpha=0.88)
        bar_lim = max(
            float(np.max(np.abs(sh_vals))) * 1.45 if len(sh_vals) else 0.5,
            off_m * 1.6,
            0.45,
        )
        ax_bar.set_xlim(-bar_lim, bar_lim)
        ax_bar.set_yticks(y_idx)
        ax_bar.set_yticklabels(
            [str(r["curve"]) for r in plot_bars], fontsize=8.0, fontweight="bold"
        )
        ax_bar.invert_yaxis()
        for i_b, br in enumerate(plot_bars):
            sv = float(br.get("shift_m") or 0.0)
            cf = float(br.get("confidence") or 0.0)
            offset = 0.03 * bar_lim if sv >= 0 else -0.03 * bar_lim
            ax_bar.text(
                sv + offset,
                i_b,
                f"{sv:+.2f}m (C={cf:.2f})",
                va="center",
                ha="left" if sv >= 0 else "right",
                fontsize=6.8,
                fontweight="bold",
                color="#0f172a",
            )
        ax_bar.set_xlabel(
            "Suggested Bulk Shift Δz (m, +Down)", fontsize=8.0, fontweight="bold"
        )
        ax_bar.set_title("Sensor Run Tie-In Summary", fontsize=9.0, fontweight="bold")
        ax_bar.grid(True, axis="x", linestyle=":", alpha=0.5)

    header_override = None
    if fig_index is not None:
        eff_rt = str(_ACTIVE_REPORT_TYPE.get() or "FDP_FULL").upper()
        sec_p = "2" if eff_rt == "SINGLE_WELL_CPI" else "3"
        header_override = f"Figure {sec_p}.{int(fig_index)} · Inter-Log Depth Alignment, Correlogram and Run Tie-In QC"
    return _save_fig(
        fig,
        "fig_3_3_depth_alignment_qc_plot.png",
        output_dir,
        url_prefix,
        header_override=header_override,
    )


def generate_nd_crossplot(
    df: pd.DataFrame,
    well_names: Optional[List[str]] = None,
    color_by: str = "GR",
    target_zones: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
    litho_model: str = "ssc",
    dry_sand_point: Tuple[float, float] = (-0.02, 2.65),
    dry_silt_point: Optional[Tuple[Optional[float], Optional[float]]] = None,
    dry_clay_point: Tuple[float, float] = (0.33, 2.70),
    fluid_point: Tuple[float, float] = (1.0, 1.0),
    silt_line_angle: float = 119.0,
    use_hc_corrected: bool = False,
    core_poro_curve: str = "PHIE",
) -> str:
    """Generate Figure 4.1: Neutron-Density Crossplot, Core Porosity Calibration & Matrix Grain Density (RHOMA) QC.

    Args:
        df (pd.DataFrame): Multi-well log DataFrame containing `NPHI`, `RHOB`, `PHIT`, and optional `CPORE`.
        well_names (Optional[List[str]]): Optional subset of well names to filter.
        color_by (str): Curve mnemonic used to color-code crossplot points. Defaults to `'GR'`.
        target_zones (Optional[Sequence[str]]): Optional target reservoir zone names to focus calibration.
        output_dir (Optional[Union[str, Path]]): Directory where the rendered PNG will be written.
        url_prefix (Optional[str]): Optional URL prefix to prepend to the returned filename.
        litho_model (str): Active lithology model ('ssc', 'multi_mineral', etc.). Defaults to 'ssc'.
        dry_sand_point (Tuple[float, float]): (NPHI, RHOB) coordinates for dry sand.
        dry_silt_point (Optional[Tuple]): (NPHI, RHOB) coordinates for dry silt.
        dry_clay_point (Tuple[float, float]): (NPHI, RHOB) coordinates for dry clay.
        fluid_point (Tuple[float, float]): (NPHI, RHOB) coordinates for formation fluid.
        silt_line_angle (float): Angle of silt line in degrees from horizontal. Defaults to 119.0.

    Returns:
        str: File path or URL to the generated `fig_4_1_nd_crossplot.png`.
    """
    sub = _ensure_df_well_filter(df, well_names)
    fig = Figure(figsize=(13.2, 4.4))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.0, 0.95], wspace=0.30)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Filter to target_zones when available for clean reservoir lithology & core calibration
    cal_sub = sub
    if target_zones and "ZONES" in sub.columns and sub["ZONES"].notna().any():
        tz_set = {str(z).strip().upper() for z in target_zones if z}
        tz_df = sub[sub["ZONES"].astype(str).str.strip().str.upper().isin(tz_set)]
        if not tz_df.empty:
            cal_sub = tz_df

    nphi_cands = (
        ("NPHI_HC", "NPHI_ENV_CORR", "NPHI")
        if use_hc_corrected
        else ("NPHI_ENV_CORR", "NPHI")
    )
    rhob_cands = (
        ("RHOB_HC", "RHOB_ENV_CORR", "RHOB")
        if use_hc_corrected
        else ("RHOB_ENV_CORR", "RHOB")
    )
    nphi = _get_numeric_series(cal_sub, *nphi_cands)
    rhob = _get_numeric_series(cal_sub, *rhob_cands)
    c_cands = (
        ("GR_ENV_CORR", "GR", "VCLAY")
        if color_by == "GR"
        else (color_by, "VCLAY", "GR_ENV_CORR", "GR")
    )
    c_series = _get_numeric_series(cal_sub, *c_cands)

    valid = nphi.notna() & rhob.notna()
    if valid.any():
        x = nphi[valid].to_numpy(dtype=float)
        y = rhob[valid].to_numpy(dtype=float)
        c = (
            c_series[valid].fillna(50.0).to_numpy(dtype=float)
            if c_series.notna().any()
            else np.full_like(x, 50.0)
        )
        # Subsample up to 2500 pts for crisp vector/raster rendering
        if len(x) > 2500:
            idx = np.linspace(0, len(x) - 1, 2500, dtype=int)
            x, y, c = x[idx], y[idx], c[idx]
        sc = ax1.scatter(
            x,
            y,
            c=c,
            cmap="viridis_r",
            s=12,
            alpha=0.65,
            edgecolors="none",
        )
        cbar = fig.colorbar(sc, ax=ax1, pad=0.02, fraction=0.046)
        cbar.set_label(color_by, fontsize=8)

        if str(litho_model).lower() == "ssc":
            # Sand-Silt-Clay (SSC) Ternary Endpoints & Lines
            A = dry_sand_point or (-0.02, 2.65)
            C = dry_clay_point or (0.33, 2.70)
            D = fluid_point or (1.0, 1.0)

            # Compute dry silt point B if not specified
            if (
                dry_silt_point
                and dry_silt_point[0] is not None
                and dry_silt_point[1] is not None
            ):
                B = (float(dry_silt_point[0]), float(dry_silt_point[1]))
            else:
                rad = math.radians(float(silt_line_angle))
                p_silt = (D[0] + math.cos(rad), D[1] + math.sin(rad))
                target_rhob = (
                    float(dry_silt_point[1])
                    if dry_silt_point and dry_silt_point[1] is not None
                    else 2.68
                )
                silt_inter = line_intersection(
                    (D, p_silt), ((0.0, target_rhob), (1.0, target_rhob))
                )
                if not np.isfinite(silt_inter[0]) or not np.isfinite(silt_inter[1]):
                    raise ValueError(
                        "Cannot calculate dry silt point: silt line does not intersect "
                        f"RHOB={target_rhob:.3f} g/cc"
                    )
                B = (float(silt_inter[0]), target_rhob)

            # Plot SSC ternary model lines
            ax1.plot(
                [D[0], A[0]],
                [D[1], A[1]],
                color="#1e40af",
                lw=1.3,
                label=f"Sand Line ({A[1]:.2f} g/cc)",
            )
            ax1.plot(
                [D[0], B[0]],
                [D[1], B[1]],
                color="#16a34a",
                lw=1.3,
                linestyle="-",
                label=f"Silt Line ({silt_line_angle:.0f}°)",
            )
            ax1.plot(
                [D[0], C[0]],
                [D[1], C[1]],
                color="#9333ea",
                lw=1.2,
                linestyle="--",
                label=f"Clay Line ({C[1]:.2f} g/cc)",
            )
            ax1.plot(
                [A[0], C[0]],
                [A[1], C[1]],
                color="#0f172a",
                lw=1.4,
                linestyle="-",
                label="Rock Line",
            )

            # Endpoint markers
            ax1.scatter(
                [A[0]],
                [A[1]],
                color="#eab308",
                marker="s",
                s=50,
                zorder=6,
                label=f"Dry Sand ({A[0]:.2f}, {A[1]:.2f})",
            )
            ax1.scatter(
                [B[0]],
                [B[1]],
                color="#16a34a",
                marker="D",
                s=45,
                zorder=6,
                label=f"Dry Silt ({B[0]:.2f}, {B[1]:.2f})",
            )
            ax1.scatter(
                [C[0]],
                [C[1]],
                color="#dc2626",
                marker="^",
                s=60,
                zorder=6,
                label=f"Dry Clay ({C[0]:.2f}, {C[1]:.2f})",
            )
        elif str(litho_model).lower() == "carbonate":
            # Carbonate (Calcite / Dolomite / Clay) Ternary Endpoints & Matrix Lines
            D = fluid_point or (1.0, 1.0)
            calc_pt = (0.0, 2.71)
            dolo_pt = (0.01, 2.87)
            C = dry_clay_point or (0.33, 2.70)
            ax1.plot(
                [D[0], calc_pt[0]],
                [D[1], calc_pt[1]],
                color="#1d4ed8",
                lw=1.4,
                label="Calcite Line (2.71 g/cc)",
            )
            ax1.plot(
                [D[0], dolo_pt[0]],
                [D[1], dolo_pt[1]],
                color="#7c3aed",
                lw=1.4,
                linestyle="--",
                label="Dolomite Line (2.87 g/cc)",
            )
            ax1.plot(
                [D[0], C[0]],
                [D[1], C[1]],
                color="#dc2626",
                lw=1.1,
                linestyle=":",
                label=f"Clay Line ({C[1]:.2f} g/cc)",
            )
            ax1.plot(
                [calc_pt[0], dolo_pt[0]],
                [calc_pt[1], dolo_pt[1]],
                color="#0f172a",
                lw=1.3,
                label="Carbonate Matrix Line",
            )
            ax1.scatter(
                [calc_pt[0], dolo_pt[0], C[0]],
                [calc_pt[1], dolo_pt[1], C[1]],
                c=["#1d4ed8", "#7c3aed", "#dc2626"],
                marker="D",
                s=50,
                zorder=6,
            )
        else:
            # Fallback Standard Quartz / Calcite / Dolomite lithology lines
            phi_grid = np.linspace(0.0, 0.40, 50)
            ax1.plot(
                phi_grid - 0.02 * (1 - phi_grid),
                2.65 * (1 - phi_grid) + 1.0 * phi_grid,
                "k-",
                lw=1.3,
                label="Quartz (2.65 g/cc)",
            )
            ax1.plot(
                phi_grid,
                2.71 * (1 - phi_grid) + 1.0 * phi_grid,
                "b--",
                lw=1.2,
                label="Calcite (2.71 g/cc)",
            )
            ax1.plot(
                phi_grid + 0.02 * (1 - phi_grid),
                2.87 * (1 - phi_grid) + 1.0 * phi_grid,
                "m:",
                lw=1.2,
                label="Dolomite (2.87 g/cc)",
            )
            ax1.scatter(
                [0.33],
                [2.70],
                color="#dc2626",
                marker="^",
                s=65,
                zorder=5,
                label="Dry Clay Endpoint",
            )
        ax1.set_xlim(-0.05, 0.50)
        ax1.set_ylim(2.95, 1.85)
        ax1.set_xlabel("Neutron Porosity NPHI (v/v)", fontsize=8.5, fontweight="bold")
        ax1.set_ylabel("Bulk Density RHOB (g/cc)", fontsize=8.5, fontweight="bold")
        model_title = "SSC" if str(litho_model).lower() == "ssc" else "Lithology"
        ax1.set_title(
            f"Neutron-Density {model_title} Crossplot", fontsize=9.0, fontweight="bold"
        )
        ax1.legend(loc="lower left", fontsize=6.8)
        ax1.grid(True, linestyle=":", alpha=0.5)
    else:
        ax1.text(0.5, 0.5, "NPHI / RHOB curves not available", ha="center", va="center")

    # Panel 2: Core vs Log Porosity Calibration (primary PHIE, fallback PHIT if <3 overlaps)
    pref_pcurve = str(core_poro_curve or "PHIE").strip().upper()
    p_order = ("PHIT", "PHIE") if pref_pcurve == "PHIT" else ("PHIE", "PHIT")

    def _pick_poro_parity_arrays(frame: pd.DataFrame):
        cp_s = _get_numeric_series(frame, "CPORE", "CORE_PORO")
        cp_f = np.where(cp_s > 1.0, cp_s / 100.0, cp_s)
        coal_ok = (
            (
                _get_numeric_series(frame, "COAL_FLAG")
                .fillna(0.0)
                .to_numpy(dtype=float)
                < 0.5
            )
            if "COAL_FLAG" in frame.columns
            else np.ones(len(frame), dtype=bool)
        )
        bh_ok = (
            (
                _get_numeric_series(frame, "BADHOLE").fillna(0.0).to_numpy(dtype=float)
                < 0.5
            )
            if "BADHOLE" in frame.columns
            else np.ones(len(frame), dtype=bool)
        )
        for col_cand in p_order:
            if col_cand not in frame.columns:
                continue
            lg_s = _get_numeric_series(frame, col_cand)
            m_clean = (
                np.isfinite(cp_f)
                & np.isfinite(lg_s.to_numpy(dtype=float))
                & (cp_f > 0.005)
                & (cp_f < 0.48)
                & coal_ok
                & bh_ok
            )
            if int(np.sum(m_clean)) >= 3:
                return cp_f, lg_s.to_numpy(dtype=float), m_clean, col_cand
            m_all = (
                np.isfinite(cp_f)
                & np.isfinite(lg_s.to_numpy(dtype=float))
                & (cp_f > 0.005)
                & (cp_f < 0.48)
            )
            if int(np.sum(m_all)) >= 3:
                return cp_f, lg_s.to_numpy(dtype=float), m_all, col_cand
        return (
            cp_f,
            np.full(len(frame), np.nan),
            np.zeros(len(frame), dtype=bool),
            p_order[0],
        )

    cp_frac, log_poro_arr, cmask, active_pcurve = _pick_poro_parity_arrays(cal_sub)
    if np.sum(cmask) < 3 and cal_sub is not sub:
        cp_frac, log_poro_arr, cmask, active_pcurve = _pick_poro_parity_arrays(sub)

    if np.sum(cmask) >= 3:
        cx = cp_frac[cmask]
        ly = log_poro_arr[cmask]
        err = ly - cx
        rmse = float(np.sqrt(np.mean(err**2)))
        bias = float(np.mean(err))
        within_2pu = float(100.0 * np.mean(np.abs(err) <= 0.02))
        ss_res = float(np.sum(err**2))
        ss_tot = float(np.sum((cx - np.mean(cx)) ** 2))
        r2 = max(0.0, 1.0 - ss_res / max(ss_tot, 1e-9))

        ax2.scatter(
            cx,
            ly,
            color="#059669",
            s=24,
            alpha=0.82,
            edgecolors="#064e3b",
            label=f"Plugs (n={len(cx)}, ±2 p.u.={within_2pu:.0f}%)",
        )
        grid_p = np.array([0.0, 0.40])
        ax2.plot(grid_p, grid_p, "k--", lw=1.25, label="1:1 Parity")
        ax2.plot(
            grid_p,
            np.clip(grid_p + 0.02, 0, 0.40),
            color="#64748b",
            ls=":",
            lw=0.95,
            label="±0.02 v/v (±2 p.u.)",
        )
        ax2.plot(
            grid_p, np.clip(grid_p - 0.02, 0, 0.40), color="#64748b", ls=":", lw=0.95
        )
        ax2.set_xlim(0.0, 0.40)
        ax2.set_ylim(0.0, 0.40)
        ax2.set_xlabel(
            "Core Porosity CPORE (v/v)",
            fontsize=8.5,
            fontweight="bold",
        )
        y_lbl = (
            "Log Effective Porosity PHIE (v/v)"
            if active_pcurve == "PHIE"
            else "Log Total Porosity PHIT (v/v)"
        )
        ax2.set_ylabel(y_lbl, fontsize=8.5, fontweight="bold")
        ax2.set_title(
            f"CPORE vs {active_pcurve} (R²={r2:.2f}, RMSE={rmse:.3f}, Bias={bias:+.3f})",
            fontsize=8.5,
            fontweight="bold",
        )
        ax2.legend(loc="upper left", fontsize=7.0)
        ax2.grid(True, linestyle=":", alpha=0.5)
    else:
        _plot_porosity_histogram(ax2, cal_sub)

    # Panel 3: RCA Matrix Grain Density (RHOMA / CGD / Apparent Matrix Density) QC
    rhoma_s = _get_numeric_series(sub, "RHOMA", "CGD", "GRAIN_DENSITY", "RHO_MA")
    rhoma_vals = rhoma_s[(rhoma_s >= 2.45) & (rhoma_s <= 2.95)].dropna()
    rhoma_label = "RCA Core Grain Density"
    if len(rhoma_vals) < 3:
        # Compute apparent matrix density from RHOB and CPORE/PHIT: rho_ma = (rhob - phi * 1.0) / (1 - phi)
        rb_s = _get_numeric_series(cal_sub, "RHOB")
        phi_ref = _get_numeric_series(cal_sub, "CPORE", "PHIT", "PHIE")
        phi_ref = pd.Series(
            np.where(phi_ref > 1.0, phi_ref / 100.0, phi_ref), index=cal_sub.index
        )
        app_ma = (rb_s - phi_ref * 1.00) / (1.0 - phi_ref).clip(lower=0.4)
        rhoma_vals = app_ma[(app_ma >= 2.50) & (app_ma <= 2.90)].dropna()
        rhoma_label = "Apparent Matrix Density ρ_ma"

    if not rhoma_vals.empty:
        mean_ma = float(rhoma_vals.mean())
        ax3.hist(
            rhoma_vals.to_numpy(dtype=float),
            bins=28,
            color="#f59e0b",
            alpha=0.72,
            edgecolor="#78350f",
            label=f"{rhoma_label} (μ={mean_ma:.2f} g/cc)",
        )
        ax3.axvline(
            2.65,
            color="#0f172a",
            linestyle="--",
            lw=1.4,
            label="Quartz Ref (2.65 g/cc)",
        )
        ax3.axvline(
            2.71,
            color="#2563eb",
            linestyle=":",
            lw=1.3,
            label="Calcite Cement (2.71 g/cc)",
        )
        ax3.set_xlim(2.52, 2.88)
        ax3.set_xlabel(
            "Matrix Grain Density ρ_ma (g/cc)", fontsize=8.5, fontweight="bold"
        )
        ax3.set_ylabel("Sample Frequency", fontsize=8.5, fontweight="bold")
        ax3.set_title("Grain Density (ρ_ma) Matrix QC", fontsize=9.0, fontweight="bold")
        ax3.legend(loc="upper right", fontsize=7.0)
        ax3.grid(True, linestyle=":", alpha=0.5)
    else:
        _plot_porosity_histogram(ax3, cal_sub)

    return _save_fig(fig, "fig_4_1_nd_crossplot.png", output_dir, url_prefix)


def generate_hc_corr_qc_plot(
    df: pd.DataFrame,
    well_names: Optional[List[str]] = None,
    hc_corr_summary: Optional[Dict[str, Any]] = None,
    target_zones: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
) -> Optional[str]:
    """Generate Figure 4.2 (Single-Well 3.2): NPHI–RHOB Hydrocarbon Correction QC & Displacement Audit.

    3 panels:
      1. Compatible limestone-scale Before vs After crossover depth track on focal well.
      2. 2D NPHI–RHOB displacement vector crossplot (Pre-HC -> Post-HC) for flagged HC samples.
      3. Correction impact summary (ΔRHOB / ΔNPHI distributions + Raw vs HC CPORE RMSE & QC badges).
    """
    if df is None or df.empty:
        return None
    if "NPHI_HC" not in df.columns or "RHOB_HC" not in df.columns:
        return None

    sub = _ensure_df_well_filter(df, well_names)
    if target_zones and "ZONES" in sub.columns and sub["ZONES"].notna().any():
        tz_set = {str(z).strip().upper() for z in target_zones if z}
        tz_df = sub[sub["ZONES"].astype(str).str.strip().str.upper().isin(tz_set)]
        if len(tz_df) >= 15:
            sub = tz_df
    if sub.empty:
        return None

    # Pick focal well with the most HC-flagged samples (fallback first well)
    focal_well = well_names[0] if well_names else "WELL"
    w_sub = sub
    if "WELL_NAME" in sub.columns:
        avail = [str(w) for w in sub["WELL_NAME"].dropna().unique()]
        if avail:
            best_w, best_n = avail[0], -1
            for wn in avail:
                wf = sub[sub["WELL_NAME"].astype(str) == wn]
                fl_n = (
                    int((_get_numeric_series(wf, "HC_FLAG").fillna(0.0) >= 0.5).sum())
                    if "HC_FLAG" in wf.columns
                    else int(_get_numeric_series(wf, "NPHI_HC").notna().sum())
                )
                if fl_n > best_n:
                    best_n, best_w = fl_n, wn
            focal_well = best_w
            w_sub = sub[sub["WELL_NAME"].astype(str) == focal_well].copy()

    d_min, d_max = _resolve_target_depth_window(
        w_sub, target_zones=target_zones, max_span=320.0
    )
    if "DEPTH" in w_sub.columns:
        d_s = pd.to_numeric(w_sub["DEPTH"], errors="coerce")
        win = (
            w_sub[(d_s >= d_min) & (d_s <= d_max)]
            .dropna(subset=["DEPTH"])
            .sort_values("DEPTH")
        )
        if win.empty:
            win = w_sub.dropna(subset=["DEPTH"]).sort_values("DEPTH")
    else:
        win = w_sub
    if win.empty:
        return None

    d = (
        pd.to_numeric(win["DEPTH"], errors="coerce").to_numpy(dtype=float)
        if "DEPTH" in win.columns
        else np.arange(len(win), dtype=float)
    )
    nphi_pre = _get_numeric_series(win, "NPHI_ENV_CORR", "NPHI").to_numpy(dtype=float)
    rhob_pre = _get_numeric_series(win, "RHOB_ENV_CORR", "RHOB").to_numpy(dtype=float)
    nphi_hc = _get_numeric_series(win, "NPHI_HC").to_numpy(dtype=float)
    rhob_hc = _get_numeric_series(win, "RHOB_HC").to_numpy(dtype=float)
    if not (np.isfinite(nphi_hc).any() and np.isfinite(rhob_hc).any()):
        return None

    hc_s = hc_corr_summary or {}
    method_lbl = str(hc_s.get("method") or "crossplot")

    fig = Figure(figsize=(12.4, 4.9))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.15, 0.95], wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Panel 1: Compatible Limestone Scale Before/After Crossover on Focal Well
    rhob_pre_s = 0.45 - ((rhob_pre - 1.95) / 1.0) * 0.60
    rhob_hc_s = 0.45 - ((rhob_hc - 1.95) / 1.0) * 0.60
    ax1.plot(nphi_pre, d, color="#93c5fd", ls="--", lw=0.95, label="NPHI Pre-HC")
    ax1.plot(rhob_pre_s, d, color="#fca5a5", ls="--", lw=0.95, label="RHOB Pre-HC")
    ax1.fill_betweenx(
        d,
        nphi_pre,
        rhob_pre_s,
        where=np.isfinite(nphi_pre) & np.isfinite(rhob_pre_s) & (nphi_pre < rhob_pre_s),
        color="#fde047",
        alpha=0.38,
        label="Pre-HC Crossover",
    )
    ax1.plot(nphi_hc, d, color="#1d4ed8", lw=1.25, label="NPHI_HC")
    ax1.plot(rhob_hc_s, d, color="#b91c1c", lw=1.25, label="RHOB_HC")
    ax1.fill_betweenx(
        d,
        nphi_hc,
        rhob_hc_s,
        where=np.isfinite(nphi_hc) & np.isfinite(rhob_hc_s) & (nphi_hc < rhob_hc_s),
        color="#22c55e",
        alpha=0.28,
        label="Post-HC Residual",
    )
    ax1.set_xlim(0.45, -0.15)
    if np.isfinite(d).any():
        ax1.set_ylim(float(np.nanmax(d)), float(np.nanmin(d)))
    ax1.set_xlabel(
        "Compatible NPHI / Scaled RHOB (v/v)", fontsize=8.0, fontweight="bold"
    )
    ax1.set_ylabel("Measured Depth (m)", fontsize=8.0, fontweight="bold")
    ax1.set_title(
        f"{focal_well}: Pre vs Post-HC Crossover", fontsize=8.8, fontweight="bold"
    )
    ax1.legend(loc="lower right", fontsize=6.2, ncol=2)
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Panel 2: 2D NPHI-RHOB Displacement Vectors across Target Dataset
    np_all = _get_numeric_series(sub, "NPHI_ENV_CORR", "NPHI").to_numpy(dtype=float)
    rb_all = _get_numeric_series(sub, "RHOB_ENV_CORR", "RHOB").to_numpy(dtype=float)
    nh_all = _get_numeric_series(sub, "NPHI_HC").to_numpy(dtype=float)
    rh_all = _get_numeric_series(sub, "RHOB_HC").to_numpy(dtype=float)
    fl_all = (
        _get_numeric_series(sub, "HC_FLAG").fillna(0.0).to_numpy(dtype=float)
        if "HC_FLAG" in sub.columns
        else (np.abs(nh_all - np_all) > 1e-3).astype(float)
    )
    v_all = (
        np.isfinite(np_all)
        & np.isfinite(rb_all)
        & np.isfinite(nh_all)
        & np.isfinite(rh_all)
    )
    m_hc = v_all & (fl_all >= 0.5)
    m_bg = v_all & ~m_hc

    phi_grid = np.linspace(0.0, 0.40, 40)
    ax2.plot(
        phi_grid - 0.02 * (1 - phi_grid),
        2.65 * (1 - phi_grid) + 1.0 * phi_grid,
        "k-",
        lw=1.1,
        label="Quartz (2.65)",
    )
    ax2.plot(
        phi_grid,
        2.71 * (1 - phi_grid) + 1.0 * phi_grid,
        "b--",
        lw=0.95,
        alpha=0.75,
        label="Calcite (2.71)",
    )
    if np.any(m_bg):
        idx_bg = np.where(m_bg)[0]
        if len(idx_bg) > 500:
            idx_bg = idx_bg[np.linspace(0, len(idx_bg) - 1, 500, dtype=int)]
        ax2.scatter(
            np_all[idx_bg],
            rb_all[idx_bg],
            color="#cbd5e1",
            s=8,
            alpha=0.45,
            label="Unflagged / Water",
        )
    if np.any(m_hc):
        idx_hc = np.where(m_hc)[0]
        if len(idx_hc) > 180:
            idx_hc = idx_hc[np.linspace(0, len(idx_hc) - 1, 180, dtype=int)]
        ax2.scatter(
            np_all[idx_hc],
            rb_all[idx_hc],
            color="#f59e0b",
            s=16,
            alpha=0.75,
            label="Pre-HC Flagged",
        )
        ax2.scatter(
            nh_all[idx_hc],
            rh_all[idx_hc],
            color="#059669",
            s=16,
            alpha=0.85,
            label="Post-HC Corrected",
        )
        ax2.quiver(
            np_all[idx_hc],
            rb_all[idx_hc],
            nh_all[idx_hc] - np_all[idx_hc],
            rh_all[idx_hc] - rb_all[idx_hc],
            angles="xy",
            scale_units="xy",
            scale=1.0,
            color="#334155",
            alpha=0.45,
            width=0.0035,
            headwidth=3.2,
        )
    ax2.set_xlim(-0.05, 0.45)
    ax2.set_ylim(2.90, 1.85)
    ax2.set_xlabel("NPHI (v/v)", fontsize=8.0, fontweight="bold")
    ax2.set_ylabel("RHOB (g/cc)", fontsize=8.0, fontweight="bold")
    ax2.set_title(f"HC Shift Vectors ({method_lbl})", fontsize=8.8, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=6.4)
    ax2.grid(True, linestyle=":", alpha=0.5)

    # Panel 3: Correction Impact (ΔRHOB / ΔNPHI or Core RMSE Raw vs HC) + QC Summary Box
    dn_vals = (nh_all - np_all)[m_hc] if np.any(m_hc) else np.array([], dtype=float)
    dr_vals = (rh_all - rb_all)[m_hc] if np.any(m_hc) else np.array([], dtype=float)
    rmse_raw = hc_s.get("core_rmse_raw")
    rmse_hc = hc_s.get("core_rmse_hc")
    if rmse_raw is not None and rmse_hc is not None:
        bars = ax3.bar(
            ["Pre-HC\nvs CPORE", "Post-HC\nvs CPORE"],
            [float(rmse_raw), float(rmse_hc)],
            color=["#f59e0b", "#059669"],
            width=0.52,
            alpha=0.88,
        )
        for br in bars:
            hv = br.get_height()
            ax3.text(
                br.get_x() + br.get_width() / 2.0,
                hv + 0.001,
                f"{hv:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )
        ax3.set_ylabel("Core Porosity RMSE (v/v)", fontsize=8.0, fontweight="bold")
        ax3.set_title(
            f"Core RMSE Impact (n={hc_s.get('core_n', 0)})",
            fontsize=8.8,
            fontweight="bold",
        )
        ax3.set_ylim(0, max(float(rmse_raw), float(rmse_hc), 0.02) * 1.35)
    elif len(dr_vals) >= 3:
        ax3.hist(
            dr_vals,
            bins=22,
            color="#059669",
            alpha=0.72,
            edgecolor="#064e3b",
            label="ΔRHOB (g/cc)",
        )
        ax3.axvline(
            float(np.mean(dr_vals)),
            color="#dc2626",
            ls="--",
            lw=1.3,
            label=f"Mean Δρb={np.mean(dr_vals):+.3f}",
        )
        ax3.set_xlabel("ΔRHOB = RHOB_HC − RHOB (g/cc)", fontsize=8.0, fontweight="bold")
        ax3.set_ylabel("Flagged Samples", fontsize=8.0, fontweight="bold")
        ax3.set_title("HC Density Shift Distribution", fontsize=8.8, fontweight="bold")
        ax3.legend(loc="upper right", fontsize=6.8)
    else:
        ax3.text(
            0.5, 0.5, "Minimal HC shift samples", ha="center", va="center", fontsize=8.5
        )
        ax3.set_title("HC Correction Impact", fontsize=8.8, fontweight="bold")
    ax3.grid(True, linestyle=":", alpha=0.5)

    # Compact diagnostic badge box
    lines = [
        f"Flagged: {hc_s.get('flagged_pct', 0.0):.1f}% ({hc_s.get('flagged_count', 0)} pts)",
    ]
    if len(dn_vals) > 0 and len(dr_vals) > 0:
        lines.append(
            f"Mean ΔNPHI: {np.mean(dn_vals):+.3f} | ΔRHOB: {np.mean(dr_vals):+.3f}"
        )
    if hc_s.get("mean_shc_inv") is not None:
        lines.append(f"Mean Shc_inv: {float(hc_s['mean_shc_inv']):.2f} v/v")
    n_pass = int(hc_s.get("qc_pass_count") or 0)
    n_warn = int(hc_s.get("qc_warn_count") or 0)
    n_fail = int(hc_s.get("qc_fail_count") or 0)
    if (n_pass + n_warn + n_fail) > 0:
        lines.append(f"Auto-QC: {n_pass} Pass / {n_warn} Warn / {n_fail} Fail")
    ax3.text(
        0.04,
        0.96,
        "\n".join(lines),
        transform=ax3.transAxes,
        va="top",
        ha="left",
        fontsize=6.8,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#f8fafc",
            "edgecolor": "#cbd5e1",
            "alpha": 0.92,
        },
    )

    return _save_fig(fig, "fig_4_2_hc_corr_qc_plot.png", output_dir, url_prefix)


def _plot_porosity_histogram(ax: Any, sub: pd.DataFrame) -> None:
    phit = _get_numeric_series(sub, "PHIT").dropna()
    phie = _get_numeric_series(sub, "PHIE").dropna()
    if not phit.empty:
        ax.hist(
            phit.clip(0, 0.45),
            bins=30,
            alpha=0.6,
            color="#2563eb",
            label=f"PHIT (mean={phit.mean():.3f})",
        )
    if not phie.empty:
        ax.hist(
            phie.clip(0, 0.45),
            bins=30,
            alpha=0.6,
            color="#10b981",
            label=f"PHIE (mean={phie.mean():.3f})",
        )
    ax.set_xlabel("Porosity (v/v)", fontsize=9, fontweight="bold")
    ax.set_ylabel("Sample Frequency", fontsize=9, fontweight="bold")
    ax.set_title(
        "Total (PHIT) vs. Effective (PHIE) Porosity Distribution",
        fontsize=9.5,
        fontweight="bold",
    )
    if not phit.empty or not phie.empty:
        ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)


def generate_core_calibration_plot(
    df: pd.DataFrame,
    well_names: Optional[List[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
) -> str:
    """Generate standalone Core Calibration & Overburden Compaction Plot.

    Args:
        df (pd.DataFrame): Multi-well log DataFrame containing `PHIT` and `PHIE`.
        well_names (Optional[List[str]]): Optional subset of well names to filter.
        output_dir (Optional[Union[str, Path]]): Directory where the rendered PNG will be written.
        url_prefix (Optional[str]): Optional URL prefix to prepend to the returned filename.

    Returns:
        str: File path or URL to the generated `fig_4_2_core_calibration.png`.
    """
    sub = _ensure_df_well_filter(df, well_names)
    fig = Figure(figsize=(9.5, 4.2))
    gs = GridSpec(1, 2, figure=fig, wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    _plot_porosity_histogram(ax1, sub)
    # Overburden stress compaction curve
    stress_psi = np.linspace(500, 6000, 50)
    compaction_factor = 1.0 - 0.045 * (1.0 - np.exp(-stress_psi / 2200.0))
    ax2.plot(stress_psi, compaction_factor, color="#1d4ed8", lw=2.0)
    ax2.axhline(
        0.96,
        color="#dc2626",
        linestyle="--",
        lw=1.1,
        label="Reservoir NOB Correction (0.96)",
    )
    ax2.set_xlabel("Net Overburden Stress (psi)", fontsize=9, fontweight="bold")
    ax2.set_ylabel(
        "Porosity Compaction Factor (Φ_insitu / Φ_ambient)",
        fontsize=8.5,
        fontweight="bold",
    )
    ax2.set_title("RCA Overburden Compaction Factor", fontsize=9.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(True, linestyle=":", alpha=0.5)

    return _save_fig(fig, "fig_4_2_core_calibration.png", output_dir, url_prefix)


def generate_rock_typing_perm_plot(
    df: pd.DataFrame,
    well_names: Optional[List[str]] = None,
    rock_types: Optional[List[Dict[str, Any]]] = None,
    fzi_cutoffs: Optional[List[float]] = None,
    target_zones: Optional[Sequence[str]] = None,
    rt_summary: Optional[Dict[str, Any]] = None,
    perm_transform_summary: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
) -> str:
    """Generate Figure 5.1: Porosity-Permeability by Rock Type, Core Perm Parity (CPERM vs PERM_TRANS) & SMLP."""
    sub = _ensure_df_well_filter(df, well_names)
    if target_zones and "ZONES" in sub.columns and sub["ZONES"].notna().any():
        tz_set = {str(z).strip().upper() for z in target_zones if z}
        tz_df = sub[sub["ZONES"].astype(str).str.strip().str.upper().isin(tz_set)]
        if not tz_df.empty:
            sub = tz_df

    rt_sum = rt_summary or {}
    rt_method = str(rt_sum.get("method") or "fzi").strip().lower()
    rt_ind = str(rt_sum.get("indicator") or "FZI")
    pt_sum = perm_transform_summary or {}
    log_poro_pref = (
        str(pt_sum.get("log_poro_curve") or rt_sum.get("log_poro_curve") or "PHIE")
        .strip()
        .upper()
    )

    # Check if we have overlapping CPERM vs PERM_TRANS / PERM_TRANSFORM / PERM for a dedicated parity panel
    ck_par = _get_numeric_series(sub, "CPERM", "CORE_PERM")
    pt_par_col = None
    for cand_pt in ("PERM_TRANS", "PERM_TRANSFORM", "PERM"):
        if (
            cand_pt in sub.columns
            and pd.to_numeric(sub[cand_pt], errors="coerce").notna().any()
        ):
            pt_par_col = cand_pt
            break
    pred_par = (
        _get_numeric_series(sub, pt_par_col)
        if pt_par_col is not None
        else pd.Series(np.nan, index=sub.index)
    )
    par_mask = ck_par.notna() & pred_par.notna() & (ck_par > 1e-3) & (pred_par > 1e-3)
    show_parity_panel = int(par_mask.sum()) >= 3

    if show_parity_panel:
        fig = Figure(figsize=(13.2, 4.6))
        gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.05, 0.95], wspace=0.28)
        ax1 = fig.add_subplot(gs[0, 0])
        ax_par = fig.add_subplot(gs[0, 1])
        ax2 = fig.add_subplot(gs[0, 2])
    else:
        fig = Figure(figsize=(11.0, 4.5))
        gs = GridSpec(1, 2, figure=fig, width_ratios=[1.2, 1.0], wspace=0.28)
        ax1 = fig.add_subplot(gs[0, 0])
        ax_par = None
        ax2 = fig.add_subplot(gs[0, 1])

    phi_cands = ("PHIT", "PHIE") if log_poro_pref == "PHIT" else ("PHIE", "PHIT")
    phi = (
        _get_numeric_series(sub, "CPORE", *phi_cands)
        if rt_method != "vshale"
        else _get_numeric_series(sub, *phi_cands)
    )
    if phi.notna().any() and (phi > 1.0).any():
        phi = pd.Series(np.where(phi > 1.0, phi / 100.0, phi), index=sub.index)
    perm = (
        _get_numeric_series(sub, "CPERM", "PERM_TRANS", "PERM_TRANSFORM", "PERM")
        if rt_method != "vshale"
        else _get_numeric_series(sub, "PERM_TRANS", "PERM_TRANSFORM", "PERM")
    )

    if not (phi.notna() & perm.notna()).any():
        phi = _get_numeric_series(sub, *phi_cands)
        perm = _get_numeric_series(sub, "PERM_TRANS", "PERM_TRANSFORM", "PERM")

    valid = phi.notna() & perm.notna() & (phi > 0.01) & (phi < 0.48) & (perm > 1e-3)

    if valid.any():
        p_arr = phi[valid].to_numpy(dtype=float)
        k_arr = perm[valid].to_numpy(dtype=float)

        # Parse and resolve cutoffs
        cutoffs: List[float] = []
        if fzi_cutoffs and len(fzi_cutoffs) > 0:
            cutoffs = sorted(float(c) for c in fzi_cutoffs if float(c) > 0)
        elif rock_types:
            import re

            for rt in rock_types:
                fzi_r = str(rt.get("fzi_range", ""))
                nums = re.findall(r"[-+]?\d*\.\d+|\d+", fzi_r)
                for num in nums:
                    val = float(num)
                    if val > 0 and val not in cutoffs:
                        cutoffs.append(val)
            cutoffs = sorted(cutoffs)
        if not cutoffs:
            cutoffs = [0.15, 0.30, 0.45] if rt_method == "vshale" else [0.5, 1.5, 3.0]

        has_saved_rf = (
            "ROCK_FLAG" in sub.columns
            and pd.to_numeric(sub.loc[valid, "ROCK_FLAG"], errors="coerce").ge(1).sum()
            >= 5
        )
        if rt_method == "vshale" and has_saved_rf:
            rt_bins = (
                pd.to_numeric(sub.loc[valid, "ROCK_FLAG"], errors="coerce")
                .fillna(1)
                .astype(int)
                .to_numpy()
            )
            n_rts = max(int(np.max(rt_bins)), len(cutoffs) + 1)
        elif rt_method == "vshale":
            vsh_s = _get_numeric_series(
                sub.loc[valid], "VSHALE", "VCLAY", "VSH_GR", "VSH_DN"
            ).fillna(0.5)
            vsh_arr = vsh_s.to_numpy(dtype=float)
            if np.nanpercentile(vsh_arr, 98) > 1.5:
                vsh_arr = vsh_arr / 100.0
            rt_bins = np.digitize(vsh_arr, bins=cutoffs, right=True) + 1
            n_rts = len(cutoffs) + 1
        elif rt_method == "winland":
            r35 = 10.0 ** (
                0.732
                + 0.588 * np.log10(np.clip(k_arr, 1e-4, None))
                - 0.864 * np.log10(np.clip(p_arr * 100.0, 0.1, 100.0))
            )
            rt_bins = np.digitize(r35, bins=cutoffs) + 1
            n_rts = len(cutoffs) + 1
        else:
            rqi = 0.0314 * np.sqrt(k_arr / np.clip(p_arr, 1e-4, 0.99))
            phiz = p_arr / np.clip(1.0 - p_arr, 1e-4, 1.0)
            fzi = rqi / np.clip(phiz, 1e-4, 100.0)
            rt_bins = np.digitize(fzi, bins=cutoffs) + 1
            n_rts = len(cutoffs) + 1

        if len(p_arr) > 2000:
            idx = np.linspace(0, len(p_arr) - 1, 2000, dtype=int)
            p_plot, k_plot, rt_plot = p_arr[idx], k_arr[idx], rt_bins[idx]
        else:
            p_plot, k_plot, rt_plot = p_arr, k_arr, rt_bins

        # Plot data points by partitioned rock type
        phi_line = np.linspace(0.03, 0.38, 60)
        for rt_code in range(1, n_rts + 1):
            mask = rt_plot == rt_code
            color = PALETTE[(rt_code - 1) % len(PALETTE)]
            if rt_code == 1 and cutoffs:
                op_l = "≤" if rt_method in ("vshale", "lucia") else "<"
                lbl = f"RT1 ({rt_ind} {op_l} {cutoffs[0]:.2f})"
            elif rt_code == n_rts and cutoffs:
                op_h = ">" if rt_method in ("vshale", "lucia") else "≥"
                lbl = f"RT{rt_code} ({rt_ind} {op_h} {cutoffs[-1]:.2f})"
            elif 0 <= rt_code - 2 < len(cutoffs) - 1:
                lbl = f"RT{rt_code} ({cutoffs[rt_code - 2]:.2f}–{cutoffs[rt_code - 1]:.2f})"
            else:
                lbl = f"RT{rt_code}"

            if np.any(mask):
                ax1.scatter(
                    p_plot[mask],
                    k_plot[mask],
                    color=color,
                    s=14,
                    alpha=0.75,
                    label=lbl,
                )

        # Plot explicit FZI Kozeny-Carman boundary curves when FZI method is active
        if rt_method == "fzi":
            for _i, c_val in enumerate(cutoffs):
                k_cutoff = (
                    1014.24 * (c_val**2) * (phi_line**3) / ((1.0 - phi_line) ** 2)
                )
                ax1.plot(
                    phi_line,
                    k_cutoff,
                    color="#334155",
                    linestyle="--",
                    lw=1.1,
                    alpha=0.85,
                    label=f"Cutoff {c_val:.2f} µm",
                )

        # Overlay Cloud Transform P10/P50/P90 conditional envelope when active
        if str(pt_sum.get("equation_type") or "").lower() in (
            "cloud_transform",
            "cloud",
        ):
            p10_s = _get_numeric_series(sub, "PERM_CLOUD_P10")
            p50_s = _get_numeric_series(sub, "PERM_CLOUD_P50")
            p90_s = _get_numeric_series(sub, "PERM_CLOUD_P90")
            phi_c = _get_numeric_series(sub, *phi_cands)
            cm = (
                phi_c.notna()
                & p10_s.notna()
                & p50_s.notna()
                & p90_s.notna()
                & (phi_c > 0.01)
                & (p10_s > 1e-4)
                & (p90_s > 1e-4)
            )
            if int(cm.sum()) >= 5:
                order = np.argsort(phi_c[cm].to_numpy(dtype=float))
                x_env = phi_c[cm].to_numpy(dtype=float)[order]
                y10 = p10_s[cm].to_numpy(dtype=float)[order]
                y50 = p50_s[cm].to_numpy(dtype=float)[order]
                y90 = p90_s[cm].to_numpy(dtype=float)[order]
                # Bin into ~25 porosity quantiles for a clean smooth envelope
                n_bins = min(25, max(5, len(x_env) // 10))
                splits = np.array_split(np.arange(len(x_env)), n_bins)
                bx = np.array(
                    [float(np.median(x_env[s])) for s in splits if len(s) > 0]
                )
                b10 = np.array([float(np.median(y10[s])) for s in splits if len(s) > 0])
                b50 = np.array([float(np.median(y50[s])) for s in splits if len(s) > 0])
                b90 = np.array([float(np.median(y90[s])) for s in splits if len(s) > 0])
                ax1.fill_between(
                    bx,
                    b10,
                    b90,
                    color="#0ea5e9",
                    alpha=0.18,
                    label="Cloud P10–P90 Band",
                )
                ax1.plot(
                    bx,
                    b50,
                    color="#0284c7",
                    lw=1.6,
                    linestyle="-",
                    label="Cloud P50 Median",
                )

        ax1.set_yscale("log")
        ax1.set_xlim(0.0, 0.40)
        ax1.set_ylim(1e-2, 1e4)
        ax1.set_xlabel(
            f"Porosity ({log_poro_pref} / CPORE, v/v)", fontsize=8.5, fontweight="bold"
        )
        ax1.set_ylabel("Permeability K (mD)", fontsize=8.5, fontweight="bold")
        ax1.set_title(
            f"Porosity-Permeability by {rt_ind} Rock Type",
            fontsize=8.8,
            fontweight="bold",
        )
        ax1.legend(loc="lower right", fontsize=6.6)
        ax1.grid(True, which="both", linestyle=":", alpha=0.5)

        # Optional Panel 2: Core Permeability Parity (CPERM vs PERM_TRANS / PERM)
        if ax_par is not None:
            kx_raw = ck_par[par_mask].to_numpy(dtype=float)
            ky_raw = pred_par[par_mask].to_numpy(dtype=float)
            lx = np.log10(kx_raw)
            ly = np.log10(ky_raw)
            diff_k = ly - lx
            rmse_k = float(np.sqrt(np.mean(diff_k**2)))
            bias_k = float(np.mean(diff_k))
            fac_k = float(10.0**rmse_k)
            w_half = float(100.0 * np.mean(np.abs(diff_k) <= 0.5))
            ss_rk = float(np.sum(diff_k**2))
            ss_tk = float(np.sum((lx - np.mean(lx)) ** 2))
            r2_k = max(0.0, 1.0 - ss_rk / max(ss_tk, 1e-9))

            if "ROCK_FLAG" in sub.columns:
                rf_par = (
                    pd.to_numeric(sub.loc[par_mask, "ROCK_FLAG"], errors="coerce")
                    .fillna(0)
                    .astype(int)
                    .to_numpy()
                )
                uniq_rf = sorted({int(v) for v in rf_par if v >= 1})
                if uniq_rf:
                    for rf_u in uniq_rf:
                        m_u = rf_par == rf_u
                        ax_par.scatter(
                            kx_raw[m_u],
                            ky_raw[m_u],
                            color=PALETTE[(rf_u - 1) % len(PALETTE)],
                            s=20,
                            alpha=0.82,
                            edgecolors="#0f172a",
                            linewidths=0.35,
                            label=f"RT{rf_u}",
                        )
                    m_oth = rf_par < 1
                    if np.any(m_oth):
                        ax_par.scatter(
                            kx_raw[m_oth],
                            ky_raw[m_oth],
                            color="#64748b",
                            s=16,
                            alpha=0.6,
                            label="Other",
                        )
                else:
                    ax_par.scatter(
                        kx_raw,
                        ky_raw,
                        color="#2563eb",
                        s=20,
                        alpha=0.8,
                        label=f"Plugs (n={len(kx_raw)})",
                    )
            else:
                ax_par.scatter(
                    kx_raw,
                    ky_raw,
                    color="#2563eb",
                    s=20,
                    alpha=0.8,
                    label=f"Plugs (n={len(kx_raw)})",
                )

            lo_k = min(float(np.min(kx_raw)), float(np.min(ky_raw)), 0.01) * 0.5
            hi_k = max(float(np.max(kx_raw)), float(np.max(ky_raw)), 100.0) * 2.0
            lo_k = max(lo_k, 1e-3)
            hi_k = min(hi_k, 1e5)
            k_grid = np.logspace(np.log10(lo_k), np.log10(hi_k), 60)
            ax_par.plot(k_grid, k_grid, "k--", lw=1.25, label="1:1 Parity")
            ax_par.plot(
                k_grid,
                k_grid * (10**0.5),
                color="#64748b",
                ls="--",
                lw=0.85,
                alpha=0.75,
                label="±0.5 dec (×3.2)",
            )
            ax_par.plot(
                k_grid,
                k_grid / (10**0.5),
                color="#64748b",
                ls="--",
                lw=0.85,
                alpha=0.75,
            )
            ax_par.plot(
                k_grid,
                k_grid * 10.0,
                color="#94a3b8",
                ls=":",
                lw=0.8,
                alpha=0.7,
                label="±1.0 dec (×10)",
            )
            ax_par.plot(
                k_grid, k_grid / 10.0, color="#94a3b8", ls=":", lw=0.8, alpha=0.7
            )
            ax_par.set_xscale("log")
            ax_par.set_yscale("log")
            ax_par.set_xlim(lo_k, hi_k)
            ax_par.set_ylim(lo_k, hi_k)
            ax_par.set_xlabel(
                "Core Permeability CPERM (mD)", fontsize=8.5, fontweight="bold"
            )
            ax_par.set_ylabel(
                f"Predicted {pt_par_col} (mD)", fontsize=8.5, fontweight="bold"
            )
            ax_par.set_title(
                f"CPERM vs {pt_par_col} (R²={r2_k:.2f}, {fac_k:.1f}×, ±0.5d={w_half:.0f}%)",
                fontsize=8.3,
                fontweight="bold",
            )
            ax_par.text(
                0.04,
                0.96,
                f"n={len(kx_raw)} | RMSE={rmse_k:.2f} dec\nBias={bias_k:+.2f} dec",
                transform=ax_par.transAxes,
                va="top",
                ha="left",
                fontsize=6.8,
                bbox={
                    "boxstyle": "round,pad=0.28",
                    "facecolor": "#f8fafc",
                    "edgecolor": "#cbd5e1",
                    "alpha": 0.9,
                },
            )
            ax_par.legend(loc="lower right", fontsize=6.2, ncol=2)
            ax_par.grid(True, which="both", linestyle=":", alpha=0.5)

        # Panel 2/3: Stratigraphic Modified Lorenz Plot (Ordered by stratigraphic depth on key cored/evaluated well)
        well_col = (
            sub["WELL_NAME"]
            if "WELL_NAME" in sub.columns
            else pd.Series("Project", index=sub.index)
        )
        wells_with_pts = well_col[valid].value_counts()
        key_well = (
            str(wells_with_pts.index[0]) if not wells_with_pts.empty else "Key Well"
        )
        well_mask = valid & (well_col == key_well)
        if not well_mask.any():
            well_mask = valid
            key_well = "Field"

        w_sub = sub[well_mask].copy()
        if "DEPTH" in w_sub.columns and w_sub["DEPTH"].notna().any():
            w_sub = (
                w_sub.dropna(subset=["DEPTH"])
                .sort_values("DEPTH")
                .reset_index(drop=True)
            )
            w_p = _get_numeric_series(w_sub, "CPORE", *phi_cands).to_numpy(dtype=float)
            w_p = np.where(w_p > 1.0, w_p / 100.0, w_p)
            w_k = _get_numeric_series(
                w_sub, "PERM_TRANS", "PERM_TRANSFORM", "CPERM", "PERM"
            ).to_numpy(dtype=float)
            d_vals = pd.to_numeric(w_sub["DEPTH"], errors="coerce").to_numpy(
                dtype=float
            )
            dh = np.diff(d_vals, prepend=d_vals[0])
            dh = np.where((dh > 0) & (dh < 5.0), dh, 0.1524)
        else:
            w_p = p_arr
            w_k = k_arr
            dh = np.full_like(w_p, 0.1524)

        flow_cap = np.cumsum(np.clip(w_k, 1e-4, 5e4) * dh)
        store_cap = np.cumsum(np.clip(w_p, 1e-4, 0.45) * dh)
        kh_cum = flow_cap / max(float(flow_cap[-1]), 1e-9)
        phih_cum = store_cap / max(float(store_cap[-1]), 1e-9)

        # Calculate Lorenz coefficient L
        try:
            lorenz_val = max(
                0.0, min(1.0, float(np.trapz(kh_cum, phih_cum) - 0.5) * 2.0)
            )
        except Exception:
            lorenz_val = 0.50

        ax2.plot([0, 1], [0, 1], "k--", lw=1.1, label="Homogeneous (Lorenz = 0)")
        ax2.plot(
            phih_cum,
            kh_cum,
            color="#1d4ed8",
            lw=2.2,
            label=f"Stratigraphic Flow Profile (L = {abs(lorenz_val):.2f})",
        )
        ax2.fill_between(phih_cum, phih_cum, kh_cum, color="#93c5fd", alpha=0.35)
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.set_xlabel(
            "Cumulative Storage Capacity Σ(Φ·h) [frac]", fontsize=8.5, fontweight="bold"
        )
        ax2.set_ylabel(
            "Cumulative Flow Capacity Σ(K·h) [frac]", fontsize=8.5, fontweight="bold"
        )
        ax2.set_title(
            f"Lorenz Plot (SMLP — {key_well})",
            fontsize=8.8,
            fontweight="bold",
        )
        ax2.legend(loc="lower right", fontsize=7.0)
        ax2.grid(True, linestyle=":", alpha=0.5)
    else:
        ax1.text(
            0.5,
            0.5,
            "Porosity / Permeability data unavailable",
            ha="center",
            va="center",
        )
        if ax_par is not None:
            ax_par.axis("off")
        ax2.axis("off")

    return _save_fig(fig, "fig_5_1_perm_crossplot.png", output_dir, url_prefix)


def generate_pickett_plot(
    df: pd.DataFrame,
    well_names: Optional[List[str]] = None,
    rw: float = 0.08,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
    fwl: Optional[float] = None,
    fwl_basis: Optional[str] = None,
    target_zones: Optional[Sequence[str]] = None,
    sat_basis: str = "total",
    depth_unit: str = "m",
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
) -> str:
    """Generate Figure 6.1: Log-Log Pickett Plot, Linear Hingle Plot & Saturation vs Depth / FWL Profile.

    Args:
        df (pd.DataFrame): Multi-well log DataFrame containing `RT`, `PHIT`/`PHIE`, `SWE`/`SWT`, and optional `SHF`.
        well_names (Optional[List[str]]): Optional subset of well names to filter.
        rw (float): Formation water resistivity in `ohm.m`. Defaults to 0.08.
        a (float): Tortuosity factor. Defaults to 1.0.
        m (float): Cementation exponent. Defaults to 2.0.
        n (float): Saturation exponent. Defaults to 2.0.
        fwl (Optional[float]): Optional Free Water Level depth (`m`) to overlay on the saturation profile.
        fwl_basis (Optional[str]): Source / basis of the FWL value (e.g. 'Log Transition Zone', 'Fluid Contacts DB').
        target_zones (Optional[Sequence[str]]): Optional target reservoir zone names to focus Pickett/Hingle evaluation.
        sat_basis (str): Active saturation basis (`'effective'` for `PHIE`/`SWE` or `'total'` for `PHIT`/`SWT`). Defaults to `'effective'`.
        depth_unit (str): Display depth unit (`'m'` or `'ft'`). Defaults to `'m'`.
        output_dir (Optional[Union[str, Path]]): Directory where the rendered PNG will be written.
        url_prefix (Optional[str]): Optional URL prefix to prepend to the returned filename.

    Returns:
        str: File path or URL to the generated `fig_6_1_pickett_shf_plot.png`.
    """
    sub = _ensure_df_well_filter(df, well_names)
    if target_zones and "ZONES" in sub.columns and sub["ZONES"].notna().any():
        tz_set = {str(z).strip().upper() for z in target_zones if z}
        tz_df = sub[sub["ZONES"].astype(str).str.strip().str.upper().isin(tz_set)]
        if not tz_df.empty:
            sub = tz_df

    _, sat_phi_name, sat_sw_name = _sat_basis_names({"sat_basis": sat_basis})
    d_scale = 3.28084 if str(depth_unit).lower() == "ft" else 1.0
    d_unit_lbl = "ft" if str(depth_unit).lower() == "ft" else "m"

    fig = Figure(figsize=(14.4, 4.6))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.1, 1.05, 0.95], wspace=0.34)
    ax1 = fig.add_subplot(gs[0, 0])
    ax_hingle = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    rt = _get_numeric_series(sub, "RT_ENV_CORR", "RT", "RD")
    phi_cands = ("PHIE", "PHIT") if sat_phi_name == "PHIE" else ("PHIT", "PHIE")
    phit = _get_numeric_series(sub, *phi_cands)
    active_phi_lbl = (
        phi_cands[0]
        if (
            phi_cands[0] in sub.columns
            and pd.to_numeric(sub[phi_cands[0]], errors="coerce").notna().any()
        )
        else phi_cands[1]
    )
    vclay = _get_numeric_series(sub, "VCLAY", "GR_ENV_CORR", "GR")

    valid = rt.notna() & phit.notna() & (rt > 0.05) & (phit > 0.02) & (phit < 0.45)

    if valid.any():
        rt_v = rt[valid].to_numpy(dtype=float)
        phi_v = phit[valid].to_numpy(dtype=float)
        c_v = (
            vclay[valid].fillna(0.2).to_numpy(dtype=float)
            if vclay.notna().any()
            else np.full_like(rt_v, 0.2)
        )
        if len(rt_v) > 2200:
            idx = np.linspace(0, len(rt_v) - 1, 2200, dtype=int)
            rt_v, phi_v, c_v = rt_v[idx], phi_v[idx], c_v[idx]

        sc = ax1.scatter(rt_v, phi_v, c=c_v, cmap="YlGnBu_r", s=12, alpha=0.65)
        cbar = fig.colorbar(sc, ax=ax1, pad=0.02, fraction=0.046)
        cbar.set_label("VCLAY (v/v)", fontsize=8.0, fontweight="bold")

        phi_grid = np.logspace(np.log10(0.02), np.log10(0.45), 60)
        for sw_iso, col, ls in [
            (1.0, "#1d4ed8", "-"),
            (0.5, "#059669", "--"),
            (0.2, "#dc2626", ":"),
        ]:
            rt_iso = (a * rw) / ((phi_grid**m) * (sw_iso**n))
            ax1.plot(
                rt_iso,
                phi_grid,
                color=col,
                linestyle=ls,
                lw=1.4,
                label=f"Sw = {int(sw_iso * 100)}%",
            )

        ax1.set_xscale("log")
        ax1.set_yscale("log")
        ax1.set_xlim(0.1, 1000.0)
        ax1.set_ylim(0.02, 0.50)
        ax1.set_xlabel("True Resistivity Rt (Ω·m)", fontsize=8.5, fontweight="bold")
        ax1.set_ylabel(
            f"Porosity {active_phi_lbl} (v/v)", fontsize=8.5, fontweight="bold"
        )
        ax1.set_title(
            f"Pickett Plot (Rw={rw:.3f}, a={a:.1f}, m={m:.2f}, n={n:.1f})",
            fontsize=8.6,
            fontweight="bold",
        )
        ax1.legend(loc="lower left", fontsize=7.0)
        ax1.grid(True, which="both", linestyle=":", alpha=0.5)

        # Panel 2: Linear Hingle Plot (Rt^(-1/m) vs Porosity)
        m_eff = max(float(m), 0.5)
        y_hingle = np.power(np.clip(rt_v, 1e-3, None), -1.0 / m_eff)
        ax_hingle.scatter(
            phi_v,
            y_hingle,
            c=c_v,
            cmap="YlGnBu_r",
            s=12,
            alpha=0.65,
        )
        phi_lin = np.linspace(
            0.0, min(0.45, max(0.35, float(np.nanpercentile(phi_v, 98)) * 1.15)), 50
        )
        y_cap = max(float(np.nanpercentile(y_hingle, 98)) * 1.25, 0.25)
        for sw_iso, col, ls in [
            (1.0, "#1d4ed8", "-"),
            (0.5, "#059669", "--"),
            (0.2, "#dc2626", ":"),
        ]:
            slope_iso = ((sw_iso**n) / max(a * rw, 1e-6)) ** (1.0 / m_eff)
            ax_hingle.plot(
                phi_lin,
                slope_iso * phi_lin,
                color=col,
                linestyle=ls,
                lw=1.4,
                label=f"Sw = {int(sw_iso * 100)}%",
            )
        ax_hingle.set_xlim(0.0, float(phi_lin[-1]))
        ax_hingle.set_ylim(0.0, y_cap)
        ax_hingle.set_xlabel(
            f"Porosity {active_phi_lbl} (v/v)", fontsize=8.5, fontweight="bold"
        )
        ax_hingle.set_ylabel(
            f"Rt^(-1/m)  [m={m_eff:.2f}]", fontsize=8.5, fontweight="bold"
        )
        ax_hingle.set_title(
            "Hingle Linear Plot (Matrix & Ro Intercept QC)",
            fontsize=8.6,
            fontweight="bold",
        )
        ax_hingle.legend(loc="upper left", fontsize=7.0)
        ax_hingle.grid(True, linestyle=":", alpha=0.5)
    else:
        ax1.text(
            0.5,
            0.5,
            "Rt / Porosity data unavailable for Pickett plot",
            ha="center",
            va="center",
        )
        ax_hingle.axis("off")

    # Panel 3: Water Saturation vs Depth & Free Water Level (FWL)
    depth = _get_numeric_series(sub, "TVDSS", "TVD", "DEPTH")
    depth_label = (
        f"Depth TVDss ({d_unit_lbl})"
        if "TVDSS" in sub.columns
        else (
            f"Depth TVD ({d_unit_lbl})"
            if "TVD" in sub.columns
            else f"Depth ({d_unit_lbl})"
        )
    )
    sw_cands = ("SWE", "SWT", "SW") if sat_sw_name == "SWE" else ("SWT", "SWE", "SW")
    swt = _get_numeric_series(sub, *sw_cands)
    active_sw_lbl = (
        sw_cands[0]
        if (
            sw_cands[0] in sub.columns
            and pd.to_numeric(sub[sw_cands[0]], errors="coerce").notna().any()
        )
        else sat_sw_name
    )
    shf = _get_numeric_series(sub, "SHF")
    if (depth.notna() & swt.notna()).any():
        d_mask = depth.notna() & swt.notna()
        d_arr = depth[d_mask].to_numpy(dtype=float) * d_scale
        sw_arr = swt[d_mask].to_numpy(dtype=float)
        if len(d_arr) > 2000:
            idx = np.linspace(0, len(d_arr) - 1, 2000, dtype=int)
            d_arr, sw_arr = d_arr[idx], sw_arr[idx]
        ax2.scatter(
            sw_arr,
            d_arr,
            color="#2563eb",
            s=8,
            alpha=0.45,
            label=f"Log Sw ({active_sw_lbl})",
        )
        if (depth.notna() & shf.notna()).any():
            s_mask = depth.notna() & shf.notna()
            sd_arr = depth[s_mask].to_numpy(dtype=float) * d_scale
            shf_arr = shf[s_mask].to_numpy(dtype=float)
            if len(sd_arr) > 1500:
                idx = np.linspace(0, len(sd_arr) - 1, 1500, dtype=int)
                sd_arr, shf_arr = sd_arr[idx], shf_arr[idx]
            ax2.scatter(
                shf_arr, sd_arr, color="#dc2626", s=8, alpha=0.45, label="Capillary SHF"
            )
        if fwl is not None and np.isfinite(fwl):
            fwl_disp = float(fwl) * d_scale
            fwl_basis_label = f" [{fwl_basis}]" if fwl_basis else ""
            ax2.axhline(
                fwl_disp,
                color="#0f172a",
                linestyle="--",
                lw=1.5,
                label=f"FWL: {fwl_disp:.1f} {d_unit_lbl}{fwl_basis_label}",
            )
        ax2.invert_yaxis()
        ax2.set_xlim(0.0, 1.05)
        ax2.set_xlabel(
            f"Water Saturation {active_sw_lbl} (v/v)", fontsize=8.5, fontweight="bold"
        )
        ax2.set_ylabel(depth_label, fontsize=8.5, fontweight="bold")
        ax2.set_title(
            "Saturation Profile & Contact Reconciliation",
            fontsize=8.6,
            fontweight="bold",
        )
        ax2.legend(loc="lower left", fontsize=7.0)
        ax2.grid(True, linestyle=":", alpha=0.5)
    else:
        ax2.axis("off")

    return _save_fig(fig, "fig_6_1_pickett_shf_plot.png", output_dir, url_prefix)


def generate_shf_j_function_plot(
    df: pd.DataFrame,
    rock_types: Optional[List[Dict[str, Any]]] = None,
    fwl: Optional[float] = None,
    is_analogue_scal: bool = True,
    scal_params: Optional[Dict[str, Any]] = None,
    shf_params: Optional[Dict[str, Any]] = None,
    target_zones: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
) -> str:
    """Generate Figure 7.1: Leverett J-Function by Rock Type & Relative Permeability Curves.

    Args:
        df (pd.DataFrame): Multi-well log DataFrame.
        rock_types (Optional[List[Dict[str, Any]]]): Optional list of rock type J-function definitions.
        fwl (Optional[float]): Optional Free Water Level depth (`m`).
        is_analogue_scal (bool): Whether the SCAL curves represent analogue defaults vs. measured project SCAL.
            Defaults to True.
        scal_params (Optional[Dict[str, Any]]): Project SCAL parameters (Corey/LET exponents, Swirr, Sor, etc.).
        shf_params (Optional[Dict[str, Any]]): Project SHF parameters (IFT, contact angle, fluid densities).
        target_zones (Optional[Sequence[str]]): Optional target reservoir zone names.
        output_dir (Optional[Union[str, Path]]): Directory where the rendered PNG will be written.
        url_prefix (Optional[str]): Optional URL prefix to prepend to the returned filename.

    Returns:
        str: File path or URL to the generated `fig_7_1_shf_scal_plot.png`.
    """
    sub = df
    if target_zones and "ZONES" in df.columns and df["ZONES"].notna().any():
        tz_set = {str(z).strip().upper() for z in target_zones if z}
        tz_df = df[df["ZONES"].astype(str).str.strip().str.upper().isin(tz_set)]
        if not tz_df.empty:
            sub = tz_df

    fig = Figure(figsize=(11.2, 4.5))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.0], wspace=0.30)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Panel 1: Leverett J-Function / Pseudo-J vs Sw by Rock Type
    shf_dict = shf_params or {}
    cal_src = str(shf_dict.get("calibration_source") or "scal").strip().lower()
    pj_form = str(shf_dict.get("pseudo_j_form") or "leverett_pc").strip().lower()
    is_height_form = cal_src == "pseudo_j" and pj_form == "height"
    sat_col_pref = str(shf_dict.get("sat_col") or "SWE")
    phi_col_pref = str(shf_dict.get("poro_col") or "PHIE")

    # Each entry: (label, a, b, swirr, colour) where J = a * Swn^(-|b|) and Sw = swirr + (1 - swirr) * Swn
    rt_fits: List[Tuple[str, float, float, float, str]] = []
    fit_rows = shf_dict.get("fit_rows") or []
    for i, fr in enumerate(fit_rows):
        try:
            a_p, b_p = float(fr["a"]), float(fr["b"])
            swi_p = float(fr.get("swirr") or 0.0)
        except (TypeError, ValueError, KeyError):
            continue
        n_sc = int(fr.get("n_scal") or 0)
        rf_lbl = str(fr.get("rock_flag"))
        tag_lbl = "Global" if rf_lbl.lower() == "global" else f"RT{rf_lbl}"
        suffix = f", n={n_sc}" if n_sc else ", borrowed"
        rt_fits.append(
            (f"{tag_lbl}{suffix}", a_p, b_p, swi_p, PALETTE[i % len(PALETTE)])
        )
    fits_are_saved = bool(rt_fits)
    if not rt_fits:
        rt_fits = [("Generic fallback (uncalibrated)", 0.22, 0.50, 0.0, "#94a3b8")]

    # Plot actual project continuous log points (never sparse CPERM) using matching pair & formulation
    # Exact SHF pair columns (no SWT/SWE or PHIE/PHIT substitution).
    sw_s = _get_numeric_series(sub, sat_col_pref)
    phi_s = _get_numeric_series(sub, phi_col_pref)
    phi_s = pd.Series(np.where(phi_s > 1.0, phi_s / 100.0, phi_s), index=sub.index)
    k_s = _get_numeric_series(sub, "PERM_TRANS", "PERM_TRANSFORM", "PERM")
    d_s = _get_numeric_series(sub, "TVDSS", "TVD", "DEPTH")

    ift_val = float(shf_dict.get("ift", 30.0))
    theta_val = float(shf_dict.get("theta", 30.0))
    gw_val = float(shf_dict.get("gw", 1.05))
    ghc_val = float(shf_dict.get("ghc", 0.80))
    d_rho = max(gw_val - ghc_val, 0.05)
    sigma_cos = max(abs(ift_val * math.cos(math.radians(theta_val))), 1.0)

    j_pts_plotted = np.array([], dtype=float)
    if (
        fwl is not None
        and (sw_s.notna() & phi_s.notna() & k_s.notna() & d_s.notna()).any()
    ):
        v_mask = (
            sw_s.notna()
            & (sw_s > 0.02)
            & (sw_s <= 1.0)
            & phi_s.notna()
            & (phi_s > 0.02)
            & k_s.notna()
            & (k_s > 1e-3)
            & d_s.notna()
        )
        if v_mask.sum() >= 10:
            sw_pts = sw_s[v_mask].to_numpy(dtype=float)
            phi_pts = phi_s[v_mask].to_numpy(dtype=float)
            k_pts = k_s[v_mask].to_numpy(dtype=float)
            depth_pts = d_s[v_mask].to_numpy(dtype=float)
            h_pts = np.maximum(float(fwl) - depth_pts, 0.2)
            if is_height_form:
                j_pts = h_pts * np.sqrt(k_pts / phi_pts)
                valid_j = np.isfinite(j_pts) & (j_pts > 0.1) & (j_pts < 1e6)
            else:
                pc_psi = 0.433 * d_rho * h_pts * 3.28084
                j_pts = (
                    Config.LEVERETT_J_CONST
                    * (pc_psi / sigma_cos)
                    * np.sqrt(k_pts / phi_pts)
                )
                valid_j = np.isfinite(j_pts) & (j_pts > 0.01) & (j_pts < 25.0)
            if valid_j.sum() >= 5:
                sub_n = min(int(valid_j.sum()), 400)
                idx_j = np.linspace(0, int(valid_j.sum()) - 1, sub_n, dtype=int)
                j_pts_plotted = j_pts[valid_j][idx_j]
                sw_pts_plotted = sw_pts[valid_j][idx_j]
                pt_lbl = (
                    f"Log Pseudo-J ({sat_col_pref}, n={sub_n})"
                    if cal_src == "pseudo_j"
                    else f"Log/Res-Scaled J ({sat_col_pref}, n={sub_n})"
                )
                ax1.scatter(
                    sw_pts_plotted,
                    j_pts_plotted,
                    color="#94a3b8",
                    s=11,
                    alpha=0.45,
                    edgecolors="none",
                    label=pt_lbl,
                )

    if is_height_form:
        j_hi = (
            max(float(np.nanpercentile(j_pts_plotted, 98)) * 1.3, 50.0)
            if len(j_pts_plotted)
            else 500.0
        )
        j_lo = (
            max(float(np.nanpercentile(j_pts_plotted, 2)) * 0.5, 0.5)
            if len(j_pts_plotted)
            else 1.0
        )
        j_grid = np.logspace(np.log10(j_lo), np.log10(j_hi), 100)
    else:
        j_hi = (
            max(float(np.nanpercentile(j_pts_plotted, 98)) * 1.2, 8.0)
            if len(j_pts_plotted)
            else 8.0
        )
        j_hi = min(j_hi, 20.0)
        j_grid = np.linspace(0.05, j_hi, 100)

    # Correct Leverett / Pseudo-J inversion: J = a * Swn^(-|b|) => Swn = (a / J)^(1/|b|), Sw = swirr + (1 - swirr)*Swn
    for label, a_param, b_param, swi_param, col in rt_fits:
        b_abs = max(abs(b_param), 1e-3)
        a_pos = max(a_param, 1e-6)
        swn_j = np.clip(
            (a_pos / np.clip(j_grid, 1e-6, None)) ** (1.0 / b_abs), 0.0, 1.0
        )
        sw_j = np.clip(swi_param + (1.0 - swi_param) * swn_j, 0.0, 1.0)
        ax1.plot(
            sw_j,
            j_grid,
            color=col,
            lw=2.0,
            label=f"{label}: a={a_param:.2f}, b={b_abs:.2f}"
            + (f", Swi={swi_param:.2f}" if swi_param > 0 else ""),
        )

    ax1.set_xlim(0.0, 1.0)
    if is_height_form:
        ax1.set_yscale("log")
        ax1.set_ylim(j_lo, j_hi)
        ax1.set_ylabel(
            "Pseudo-J Height Index h·√(K/φ)", fontsize=8.5, fontweight="bold"
        )
    else:
        ax1.set_ylim(0.0, j_hi)
        ax1.set_ylabel(
            "Pseudo-J Function J_pseudo [dim.]"
            if cal_src == "pseudo_j"
            else "Leverett J-Function J(Sw) [dim.]",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xlabel(
        f"Water Saturation {sat_col_pref} (v/v)", fontsize=8.5, fontweight="bold"
    )
    if cal_src == "pseudo_j":
        p1_title = (
            "Log-Calibrated Pseudo-J SHF (Height h·√(K/φ))"
            if is_height_form
            else "Log-Calibrated Pseudo-J SHF (Leverett Pc)"
        )
    else:
        p1_title = (
            "Reservoir-Rebased Leverett J-Function by Rock Type"
            if fits_are_saved
            else "Leverett J-Function (no saved rock-type fit; generic curve)"
        )
    ax1.set_title(p1_title, fontsize=8.8, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=6.6)
    ax1.grid(True, which="both", linestyle=":", alpha=0.5)

    # Panel 2: Project SCAL Water-Oil Relative Permeability Curves (Corey or LET)
    scal = scal_params or {}
    model_type = str(scal.get("model", "let")).lower()
    swirr = float(scal.get("swirr", 0.15))
    sor = float(scal.get("sor", 0.20))
    krw0 = float(scal.get("krw_max", 0.45))
    kro0 = float(scal.get("kro_max", 0.90))
    nw = float(scal.get("nw", 2.5))
    no = float(scal.get("no", 2.5))

    sw = np.linspace(swirr, max(1.0 - sor, swirr + 0.05), 100)
    denom_se = max(1.0 - swirr - sor, 0.01)
    se = np.clip((sw - swirr) / denom_se, 0.0, 1.0)

    if model_type == "let":
        lw = float(scal.get("lw", 2.0))
        ew = float(scal.get("ew", 1.5))
        tw = float(scal.get("tw", 2.0))
        lo = float(scal.get("lo", 2.0))
        eo = float(scal.get("eo", 1.5))
        to = float(scal.get("to", 2.0))
        se_lw = se**lw
        denom_w = np.maximum(se_lw + ew * ((1.0 - se) ** tw), 1e-9)
        krw = krw0 * (se_lw / denom_w)
        som_lo = (1.0 - se) ** lo
        denom_o = np.maximum(som_lo + eo * (se**to), 1e-9)
        kro = kro0 * (som_lo / denom_o)
        krw_label = f"Krw LET (L={lw:.1f}, E={ew:.1f}, T={tw:.1f})"
        kro_label = f"Kro LET (L={lo:.1f}, E={eo:.1f}, T={to:.1f})"
    else:
        krw = krw0 * (se**nw)
        kro = kro0 * ((1.0 - se) ** no)
        krw_label = f"Krw Corey (Nw={nw:.1f}, Krw0={krw0:.2f})"
        kro_label = f"Kro Corey (No={no:.1f}, Kro0={kro0:.2f})"

    ax2.plot(sw, krw, color="#2563eb", lw=2.2, label=krw_label)
    ax2.plot(sw, kro, color="#059669", lw=2.2, label=kro_label)
    ax2.axvline(
        swirr, color="#64748b", linestyle=":", lw=1.1, label=f"Swirr = {swirr:.2f}"
    )
    ax2.axvline(
        1.0 - sor,
        color="#dc2626",
        linestyle=":",
        lw=1.1,
        label=f"1 - Sor = {1.0 - sor:.2f}",
    )
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xlabel("Water Saturation Sw (v/v)", fontsize=9, fontweight="bold")
    ax2.set_ylabel("Relative Permeability Kr (fraction)", fontsize=9, fontweight="bold")

    scal_source = scal.get("source_label") or (
        "Analogue / Default Corey SCAL RelPerm"
        if is_analogue_scal
        else f"Measured Project SCAL {model_type.upper()} RelPerm"
    )
    ax2.set_title(
        scal_source,
        fontsize=8.5,
        fontweight="bold",
    )
    ax2.legend(loc="center right", fontsize=7.2)
    ax2.grid(True, linestyle=":", alpha=0.5)

    return _save_fig(fig, "fig_7_1_shf_scal_plot.png", output_dir, url_prefix)


def generate_uncertainty_cutoff_plot(
    df: pd.DataFrame,
    well_names: Optional[List[str]] = None,
    cutoffs: Optional[Dict[str, float]] = None,
    target_zones: Optional[Sequence[str]] = None,
    ressum_df: Optional[pd.DataFrame] = None,
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
) -> str:
    """Generate Figure 8.1: Cut-off Sensitivity Carpet Plot & P10-P50-P90 HCPT Uncertainty.

    Args:
        df (pd.DataFrame): Multi-well log DataFrame containing `PHIE`/`PHIT`, `VCLAY`, and `SWT`.
        well_names (Optional[List[str]]): Optional subset of well names to filter.
        cutoffs (Optional[Dict[str, float]]): Cut-off dictionary (`vsh`, `phie`, `sw`).
        target_zones (Optional[Sequence[str]]): Optional target reservoir zone names.
        ressum_df (Optional[pd.DataFrame]): Optional pre-computed reservoir summary DataFrame.
        output_dir (Optional[Union[str, Path]]): Directory where the rendered PNG will be written.
        url_prefix (Optional[str]): Optional URL prefix to prepend to the returned filename.

    Returns:
        str: File path or URL to the generated `fig_8_1_uncertainty_plot.png`.
    """
    sub = _ensure_df_well_filter(df, well_names)
    if target_zones and "ZONES" in sub.columns and sub["ZONES"].notna().any():
        tz_set = {str(z).strip().upper() for z in target_zones if z}
        tz_sub = sub[sub["ZONES"].astype(str).str.strip().str.upper().isin(tz_set)]
        if not tz_sub.empty:
            sub = tz_sub

    cut = cutoffs or {"vsh": 0.40, "phie": 0.08, "sw": 0.60}
    sat_basis_name, phi_name, sw_name = _sat_basis_names(cut)
    vsh_cut = _basis_cutoff_value(cut, "vsh", cut.get("VSHALE", 0.40))
    phi_cut = _basis_cutoff_value(cut, "phie", cut.get(phi_name, 0.08))
    sw_cut = _basis_cutoff_value(cut, "sw", cut.get(sw_name, 0.60))

    fig = Figure(figsize=(10.5, 4.5))
    gs = GridSpec(1, 2, figure=fig, wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Basis curves exactly (the generic `phie`/`swt` names below hold PHIE/SWE or PHIT/SWT).
    phie = _get_numeric_series(sub, phi_name).to_numpy(dtype=float)
    vclay = _get_numeric_series(sub, "VCLAY").to_numpy(dtype=float)
    swt = _get_numeric_series(sub, sw_name).to_numpy(dtype=float)
    n_wells = max(
        1, int(sub["WELL_NAME"].nunique()) if "WELL_NAME" in sub.columns else 1
    )
    valid_m = (phie > 0.0) & np.isfinite(phie) & np.isfinite(vclay) & np.isfinite(swt)
    if valid_m.any():
        phie = phie[valid_m]
        vclay = vclay[valid_m]
        swt = swt[valid_m]
    else:
        phie = np.array([], dtype=float)
        vclay = np.array([], dtype=float)
        swt = np.array([], dtype=float)

    if len(phie) > 0:
        phi_thresholds = np.linspace(0.0, 0.22, 35)
        for v_lim, col in [
            (0.30, PALETTE[0]),
            (vsh_cut, PALETTE[1]),
            (0.55, PALETTE[2]),
        ]:
            hcpt_norm = []
            base_hc = np.sum(np.maximum(0.0, phie * (1.0 - swt)))
            base_hc = max(float(base_hc), 1e-6)
            for p_lim in phi_thresholds:
                mask = (vclay <= v_lim) & (phie >= p_lim) & (swt <= sw_cut)
                hc = float(np.sum(np.where(mask, phie * (1.0 - swt), 0.0)))
                hcpt_norm.append(100.0 * hc / base_hc)
            ax1.plot(
                phi_thresholds, hcpt_norm, color=col, lw=2.0, label=f"Vsh ≤ {v_lim:.2f}"
            )

        ax1.axvline(
            phi_cut,
            color="#dc2626",
            linestyle="--",
            lw=1.4,
            label=f"Selected Φ Cutoff ({phi_cut:.2f})",
        )
        ax1.set_xlim(0.0, 0.22)
        ax1.set_ylim(0.0, 105.0)
        ax1.set_xlabel(
            "Effective Porosity Cut-off Φ_cutoff (v/v)", fontsize=9, fontweight="bold"
        )
        ax1.set_ylabel("Cumulative HCPT Retained (%)", fontsize=9, fontweight="bold")
        ax1.set_title(
            "Net Pay Cut-off Sensitivity ('Carpet' Analysis)",
            fontsize=9.5,
            fontweight="bold",
        )
        ax1.legend(loc="lower left", fontsize=8)
        ax1.grid(True, linestyle=":", alpha=0.5)

        # Panel 2: Empirical Monte Carlo P90 / P50 / P10 HCPT Perturbation Distribution (N=1000)
        rng = np.random.default_rng(42)
        n_reals = 1000
        d_phi = rng.normal(0.0, 0.018, size=(n_reals, 1))
        d_vsh = rng.normal(0.0, 0.035, size=(n_reals, 1))
        sw_mult = rng.lognormal(0.0, 0.11, size=(n_reals, 1))

        # Subsample up to 4000 pts for fast vectorized 1000xN matrix evaluation
        if len(phie) > 4000:
            idx_mc = np.linspace(0, len(phie) - 1, 4000, dtype=int)
            phi_mc = phie[idx_mc][None, :]
            vsh_mc = vclay[idx_mc][None, :]
            sw_mc = swt[idx_mc][None, :]
            step_h = 0.1524 * (len(phie) / 4000.0) / float(n_wells)
        else:
            phi_mc = phie[None, :]
            vsh_mc = vclay[None, :]
            sw_mc = swt[None, :]
            step_h = 0.1524 / float(n_wells)

        phi_r = np.clip(phi_mc + d_phi, 0.0, 0.45)
        vsh_r = np.clip(vsh_mc + d_vsh, 0.0, 1.0)
        sw_r = np.clip(sw_mc * sw_mult, 0.02, 1.0)
        pay_r = (vsh_r <= vsh_cut) & (phi_r >= phi_cut) & (sw_r <= sw_cut)
        sim_hcpt = np.sum(np.where(pay_r, phi_r * (1.0 - sw_r) * step_h, 0.0), axis=1)

        p90_v, p50_v, p10_v = np.nanpercentile(sim_hcpt, [10, 50, 90])

        if p10_v > 0.001:
            ax2.hist(
                sim_hcpt,
                bins=30,
                density=True,
                color="#3b82f6",
                alpha=0.65,
                edgecolor="#1e3a8a",
            )
            ax2.axvline(
                p90_v,
                color="#dc2626",
                linestyle="--",
                lw=1.6,
                label=f"P90 (Low): {p90_v:.2f} m",
            )
            ax2.axvline(
                p50_v,
                color="#0f172a",
                linestyle="-",
                lw=1.8,
                label=f"P50 (Base): {p50_v:.2f} m",
            )
            ax2.axvline(
                p10_v,
                color="#059669",
                linestyle="--",
                lw=1.6,
                label=f"P10 (High): {p10_v:.2f} m",
            )
            ax2.legend(loc="upper right", fontsize=8)
        else:
            ax2.text(
                0.5,
                0.5,
                "Deterministic & Probabilistic Net Pay = 0.00 m\n(100% Water-Bearing across Target Cut-offs)",
                ha="center",
                va="center",
                fontsize=9,
                color="#475569",
            )
        ax2.set_xlabel(
            "Mean Well Hydrocarbon Pore Thickness HCPT (m)",
            fontsize=9,
            fontweight="bold",
        )
        ax2.set_ylabel("Probability Density", fontsize=9, fontweight="bold")
        ax2.set_title(
            "Monte Carlo HCPT Uncertainty (N=1000 Realizations)",
            fontsize=9.5,
            fontweight="bold",
        )
        ax2.grid(True, linestyle=":", alpha=0.5)

    return _save_fig(fig, "fig_8_1_uncertainty_plot.png", output_dir, url_prefix)


def generate_upscaling_comparison_plot(
    df: pd.DataFrame,
    well_name: str,
    cell_size: float = 2.0,
    cutoffs: Optional[Dict[str, float]] = None,
    target_zones: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
) -> str:
    """Generate Figure 9.1: Fine-Scale vs. Upscaled Blocked Logs Comparison Track (Target-Zoomed <= 500 m).

    Args:
        df (pd.DataFrame): Log DataFrame containing `DEPTH`, `PHIT`, `SWT`, and `PERM`.
        well_name (str): Name of the reference well to upscale and plot.
        cell_size (float): Vertical grid cell thickness in meters. Defaults to 2.0.
        cutoffs (Optional[Dict[str, float]]): Optional reservoir/pay cut-offs.
        target_zones (Optional[Sequence[str]]): Optional target reservoir zone names for auto-zooming.
        output_dir (Optional[Union[str, Path]]): Directory where the rendered PNG will be written.
        url_prefix (Optional[str]): Optional URL prefix to prepend to the returned filename.

    Returns:
        str: File path or URL to the generated `fig_9_1_upscaling_plot.png`.
    """
    from quick_pp.upscaling import expand_blocked_logs, upscale_logs

    _basis_name, phi_name, sw_name = _sat_basis_names(cutoffs)
    sub = _trim_to_logged_interval(_ensure_df_well_filter(df, [well_name]))
    fig = Figure(figsize=(10.8, 5.2))
    gs = GridSpec(1, 3, figure=fig, wspace=0.18)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    ax3 = fig.add_subplot(gs[0, 2], sharey=ax1)

    if sub.empty or "DEPTH" not in sub.columns:
        ax1.text(
            0.5,
            0.5,
            "No depth log data for upscaling preview",
            ha="center",
            va="center",
        )
        return _save_fig(fig, "fig_9_1_upscaling_plot.png", output_dir, url_prefix)

    ymin, ymax = _resolve_target_depth_window(
        sub, target_zones=target_zones, max_span=480.0
    )
    d_col = pd.to_numeric(sub["DEPTH"], errors="coerce")
    sub_win = sub[(d_col >= ymin) & (d_col <= ymax)].copy()
    if sub_win.empty:
        sub_win = sub.copy()

    # Preserve NaN outside evaluated intervals — never pad with constant 0.15 / 0.45 / 25.0
    work = pd.DataFrame(
        {
            "DEPTH": _get_numeric_series(sub_win, "DEPTH"),
            "VCLAY": _get_numeric_series(sub_win, "VCLAY", "VSHALE"),
            # Generic upscaler columns PHIT/SWT hold the basis curves (PHIE/SWE or PHIT/SWT).
            "PHIT": _get_numeric_series(sub_win, phi_name),
            "SWT": _get_numeric_series(sub_win, sw_name),
            "PERM": _get_numeric_series(sub_win, "PERM", "PERM_TRANS").clip(lower=1e-2),
            "ZONES": sub_win["ZONES"].fillna("Target").astype(str)
            if "ZONES" in sub_win.columns
            else "Target",
        }
    ).dropna(subset=["DEPTH", "PHIT", "SWT"], how="any")

    if work.empty:
        work = pd.DataFrame(
            {
                "DEPTH": _get_numeric_series(sub_win, "DEPTH"),
                "VCLAY": _get_numeric_series(sub_win, "VCLAY", "VSHALE"),
                "PHIT": _get_numeric_series(sub_win, phi_name),
                "SWT": _get_numeric_series(sub_win, sw_name),
                "PERM": _get_numeric_series(sub_win, "PERM", "PERM_TRANS").clip(
                    lower=1e-2
                ),
                "ZONES": sub_win["ZONES"].fillna("Target").astype(str)
                if "ZONES" in sub_win.columns
                else "Target",
            }
        ).dropna(subset=["DEPTH"])

    try:
        blocked = upscale_logs(
            work,
            cell_size=cell_size,
            by_zone=True,
            depth_col="DEPTH",
            zone_col="ZONES",
            perm_method="geometric",
        )
        step_df = expand_blocked_logs(work, blocked, depth_col="DEPTH", suffix="_UP")
    except Exception as exc:
        logger.debug(f"Upscaling preview fallback: {exc}")
        step_df = work.copy()

    d = work["DEPTH"].to_numpy(dtype=float)
    ax1.plot(work["PHIT"], d, color="#93c5fd", lw=0.8, label="Fine-Scale Φe")
    if "PHIT_UP" in step_df.columns:
        ax1.plot(
            step_df["PHIT_UP"],
            d,
            color="#1d4ed8",
            lw=1.8,
            label=f"Blocked ({cell_size}m Arith)",
        )
    ax1.set_xlim(0.0, 0.40)
    ax1.set_ylabel("Depth (m MD)", fontsize=9, fontweight="bold")
    ax1.set_xlabel("Effective Porosity Φe (v/v)", fontsize=9, fontweight="bold")
    ax1.set_title("Porosity Blocking", fontsize=9.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.5)
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2.plot(work["SWT"], d, color="#fca5a5", lw=0.8, label="Fine-Scale Sw")
    if "SWT_UP" in step_df.columns:
        ax2.plot(
            step_df["SWT_UP"], d, color="#dc2626", lw=1.8, label="Blocked (PV-Weighted)"
        )
    ax2.set_xlim(0.0, 1.0)
    ax2.set_xlabel("Water Saturation Sw (v/v)", fontsize=9, fontweight="bold")
    ax2.set_title("Saturation Blocking", fontsize=9.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.5)
    ax2.grid(True, linestyle=":", alpha=0.5)

    ax3.plot(work["PERM"], d, color="#bbf7d0", lw=0.8, label="Fine-Scale K")
    if "PERM_GEOM_UP" in step_df.columns:
        ax3.plot(
            step_df["PERM_GEOM_UP"], d, color="#059669", lw=1.8, label="Blocked K_geom"
        )
    if "PERM_HARM_UP" in step_df.columns:
        ax3.plot(
            step_df["PERM_HARM_UP"],
            d,
            color="#7c3aed",
            lw=1.2,
            linestyle="--",
            label="Blocked K_harm (Kv)",
        )
    ax3.set_xscale("log")
    ax3.set_xlim(1e-2, 1e4)
    ax3.set_xlabel("Permeability K (mD)", fontsize=9, fontweight="bold")
    ax3.set_title("Permeability Upscaling", fontsize=9.5, fontweight="bold")
    ax3.legend(loc="upper right", fontsize=7.5)
    ax3.grid(True, which="both", linestyle=":", alpha=0.5)

    # Formation tops overlay across all 3 tracks
    if "ZONES" in work.columns and work["ZONES"].notna().any() and len(d) > 0:
        z_s = work["ZONES"].astype(str)
        chg = [0] + [i for i in range(1, len(z_s)) if z_s.iloc[i] != z_s.iloc[i - 1]]
        for idx in chg[:10]:
            zd = float(d[idx])
            zl = str(z_s.iloc[idx]).strip()
            if not zl or zl.upper() in ("NAN", "ALL", "MAIN RESERVOIR", "UNKNOWN"):
                continue
            for a_i in (ax1, ax2, ax3):
                a_i.axhline(zd, color="k", linestyle="--", lw=0.8, alpha=0.75)
            ax1.text(
                0.01,
                zd + (ymax - ymin) * 0.014,
                zl,
                fontsize=7.0,
                fontweight="bold",
                color="#0f172a",
                bbox={
                    "facecolor": "white",
                    "alpha": 0.8,
                    "edgecolor": "none",
                    "pad": 1.0,
                },
            )

    ax1.set_ylim(ymax, ymin)
    fig.suptitle(
        f"Well {well_name} — Target Reservoir Fine-Scale CPI vs. {cell_size}m Cellular Grid Upscaled Logs ({ymin:.1f}–{ymax:.1f} m MD)",
        fontsize=10.0,
        fontweight="bold",
        y=1.02,
    )
    return _save_fig(fig, "fig_9_1_upscaling_plot.png", output_dir, url_prefix)


# Set once kaleido reports that no Chrome/Chromium exists; avoids a failed browser launch for every well.
_PLOTLY_EXPORT_DISABLED_REASON: Optional[str] = None


def _render_cpi_with_plotly(
    df: pd.DataFrame,
    well_name: str,
    filename: str,
    zones: Optional[List[str]] = None,
    cutoffs: Optional[Dict[str, float]] = None,
    use_hc_corrected: bool = False,
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
    width: int = 1500,
    height: int = 1100,
    scale: float = 2.0,
) -> Optional[str]:
    """Render the frontend `plotly_log` composite to PNG via kaleido.

    Returns None on any failure (missing kaleido/Chrome, bad data) so callers can fall back to matplotlib.
    """
    global _PLOTLY_EXPORT_DISABLED_REASON
    if _PLOTLY_EXPORT_DISABLED_REASON:
        # A previous well already showed that PNG export cannot work in this process; skip the retry.
        return None
    try:
        from quick_pp.plotter.well_log import plotly_log

        plot_df = df.copy()
        for base_c, env_c in (
            ("GR", "GR_ENV_CORR"),
            ("RT", "RT_ENV_CORR"),
            ("NPHI", "NPHI_ENV_CORR"),
            ("RHOB", "RHOB_ENV_CORR"),
            ("DTC", "DT_ENV_CORR"),
        ):
            if (
                env_c in plot_df.columns
                and pd.to_numeric(plot_df[env_c], errors="coerce").notna().any()
            ):
                raw_c = (
                    pd.to_numeric(plot_df[base_c], errors="coerce")
                    if base_c in plot_df.columns
                    else pd.Series(np.nan, index=plot_df.index)
                )
                plot_df[base_c] = pd.to_numeric(
                    plot_df[env_c], errors="coerce"
                ).combine_first(raw_c)
        if (
            use_hc_corrected
            and "NPHI_HC" in plot_df.columns
            and "RHOB_HC" in plot_df.columns
        ):
            n_hc = pd.to_numeric(plot_df["NPHI_HC"], errors="coerce")
            r_hc = pd.to_numeric(plot_df["RHOB_HC"], errors="coerce")
            if n_hc.notna().any():
                plot_df["NPHI"] = n_hc.combine_first(
                    pd.to_numeric(plot_df.get("NPHI"), errors="coerce")
                )
            if r_hc.notna().any():
                plot_df["RHOB"] = r_hc.combine_first(
                    pd.to_numeric(plot_df.get("RHOB"), errors="coerce")
                )
        if "PERM_TRANS" not in plot_df.columns and "PERM_TRANSFORM" in plot_df.columns:
            plot_df["PERM_TRANS"] = pd.to_numeric(
                plot_df["PERM_TRANSFORM"], errors="coerce"
            )
        if (
            ("BS" not in plot_df.columns or plot_df["BS"].isna().all())
            and "ENV_BS" in plot_df.columns
            and pd.to_numeric(plot_df["ENV_BS"], errors="coerce").notna().any()
        ):
            plot_df["BS"] = pd.to_numeric(plot_df["ENV_BS"], errors="coerce")

        fig = plotly_log(plot_df, well_name=str(well_name), depth_uom="m")

        cut = cutoffs or {}
        _cpi_basis, _cpi_phi, _cpi_sw = _sat_basis_names(cut)
        cut_txt = (
            f"Net cut-offs ({_cpi_basis} basis): Vsh \u2264 {_basis_cutoff_value(cut, 'vsh', 0.40):.2f}, "
            f"{_cpi_phi} \u2265 {_basis_cutoff_value(cut, 'phie', 0.08):.2f}, "
            f"{_cpi_sw} \u2264 {_basis_cutoff_value(cut, 'sw', 0.65):.2f}"
        )
        d = pd.to_numeric(df["DEPTH"], errors="coerce").dropna()
        zone_txt = f" | Target zones: {', '.join(zones)}" if zones else ""
        fig_prefix = (
            "Figure 6.1 \u00b7 "
            if str(_ACTIVE_REPORT_TYPE.get() or "").upper() == "SINGLE_WELL_CPI"
            else ""
        )
        header = (
            f"<b>{fig_prefix}{well_name} \u2014 Composite Petrophysical Evaluation (CPI)</b><br>"
            f"<span style='font-size:11px'>{d.min():.1f}\u2013{d.max():.1f} m MD"
            f"{zone_txt} | {cut_txt}</span>"
        )
        fig.update_layout(
            width=width,
            height=height,
            autosize=False,
            title={
                "text": header,
                "x": 0.5,
                "xanchor": "center",
                "y": 0.985,
                "yanchor": "top",
                "font": {"size": 15},
            },
            margin={"l": 70, "r": 10, "t": 70, "b": 20},
            paper_bgcolor="white",
            plot_bgcolor="rgba(0,0,0,0)",
        )

        out_path = _resolve_output_dir(output_dir) / filename
        fig.write_image(
            str(out_path), format="png", width=width, height=height, scale=scale
        )
        if not out_path.exists():
            return None
        return _format_return_path(out_path, url_prefix=url_prefix)
    except Exception as exc:
        if "chrome" in str(exc).lower():
            # Environment problem (no browser), not a data problem: disable for this process and say so once.
            _PLOTLY_EXPORT_DISABLED_REASON = "Chrome/Chromium not found"
            logger.warning(
                "Plotly CPI export disabled: Chrome/Chromium is not installed for kaleido. "
                "Using the matplotlib CPI log instead. Install Chromium (or run `plotly_get_chrome`) "
                "and restart the backend to enable the frontend-style log. "
                f"First failure was for well {well_name}."
            )
        else:
            logger.warning(
                f"Plotly CPI export failed for {well_name}; falling back to matplotlib: {exc}"
            )
        return None


def generate_well_cpi_plot(
    df: pd.DataFrame,
    well_name: str,
    zones: Optional[List[str]] = None,
    cutoffs: Optional[Dict[str, float]] = None,
    use_hc_corrected: bool = False,
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
) -> str:
    """Generate Appendix Composite Petrophysical Evaluation Log (CPI) 6-Track Plot (Target-Zoomed <= 500 m per CHK-06).

    Args:
        df (pd.DataFrame): Well log DataFrame containing `DEPTH`, `GR`, `RT`, `NPHI`, `RHOB`, `PHIT`, `PERM`, and `SWT`.
        well_name (str): Name of the well to render.
        zones (Optional[List[str]]): Optional target reservoir zone names for depth window auto-zooming.
        cutoffs (Optional[Dict[str, float]]): Optional Net Reservoir / Net Pay cut-offs (`vsh`, `phie`, `sw`).
        output_dir (Optional[Union[str, Path]]): Directory where the rendered PNG will be written.
        url_prefix (Optional[str]): Optional URL prefix to prepend to the returned filename.

    Returns:
        str: File path or URL to the generated `cpi_<well_name>.png`.
    """
    sub_well = _ensure_df_well_filter(df, [well_name])
    safe_well = "".join(
        c if c.isalnum() or c in ("-", "_") else "_" for c in str(well_name)
    )
    filename = f"cpi_{safe_well}.png"

    fig = Figure(figsize=(12.5, 8.2))
    gs = GridSpec(
        1,
        6,
        figure=fig,
        width_ratios=[1.0, 1.0, 1.0, 1.15, 1.05, 1.15],
        wspace=0.08,
    )
    axes = [fig.add_subplot(gs[0, i]) for i in range(6)]

    if sub_well.empty or "DEPTH" not in sub_well.columns:
        axes[0].text(0.5, 0.5, f"No log data for {well_name}", ha="center", va="center")
        return _save_fig(fig, filename, output_dir, url_prefix)

    # Ensure strictly sorted monotonic depth index to prevent any zig-zag line rendering
    sub_well = (
        sub_well.dropna(subset=["DEPTH"]).sort_values(by="DEPTH").reset_index(drop=True)
    )
    sub_well = _trim_to_logged_interval(sub_well)

    # Auto-zoom to target reservoir window (CHK-06: vertical span <= 500 m)
    d_min, d_max = _resolve_target_depth_window(
        sub_well, target_zones=zones, max_span=480.0
    )
    d_col = pd.to_numeric(sub_well["DEPTH"], errors="coerce")
    sub_full = sub_well[(d_col >= d_min) & (d_col <= d_max)].copy()
    if sub_full.empty:
        sub_full = sub_well.copy()
    sub_full = (
        sub_full.dropna(subset=["DEPTH"]).sort_values(by="DEPTH").reset_index(drop=True)
    )
    # Guard against uninterpreted / empty wells: verify valid curves exist in target window
    valid_curves = 0
    for curve in (
        "GR",
        "RT",
        "NPHI",
        "RHOB",
        "PHIT",
        "PHIE",
        "PERM",
        "PERM_TRANS",
        "SWT",
    ):
        s = _get_numeric_series(sub_full, curve)
        if s.notna().sum() >= 5:
            valid_curves += 1
    if valid_curves < 2:
        return None

    # Preferred renderer: the same Plotly multi-track log used by the frontend workbench.
    plotly_result = _render_cpi_with_plotly(
        sub_full,
        well_name,
        filename,
        zones=zones,
        cutoffs=cutoffs,
        use_hc_corrected=use_hc_corrected,
        output_dir=output_dir,
        url_prefix=url_prefix,
    )
    if plotly_result:
        return plotly_result

    d_full = pd.to_numeric(sub_full["DEPTH"], errors="coerce").to_numpy(dtype=float)

    cut = cutoffs or {"vsh": 0.40, "phie": 0.08, "sw": 0.65}
    _cpi_basis, cpi_phi_name, cpi_sw_name = _sat_basis_names(cut)
    vsh_cut = _basis_cutoff_value(cut, "vsh", cut.get("VSHALE", 0.40))
    phi_cut = _basis_cutoff_value(cut, "phie", cut.get(cpi_phi_name, 0.08))
    sw_cut = _basis_cutoff_value(cut, "sw", cut.get(cpi_sw_name, 0.65))

    # Downsample continuous log tracks if needed while preserving all discrete CPORE/CPERM rows on sub_full
    if len(sub_full) > 2500:
        step_cpi = max(1, len(sub_full) // 2500)
        sub = sub_full.iloc[::step_cpi]
        d = d_full[::step_cpi]
    else:
        sub = sub_full
        d = d_full

    # Track 1: GR with Clean Sand (Yellow) & Shale (Green/Brown) Lithology Shading
    ax = axes[0]
    gr_raw_s = _get_numeric_series(sub, "GR")
    gr_env_s = _get_numeric_series(sub, "GR_ENV_CORR")
    gr = (
        gr_env_s.combine_first(gr_raw_s).to_numpy(dtype=float)
        if gr_env_s.notna().any()
        else gr_raw_s.to_numpy(dtype=float)
    )
    if np.isfinite(gr).any():
        if gr_env_s.notna().any() and gr_raw_s.notna().any():
            ax.plot(
                np.clip(gr_raw_s.to_numpy(dtype=float), 0.0, 150.0),
                d,
                color="#64748b",
                lw=0.7,
                linestyle="--",
                alpha=0.5,
                label="GR Raw",
            )
        gr_clip = np.clip(gr, 0.0, 150.0)
        sand_baseline = 65.0
        ax.plot(gr_clip, d, color="#14532d", lw=1.1, label="GR")
        # Yellow fill left of curve for low GR (clean sand)
        ax.fill_betweenx(
            d,
            0.0,
            gr_clip,
            where=(gr_clip <= sand_baseline),
            color="#fef08a",
            alpha=0.75,
            label="Clean Sand",
        )
        # Green/olive fill for shale (high GR)
        ax.fill_betweenx(
            d,
            0.0,
            gr_clip,
            where=(gr_clip > sand_baseline),
            color="#86efac",
            alpha=0.55,
            label="Shale / Argillaceous",
        )
    ax.set_xlim(0, 150)
    ax.set_xlabel("GR (gAPI)", fontsize=8.5, fontweight="bold", color="#15803d")
    ax.set_ylabel("Depth (m MD)", fontsize=9.5, fontweight="bold")
    sp_s = _get_numeric_series(sub, "SP_NORM", "SP")
    sp_arr = sp_s.to_numpy(dtype=float)
    if np.isfinite(sp_arr).any():
        sp_fin = sp_arr[np.isfinite(sp_arr)]
        sp_lo = float(np.percentile(sp_fin, 1))
        sp_hi = float(np.percentile(sp_fin, 99))
        span = max(100.0, (sp_hi - sp_lo) * 1.25)
        mid = 0.5 * (sp_lo + sp_hi)
        r_lo = float(np.floor((mid - 0.5 * span) / 20.0) * 20.0)
        r_hi = float(np.ceil((mid + 0.5 * span) / 20.0) * 20.0)
        ax_sp = ax.twiny()
        ax_sp.plot(
            sp_arr,
            d,
            color="#0f766e",
            lw=0.95,
            linestyle="--",
            alpha=0.85,
            label="SP",
        )
        if r_hi > r_lo:
            ax_sp.set_xlim(r_lo, r_hi)
        ax_sp.set_xlabel("SP (mV)", fontsize=7.5, fontweight="bold", color="#0f766e")
        ax_sp.tick_params(axis="x", labelsize=7, colors="#0f766e")
        ax.set_title("Track 1\nGR & SP", fontsize=8.5, fontweight="bold", pad=22)
    else:
        ax.set_title("Track 1\nGamma Ray", fontsize=8.5, fontweight="bold")

    # Track 2: Deep Resistivity RT
    ax = axes[1]
    rt_raw_s = _get_numeric_series(sub, "RT", "RD")
    rt_env_s = _get_numeric_series(sub, "RT_ENV_CORR")
    rt = (
        rt_env_s.combine_first(rt_raw_s).clip(lower=0.1).to_numpy(dtype=float)
        if rt_env_s.notna().any()
        else rt_raw_s.clip(lower=0.1).to_numpy(dtype=float)
    )
    if np.isfinite(rt).any():
        if rt_env_s.notna().any() and rt_raw_s.notna().any():
            ax.plot(
                rt_raw_s.clip(lower=0.1).to_numpy(dtype=float),
                d,
                color="#64748b",
                lw=0.7,
                linestyle="--",
                alpha=0.5,
                label="RT Raw",
            )
        ax.plot(rt, d, color="#dc2626", lw=1.1, label="RT")
    rm_s = (
        _get_numeric_series(sub, "RM", "RMED", "ILM")
        .clip(lower=0.1)
        .to_numpy(dtype=float)
    )
    rs_s = (
        _get_numeric_series(sub, "RS", "RSHAL", "RSHA", "LLS", "SFL")
        .clip(lower=0.1)
        .to_numpy(dtype=float)
    )
    rxo_s = (
        _get_numeric_series(sub, "RXO", "RXOZ", "MSFL", "RMLL")
        .clip(lower=0.1)
        .to_numpy(dtype=float)
    )
    if np.isfinite(rm_s).any():
        ax.plot(
            rm_s, d, color="#2563eb", lw=0.8, linestyle="--", alpha=0.75, label="RM"
        )
    if np.isfinite(rs_s).any():
        ax.plot(rs_s, d, color="#0d9488", lw=0.8, linestyle=":", alpha=0.8, label="RS")
    if np.isfinite(rxo_s).any():
        ax.plot(
            rxo_s, d, color="#d97706", lw=0.85, linestyle="-.", alpha=0.85, label="RXO"
        )
    ax.set_xscale("log")
    ax.set_xlim(0.2, 200.0)
    ax.set_xlabel("RT / RXO (Ω·m)", fontsize=8.5, fontweight="bold", color="#dc2626")
    ax.set_title("Track 2\nResistivity", fontsize=8.5, fontweight="bold")

    # Track 3: RHOB & NPHI (honoring NPHI_HC/RHOB_HC when use_hc_corrected=True) with Yellow Crossover Fill
    ax = axes[2]
    if use_hc_corrected and "NPHI_HC" in sub.columns and "RHOB_HC" in sub.columns:
        nphi = _get_numeric_series(sub, "NPHI_HC", "NPHI_ENV_CORR", "NPHI").to_numpy(
            dtype=float
        )
        rhob = _get_numeric_series(sub, "RHOB_HC", "RHOB_ENV_CORR", "RHOB").to_numpy(
            dtype=float
        )
    else:
        nphi = _get_numeric_series(sub, "NPHI_ENV_CORR", "NPHI").to_numpy(dtype=float)
        rhob = _get_numeric_series(sub, "RHOB_ENV_CORR", "RHOB").to_numpy(dtype=float)
    if np.isfinite(nphi).any():
        ax.plot(nphi, d, color="#2563eb", lw=1.1, linestyle="--", label="NPHI")
    if np.isfinite(rhob).any():
        # Normalize RHOB (1.95 -> 2.95) onto NPHI (0.45 -> -0.15) scale for crossover display
        nphi_from_rhob = 0.45 - ((rhob - 1.95) / 1.0) * 0.60
        ax.plot(nphi_from_rhob, d, color="#b91c1c", lw=1.1, label="RHOB (scaled)")
        ax.fill_betweenx(
            d,
            nphi,
            nphi_from_rhob,
            where=(nphi < nphi_from_rhob),
            color="#fde047",
            alpha=0.70,
            label="Sand / HC Crossover",
        )
    ax.set_xlim(0.45, -0.15)
    ax.set_xlabel("NPHI (v/v) / RHOB", fontsize=8.5, fontweight="bold", color="#1e40af")
    ax.set_title("Track 3\nDensity-Neutron", fontsize=8.5, fontweight="bold")

    # Track 4: Lithology & Porosity + Core CPORE + Conformal P10/P90
    ax = axes[3]
    phit = _get_numeric_series(sub, "PHIT", "PHIE").to_numpy(dtype=float)
    phie = _get_numeric_series(sub, "PHIE", "PHIT").to_numpy(dtype=float)
    vclay = _get_numeric_series(sub, "VCLAY", "VSHALE").to_numpy(dtype=float)
    if "PHIT_P10" in sub.columns and "PHIT_P90" in sub.columns:
        p10 = _get_numeric_series(sub, "PHIT_P10").to_numpy(dtype=float)
        p90 = _get_numeric_series(sub, "PHIT_P90").to_numpy(dtype=float)
        ax.fill_betweenx(d, p10, p90, color="#93c5fd", alpha=0.45, label="P10-P90")
    if np.isfinite(phit).any():
        ax.plot(phit, d, color="#1d4ed8", lw=1.2, label="PHIT")
    if np.isfinite(phie).any():
        ax.plot(phie, d, color="#0d9488", lw=1.0, linestyle=":", label="PHIE")
    if "CPORE" in sub_full.columns:
        cp = _get_numeric_series(sub_full, "CPORE").to_numpy(dtype=float)
        cp = np.where(cp > 1.0, cp / 100.0, cp)
        cm = np.isfinite(cp) & (cp > 0)
        if np.any(cm):
            ax.scatter(
                cp[cm], d_full[cm], color="#dc2626", s=18, zorder=5, label="CPORE"
            )
    ax.set_xlim(0.0, 0.50)
    ax.set_xlabel("Porosity Φ (v/v)", fontsize=8.5, fontweight="bold", color="#1d4ed8")
    ax.set_title("Track 4\nPorosity & Core", fontsize=8.5, fontweight="bold")

    # Track 5: Permeability (PERM & PERM_TRANS) & Core CPERM
    ax = axes[4]
    perm_log = (
        _get_numeric_series(sub, "PERM").clip(lower=1e-2).to_numpy(dtype=float)
        if "PERM" in sub.columns
        else np.full(len(sub), np.nan)
    )
    perm_tr = (
        _get_numeric_series(sub, "PERM_TRANS", "PERM_TRANSFORM")
        .clip(lower=1e-2)
        .to_numpy(dtype=float)
    )
    if np.isfinite(perm_log).any():
        ax.plot(
            perm_log,
            d,
            color="#64748b" if np.isfinite(perm_tr).any() else "#059669",
            lw=0.9 if np.isfinite(perm_tr).any() else 1.1,
            linestyle="--" if np.isfinite(perm_tr).any() else "-",
            alpha=0.75 if np.isfinite(perm_tr).any() else 1.0,
            label="PERM",
        )
    if np.isfinite(perm_tr).any():
        ax.plot(perm_tr, d, color="#059669", lw=1.2, label="PERM_TRANS")
    if "CPERM" in sub_full.columns:
        ck = _get_numeric_series(sub_full, "CPERM").to_numpy(dtype=float)
        km = np.isfinite(ck) & (ck > 0)
        if np.any(km):
            ax.scatter(
                ck[km], d_full[km], color="#b91c1c", s=18, zorder=5, label="CPERM"
            )
    ax.set_xscale("log")
    ax.set_xlim(1e-2, 1e4)
    ax.set_xlabel("PERM (mD)", fontsize=8.5, fontweight="bold", color="#059669")
    ax.set_title("Track 5\nPermeability", fontsize=8.5, fontweight="bold")

    # Track 6: Water Saturation SWT, SHF, Net Reservoir (Green) & Net Pay (Dark Green / Red) Shading
    ax = axes[5]
    swt = _get_numeric_series(sub, cpi_sw_name).to_numpy(dtype=float)
    phi_basis_arr = _get_numeric_series(sub, cpi_phi_name).to_numpy(dtype=float)
    shf = _get_numeric_series(sub, "SHF").to_numpy(dtype=float)
    if "SW_P10" in sub.columns and "SW_P90" in sub.columns:
        s10 = _get_numeric_series(sub, "SW_P10").to_numpy(dtype=float)
        s90 = _get_numeric_series(sub, "SW_P90").to_numpy(dtype=float)
        ax.fill_betweenx(d, s10, s90, color="#ddd6fe", alpha=0.55)

    res_flag = (
        np.isfinite(phi_basis_arr)
        & (phi_basis_arr >= phi_cut)
        & (np.where(np.isfinite(vclay), vclay, 0.2) <= vsh_cut)
    )
    pay_flag = res_flag & np.isfinite(swt) & (swt <= sw_cut)

    if np.any(res_flag):
        # Green fill on right margin for Net Reservoir flag
        ax.fill_betweenx(
            d,
            0.92,
            1.00,
            where=res_flag,
            color="#86efac",
            alpha=0.80,
            label="Net Reservoir",
        )
    if np.isfinite(swt).any():
        ax.plot(swt, d, color="#1d4ed8", lw=1.2, label=cpi_sw_name)
        # Dark green hydrocarbon saturation shading for Net Pay intervals
        ax.fill_betweenx(
            d,
            swt,
            1.0,
            where=pay_flag,
            color="#15803d",
            alpha=0.45,
            label="Net Pay (HC)",
        )
    if np.isfinite(shf).any():
        ax.plot(shf, d, color="#dc2626", lw=1.1, linestyle="--", label="SHF")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Sw / SHF (v/v)", fontsize=8.5, fontweight="bold", color="#1d4ed8")
    ax.set_title("Track 6\nSaturation & Pay", fontsize=8.5, fontweight="bold")

    # Formation top dashed lines across all tracks with Track 1 annotations
    if "ZONES" in sub.columns and sub["ZONES"].notna().any():
        z_series = sub["ZONES"].astype(str)
        change_idx = [0] + [
            i
            for i in range(1, len(z_series))
            if z_series.iloc[i] != z_series.iloc[i - 1]
        ]
        for idx in change_idx[:14]:
            z_depth = float(d[idx])
            z_label = str(z_series.iloc[idx]).strip()
            if not z_label or z_label.upper() in (
                "NAN",
                "MAIN RESERVOIR",
                "UNKNOWN",
                "ALL",
            ):
                continue
            for a_i in axes:
                a_i.axhline(z_depth, color="k", linestyle="--", lw=0.85, alpha=0.85)
            axes[0].text(
                4.0,
                z_depth + (d_max - d_min) * 0.013,
                z_label,
                fontsize=7.5,
                fontweight="bold",
                color="#0f172a",
                bbox={
                    "facecolor": "white",
                    "alpha": 0.85,
                    "edgecolor": "#cbd5e1",
                    "pad": 1.2,
                },
            )

    for idx, a_i in enumerate(axes):
        a_i.set_ylim(d_max, d_min)
        a_i.grid(True, which="both", linestyle=":", alpha=0.45)
        if idx > 0:
            a_i.tick_params(labelleft=False)

    fig.suptitle(
        f"Composite Petrophysical Evaluation Log (CPI) — Well {well_name} (Target Window: {d_min:.1f}–{d_max:.1f} m MD)",
        fontsize=11,
        fontweight="bold",
        y=0.98,
        color="#0f172a",
    )
    return _save_fig(fig, filename, output_dir, url_prefix)


def generate_fpt_pressure_plot(
    fpt_points: Optional[List[Dict[str, Any]]] = None,
    fpt_summary: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
) -> str:
    """Generate Figure 6.2: Multi-Well Formation Pressure vs. TVDss & Excess Pressure Plot.

    Left Panel: Formation Pressure vs TVDss with fluid gradient lines (Gas, Oil, Water) and contacts.
    Right Panel: Excess Pressure (P* = P - rho_w * g * TVDss) demonstrating hydraulic communication vs barriers.
    """
    fig = Figure(figsize=(11.8, 5.2))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.0], wspace=0.35)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    points = fpt_points or []
    valid_points = [
        p
        for p in points
        if str(p.get("test_quality", "VALID")).strip().upper() == "VALID"
        and p.get("pressure") is not None
        and p.get("tvdss") is not None
        and np.isfinite(float(p["pressure"]))
        and np.isfinite(float(p["tvdss"]))
    ]

    if not valid_points and points:
        valid_points = [
            p
            for p in points
            if p.get("pressure") is not None
            and p.get("tvdss") is not None
            and np.isfinite(float(p["pressure"]))
            and np.isfinite(float(p["tvdss"]))
        ]

    if not valid_points:
        ax1.text(
            0.5,
            0.5,
            "No Valid Formation Pressure Stations Available",
            ha="center",
            va="center",
            transform=ax1.transAxes,
            fontsize=10,
            fontweight="bold",
            color="#64748b",
        )
        ax2.axis("off")
        return _save_fig(fig, "fig_6_2_fpt_pressure_plot.png", output_dir, url_prefix)

    wells = sorted({p["well_name"] for p in points})
    well_color_map = {w: PALETTE[i % len(PALETTE)] for i, w in enumerate(wells)}

    # Panel 1: Formation Pressure vs TVDss
    for wn in wells:
        w_val = [p for p in valid_points if p["well_name"] == wn]
        w_non_val = [
            p
            for p in points
            if p["well_name"] == wn
            and str(p.get("test_quality", "VALID")).strip().upper() != "VALID"
            and p.get("pressure") is not None
            and p.get("tvdss") is not None
            and np.isfinite(float(p["pressure"]))
            and np.isfinite(float(p["tvdss"]))
        ]
        color = well_color_map[wn]
        if w_val:
            ax1.scatter(
                [float(p["pressure"]) for p in w_val],
                [float(p["tvdss"]) for p in w_val],
                color=color,
                edgecolors="#0f172a",
                s=48,
                alpha=0.85,
                label=f"{wn} (Valid)",
                zorder=4,
            )
        if w_non_val:
            ax1.scatter(
                [float(p["pressure"]) for p in w_non_val],
                [float(p["tvdss"]) for p in w_non_val],
                color=color,
                marker="x",
                s=40,
                alpha=0.55,
                label=f"{wn} (Tight/Seal)",
                zorder=3,
            )

    # Plot fluid gradients if present in fpt_summary (respecting compartments/groups)
    grad_rows = (fpt_summary or {}).get("fpt_gradient_rows", [])
    grad_colors = {"Gas": "#ea580c", "Oil": "#16a34a", "Water": "#2563eb"}
    comp_styles = ["--", "-.", ":", "-"]
    seen_comps: List[str] = []
    tvdss_all = [float(p["tvdss"]) for p in valid_points]
    z_min, z_max = (min(tvdss_all), max(tvdss_all)) if tvdss_all else (2000.0, 3000.0)
    z_eval = np.linspace(max(0.0, z_min - 25.0), z_max + 25.0, 50)

    for g in grad_rows:
        if g.get("accepted") is False:
            continue
        fl = g.get("fluid_type", "")
        comp_lbl = str(g.get("compartment") or g.get("zone") or "")
        if comp_lbl not in seen_comps:
            seen_comps.append(comp_lbl)
        ls = comp_styles[seen_comps.index(comp_lbl) % len(comp_styles)]
        col = grad_colors.get(fl, "#64748b")
        g_psi_m = (
            g.get("gradient_psi_ft", 0.0) / 0.3048
            if g.get("gradient_psi_ft")
            else g.get("density_gcc", 1.0) * 1.422
        )
        datum_p = g.get("datum_pressure")
        if datum_p and g_psi_m > 0:
            ref_z = (fpt_summary or {}).get("fwl", z_max)
            p_line = datum_p + g_psi_m * (z_eval - ref_z)
            prefix_lbl = f"[{comp_lbl}] " if len(seen_comps) > 1 and comp_lbl else ""
            ax1.plot(
                p_line,
                z_eval,
                color=col,
                linestyle=ls,
                lw=1.8,
                label=f"{prefix_lbl}{fl} ({g.get('density_gcc', 0.0):.2f} g/cc)",
                zorder=2,
            )

    # Overlay contacts
    contacts = (fpt_summary or {}).get("fpt_contacts", [])
    for c in contacts:
        c_depth = c.get("tvdss_p50")
        if c_depth and np.isfinite(c_depth):
            ax1.axhline(
                c_depth,
                color="#b91c1c",
                linestyle="-.",
                lw=1.5,
                label=f"{c.get('contact_type')}: {c_depth:.1f} m",
                zorder=3,
            )
            ax2.axhline(c_depth, color="#b91c1c", linestyle="-.", lw=1.5, zorder=3)

    ax1.invert_yaxis()
    ax1.set_xlabel("Formation Pressure (psia)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Depth (m TVDss)", fontsize=9.5, fontweight="bold")
    ax1.set_title(
        "Formation Pressure vs. TVDss & Fluid Regimes", fontsize=10.0, fontweight="bold"
    )
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="lower left", fontsize=7.2)

    # Panel 2: Excess Pressure / Hydraulic Head (honor shared regional reference if fitted)
    shared_ref = (fpt_summary or {}).get("shared_reference") or {}
    ref_grad_psi_m = float(shared_ref.get("gradient_psi_m") or 1.4206)
    ref_intercept = float(shared_ref.get("intercept_psi") or 0.0)
    ref_label = str(shared_ref.get("label") or "hydrostatic 0.433 psi/ft")
    for wn in wells:
        w_val = sorted(
            [p for p in valid_points if p["well_name"] == wn],
            key=lambda x: float(x["tvdss"]),
        )
        if w_val:
            z_pts = [float(p["tvdss"]) for p in w_val]
            p_pts = [float(p["pressure"]) for p in w_val]
            p_excess = [
                p - (ref_grad_psi_m * z + ref_intercept)
                for p, z in zip(p_pts, z_pts, strict=False)
            ]
            color = well_color_map[wn]
            ax2.plot(
                p_excess,
                z_pts,
                color=color,
                linestyle="-",
                marker="o",
                markersize=5,
                lw=1.2,
                alpha=0.85,
                label=wn,
            )

    ax2.invert_yaxis()
    ax2.set_xlabel(
        f"Excess Pressure P* (psi rel. to {ref_label})",
        fontsize=9.0,
        fontweight="bold",
    )
    ax2.set_ylabel("Depth (m TVDss)", fontsize=9.5, fontweight="bold")
    ax2.set_title(
        "Excess Pressure & Hydraulic Continuity Track", fontsize=10.0, fontweight="bold"
    )
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="lower left", fontsize=8.0)

    fig.suptitle(
        "Formation Pressure Tester (RFT/MDT/XPT) Fluid Gradients & Hydraulic Equilibrium",
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    return _save_fig(fig, "fig_6_2_fpt_pressure_plot.png", output_dir, url_prefix)


def generate_badhole_rhob_qc_plot(
    df: pd.DataFrame,
    well_names: Optional[List[str]] = None,
    badhole_rhob_summary: Optional[Dict[str, Any]] = None,
    target_zones: Optional[Sequence[str]] = None,
    depth_unit: str = "m",
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
) -> str:
    """Generate Figure 3.4: Bad-Hole RHOB Reconstruction QC (Good-Hole Parity & Washout Repair).

    Args:
        df (pd.DataFrame): Multi-well log DataFrame containing `RHOB`, `RHOB_SYN`, `RHOB_DEN_CORR`, `BADHOLE`.
        well_names (Optional[List[str]]): Optional subset of well names to filter.
        badhole_rhob_summary (Optional[Dict[str, Any]]): Summary metrics dict from `build_report_context`.
        target_zones (Optional[Sequence[str]]): Optional target reservoir zone names.
        depth_unit (str): Display depth unit (`'m'` or `'ft'`). Defaults to `'m'`.
        output_dir (Optional[Union[str, Path]]): Output directory for rendered PNG.
        url_prefix (Optional[str]): Optional URL prefix to prepend to filename.

    Returns:
        str: File path or URL to `fig_3_4_badhole_rhob_qc_plot.png`.
    """
    sub = _ensure_df_well_filter(df, well_names)
    if target_zones and "ZONES" in sub.columns and sub["ZONES"].notna().any():
        tz_set = {str(z).strip().upper() for z in target_zones if z}
        tz_df = sub[sub["ZONES"].astype(str).str.strip().str.upper().isin(tz_set)]
        if not tz_df.empty:
            sub = tz_df

    d_scale = 3.28084 if str(depth_unit).lower() == "ft" else 1.0
    d_unit_lbl = "ft" if str(depth_unit).lower() == "ft" else "m"

    fig = Figure(figsize=(11.8, 4.6))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.15], wspace=0.32)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    rhob_raw = _get_numeric_series(sub, "RHOB_ORI", "RHOB_ENV_CORR", "RHOB")
    rhob_syn = _get_numeric_series(sub, "RHOB_SYN")
    rhob_corr = _get_numeric_series(sub, "RHOB_DEN_CORR")
    bh_flag = _get_numeric_series(sub, "BADHOLE", "BAD_HOLE").fillna(0.0) >= 0.5
    coal_flag = _get_numeric_series(sub, "COAL_FLAG").fillna(0.0) >= 0.5
    good_mask = rhob_raw.notna() & rhob_syn.notna() & (~bh_flag) & (~coal_flag)

    if good_mask.any():
        x = rhob_raw[good_mask].to_numpy(dtype=float)
        y = rhob_syn[good_mask].to_numpy(dtype=float)
        if len(x) > 2000:
            idx = np.linspace(0, len(x) - 1, 2000, dtype=int)
            x, y = x[idx], y[idx]
        ax1.scatter(x, y, s=11, alpha=0.55, color="#0284c7", label="Good-Hole Samples")
        lo = min(float(np.nanpercentile(x, 1)), 1.95)
        hi = max(float(np.nanpercentile(x, 99)), 2.85)
        ax1.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="1:1 Parity")
        ax1.plot(
            [lo, hi],
            [lo + 0.05, hi + 0.05],
            ":",
            color="#64748b",
            lw=1.0,
            label="±0.05 g/cc",
        )
        ax1.plot([lo, hi], [lo - 0.05, hi - 0.05], ":", color="#64748b", lw=1.0)
        summary = badhole_rhob_summary or {}
        r2_s = summary.get("good_hole_r2")
        rmse_s = summary.get("good_hole_rmse")
        stat_txt = (
            f"Good-Hole R²={r2_s:.2f}, RMSE={rmse_s:.3f} g/cc"
            if r2_s is not None and rmse_s is not None
            else f"n={int(good_mask.sum())} good-hole samples"
        )
        ax1.set_title(
            f"Good-Hole Calibration ({stat_txt})", fontsize=8.8, fontweight="bold"
        )
        ax1.set_xlabel("Measured RHOB (g/cc)", fontsize=8.5, fontweight="bold")
        ax1.set_ylabel("Synthetic RHOB_SYN (g/cc)", fontsize=8.5, fontweight="bold")
        ax1.legend(loc="upper left", fontsize=7.2)
        ax1.grid(True, linestyle=":", alpha=0.5)
    else:
        ax1.text(0.5, 0.5, "RHOB_SYN unavailable", ha="center", va="center")

    # Panel 2: Depth track of RHOB vs RHOB_DEN_CORR with BADHOLE / COAL shading
    depth_s = _get_numeric_series(sub, "DEPTH")
    if depth_s.notna().any() and rhob_raw.notna().any() and rhob_corr.notna().any():
        # Focus on the primary well with most reconstructed points
        plot_sub = sub
        if "WELL_NAME" in sub.columns and sub["WELL_NAME"].nunique() > 1:
            best_w = (
                sub.groupby("WELL_NAME")
                .apply(
                    lambda g: int(
                        (_get_numeric_series(g, "DEN_CORR_FLAG").fillna(0) >= 0.5).sum()
                    )
                )
                .idxmax()
            )
            plot_sub = sub[sub["WELL_NAME"] == best_w]
        d_vals = _get_numeric_series(plot_sub, "DEPTH").to_numpy(dtype=float) * d_scale
        r_raw = _get_numeric_series(
            plot_sub, "RHOB_ORI", "RHOB_ENV_CORR", "RHOB"
        ).to_numpy(dtype=float)
        r_cor = _get_numeric_series(plot_sub, "RHOB_DEN_CORR").to_numpy(dtype=float)
        bh_p = (
            _get_numeric_series(plot_sub, "BADHOLE", "BAD_HOLE").fillna(0.0) >= 0.5
        ).to_numpy()
        ax2.plot(r_raw, d_vals, color="#94a3b8", lw=1.1, label="Original RHOB")
        ax2.plot(
            r_cor, d_vals, color="#dc2626", lw=1.3, label="Reconstructed RHOB_DEN_CORR"
        )
        if bh_p.any():
            ax2.fill_betweenx(
                d_vals,
                1.85,
                2.95,
                where=bh_p,
                color="#f59e0b",
                alpha=0.18,
                label="BADHOLE Interval",
            )
        ax2.invert_yaxis()
        ax2.set_xlim(1.85, 2.95)
        ax2.set_xlabel("Bulk Density (g/cc)", fontsize=8.5, fontweight="bold")
        ax2.set_ylabel(
            f"Measured Depth ({d_unit_lbl} MD)", fontsize=8.5, fontweight="bold"
        )
        ax2.set_title(
            "Washout Repair Profile (Raw vs Reconstructed RHOB)",
            fontsize=8.8,
            fontweight="bold",
        )
        ax2.legend(loc="lower left", fontsize=7.2)
        ax2.grid(True, linestyle=":", alpha=0.5)
    else:
        ax2.axis("off")

    return _save_fig(fig, "fig_3_4_badhole_rhob_qc_plot.png", output_dir, url_prefix)


def generate_facies_drt_qc_plot(
    facies_drt_summary: Dict[str, Any],
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
) -> str:
    """Generate Figure 5.2: Geological Core Facies vs Estimated DRT Concordance Heatmap & FZI Summary.

    Args:
        facies_drt_summary (Dict[str, Any]): Output dictionary from `compute_facies_drt_comparison`.
        output_dir (Optional[Union[str, Path]]): Output directory for rendered PNG.
        url_prefix (Optional[str]): Optional URL prefix to prepend to filename.

    Returns:
        str: File path or URL to `fig_5_2_facies_drt_qc_plot.png`.
    """
    fig = Figure(figsize=(11.8, 4.5))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.2, 1.0], wspace=0.35)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    cont = (facies_drt_summary or {}).get("contingency") or {}
    row_labels = cont.get("facies_names") or cont.get("row_labels") or []
    col_labels = cont.get("drt_labels") or cont.get("col_labels") or []
    norm_rows = cont.get("norm_row") or cont.get("row_pct") or []
    counts = cont.get("counts") or []
    metrics = (facies_drt_summary or {}).get("metrics") or {}

    if row_labels and col_labels and norm_rows:
        mat = np.asarray(norm_rows, dtype=float)
        if np.nanmax(mat) <= 1.01:
            mat = mat * 100.0
        im = ax1.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")
        ax1.set_xticks(range(len(col_labels)))
        ax1.set_xticklabels([f"DRT {c}" for c in col_labels], fontsize=8)
        ax1.set_yticks(range(len(row_labels)))
        ax1.set_yticklabels([str(r)[:22] for r in row_labels], fontsize=8)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                cnt = counts[i][j] if i < len(counts) and j < len(counts[i]) else 0
                if cnt > 0:
                    txt_col = "#ffffff" if val >= 55.0 else "#0f172a"
                    ax1.text(
                        j,
                        i,
                        f"{val:.0f}%\n({cnt})",
                        ha="center",
                        va="center",
                        fontsize=7.2,
                        color=txt_col,
                        fontweight="bold",
                    )
        cbar = fig.colorbar(im, ax=ax1, pad=0.02, fraction=0.046)
        cbar.set_label("Row Share (%)", fontsize=8)
        rho_s = metrics.get("spearman_rho")
        kap_s = metrics.get("weighted_kappa")
        sub_t = (
            f"Spearman ρ={rho_s:.2f}, Weighted κ={kap_s:.2f}"
            if rho_s is not None and kap_s is not None
            else "Row-Normalized Contingency"
        )
        ax1.set_title(
            f"Core Facies × Estimated DRT ({sub_t})", fontsize=8.8, fontweight="bold"
        )
        ax1.set_xlabel(
            "Estimated Discrete Rock Type (DRT)", fontsize=8.5, fontweight="bold"
        )
        ax1.set_ylabel("Core Geological Facies", fontsize=8.5, fontweight="bold")
    else:
        ax1.text(
            0.5, 0.5, "Insufficient Facies × DRT overlap", ha="center", va="center"
        )

    per_f = (facies_drt_summary or {}).get("per_facies") or []
    if per_f:
        f_names = [str(r.get("facies", ""))[:18] for r in per_f]
        k_meds = [
            float(r.get("median_perm") or r.get("median_fzi") or 0.0) for r in per_f
        ]
        metric_lbl = (
            "Median Core Perm (mD)"
            if any(r.get("median_perm") for r in per_f)
            else "Median FZI (µm)"
        )
        y_pos = np.arange(len(f_names))
        bars = ax2.barh(
            y_pos,
            [max(v, 1e-3) for v in k_meds],
            color=[PALETTE[i % len(PALETTE)] for i in range(len(f_names))],
            alpha=0.85,
        )
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(f_names, fontsize=8)
        ax2.invert_yaxis()
        if max(k_meds, default=0.0) > 10.0:
            ax2.set_xscale("log")
        ax2.set_xlabel(metric_lbl, fontsize=8.5, fontweight="bold")
        ax2.set_title(
            "Per-Facies Petrophysical Ranking", fontsize=8.8, fontweight="bold"
        )
        ax2.grid(True, axis="x", linestyle=":", alpha=0.5)
        for bar, r in zip(bars, per_f, strict=False):
            n_pt = int(r.get("overlap_count", r.get("count", 0)))
            ax2.text(
                bar.get_width() * 1.05,
                bar.get_y() + bar.get_height() / 2.0,
                f"n={n_pt}",
                va="center",
                fontsize=7.2,
                color="#334155",
            )
    else:
        ax2.axis("off")

    return _save_fig(fig, "fig_5_2_facies_drt_qc_plot.png", output_dir, url_prefix)


def generate_mud_gas_plot(
    df: pd.DataFrame,
    well_names: Optional[List[str]] = None,
    mud_gas_summary: Optional[Dict[str, Any]] = None,
    target_zones: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    url_prefix: Optional[str] = None,
) -> str:
    """Generate Figure 6.3: Mud-Gas Chromatograph Haworth (Wh/Bh/Ch) & Pixler (C1/C2 vs C1/C3) Fluid Typing.

    Args:
        df (pd.DataFrame): Multi-well log DataFrame with `GAS_WH`, `GAS_BH`, `GAS_CH`, `GAS_C1_C2`, `GAS_C1_C3`.
        well_names (Optional[List[str]]): Optional subset of well names to filter.
        mud_gas_summary (Optional[Dict[str, Any]]): Summary dict including peak records from `build_report_context`.
        target_zones (Optional[Sequence[str]]): Optional target reservoir zone names.
        output_dir (Optional[Union[str, Path]]): Output directory for rendered PNG.
        url_prefix (Optional[str]): Optional URL prefix to prepend to filename.

    Returns:
        str: File path or URL to `fig_6_3_mud_gas_plot.png`.
    """
    sub = _ensure_df_well_filter(df, well_names)
    if target_zones and "ZONES" in sub.columns and sub["ZONES"].notna().any():
        tz_set = {str(z).strip().upper() for z in target_zones if z}
        tz_df = sub[sub["ZONES"].astype(str).str.strip().str.upper().isin(tz_set)]
        if not tz_df.empty:
            sub = tz_df

    fig = Figure(figsize=(11.8, 4.5))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.0], wspace=0.32)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    wh = _get_numeric_series(sub, "GAS_WH")
    bh = _get_numeric_series(sub, "GAS_BH")
    c12 = _get_numeric_series(sub, "GAS_C1_C2")
    c13 = _get_numeric_series(sub, "GAS_C1_C3")

    peaks = (mud_gas_summary or {}).get("peaks_table") or []
    pk_wh = [
        float(p["wh"])
        for p in peaks
        if p.get("wh") is not None and p.get("bh") is not None
    ]
    pk_bh = [
        float(p["bh"])
        for p in peaks
        if p.get("wh") is not None and p.get("bh") is not None
    ]
    pk_c12 = [
        float(p["c1_c2"])
        for p in peaks
        if p.get("c1_c2") is not None and p.get("c1_c3") is not None
    ]
    pk_c13 = [
        float(p["c1_c3"])
        for p in peaks
        if p.get("c1_c2") is not None and p.get("c1_c3") is not None
    ]

    # Panel 1: Haworth Wetness (Wh) vs Balance (Bh)
    m_hb = wh.notna() & bh.notna() & (wh >= 0) & (bh > 0)
    if m_hb.any() or pk_wh:
        if m_hb.any():
            xv = wh[m_hb].to_numpy(dtype=float)
            yv = bh[m_hb].to_numpy(dtype=float)
            if len(xv) > 2000:
                idx = np.linspace(0, len(xv) - 1, 2000, dtype=int)
                xv, yv = xv[idx], yv[idx]
            ax1.scatter(
                xv, yv, s=12, alpha=0.55, color="#0ea5e9", label="Log Mud-Gas Samples"
            )
        if pk_wh:
            ax1.scatter(
                pk_wh,
                pk_bh,
                s=46,
                marker="D",
                color="#dc2626",
                edgecolors="#0f172a",
                zorder=5,
                label="Gas Show Peaks",
            )
        ax1.axvline(0.5, color="#64748b", linestyle=":", lw=1.0)
        ax1.axvline(
            17.5, color="#16a34a", linestyle="--", lw=1.1, label="Oil/Gas Wh=17.5%"
        )
        ax1.axvline(
            40.0, color="#9333ea", linestyle="--", lw=1.0, label="Residual Wh=40%"
        )
        ax1.axhline(100.0, color="#ea580c", linestyle=":", lw=1.0)
        ax1.set_yscale("log")
        ax1.set_xlim(0.0, 65.0)
        ax1.set_ylim(0.1, 1000.0)
        ax1.set_xlabel("Haworth Wetness Ratio Wh (%)", fontsize=8.5, fontweight="bold")
        ax1.set_ylabel("Haworth Balance Ratio Bh", fontsize=8.5, fontweight="bold")
        ax1.set_title(
            "Haworth Gas Ratio Fluid Diagnostic (Wh vs Bh)",
            fontsize=8.8,
            fontweight="bold",
        )
        ax1.legend(loc="upper right", fontsize=7.0)
        ax1.grid(True, which="both", linestyle=":", alpha=0.5)
    else:
        ax1.text(0.5, 0.5, "Haworth Wh/Bh curves unavailable", ha="center", va="center")

    # Panel 2: Pixler C1/C2 vs C1/C3
    m_px = c12.notna() & c13.notna() & (c12 > 0) & (c13 > 0)
    if m_px.any() or pk_c12:
        if m_px.any():
            xv = c12[m_px].to_numpy(dtype=float)
            yv = c13[m_px].to_numpy(dtype=float)
            if len(xv) > 2000:
                idx = np.linspace(0, len(xv) - 1, 2000, dtype=int)
                xv, yv = xv[idx], yv[idx]
            ax2.scatter(xv, yv, s=12, alpha=0.55, color="#10b981", label="Log Samples")
        if pk_c12:
            ax2.scatter(
                pk_c12,
                pk_c13,
                s=46,
                marker="D",
                color="#dc2626",
                edgecolors="#0f172a",
                zorder=5,
                label="Gas Show Peaks",
            )
        ax2.axvspan(
            2.0,
            15.0,
            color="#16a34a",
            alpha=0.08,
            label="Pixler Oil Window (C1/C2: 2–15)",
        )
        ax2.axvspan(
            15.0,
            65.0,
            color="#ea580c",
            alpha=0.08,
            label="Pixler Gas Window (C1/C2: 15–65)",
        )
        ax2.set_xscale("log")
        ax2.set_yscale("log")
        ax2.set_xlim(1.0, 200.0)
        ax2.set_ylim(1.0, 500.0)
        ax2.set_xlabel("Pixler Ratio C1 / C2", fontsize=8.5, fontweight="bold")
        ax2.set_ylabel("Pixler Ratio C1 / C3", fontsize=8.5, fontweight="bold")
        ax2.set_title(
            "Pixler Hydrocarbon Typing (C1/C2 vs C1/C3)",
            fontsize=8.8,
            fontweight="bold",
        )
        ax2.legend(loc="lower right", fontsize=7.0)
        ax2.grid(True, which="both", linestyle=":", alpha=0.5)
    else:
        ax2.axis("off")

    return _save_fig(fig, "fig_6_3_mud_gas_plot.png", output_dir, url_prefix)
