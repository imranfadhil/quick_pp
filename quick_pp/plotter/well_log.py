"""Interactive Plotly multi-track well log composite plotting utilities."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quick_pp.plotter.well_log_config import (
    COLOR_DICT,
    TRACE_DEFS,
    UNCERTAINTY_FILL_DICT,
    XAXIS_DEFS,
)


def _color_to_rgba(color_str: str, alpha: float = 0.20) -> str:
    """Convert a hex color string (e.g., '#0000FF') to an rgba(...) string."""
    if not isinstance(color_str, str):
        return f"rgba(38, 38, 38, {alpha})"
    c = color_str.strip()
    if c.startswith("#") and len(c) == 7:
        try:
            r = int(c[1:3], 16)
            g = int(c[3:5], 16)
            b = int(c[5:7], 16)
            return f"rgba({r}, {g}, {b}, {alpha})"
        except ValueError:
            pass
    return f"rgba(38, 38, 38, {alpha})"


# --- Helper to add traces from trace_defs ---
def add_defined_traces(
    fig, df, index, no_of_track, trace_defs, xaxis_defs=None, **kwargs
):
    """Add predefined traces to a Plotly figure.

    Args:
        fig (plotly.graph_objects.Figure): The Plotly figure to add traces to.
        df (pd.DataFrame): The DataFrame containing the log data.
        index (pd.Series): The depth index for the y-axis.
        no_of_track (int): The total number of tracks in the plot.
        trace_defs (dict): A dictionary defining the traces and their styles.
        xaxis_defs (dict, optional): Axis configuration dictionary used to distinguish primary vs overlay axes.
        **kwargs: Additional keyword arguments to pass to `go.Scatter`.

    Returns:
        plotly.graph_objects.Figure: The figure with the added traces.
    """
    eff_xdefs = xaxis_defs if xaxis_defs is not None else XAXIS_DEFS
    primary_track_claimed = set()
    next_overlay_ix = no_of_track + 1
    litho_count = 0
    for col, trace_def in trace_defs.items():
        # Skip special cases handled separately
        if col in ["COAL_FLAG", "ZONES"]:
            continue

        style = dict(trace_def.get("style", {}))
        is_litho = style.get("stackgroup") == "litho"

        # For lithology curves, only add to the track if available with non-zero data
        if is_litho:
            if (
                col not in df.columns
                or not df[col].notna().any()
                or not (df[col].dropna() > 1e-4).any()
            ):
                continue
            if litho_count == 0:
                style["fill"] = "tozerox"
            else:
                style["fill"] = "tonextx"
            litho_count += 1

        # For optional spectral GR curves, only add to Track 1 if available with non-zero data
        if col in ["POTA", "THOR", "URAN", "CGR"]:
            if (
                col not in df.columns
                or not df[col].notna().any()
                or not (df[col].dropna() > 1e-4).any()
            ):
                continue

        # For optional SP curve, only add to Track 1 if present with finite data (SP may be negative or zero)
        if col == "SP":
            if (
                col not in df.columns
                or not pd.to_numeric(df[col], errors="coerce").notna().any()
            ):
                continue

        track_num = int(trace_def["track"])
        trace_args = {
            "x": round(df[col], 3) if df[col].dtype == "float64" else df[col],
            "y": index,
            "name": col,
            **kwargs,
        }
        trace_args.update(style)
        fig.add_trace(
            go.Scatter(**trace_args),
            row=1,
            col=track_num,
            secondary_y=trace_def.get("secondary_y", False),
        )
        # Keep the first non-overlay trace per track on the subplot's primary x-axis (x, x2..xN);
        # assign every subsequent visible-axis trace its own overlay x-axis (x{N+1}, x{N+2}, ...)
        # so optional curves (e.g. CGR/POTA/THOR/URAN/DTS) never collide with or shift track base axes.
        if not trace_def.get("hide_xaxis", True):
            ax_cfg = eff_xdefs.get(col, {})
            if track_num not in primary_track_claimed and "overlaying" not in ax_cfg:
                primary_track_claimed.add(track_num)
            else:
                fig.data[-1].update(xaxis=f"x{next_overlay_ix}")
                next_overlay_ix += 1

    return fig


def add_uncertainty_traces(fig, df, index, trace_defs):
    """Add P10–P90 shaded uncertainty band traces around ML-predicted log curves.

    For any defined curve `<COL>` where `<COL>_P10` and `<COL>_P90` exist and contain
    valid data in `df`, this function adds a pair of invisible boundary traces filled
    with `fill='tonextx'` on the exact same track and x-axis as `<COL>`.

    Args:
        fig (plotly.graph_objects.Figure): The Plotly figure with defined traces already added.
        df (pd.DataFrame): The DataFrame containing log curves and `<COL>_P10`/`<COL>_P90` columns.
        index (pd.Series): The depth index for the y-axis.
        trace_defs (dict): Dictionary defining the traces and their tracks.

    Returns:
        plotly.graph_objects.Figure: The figure with P10–P90 shaded uncertainty bands added.
    """
    for col, trace_def in trace_defs.items():
        if col in ["COAL_FLAG", "ZONES"] or trace_def.get("style", {}).get(
            "stackgroup"
        ):
            continue

        p10_col = f"{col}_P10"
        p50_col = f"{col}_P50"
        p90_col = f"{col}_P90"
        if p10_col not in df.columns or p90_col not in df.columns:
            continue
        if not (df[p10_col].notna().any() and df[p90_col].notna().any()):
            continue

        parent_trace = next((t for t in fig.data if t.name == col), None)
        parent_xaxis = (
            getattr(parent_trace, "xaxis", None) if parent_trace is not None else None
        )
        track = trace_def["track"]
        sec_y = trace_def.get("secondary_y", False)

        fill_rgba = UNCERTAINTY_FILL_DICT.get(
            col, _color_to_rgba(COLOR_DICT.get(col, "#262626"), alpha=0.20)
        )

        x_p10 = round(df[p10_col], 3) if df[p10_col].dtype == "float64" else df[p10_col]
        x_p90 = round(df[p90_col], 3) if df[p90_col].dtype == "float64" else df[p90_col]

        fig.add_trace(
            go.Scatter(
                x=x_p10,
                y=index,
                name=p10_col,
                mode="lines",
                line={"width": 0, "color": "rgba(0,0,0,0)"},
                showlegend=False,
                hovertemplate=f"<b>{p10_col}</b>: %{{x}}<extra></extra>",
            ),
            row=1,
            col=track,
            secondary_y=sec_y,
        )
        fig.add_trace(
            go.Scatter(
                x=x_p90,
                y=index,
                name=p90_col,
                mode="lines",
                line={"width": 0, "color": "rgba(0,0,0,0)"},
                fill="tonextx",
                fillcolor=fill_rgba,
                showlegend=False,
                hovertemplate=f"<b>{p90_col}</b>: %{{x}}<extra></extra>",
            ),
            row=1,
            col=track,
            secondary_y=sec_y,
        )

        if parent_xaxis:
            fig.data[-2].update(xaxis=parent_xaxis)
            fig.data[-1].update(xaxis=parent_xaxis)

        if p50_col in df.columns and df[p50_col].notna().any():
            x_p50 = (
                round(df[p50_col], 3) if df[p50_col].dtype == "float64" else df[p50_col]
            )
            fig.add_trace(
                go.Scatter(
                    x=x_p50,
                    y=index,
                    name=p50_col,
                    mode="lines",
                    line={
                        "width": 1,
                        "dash": "dash",
                        "color": COLOR_DICT.get(col, "#262626"),
                    },
                    showlegend=False,
                    hovertemplate=f"<b>{p50_col}</b>: %{{x}}<extra></extra>",
                ),
                row=1,
                col=track,
                secondary_y=sec_y,
            )
            if parent_xaxis:
                fig.data[-1].update(xaxis=parent_xaxis)

        # Also expose SW_P10 / SW_P50 / SW_P90 on Track 6 alongside SWT_P10 / SWT_P50 / SWT_P90
        if col == "SWT":
            for sw_pct in ("SW_P10", "SW_P50", "SW_P90"):
                if sw_pct in df.columns and df[sw_pct].notna().any():
                    x_sw = (
                        round(df[sw_pct], 3)
                        if df[sw_pct].dtype == "float64"
                        else df[sw_pct]
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=x_sw,
                            y=index,
                            name=sw_pct,
                            mode="lines",
                            line={"width": 0, "color": "rgba(0,0,0,0)"},
                            showlegend=False,
                            hovertemplate=f"<b>{sw_pct}</b>: %{{x}}<extra></extra>",
                        ),
                        row=1,
                        col=track,
                        secondary_y=sec_y,
                    )
                    if parent_xaxis:
                        fig.data[-1].update(xaxis=parent_xaxis)

    return fig


def add_crossover_traces(df):
    """Calculate and add gas crossover shading traces to the DataFrame.

    If 'NPHI' and 'RHOB' are present, this function calculates the region
    where neutron porosity crosses over bulk density, indicating potential
    gas zones. It adds 'RHOB_ON_NPHI_SCALE', 'GAS_XOVER_TOP', and
    'GAS_XOVER_BOTTOM' columns to the DataFrame for plotting.

    Returns:
        pd.DataFrame: The DataFrame with added crossover-related columns.

    """
    if (
        "NPHI" in df.columns
        and "RHOB" in df.columns
        and "NPHI_XOVER_BOTTOM" not in df.columns
    ):
        rhob_min, rhob_max = 1.95, 2.95
        nphi_min_scale, nphi_max_scale = 0.45, -0.15
        rhob_on_nphi_scale = nphi_min_scale + (df["RHOB"] - rhob_min) * (
            nphi_max_scale - nphi_min_scale
        ) / (rhob_max - rhob_min)
        crossover_condition = df["NPHI"] < rhob_on_nphi_scale
        # Fill first and last crossover_condition values with False to avoid edge effects when plotting
        if len(crossover_condition) > 0:
            crossover_condition.iloc[0] = False
            crossover_condition.iloc[-1] = False
        df["RHOB_ON_NPHI_SCALE"] = rhob_on_nphi_scale
        df["GAS_XOVER_TOP"] = np.where(
            crossover_condition, rhob_on_nphi_scale, nphi_min_scale
        )
        df["GAS_XOVER_BOTTOM"] = np.where(
            crossover_condition, df["NPHI"], nphi_min_scale
        )
    return df


def add_rock_flag_traces(df):
    """Prepare rock flag data for plotting by one-hot encoding.

    If a 'ROCK_FLAG' column exists, this function:
    1. Converts it to integer type.
    2. Assigns a unique color to each flag value in `COLOR_DICT`.
    3. One-hot encodes the 'ROCK_FLAG' column into separate 'ROCK_FLAG_X' columns.

    Returns:
        pd.DataFrame: The DataFrame with one-hot encoded rock flag columns.

    """
    if "ROCK_FLAG" in df.columns:
        # Add ROCK_FLAG colors
        df["ROCK_FLAG"] = df["ROCK_FLAG"].fillna(0).astype(int)
        no_of_rock_flags = df["ROCK_FLAG"].nunique() + 1
        df["ROCK_FLAG"] = df["ROCK_FLAG"].fillna(no_of_rock_flags)
        sorted_rock_flags = sorted(df["ROCK_FLAG"].unique().tolist())
        for i, rock_flag in enumerate(sorted_rock_flags):
            lightness = 100 - (i / no_of_rock_flags * 100)
            fill_color = f"hsl(30, 70%, {lightness}%)"
            COLOR_DICT[f"ROCK_FLAG_{rock_flag}"] = fill_color
            # print(f"i: {i}, rock_flag: {rock_flag}, fill_color: {fill_color}")

        df["ROCK_FLAG"] = df["ROCK_FLAG"].astype("category")
        df = df.drop(columns=[c for c in df.columns if "ROCK_FLAG_" in c])
        df = pd.get_dummies(df, columns=["ROCK_FLAG"], prefix="ROCK_FLAG", dtype=int)
        if "ROCK_FLAG_0" not in df.columns:
            df["ROCK_FLAG_0"] = 0
    return df


def fix_missing_volumetrics(df):
    """Ensure standard volumetric columns exist and fill NaNs.

    Iterates through a predefined list of volumetric curve names. If a column
    exists, it fills missing values with 0. If it doesn't exist, it is not added.

    Returns:
        pd.DataFrame: The DataFrame with NaNs filled in volumetric columns.
    """
    volumetrics = [
        "VCLAY",
        "VSILT",
        "VSAND",
        "VCALC",
        "VDOLO",
        "VGAS",
        "VOIL",
        "VHC",
        "VFELD",
        "VKAOL",
        "VANHY",
        "VGYPS",
        "VHALI",
        "VPYRI",
        "VCOAL",
        "VILLI",
        "VSMEC",
        "VCHLO",
        "VGLAUC",
        "VMUSC",
        "VBIOT",
        "VKFELD",
        "VALBI",
        "VSIDE",
        "VANKE",
        "VKERO",
    ]
    for col in volumetrics:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    return df


def fix_missing_depths(df: pd.DataFrame) -> pd.DataFrame:
    """Resamples a DataFrame to a regular depth interval.

    This function addresses gaps in depth data by creating a complete,
    evenly-spaced depth range and merging the original data onto it. It uses
    the most common depth interval found in the data as the new step.

    Args:
        df (pd.DataFrame): The input DataFrame, which must contain a 'DEPTH' column.

    Returns:
        pd.DataFrame: A new, resampled DataFrame with consistent depth steps.
                      Returns an empty DataFrame if the input is invalid.
    """
    if df.empty or "DEPTH" not in df.columns or df["DEPTH"].nunique() < 2:
        # Cannot process if DataFrame is empty, no 'DEPTH' column,
        # or not enough data points to determine an interval.
        return pd.DataFrame(columns=df.columns)

    # --- FIX: Sort the right DataFrame (df) by the merge key ('DEPTH') ---
    # This is required by pd.merge_asof.
    df = df.sort_values(by="DEPTH").reset_index(drop=True)

    # Calculate the most common depth interval (step).
    # Using the median of positive differences is more robust against outliers.
    depth_diffs = df["DEPTH"].diff()
    if depth_diffs.iloc[1:].empty:  # Check if diff() resulted in an empty series
        return df  # Not enough data to resample, return sorted original
    depth_step = depth_diffs.iloc[1:].median()

    # If the calculated step is zero or negative, we can't proceed.
    if depth_step <= 0:
        return df  # Return the sorted original DataFrame

    depth_min = df["DEPTH"].min()
    depth_max = df["DEPTH"].max()

    # Create a new, complete depth range.
    # The tolerance ensures the max depth is included in the range.
    complete_depths = np.arange(depth_min, depth_max + depth_step, depth_step)

    # Create a new DataFrame with the complete depth range.
    df_complete = pd.DataFrame({"DEPTH": complete_depths})

    # Merge the original data onto the complete depth range.
    # 'direction="nearest"' finds the closest original depth for each new depth point.
    df_resampled = pd.merge_asof(
        df_complete, df, on="DEPTH", direction="nearest", tolerance=depth_step
    )

    return df_resampled


def plotly_log(
    well_data,
    well_name: str = "",
    depth_uom="",
    trace_defs: dict = None,
    xaxis_defs: dict = None,
    column_widths: list = None,
    datum_elevation: float = None,
):
    """Generate a multi-track well log plot using Plotly.

    This function creates a comprehensive, interactive well log plot with multiple
    tracks, supporting various log types, custom styling, and special overlays
    like gas crossover, rock flags, and formation tops.

    Args:
        well_data (pd.DataFrame): The primary DataFrame containing well log data.
                                  It must include a 'DEPTH' column.
        well_name (str, optional): The name of the well, to be displayed as the plot title. Defaults to ''.
        depth_uom (str, optional): The unit of measurement for depth (e.g., 'm', 'ft'). Defaults to "".
        trace_defs (dict, optional): A dictionary to define and style traces. If not provided,
                                     defaults to `TRACE_DEFS` from the config.
        xaxis_defs (dict, optional): A dictionary to configure x-axes. If not provided,
                                     defaults to `XAXIS_DEFS` from the config.
        column_widths (list, optional): A list of relative widths for each track.
                                        If empty, all tracks will have equal width. Defaults to [].

    Returns:
        go.Figure: A Plotly Figure object representing the well log plot.

    Example:
        >>> from quick_pp.plotter import plotly_log
        >>> fig = plotly_log(well_df, well_name='MyWell', depth_uom='m')
        >>> fig.show()
    """
    trace_defs = trace_defs or TRACE_DEFS
    xaxis_defs = xaxis_defs or XAXIS_DEFS
    no_of_track = max([trace["track"] for trace in trace_defs.values()])
    column_widths = column_widths or [1] * no_of_track
    df = well_data.copy()

    # Fix missing depths
    df = fix_missing_depths(df)
    index = df.DEPTH

    # Add yellow shaded crossover if NPHI RHOB present in df
    df = add_crossover_traces(df)

    # Alias SW -> SWT if SWT is absent so Track 6 displays saturation and its P10-P50-P90 band
    if "SWT" not in df.columns or df["SWT"].isna().all():
        if "SW" in df.columns and df["SW"].notna().any():
            df["SWT"] = df["SW"]
        elif "SW_P50" in df.columns and df["SW_P50"].notna().any():
            df["SWT"] = df["SW_P50"]
        elif "SWT_P50" in df.columns and df["SWT_P50"].notna().any():
            df["SWT"] = df["SWT_P50"]
    for pct in ("P10", "P50", "P90"):
        sw_col = f"SW_{pct}"
        swt_col = f"SWT_{pct}"
        if sw_col in df.columns and (
            swt_col not in df.columns or df[swt_col].isna().all()
        ):
            df[swt_col] = df[sw_col]
        elif swt_col in df.columns and (
            sw_col not in df.columns or df[sw_col].isna().all()
        ):
            df[sw_col] = df[swt_col]

    # Ensure all required columns exist (fill with NaN if missing),
    # but do NOT inject fake columns for optional lithology curves if absent from the data.
    for k in trace_defs.keys():
        if k not in df.columns:
            if trace_defs[k].get("style", {}).get("stackgroup") == "litho" or k in [
                "POTA",
                "THOR",
                "URAN",
                "CGR",
                "SP",
            ]:
                continue
            df[k] = np.nan

    # One-hot encode ROCK_FLAG if present
    df = add_rock_flag_traces(df)

    # Fix missing volumetrics
    df = fix_missing_volumetrics(df)

    fig = make_subplots(
        rows=1,
        cols=no_of_track,
        shared_yaxes=True,
        horizontal_spacing=0.02,
        column_widths=column_widths,
        specs=[list([{"secondary_y": True}] * no_of_track)],
    )
    fig = add_defined_traces(
        fig, df, index, no_of_track, trace_defs, xaxis_defs=xaxis_defs
    )
    fig = add_uncertainty_traces(fig, df, index, trace_defs)

    # --- ROCK_FLAG_X traces (special style, always on track 7, secondary_y=False) ---
    if (
        "ROCK_FLAG_0" in df.columns
        and no_of_track >= 7
        and "ROCK_FLAG_0" in trace_defs.keys()
    ):
        rock_flag_columns = [col for col in df.columns if col.startswith("ROCK_FLAG_")]
        # Remove 'ROCK_FLAG_0' if it already exists as a trace in fig.data
        if any(trace.name == "ROCK_FLAG_0" for trace in fig.data):
            rock_flag_columns.remove("ROCK_FLAG_0")
        fig.update_traces(selector={"name": "ROCK_FLAG_0"}, visible=False)
        for feature in rock_flag_columns:
            fig.add_trace(
                go.Scatter(
                    x=df[feature].replace(0, -999.25),
                    y=index,
                    line_color=COLOR_DICT[feature],
                    name=feature,
                    fill="tozerox",
                    fillcolor=COLOR_DICT.get(feature, "#000000"),
                ),
                row=1,
                col=7,
                secondary_y=False,
            )

    # --- COAL_FLAG traces (special style, always on tracks 4-8, secondary_y=True) ---
    if "COAL_FLAG" in df.columns and no_of_track >= 8:
        COAL_FLAG_HOVER = np.where(
            df["COAL_FLAG"] == 1, "COAL_FLAG<extra></extra>", "<extra></extra>"
        )
        df["COAL_FLAG"] = df["COAL_FLAG"].replace(
            {0: 1e-3, 1: 1e9}
        )  # Cater for plotting on log scale
        for c in [4, 5, 6, 7, 8]:
            fig.add_trace(
                go.Scatter(
                    x=df["COAL_FLAG"],
                    y=index,
                    text=COAL_FLAG_HOVER,
                    line_width=0,
                    fill="tozerox",
                    fillcolor="rgba(0,0,0,1)",
                    hovertemplate="%{text}",
                ),
                row=1,
                col=c,
                secondary_y=True,
            )

    # Add ZONES to hover box in each tracks if available
    if "ZONES" in df.columns:
        for c in range(1, no_of_track + 1):
            fig.add_trace(
                go.Scatter(
                    x=np.zeros(len(df)),
                    y=index,
                    name="ZONES",
                    line={"width": 0},
                    text=df["ZONES"],
                    hovertemplate="<b>ZONES</b>: %{text}<extra></extra>",
                ),
                row=1,
                col=c,
                secondary_y=False,
            )

    # Resolve TVDSS if not present but TVD and datum_elevation are provided
    tvd_col = next(
        (c for c in ("TVD", "tvd", "DEPT_TVD", "DEPTH_TVD") if c in df.columns), None
    )
    tvdss_col = next(
        (c for c in ("TVDSS", "tvdss", "DEPT_TVDSS", "DEPTH_TVDSS") if c in df.columns),
        None,
    )

    if tvdss_col is None and tvd_col is not None and datum_elevation is not None:
        try:
            df["TVDSS"] = pd.to_numeric(df[tvd_col], errors="coerce") - float(
                datum_elevation
            )
            tvdss_col = "TVDSS"
        except Exception:
            pass

    # Add TVD to hover box in each track if available
    if tvd_col:
        for c in range(1, no_of_track + 1):
            fig.add_trace(
                go.Scatter(
                    x=df[tvd_col],
                    y=index,
                    name="TVD",
                    line={"width": 0},
                    hovertemplate=f"<b>TVD</b>: %{{x:.2f}} {depth_uom}<extra></extra>"
                    if depth_uom
                    else "<b>TVD</b>: %{x:.2f}<extra></extra>",
                ),
                row=1,
                col=c,
                secondary_y=False,
            )

    # Add TVDSS to hover box in each track if available
    if tvdss_col:
        for c in range(1, no_of_track + 1):
            fig.add_trace(
                go.Scatter(
                    x=df[tvdss_col],
                    y=index,
                    name="TVDSS",
                    line={"width": 0},
                    hovertemplate=f"<b>TVDSS</b>: %{{x:.2f}} {depth_uom}<extra></extra>"
                    if depth_uom
                    else "<b>TVDSS</b>: %{x:.2f}<extra></extra>",
                ),
                row=1,
                col=c,
                secondary_y=False,
            )

    # Update xaxis and yaxis layout configurations
    visible_xaxis = {
        col
        for col, trace_def in trace_defs.items()
        if not trace_def.get("hide_xaxis", True)
    }
    base_axis_ids = {"x", *(f"x{t}" for t in range(2, no_of_track + 1))}
    layout_dict = {}

    # Seed every track's primary x-axis (x, x2..xN) so tracks whose primary curve was skipped
    # (e.g. VCLAY == 0 on Track 8) still get top-anchored ranges instead of bottom auto-ranges.
    for col_k, tdef in trace_defs.items():
        tr_num = int(tdef["track"])
        base_layout_key = "xaxis" if tr_num == 1 else f"xaxis{tr_num}"
        if (
            base_layout_key not in layout_dict
            and col_k in visible_xaxis
            and col_k in xaxis_defs
            and "overlaying" not in xaxis_defs[col_k]
        ):
            cfg = dict(xaxis_defs[col_k])
            cfg.pop("overlaying", None)
            layout_dict[base_layout_key] = cfg

    for tr in fig.data:
        tname = getattr(tr, "name", None)
        if tname not in visible_xaxis or tname not in xaxis_defs:
            continue
        ax_id = getattr(tr, "xaxis", None) or "x"
        if ax_id == "x1":
            ax_id = "x"
        layout_key = "xaxis" if ax_id == "x" else f"xaxis{ax_id[1:]}"
        cfg = dict(xaxis_defs[tname])
        if tname == "SP" and "SP" in df.columns:
            sp_vals = (
                pd.to_numeric(df["SP"], errors="coerce").dropna().to_numpy(dtype=float)
            )
            if sp_vals.size > 0:
                sp_lo = float(np.percentile(sp_vals, 1))
                sp_hi = float(np.percentile(sp_vals, 99))
                span = max(100.0, (sp_hi - sp_lo) * 1.25)
                mid = 0.5 * (sp_lo + sp_hi)
                r_lo = float(np.floor((mid - 0.5 * span) / 20.0) * 20.0)
                r_hi = float(np.ceil((mid + 0.5 * span) / 20.0) * 20.0)
                if r_hi > r_lo:
                    cfg["range"] = [r_lo, r_hi]
                    cfg["dtick"] = max(20.0, round((r_hi - r_lo) / 5.0 / 10.0) * 10.0)
        if ax_id in base_axis_ids:
            # Base subplot x-axes hold the track domain and must never overlay themselves.
            cfg.pop("overlaying", None)
        else:
            ov = cfg.get("overlaying")
            if ov == "x1" or not ov:
                tr_num = int(trace_defs[tname]["track"])
                cfg["overlaying"] = "x" if tr_num == 1 else f"x{tr_num}"
        layout_dict[layout_key] = cfg
    y_title_text = (
        f"<b>DEPTH ({depth_uom.upper()}) MD</b>" if depth_uom else "<b>DEPTH MD</b>"
    )
    if tvdss_col and tvd_col:
        y_title_text += (
            "<br><span style='font-size:9px;color:#64748B'>[Hover: TVD & TVDSS]</span>"
        )
    elif tvdss_col:
        y_title_text += (
            "<br><span style='font-size:9px;color:#64748B'>[Hover: TVDSS]</span>"
        )
    elif tvd_col:
        y_title_text += (
            "<br><span style='font-size:9px;color:#64748B'>[Hover: TVD]</span>"
        )

    layout_dict["yaxis"] = {
        "domain": [0, 0.84],
        "title": {"text": y_title_text, "font_size": 12},
    }

    for i in range(1, no_of_track * 2):
        layout_dict[f"yaxis{i}"] = {
            "domain": [0, 0.84],
            "visible": False if i % 2 == 0 and i != no_of_track * 2 else True,
            "showgrid": False,
        }
    fig.update_layout(**layout_dict)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(
        matches="y",
        constrain="domain",
        range=[df["DEPTH"].max() + 10, df["DEPTH"].min() - 10],
    )

    def add_zone_markers(fig, df):
        """Adds horizontal lines and labels for formation tops.

        If a 'ZONES' column is present, this function identifies changes in
        the zone names and adds a horizontal line and a text annotation to the
        plot for each formation top.

        Args:
            fig (plotly.graph_objects.Figure): The figure to add markers to.
            df (pd.DataFrame): The DataFrame containing 'DEPTH' and 'ZONES' columns.

        """
        if "ZONES" in df.columns:
            tops_df = df[["DEPTH", "ZONES"]].dropna().reset_index()
            # Limit the autogenerated ZONE_* to optimize the plotting
            if (
                not tops_df.empty
                and sum([1 for c in tops_df.ZONES.unique() if "ZONE_" in c]) < 30
            ):
                zone_tops_idx = [0] + [
                    idx
                    for idx, (i, j) in enumerate(
                        zip(tops_df["ZONES"], tops_df["ZONES"][1:], strict=False), 1
                    )
                    if i != j
                ]
                zone_tops = tops_df.loc[zone_tops_idx, :]
                for tops in zone_tops.values:
                    fig.add_shape(
                        {
                            "type": "line",
                            "x0": -5,
                            "y0": tops[1],
                            "x1": 1e6,
                            "y1": tops[1],
                        },
                        row=1,
                        col="all",
                        line={"color": "#763F98", "dash": "dot", "width": 1.5},
                    )
                    fig.add_trace(
                        go.Scatter(
                            name=tops[2],
                            x=[1.1, 1.1],
                            y=[tops[1] - 1, tops[1] - 1],
                            hoverinfo="skip",
                            text=tops[2],
                            mode="text",
                            textfont={"color": "#763F98", "size": 12},
                            textposition="top right",
                        ),
                        row=1,
                        col=2,
                    )

    add_zone_markers(fig, df)

    fig.update_layout(
        height=900,
        autosize=True,
        showlegend=False,
        title={
            "text": "<b>%s Well Logs</b>" % well_name,
            "y": 0.99,
            "xanchor": "center",
            "yanchor": "top",
            "font_size": 12,
        },
        hovermode="y unified",
        hoverdistance=1,
        hoverlabel_font_size=10,
        hoverlabel_bgcolor="#F3F3F3",
        dragmode="pan",
        modebar_remove=["lasso", "select", "autoscale"],
        modebar_add=["drawline", "drawcircle", "drawrect", "eraseshape"],
        newshape_line_color="cyan",
        newshape_line_width=3,
        template="none",
        margin={"l": 70, "r": 0, "t": 20, "b": 10},
        paper_bgcolor="#dadada",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    return fig
