"""Styled Multi-Tab Excel Workbook Formatters for Static, Dynamic, and Master Handovers."""

from __future__ import annotations

import datetime
import io
from typing import TYPE_CHECKING, List, Optional, Tuple

import pandas as pd

from quick_pp import __version__ as quick_pp_version
from quick_pp import logger

if TYPE_CHECKING:
    from quick_pp.deliverables.context import DeliverablesContext
    from quick_pp.deliverables.dynamic_model import DynamicDeliverablesBundle
    from quick_pp.deliverables.resource_assessment import ResourceAssessmentBundle
    from quick_pp.deliverables.static_model import StaticDeliverablesBundle
    from quick_pp.deliverables.uncertainty_matrix import UncertaintyDeliverablesBundle
    from quick_pp.deliverables.validators import ValidationReport


def _sanitize_sheet_name(name: str) -> str:
    """Ensure Excel sheet name obeys the 31-character limit and forbidden character rules."""
    cleaned = (
        str(name or "Sheet")
        .replace("/", "_")
        .replace("\\", "_")
        .replace("*", "_")
        .replace("?", "_")
        .replace(":", "_")
        .replace("[", "(")
        .replace("]", ")")
    )
    return cleaned[:31]


def _style_worksheet(ws, has_header: bool = True) -> None:
    """Apply executive styling: navy header, frozen pane, auto-filter, column widths, status colors."""
    from openpyxl.styles import Alignment, Font, PatternFill

    header_fill = PatternFill(
        start_color="1E293B", end_color="1E293B", fill_type="solid"
    )
    header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="0F172A")

    status_fills = {
        "PASS": (
            PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid"),
            Font(name="Calibri", size=10, bold=True, color="166534"),
        ),
        "WARN": (
            PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid"),
            Font(name="Calibri", size=10, bold=True, color="92400E"),
        ),
        "FAIL": (
            PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid"),
            Font(name="Calibri", size=10, bold=True, color="991B1B"),
        ),
    }

    if has_header and ws.max_row >= 1:
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(
                horizontal="center", vertical="center", wrap_text=True
            )
        ws.row_dimensions[1].height = 24
        ws.freeze_panes = "A2"
        if ws.max_column >= 1 and ws.max_row >= 1:
            ws.auto_filter.ref = ws.dimensions

    # Style body cells & highlight STATUS / QC_STATUS columns
    status_col_indices = set()
    if has_header and ws.max_row >= 1:
        for c_idx in range(1, ws.max_column + 1):
            h_val = str(ws.cell(row=1, column=c_idx).value or "").strip().upper()
            if h_val in ("STATUS", "QC_STATUS"):
                status_col_indices.add(c_idx)

    for row_idx in range(2 if has_header else 1, ws.max_row + 1):
        for col_idx in range(1, ws.max_column + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font = body_font
            if col_idx in status_col_indices:
                sv = str(cell.value or "").strip().upper()
                if sv in status_fills:
                    cell.fill, cell.font = status_fills[sv]
                    cell.alignment = Alignment(horizontal="center")

    # Auto-fit column widths sensibly
    for col_cells in ws.columns:
        col_letter = col_cells[0].column_letter
        max_len = 0
        for cell in col_cells[:200]:
            v = cell.value
            if v is not None:
                max_len = max(max_len, len(str(v)))
        ws.column_dimensions[col_letter].width = float(min(max(max_len + 3, 11), 42))


def _write_cover_sheet(
    wb,
    title: str,
    ctx: DeliverablesContext,
    validation_report: Optional[ValidationReport],
    sheet_inventory: List[Tuple[str, int]],
) -> None:
    """Create the executive Cover_and_Contract sheet with Basis Banner and Gate-Check traffic lights."""
    from openpyxl.styles import Alignment, Font, PatternFill

    ws = wb.create_sheet(title="Cover_and_Contract", index=0)
    ws.views.sheetView[0].showGridLines = True

    navy_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    banner_fill = PatternFill(
        start_color="EFF6FF", end_color="EFF6FF", fill_type="solid"
    )
    subhdr_fill = PatternFill(
        start_color="E2E8F0", end_color="E2E8F0", fill_type="solid"
    )

    ws["A1"] = f"{ctx.project_name} — {title}"
    ws["A1"].font = Font(name="Calibri", size=15, bold=True, color="FFFFFF")
    ws["A1"].fill = navy_fill
    ws["A1"].alignment = Alignment(vertical="center", indent=1)
    ws.merge_cells("A1:E1")
    ws.row_dimensions[1].height = 32

    ws["A2"] = ctx.basis_contract_banner
    ws["A2"].font = Font(name="Calibri", size=11, bold=True, color="1E3A8A")
    ws["A2"].fill = banner_fill
    ws["A2"].alignment = Alignment(vertical="center", indent=1, wrap_text=True)
    ws.merge_cells("A2:E2")
    ws.row_dimensions[2].height = 24

    exported_at = datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%d %H:%M UTC"
    )
    meta_rows = [
        ("Project Name", ctx.project_name),
        ("Export Profile", ctx.options.normalized_profile()),
        (
            "Unit System",
            f"{ctx.units.unit_system} (Depth: {ctx.units.depth_unit}, Pressure: {ctx.units.pressure_unit}, Gradient: {ctx.units.gradient_unit}, KH: {ctx.units.kh_unit})",
        ),
        ("TVDSS Sign Convention", ctx.units.tvdss_sign),
        (
            "Porosity / Saturation Basis",
            f"{ctx.poro_sat_basis} ({ctx.primary_poro_name} / {ctx.primary_sw_name})",
        ),
        (
            "Wells Included",
            f"{len(ctx.wells)} ({', '.join(w.name for w in ctx.wells[:8])}{'...' if len(ctx.wells) > 8 else ''})",
        ),
        ("Generated By", f"quick_pp v{quick_pp_version} on {exported_at}"),
    ]

    r_cur = 4
    ws.cell(row=r_cur, column=1, value="HANDOVER SPECIFICATION").font = Font(
        name="Calibri", size=10, bold=True
    )
    ws.cell(row=r_cur, column=1).fill = subhdr_fill
    ws.merge_cells(start_row=r_cur, start_column=1, end_row=r_cur, end_column=5)
    r_cur += 1
    for k, v in meta_rows:
        c1 = ws.cell(row=r_cur, column=1, value=k)
        c1.font = Font(name="Calibri", size=10, bold=True, color="334155")
        c2 = ws.cell(row=r_cur, column=2, value=v)
        c2.font = Font(name="Calibri", size=10, color="0F172A")
        ws.merge_cells(start_row=r_cur, start_column=2, end_row=r_cur, end_column=5)
        r_cur += 1

    # Gate checks block
    if validation_report is not None and validation_report.checks:
        r_cur += 1
        ws.cell(
            row=r_cur,
            column=1,
            value=f"PRE-FLIGHT SUBSURFACE GATE CHECKS — OVERALL: {validation_report.overall_status}",
        ).font = Font(name="Calibri", size=10, bold=True)
        ws.cell(row=r_cur, column=1).fill = subhdr_fill
        ws.merge_cells(start_row=r_cur, start_column=1, end_row=r_cur, end_column=5)
        r_cur += 1
        for c_i, h in enumerate(
            ["Gate", "Category", "Status", "Findings", "Recommended Action"], start=1
        ):
            hc = ws.cell(row=r_cur, column=c_i, value=h)
            hc.font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
            hc.fill = PatternFill(
                start_color="334155", end_color="334155", fill_type="solid"
            )
        r_cur += 1
        status_colors = {
            "PASS": ("DCFCE7", "166534"),
            "WARN": ("FEF3C7", "92400E"),
            "FAIL": ("FEE2E2", "991B1B"),
        }
        for chk in validation_report.checks:
            ws.cell(row=r_cur, column=1, value=chk.code).font = Font(
                name="Calibri", size=10, bold=True
            )
            ws.cell(row=r_cur, column=2, value=chk.category).font = Font(
                name="Calibri", size=10
            )
            sc = ws.cell(row=r_cur, column=3, value=chk.status)
            bg, fg = status_colors.get(chk.status, ("F1F5F9", "0F172A"))
            sc.fill = PatternFill(start_color=bg, end_color=bg, fill_type="solid")
            sc.font = Font(name="Calibri", size=10, bold=True, color=fg)
            sc.alignment = Alignment(horizontal="center")
            ws.cell(row=r_cur, column=4, value=chk.message).alignment = Alignment(
                wrap_text=True
            )
            ws.cell(row=r_cur, column=5, value=chk.mitigation).alignment = Alignment(
                wrap_text=True
            )
            r_cur += 1

    # Sheet inventory
    r_cur += 1
    ws.cell(row=r_cur, column=1, value="WORKBOOK CONTENTS").font = Font(
        name="Calibri", size=10, bold=True
    )
    ws.cell(row=r_cur, column=1).fill = subhdr_fill
    ws.merge_cells(start_row=r_cur, start_column=1, end_row=r_cur, end_column=5)
    r_cur += 1
    for sname, nrows in sheet_inventory:
        ws.cell(row=r_cur, column=1, value=sname).font = Font(
            name="Calibri", size=10, bold=True, color="1D4ED8"
        )
        ws.cell(row=r_cur, column=2, value=f"{nrows} row(s)")
        r_cur += 1

    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 28
    ws.column_dimensions["C"].width = 12
    ws.column_dimensions["D"].width = 58
    ws.column_dimensions["E"].width = 48


def build_styled_workbook_bytes(
    title: str,
    ctx: DeliverablesContext,
    sheets: List[Tuple[str, pd.DataFrame]],
    validation_report: Optional[ValidationReport] = None,
) -> Optional[bytes]:
    """Write a styled multi-tab Excel workbook to bytes with an executive Cover_and_Contract sheet."""
    try:
        buf = io.BytesIO()
        inventory: List[Tuple[str, int]] = []
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            used_names: set[str] = {"Cover_and_Contract"}
            for raw_name, df in sheets:
                if df is None:
                    continue
                sname = _sanitize_sheet_name(raw_name)
                if sname in used_names:
                    sname = f"{sname[:28]}_2"
                used_names.add(sname)
                df.to_excel(writer, sheet_name=sname, index=False)
                _style_worksheet(writer.sheets[sname], has_header=True)
                inventory.append((sname, int(len(df))))

            _write_cover_sheet(
                writer.book,
                title=title,
                ctx=ctx,
                validation_report=validation_report,
                sheet_inventory=inventory,
            )
        return buf.getvalue()
    except Exception as exc:
        logger.debug(f"Could not build styled Excel workbook '{title}': {exc}")
        return None


def build_static_workbook_bytes(
    ctx: DeliverablesContext,
    static_bundle: StaticDeliverablesBundle,
    uncertainty_bundle: Optional[UncertaintyDeliverablesBundle] = None,
    validation_report: Optional[ValidationReport] = None,
    well_headers_df: Optional[pd.DataFrame] = None,
    tops_df: Optional[pd.DataFrame] = None,
    contacts_df: Optional[pd.DataFrame] = None,
    core_audit_df: Optional[pd.DataFrame] = None,
) -> Optional[bytes]:
    """Build `<Project>_Static_Model_Handover.xlsx` tailored for the Geomodeler."""
    sheets: List[Tuple[str, pd.DataFrame]] = [
        ("Ressum_Well_Zone", static_bundle.ressum_well_zone_df),
        ("Ressum_Well_Zone_RT", static_bundle.ressum_well_zone_rt_df),
        ("SHF_Parameters_by_RT", static_bundle.shf_table_df),
    ]
    if (
        hasattr(static_bundle, "shf_compartments_df")
        and not static_bundle.shf_compartments_df.empty
    ):
        sheets.append(("SHF_Compartments_FWL", static_bundle.shf_compartments_df))
    sheets.append(("Upscaling_Bias_QC", static_bundle.upscaling_bias_qc_df))
    if uncertainty_bundle is not None:
        sheets.append(("Uncertainty_Matrix", uncertainty_bundle.matrix_df))
        sheets.append(("Low_Base_High_Scenarios", uncertainty_bundle.scenarios_df))
        if (
            hasattr(uncertainty_bundle, "handoff_3d_scenarios_df")
            and not uncertainty_bundle.handoff_3d_scenarios_df.empty
        ):
            sheets.append(
                (
                    "3D_Model_Handoff_Scenarios",
                    uncertainty_bundle.handoff_3d_scenarios_df,
                )
            )
        if (
            hasattr(uncertainty_bundle, "shf_diagnostics_df")
            and not uncertainty_bundle.shf_diagnostics_df.empty
        ):
            sheets.append(
                ("SHF_Transition_Diagnostics", uncertainty_bundle.shf_diagnostics_df)
            )
    if validation_report is not None:
        sheets.append(("PreFlight_Gate_Checks", validation_report.to_dataframe()))
        if not validation_report.reconciliation_df.empty:
            sheets.append(("Static_Dynamic_Recon", validation_report.reconciliation_df))
    if core_audit_df is not None and not core_audit_df.empty:
        sheets.append(("Core_Calibration_Audit", core_audit_df))
    if well_headers_df is not None and not well_headers_df.empty:
        sheets.append(("Well_Headers", well_headers_df))
    if tops_df is not None and not tops_df.empty:
        sheets.append(("Formation_Tops", tops_df))
    if contacts_df is not None and not contacts_df.empty:
        sheets.append(("Fluid_Contacts", contacts_df))
    return build_styled_workbook_bytes(
        title="Static Model (Geomodeler) Handover",
        ctx=ctx,
        sheets=sheets,
        validation_report=validation_report,
    )


def build_dynamic_workbook_bytes(
    ctx: DeliverablesContext,
    dynamic_bundle: DynamicDeliverablesBundle,
    uncertainty_bundle: Optional[UncertaintyDeliverablesBundle] = None,
    validation_report: Optional[ValidationReport] = None,
) -> Optional[bytes]:
    """Build `<Project>_Dynamic_Model_Handover.xlsx` tailored for the Reservoir Engineer."""
    sheets: List[Tuple[str, pd.DataFrame]] = [
        ("RT_to_SATNUM", dynamic_bundle.rt_satnum_df),
        ("SATNUM_Endpoints", dynamic_bundle.endpoints_df),
        ("Fluid_Contacts_EQUIL", dynamic_bundle.equil_df),
        ("k_phi_Transforms", dynamic_bundle.k_phi_df),
        ("Rock_Compressibility", dynamic_bundle.rock_comp_df),
        ("kh_Reconciliation", dynamic_bundle.kh_reconciliation_df),
    ]
    # Add combined SWOF & SGOF tabular sheets for easy inspection in Excel
    swof_rows = []
    for sn, df in sorted(dynamic_bundle.swof_by_satnum.items()):
        tmp = df.copy()
        tmp.insert(0, "SATNUM", sn)
        swof_rows.append(tmp)
    if swof_rows:
        sheets.append(("SWOF_Tables", pd.concat(swof_rows, ignore_index=True)))

    sgof_rows = []
    for sn, df in sorted(dynamic_bundle.sgof_by_satnum.items()):
        tmp = df.copy()
        tmp.insert(0, "SATNUM", sn)
        sgof_rows.append(tmp)
    if sgof_rows:
        sheets.append(("SGOF_Tables", pd.concat(sgof_rows, ignore_index=True)))

    if uncertainty_bundle is not None:
        sheets.append(("Uncertainty_Matrix", uncertainty_bundle.matrix_df))
        sheets.append(("Low_Base_High_Scenarios", uncertainty_bundle.scenarios_df))
        if (
            hasattr(uncertainty_bundle, "handoff_3d_scenarios_df")
            and not uncertainty_bundle.handoff_3d_scenarios_df.empty
        ):
            sheets.append(
                (
                    "3D_Model_Handoff_Scenarios",
                    uncertainty_bundle.handoff_3d_scenarios_df,
                )
            )
        if (
            hasattr(uncertainty_bundle, "shf_diagnostics_df")
            and not uncertainty_bundle.shf_diagnostics_df.empty
        ):
            sheets.append(
                ("SHF_Transition_Diagnostics", uncertainty_bundle.shf_diagnostics_df)
            )
    if validation_report is not None:
        sheets.append(("PreFlight_Gate_Checks", validation_report.to_dataframe()))
        if not validation_report.reconciliation_df.empty:
            sheets.append(("Static_Dynamic_Recon", validation_report.reconciliation_df))

    return build_styled_workbook_bytes(
        title="Dynamic Model (Reservoir Engineer) Handover",
        ctx=ctx,
        sheets=sheets,
        validation_report=validation_report,
    )


def build_prms_workbook_bytes(
    ctx: DeliverablesContext,
    resource_bundle: ResourceAssessmentBundle,
    uncertainty_bundle: Optional[UncertaintyDeliverablesBundle] = None,
    validation_report: Optional[ValidationReport] = None,
) -> Optional[bytes]:
    """Build `<Project>_PRMS_Resource_Assessment.xlsx` tailored for Reserves Auditors & Asset Management."""
    sheets: List[Tuple[str, pd.DataFrame]] = []
    if not resource_bundle.prms_summary_df.empty:
        sheets.append(("PRMS_Resource_Summary", resource_bundle.prms_summary_df))
    if not resource_bundle.well_hcpt_audit_df.empty:
        sheets.append(("Well_Zone_HCPT_Inputs", resource_bundle.well_hcpt_audit_df))
    if not resource_bundle.contacts_lkh_df.empty:
        sheets.append(("Contacts_and_LKH_Basis", resource_bundle.contacts_lkh_df))
    if not resource_bundle.input_distributions_df.empty:
        sheets.append(("Input_Distributions", resource_bundle.input_distributions_df))
    if not resource_bundle.cutoff_justification_df.empty:
        sheets.append(("Cutoff_Justification", resource_bundle.cutoff_justification_df))
    if uncertainty_bundle is not None:
        sheets.append(("Uncertainty_Matrix", uncertainty_bundle.matrix_df))
        sheets.append(("Low_Base_High_Scenarios", uncertainty_bundle.scenarios_df))
        if (
            hasattr(uncertainty_bundle, "handoff_3d_scenarios_df")
            and not uncertainty_bundle.handoff_3d_scenarios_df.empty
        ):
            sheets.append(
                (
                    "3D_Model_Handoff_Scenarios",
                    uncertainty_bundle.handoff_3d_scenarios_df,
                )
            )
        if (
            hasattr(uncertainty_bundle, "shf_diagnostics_df")
            and not uncertainty_bundle.shf_diagnostics_df.empty
        ):
            sheets.append(
                ("SHF_Transition_Diagnostics", uncertainty_bundle.shf_diagnostics_df)
            )
    if validation_report is not None:
        sheets.append(("PreFlight_Gate_Checks", validation_report.to_dataframe()))

    cls_lbl = "/".join(resource_bundle.recoverable_labels)
    return build_styled_workbook_bytes(
        title=f"SPE-PRMS Resource Assessment ({resource_bundle.classification}: {cls_lbl})",
        ctx=ctx,
        sheets=sheets,
        validation_report=validation_report,
    )
