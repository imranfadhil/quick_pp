"""Unit tests for provenance-first RAW / EDITED / COMPUTED curve classification."""

from __future__ import annotations

from quick_pp.app.backend.services.report import _classify_curve_provenance
from quick_pp.core.curve_provenance import (
    classify_curve_category,
    classify_well_curves,
    group_well_curves,
    is_computed_curve_mnemonic,
    is_core_corrected_mnemonic,
    is_core_raw_mnemonic,
    is_raw_backup_mnemonic,
)
from quick_pp.core.lineage_dag import get_stage_for_curve


def test_leaked_computed_curves_classify_as_computed_not_raw():
    """All derived multi-mineral, reconstructed, fluid, baseline, and upscaling curves classify as computed."""
    computed_curves = [
        "AVG_ERROR",
        "A_CALC",
        "BADHOLE_DEWEIGHTED",
        "BVW_MM",
        "CELL_ID",
        "CHI2_ERROR",
        "COAL_FLAG_BASE",
        "DTC_RECONSTRUCTED",
        "GR_CLEAN_LINE",
        "GR_RECONSTRUCTED",
        "GR_SHALE_LINE",
        "HI_G",
        "HI_H",
        "HI_MF",
        "HI_O",
        "HI_W",
        "IGR",
        "MISFIT_RMS",
        "MM_LOW_CONF",
        "M_CALC",
        "NPHI_RECONSTRUCTED",
        "N_CALC",
        "N_LOGS_USED",
        "RESID_DTC",
        "RESID_GR",
        "RESID_NPHI",
        "RESID_RHOB",
        "RSH_TREND",
        "RWB",
        "SATNUM",
        "SWB",
        "TOP_FAULT_BLOCK",
        "TOP_PRESSURE_SYSTEM",
        "ZONE_ID",
    ]
    cats = classify_well_curves(computed_curves)
    for curve in computed_curves:
        assert cats[curve] == "computed", (
            f"Expected {curve} -> computed, got {cats[curve]}"
        )
        assert is_computed_curve_mnemonic(curve) is True
        assert get_stage_for_curve(curve) != "RAW", f"Expected {curve} DAG stage != RAW"


def test_raw_wireline_and_unmodified_core_stay_in_raw():
    """Original wireline logs and unmodified core measurements stay in raw."""
    raw_curves = [
        "CALI",
        "CALS",
        "CPERM",
        "CPORE",
        "CGD",
        "DRHO",
        "DTC",
        "GR",
        "GRD",
        "GRL",
        "GRS",
        "LLD",
        "LLS",
        "MINV",
        "MLL",
        "MNOR",
        "NPHI",
    ]
    cats = classify_well_curves(raw_curves)
    for curve in raw_curves:
        assert cats[curve] == "raw", f"Expected {curve} -> raw, got {cats[curve]}"
    assert is_core_raw_mnemonic("CPORE") is True
    assert is_core_raw_mnemonic("CPERM") is True


def test_shifted_and_corrected_core_moves_to_edited_while_raw_backups_stay_raw():
    """Raw core backups stay raw; shifted/stress-corrected/Klinkenberg core moves to edited."""
    curves_with_backups = [
        "GR",
        "CPORE",
        "CPORE_UNSHIFTED",
        "CPERM",
        "CPERM_AIR",
        "CPORE_AMB",
        "CPORE_NOBP",
        "CPERM_KLINK",
        "CPORE_SHIFTED",
    ]
    cats = classify_well_curves(curves_with_backups)
    assert cats["GR"] == "raw"
    # Raw unshifted/ambient/air backups stay in RAW
    assert cats["CPORE_UNSHIFTED"] == "raw"
    assert cats["CPERM_AIR"] == "raw"
    assert cats["CPORE_AMB"] == "raw"
    assert is_raw_backup_mnemonic("CPORE_UNSHIFTED") is True
    assert is_raw_backup_mnemonic("CPERM_AIR") is True
    assert is_raw_backup_mnemonic("CPORE_AMB") is True
    # Shifted / stress- or Klinkenberg-corrected core curves move to EDITED
    assert cats["CPORE"] == "edited"
    assert cats["CPERM"] == "edited"
    assert cats["CPORE_NOBP"] == "edited"
    assert cats["CPERM_KLINK"] == "edited"
    assert cats["CPORE_SHIFTED"] == "edited"
    assert is_core_corrected_mnemonic("CPORE_NOBP") is True
    assert is_core_corrected_mnemonic("CPERM_KLINK") is True

    # Core shift flag alone moves CPORE/CPERM to edited
    shifted_only = classify_well_curves(
        ["GR", "CPORE", "CPERM"], core_shift_applied=True
    )
    assert shifted_only == {"GR": "raw", "CPORE": "edited", "CPERM": "edited"}


def test_provenance_first_calc_run_and_curve_provenance():
    """DB CalcRun membership classifies custom computed outputs without hijacking raw/edited logs."""
    cats = classify_well_curves(
        ["GR", "GR_ORI", "RT", "RHOB", "CUSTOM_SOLVER_OUT", "CPORE"],
        curve_provenance={
            "RT": {"origin": "duplicate", "sources": ["LLD"], "root_source": "LLD"},
        },
        # Pass-through CalcRun stamps on RT/RHOB/GR must NOT reclassify them as computed
        calc_run_curves={"RT", "RHOB", "GR", "CUSTOM_SOLVER_OUT"},
        edited_calc_run_curves={"CPORE"},
    )
    assert cats["GR_ORI"] == "raw"
    assert cats["GR"] == "edited"  # backed up by GR_ORI
    assert cats["RT"] == "edited"  # duplicated/aliased from LLD, stays in edited
    assert cats["RHOB"] == "raw"  # unmodified raw wireline log stays in raw
    assert cats["CUSTOM_SOLVER_OUT"] == "computed"  # written by CalcRun
    assert cats["CPORE"] == "edited"  # edited via core correction run


def test_conditioned_raw_logs_classify_as_edited_not_computed():
    """Conditioned/corrected raw log variants belong in edited/corrected, not computed."""
    conditioned = [
        "GR_ENV_CORR",
        "RHOB_DEN_CORR",
        "NPHI_NEU_CORR",
        "RHOB_HC",
        "NPHI_HC",
        "GR_NORM",
        "RHOB_ENH",
        "RHOB_RECON",
        "NPHI_IMP",
        "DTC_CORR",
        "DTS_CORR",
    ]
    cats = classify_well_curves(conditioned, calc_run_curves=set(conditioned))
    for curve in conditioned:
        assert cats[curve] == "edited", f"Expected {curve} -> edited, got {cats[curve]}"


def test_report_classify_curve_provenance_uses_ssot():
    """report._classify_curve_provenance delegates to core SSOT group_well_curves."""
    sample = [
        "GR",
        "CPORE",
        "CPERM",
        "AVG_ERROR",
        "HI_MF",
        "GR_RECONSTRUCTED",
        "CPORE_NOBP",
    ]
    assert _classify_curve_provenance(sample) == group_well_curves(sample)
    assert classify_curve_category("DEPTH") == "raw"
