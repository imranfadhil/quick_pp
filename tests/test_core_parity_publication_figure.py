"""Unit tests for 4-panel publication-grade Core Parity SVG figure rendering."""

from __future__ import annotations

from quick_pp.plotter.core_parity_figure import (
    format_well_name,
    render_core_parity_publication_svg,
)


def _sample_parity_result() -> dict:
    return {
        "poro_curve": "PHIT",
        "alt_poro_curve": "PHIE",
        "perm_curve": "AUTO",
        "wells": ["2-5-1", "2-5-H2"],
        "zones": ["Ness", "Rannoch"],
        "field_summary": {
            "cored_wells": 2,
            "evaluated_cells": 3,
            "status_counts": {"ALIGNED": 1, "REVIEW": 1, "MISALIGNED": 1},
            "diagnosis_counts": {},
            "poro": {
                "count": 20,
                "bias": -0.025,
                "rmse": 0.032,
                "ccc": 0.78,
            },
            "perm": {
                "count": 18,
                "log10_rmse": 0.68,
                "factor_error": 4.8,
                "ccc": 0.61,
            },
            "cgd": {"count": 0},
        },
        "cells": [
            {
                "well_name": "2-5-1",
                "zone": "Ness",
                "poro": {"count": 10, "bias": -0.042, "rmse": 0.048, "ccc": 0.55},
                "perm": {
                    "count": 9,
                    "log10_rmse": 0.72,
                    "factor_error": 5.2,
                    "ccc": 0.51,
                },
                "diagnosis": {
                    "status": "MISALIGNED",
                    "primary_diagnosis": "DEPTH_MISMATCH",
                    "diagnosis_label": "Depth Mismatch",
                },
                "perm_diagnosis": {
                    "status": "MISALIGNED",
                    "primary_diagnosis": "SYSTEMATIC_OVERESTIMATE",
                    "diagnosis_label": "Overestimate",
                },
            },
            {
                "well_name": "2-5-H2",
                "zone": "Rannoch",
                "poro": {"count": 10, "bias": 0.005, "rmse": 0.014, "ccc": 0.92},
                "perm": {
                    "count": 9,
                    "log10_rmse": 0.35,
                    "factor_error": 2.2,
                    "ccc": 0.85,
                },
                "diagnosis": {
                    "status": "ALIGNED",
                    "primary_diagnosis": "ALIGNED",
                    "diagnosis_label": "Aligned",
                },
                "perm_diagnosis": {
                    "status": "ALIGNED",
                    "primary_diagnosis": "ALIGNED",
                    "diagnosis_label": "Aligned",
                },
            },
        ],
        "scatter_points": [
            {
                "well_name": "2-5-1",
                "zone": "Ness",
                "depth": 3100.0 + i,
                "core": 0.14 + 0.01 * i,
                "log": 0.12 + 0.01 * i,
                "excluded": False,
                "diagnosis": "DEPTH_MISMATCH",
                "status": "MISALIGNED",
            }
            for i in range(6)
        ]
        + [
            {
                "well_name": "2-5-H2",
                "zone": "Rannoch",
                "depth": 3200.0 + i,
                "core": 0.20 + 0.008 * i,
                "log": 0.205 + 0.008 * i,
                "excluded": False,
                "diagnosis": "ALIGNED",
                "status": "ALIGNED",
            }
            for i in range(6)
        ],
        "perm_scatter_points": [
            # Floor artifact cluster (0.001 mD)
            {
                "well_name": "2-5-1",
                "zone": "Ness",
                "depth": 3100.0 + i,
                "core": 0.05 * (i + 1),
                "log": 0.001,
                "excluded": False,
                "diagnosis": "UNDERESTIMATE",
                "status": "MISALIGNED",
            }
            for i in range(4)
        ]
        + [
            # Tight-rock overprediction cluster
            {
                "well_name": "2-5-1",
                "zone": "Ness",
                "depth": 3120.0 + i,
                "core": 0.02,
                "log": 2.5,
                "excluded": False,
                "diagnosis": "OVERESTIMATE",
                "status": "MISALIGNED",
            }
            for i in range(4)
        ]
        + [
            # Aligned moderate-perm points
            {
                "well_name": "2-5-H2",
                "zone": "Rannoch",
                "depth": 3200.0 + i,
                "core": 10.0 * (i + 1),
                "log": 12.0 * (i + 1),
                "excluded": False,
                "diagnosis": "RESOLUTION_HETEROGENEITY",
                "status": "REVIEW",
            }
            for i in range(5)
        ],
    }


def test_format_well_name_ukcs_and_raw():
    assert format_well_name("2-5-1", "ukcs") == "2/05-1"
    assert format_well_name("2-5-H2", "ukcs") == "2/05-H2"
    assert format_well_name("2-15-3A", "ukcs") == "2/15-3A"
    assert format_well_name("WELL_A", "ukcs") == "WELL_A"
    assert format_well_name("2-5-1", "raw") == "2-5-1"


def test_render_core_parity_publication_svg_four_panels_and_annotations():
    svg_bytes = render_core_parity_publication_svg(
        _sample_parity_result(),
        width_mm=170.0,
        notation_style="publication",
        well_name_style="ukcs",
        color_by="diagnosis",
        annotate_perm_floor=True,
    )
    svg_text = svg_bytes.decode("utf-8")

    assert "<svg" in svg_text
    assert "<text" in svg_text  # editable text preserved (svg.fonttype = 'none')
    for panel_tag in ("(a)", "(b)", "(c)", "(d)"):
        assert panel_tag in svg_text
    assert "2/05-1" in svg_text
    assert "2/05-H2" in svg_text
    assert "AUTO" not in svg_text
    assert "RESOLUTION_HETEROGENEITY" not in svg_text
    assert "UNDERESTIMATE" not in svg_text
    assert "Thin-bed / het." in svg_text
    assert "Underestimate" in svg_text
    assert "0.001 mD floor" in svg_text
    assert "Tight-rock overpred." in svg_text


def test_render_core_parity_publication_svg_dual_encoding_and_empty_graceful():
    svg_dual = render_core_parity_publication_svg(
        _sample_parity_result(),
        color_by="zone-well",
        well_name_style="raw",
        notation_style="las",
        annotate_perm_floor=False,
    ).decode("utf-8")
    assert "2-5-1" in svg_dual
    assert "PHIT" in svg_dual

    svg_empty = render_core_parity_publication_svg(
        {
            "wells": [],
            "zones": [],
            "cells": [],
            "scatter_points": [],
            "perm_scatter_points": [],
        }
    ).decode("utf-8")
    assert "<svg" in svg_empty
    assert "No cored well-zone data" in svg_empty
