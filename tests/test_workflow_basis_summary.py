"""Unit tests for the single-well Workflow Basis of Evaluation v1 router helpers."""

from __future__ import annotations

from types import SimpleNamespace

from quick_pp.app.backend.api.v1.routers.workflow_basis import (
    _build_core_basis_summary,
    _build_datum_summary,
    _extract_input_tiers,
    _extract_zone_override_keys,
)


def test_datum_summary_preserves_missing_elevation_warning():
    well_missing = SimpleNamespace(header_data={}, depth_uom="m")
    summary_missing = _build_datum_summary(well_missing, survey_count=0)
    assert summary_missing.kb_elev is None
    assert summary_missing.df_elev is None
    assert summary_missing.gl_elev is None
    assert summary_missing.has_survey is False
    assert summary_missing.missing_datum_warning is True

    well_complete = SimpleNamespace(
        header_data={"kb_elev": 25.5, "water_depth_m": 120.0, "air_gap_m": 18.0},
        depth_uom="m",
    )
    summary_complete = _build_datum_summary(well_complete, survey_count=42)
    assert summary_complete.kb_elev == 25.5
    assert summary_complete.water_depth == 120.0
    assert summary_complete.air_gap == 18.0
    assert summary_complete.has_survey is True
    assert summary_complete.survey_point_count == 42
    assert summary_complete.missing_datum_warning is False


def test_core_basis_summary_flags_mixed_permeability_bases():
    samples = [
        SimpleNamespace(drying_method="humidity_oven"),
        SimpleNamespace(drying_method="humidity_oven"),
    ]
    homogeneous = _build_core_basis_summary(samples, ["CPORE", "CPERM_KLINK"])
    assert homogeneous.total_samples == 2
    assert homogeneous.drying_methods == ["humidity_oven"]
    assert homogeneous.perm_bases_detected == ["Klinkenberg"]
    assert homogeneous.mixed_perm_basis_warning is False

    mixed = _build_core_basis_summary(samples, ["CPERM_AIR", "CPERM_NOBP"])
    assert mixed.perm_bases_detected == ["Ambient Air", "NOBP Stress"]
    assert mixed.mixed_perm_basis_warning is True


def test_zone_overrides_and_input_tiers_extraction():
    params = {
        "method": "archie",
        "m": 2.0,
        "zone_params": {"Sand_A": {"rw": 0.05}, "Sand_B": {"rw": 0.08}},
        "electrical_zones": [{"name": "EZ1"}],
    }
    assert _extract_zone_override_keys(params) == [
        "Sand_A",
        "Sand_B",
        "electrical_zones(1)",
    ]

    latest_run = {
        "inputs_used": [
            {"role": "gr", "mnemonic": "GR_NORM"},
            {"role": "rhob", "mnemonic": "RHOB_RECON"},
            {"role": "rt", "mnemonic": "RT", "tier": "raw"},
            {"role": "dup", "mnemonic": "GR_NORM"},
        ]
    }
    assert _extract_input_tiers(latest_run) == ["normalized", "reconstructed", "raw"]


def test_extract_provenance_params_from_request_captures_physical_endpoints():
    from quick_pp.app.backend.services.provenance import (
        extract_provenance_params_from_request,
    )

    req = {
        "model": "vsh_gr",
        "gr_clean": 13.0,
        "gr_clay": 134.0,
        "dry_sand_point": [0.0, 2.65],
        "use_hc_corrected": True,
        "optional_none": None,
        "save": True,
        "depths": [1.0] * 50,
    }
    out = extract_provenance_params_from_request(req)
    assert out["gr_clean"] == {"value": 13.0, "origin": "user"}
    assert out["gr_clay"] == {"value": 134.0, "origin": "user"}
    assert out["dry_sand_point"] == {"value": "0.0, 2.65", "origin": "user"}
    assert out["use_hc_corrected"] == {"value": True, "origin": "user"}
    assert "optional_none" not in out
    assert "save" not in out
    assert "depths" not in out
