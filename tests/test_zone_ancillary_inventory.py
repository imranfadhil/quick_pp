"""Domain tests for per-zone ancillary & core data availability inventory.

Covers both pure-Python binning/QC helpers in ``quick_pp.core.zone_inventory``
and end-to-end integration with ``get_project_summary`` against an in-memory
SQLite database.
"""

from __future__ import annotations

import pytest

from quick_pp.core.zone_inventory import (
    UNASSIGNED_ZONE_KEY,
    ContactRecord,
    CoreSampleRecord,
    MudGasRecord,
    PerforationRecord,
    PressureRecord,
    ZoneInterval,
    aggregate_field_zone_inventory,
    bin_well_ancillary_by_zone,
    classify_core_measurements,
    compute_cored_coverage_m,
    is_valid_pressure_quality,
)


def test_compute_cored_coverage_caps_gaps_between_separate_runs():
    # Two separate core runs: [3100.0, 3100.3, 3100.6, 3100.9] (0.9m + cap)
    # and [3120.0, 3120.5] (0.5m + cap), separated by a 19.1m uncored gap.
    depths = [3100.0, 3100.3, 3100.6, 3100.9, 3120.0, 3120.5]
    cored_m, med_spacing = compute_cored_coverage_m(
        depths, gross_thickness_m=50.0, max_gap_m=1.5
    )
    # Must NOT bridge the 19.1 m uncored gap between runs
    assert 1.5 <= cored_m <= 2.5
    assert med_spacing == pytest.approx(0.3, abs=0.05)


def test_classify_core_measurements_detects_properties_shift_and_stress_lineage():
    flags = classify_core_measurements(
        3160.5,
        [
            ("CPORE", 0.21),
            ("CPERM", 145.0),
            ("CGRAIN_DENSITY", 2.65),
            ("CPERMV", 42.0),
            ("M_CORE", 1.95),
            ("CPERM_AIR", 180.0),
            ("RAW_DEPTH", 3158.0),
        ],
    )
    assert flags["has_poro"] is True
    assert flags["has_perm"] is True
    assert flags["has_perm_v"] is True
    assert flags["has_grain_density"] is True
    assert flags["has_electrical"] is True
    assert flags["has_stress_lineage"] is True
    assert flags["is_shifted"] is True
    assert flags["has_sw_core"] is False


def test_bin_well_ancillary_handles_zones_overlaps_conflicts_and_unassigned():
    zones = [
        ZoneInterval(name="Etive", top_m=3100.0, base_m=3150.0, is_td_truncated=False),
        ZoneInterval(name="Broom", top_m=3150.0, base_m=3180.0, is_td_truncated=True),
    ]
    core_samples = [
        CoreSampleRecord(
            sample_id=1,
            depth=3155.0,
            is_rca=True,
            has_poro=True,
            has_perm=True,
            has_grain_density=True,
            is_shifted=True,
            scal_pc_points=10,
            scal_pc_methods=("micp",),
        ),
        CoreSampleRecord(
            sample_id=2,
            depth=3155.3,
            is_rca=True,
            has_poro=True,
            has_perm=False,
            is_shifted=True,
            relperm_points=8,
            relperm_systems=("water_oil",),
        ),
        # Plug above shallowest top -> must land in __unassigned__
        CoreSampleRecord(
            sample_id=3,
            depth=3050.0,
            is_rca=True,
            has_poro=True,
            has_perm=True,
        ),
    ]
    pressures = [
        PressureRecord(depth=3160.0, test_quality="VALID", zone=None),
        PressureRecord(depth=3162.0, test_quality="TIGHT", zone=None),
        # Explicit zone tag conflicts with MD (3120 sits in Etive, tagged Broom)
        PressureRecord(depth=3120.0, test_quality="VALID", zone="Broom"),
    ]
    contacts = [ContactRecord(depth=3170.0, contact_type="OWC")]
    # Perforation straddles Etive and Broom
    perfs = [PerforationRecord(top=3145.0, bottom=3158.0, has_well_test=True)]
    mud_gas = [MudGasRecord(depth=3156.0)]

    binned = bin_well_ancillary_by_zone(
        zones,
        core_samples=core_samples,
        pressure_tests=pressures,
        fluid_contacts=contacts,
        perforations=perfs,
        mud_gas_peaks=mud_gas,
        well_core_basis={"stress_state": "overburden", "perm_basis": "klinkenberg"},
    )

    broom = binned["Broom"]
    assert broom["gross_thickness_m"] == 30.0
    assert broom["is_td_truncated"] is True
    assert broom["rca_plugs"] == 2
    assert broom["rca_phi_k_pairs"] == 1
    assert broom["rca_grain_density"] == 1
    assert broom["rca_shifted"] == 2
    assert broom["core_stress_state"] == "overburden"
    assert broom["core_perm_basis"] == "klinkenberg"
    assert broom["scal_pc_points"] == 10
    assert broom["scal_pc_plugs"] == 1
    assert broom["scal_pc_methods"] == ["micp"]
    assert broom["relperm_points"] == 8
    assert broom["relperm_plugs"] == 1
    assert broom["pressure_total"] == 3
    assert broom["pressure_valid"] == 2
    assert broom["pressure_zone_conflicts"] == 1
    assert broom["contact_count"] == 1
    assert broom["contact_types"] == ["OWC"]
    assert broom["perforation_count"] == 1
    assert broom["dst_count"] == 1
    assert broom["mud_gas_peaks"] == 1

    # Straddling perforation also counted in Etive
    etive = binned["Etive"]
    assert etive["rca_plugs"] == 0
    assert etive["perforation_count"] == 1
    assert etive["dst_count"] == 1

    # Out-of-zone plug reconciled in __unassigned__
    unassigned = binned[UNASSIGNED_ZONE_KEY]
    assert unassigned["rca_plugs"] == 1


def test_fault_repeated_zone_accumulates_occurrences_and_counts():
    zones = [
        ZoneInterval(name="Broom", top_m=3100.0, base_m=3120.0),
        ZoneInterval(name="Drake", top_m=3120.0, base_m=3160.0),
        ZoneInterval(name="Broom", top_m=3160.0, base_m=3185.0),
    ]
    samples = [
        CoreSampleRecord(sample_id=1, depth=3110.0, is_rca=True),
        CoreSampleRecord(sample_id=2, depth=3170.0, is_rca=True),
    ]
    binned = bin_well_ancillary_by_zone(zones, core_samples=samples)
    assert binned["Broom"]["occurrences"] == 2
    assert binned["Broom"]["gross_thickness_m"] == 45.0
    assert binned["Broom"]["rca_plugs"] == 2


def test_aggregate_field_zone_inventory_flags_mixed_basis_bias_and_ml_readiness():
    wells = [
        {
            "name": "W-1",
            "zone_ancillary": {
                "Broom": {
                    "rca_plugs": 20,
                    "rca_table_plugs": 20,
                    "rca_phi_k_pairs": 18,
                    "rca_shifted": 20,
                    "core_coverage_pct": 60.0,
                    "core_stress_state": "overburden",
                    "core_perm_basis": "klinkenberg",
                    "scal_pc_points": 30,
                    "scal_pc_plugs": 3,
                    "pressure_total": 4,
                    "pressure_valid": 3,
                }
            },
        },
        {
            "name": "W-2",
            "zone_ancillary": {
                "Broom": {
                    "rca_plugs": 3,
                    "rca_table_plugs": 3,
                    "rca_phi_k_pairs": 3,
                    "rca_shifted": 0,
                    "core_coverage_pct": 15.0,
                    "core_stress_state": "ambient",
                    "core_perm_basis": "air",
                    "scal_pc_points": 0,
                    "scal_pc_plugs": 0,
                    "pressure_total": 2,
                    "pressure_valid": 0,
                }
            },
        },
        {
            "name": "W-3",
            "zone_ancillary": {
                "Broom": {
                    "rca_plugs": 2,
                    "rca_table_plugs": 2,
                    "rca_phi_k_pairs": 2,
                    "rca_shifted": 2,
                    "core_coverage_pct": 10.0,
                    "core_stress_state": "overburden",
                    "core_perm_basis": "klinkenberg",
                    "scal_pc_points": 0,
                    "scal_pc_plugs": 0,
                    "pressure_total": 0,
                    "pressure_valid": 0,
                }
            },
        },
    ]
    agg = aggregate_field_zone_inventory(wells, ["Broom"])
    broom = agg["Broom"]
    assert broom["penetrated_wells"] == 3
    assert broom["cored_wells"] == 3
    assert broom["rca_plugs"] == 25
    assert broom["blind_well_ml_ready"] is True
    assert broom["mixed_core_basis"] is True
    assert broom["core_stress_states"] == ["ambient", "overburden"]
    assert broom["dominant_core_well"] == "W-1"
    assert broom["dominant_core_share_pct"] == 80.0
    assert broom["spatial_bias_warning"] is True
    assert broom["unshifted_core_wells"] == 1
    assert broom["pressure_valid"] == 3
    assert broom["pressure_total"] == 6


def test_is_valid_pressure_quality():
    assert is_valid_pressure_quality("VALID") is True
    assert is_valid_pressure_quality(None) is True
    assert is_valid_pressure_quality("TIGHT") is False
    assert is_valid_pressure_quality("SUPERCHARGED") is False
    assert is_valid_pressure_quality("LOST_SEAL") is False


def test_get_project_summary_populates_zone_ancillary_and_field_rollup(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from quick_pp.app.backend.services import database as db_service
    from quick_pp.app.backend.services.database import get_project_summary
    from quick_pp.database import models as db_models
    from quick_pp.database import objects as db_objects

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    db_models.Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    class _SessionCtx:
        def __enter__(self):
            return session

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(db_service, "get_db", lambda: _SessionCtx())

    try:
        with db_service.get_db() as s:
            proj = db_objects.Project(s, name="ZoneInventoryIntegrationField")
            proj.save()
            pid = int(proj.project_id)

            w_a = db_models.Well(project_id=pid, name="W-A", uwi="UWI-A", depth_uom="m")
            w_b = db_models.Well(project_id=pid, name="W-B", uwi="UWI-B", depth_uom="m")
            s.add_all([w_a, w_b])
            s.flush()

            # Add minimal GR curves so min_depth/max_depth span 3100..3200 m
            for well_row in (w_a, w_b):
                c_gr = db_models.Curve(
                    well_id=well_row.well_id,
                    mnemonic="GR",
                    unit="API",
                    data_type="numeric",
                )
                s.add(c_gr)
                s.flush()
                s.add_all(
                    [
                        db_models.CurveData(
                            curve_id=c_gr.curve_id, depth=d, value_numeric=45.0
                        )
                        for d in (3100.0, 3125.0, 3150.0, 3175.0, 3200.0)
                    ]
                )
            # W-A penetrates Etive (3100-3150) & Broom (3150-3200); W-B penetrates Etive only
            s.add_all(
                [
                    db_models.FormationTop(
                        well_id=w_a.well_id, name="Etive", depth=3100.0
                    ),
                    db_models.FormationTop(
                        well_id=w_a.well_id, name="Broom", depth=3150.0
                    ),
                    db_models.FormationTop(
                        well_id=w_b.well_id, name="Etive", depth=3100.0
                    ),
                ]
            )
            # Add 2 Broom RCA plugs (1 with SCAL Pc) + 1 Etive plug in W-A
            s1 = db_models.CoreSample(
                well_id=w_a.well_id, sample_name="P1", depth=3160.0
            )
            s2 = db_models.CoreSample(
                well_id=w_a.well_id, sample_name="P2", depth=3160.3
            )
            s3 = db_models.CoreSample(
                well_id=w_a.well_id, sample_name="P3", depth=3120.0
            )
            s.add_all([s1, s2, s3])
            s.flush()
            s.add_all(
                [
                    db_models.CoreMeasurement(
                        sample_id=s1.sample_id,
                        property_name="CPORE",
                        value=0.22,
                        unit="v/v",
                    ),
                    db_models.CoreMeasurement(
                        sample_id=s1.sample_id,
                        property_name="CPERM",
                        value=120.0,
                        unit="mD",
                    ),
                    db_models.CoreMeasurement(
                        sample_id=s1.sample_id,
                        property_name="SHIFT_M",
                        value=1.2,
                        unit="m",
                    ),
                    db_models.CoreMeasurement(
                        sample_id=s2.sample_id,
                        property_name="CPORE",
                        value=0.19,
                        unit="v/v",
                    ),
                    db_models.CoreMeasurement(
                        sample_id=s3.sample_id,
                        property_name="CPORE",
                        value=0.24,
                        unit="v/v",
                    ),
                    db_models.CapillaryPressure(
                        sample_id=s1.sample_id,
                        saturation=0.5,
                        pressure=25.0,
                        experiment_type="micp",
                        cycle="drainage",
                    ),
                    db_models.PressureTest(
                        well_id=w_a.well_id,
                        depth=3165.0,
                        pressure=4510.0,
                        test_quality="VALID",
                    ),
                    db_models.PressureTest(
                        well_id=w_a.well_id,
                        depth=3168.0,
                        pressure=4525.0,
                        test_quality="TIGHT",
                    ),
                    db_models.FluidContact(
                        well_id=w_a.well_id,
                        name="OWC",
                        depth=3172.0,
                    ),
                ]
            )
            s.commit()

        summary = get_project_summary(pid)
        wells_by_name = {w["name"]: w for w in summary["wells"]}

        wa_broom = wells_by_name["W-A"]["zone_ancillary"]["Broom"]
        assert wa_broom["rca_plugs"] == 2
        assert wa_broom["rca_phi_k_pairs"] == 1
        assert wa_broom["rca_shifted"] == 1
        assert wa_broom["scal_pc_points"] == 1
        assert wa_broom["scal_pc_plugs"] == 1
        assert wa_broom["pressure_total"] == 2
        assert wa_broom["pressure_valid"] == 1
        assert wa_broom["contact_count"] == 1
        assert wa_broom["contact_types"] == ["OWC"]

        wa_etive = wells_by_name["W-A"]["zone_ancillary"]["Etive"]
        assert wa_etive["rca_plugs"] == 1

        # W-B did not penetrate Broom -> absent from zone_ancillary
        assert "Broom" not in wells_by_name["W-B"]["zone_ancillary"]
        assert wells_by_name["W-B"]["zone_ancillary"]["Etive"]["rca_plugs"] == 0

        field_broom = summary["zone_inventory_summary"]["Broom"]
        assert field_broom["penetrated_wells"] == 1
        assert field_broom["cored_wells"] == 1
        assert field_broom["rca_plugs"] == 2
        assert field_broom["pressure_valid"] == 1
        assert field_broom["pressure_total"] == 2
    finally:
        session.close()
        engine.dispose()
