import pytest

from quick_pp.fpt_remarks import classify_fpt_remark, resolve_auto_qc


@pytest.mark.parametrize(
    "remark,pressure,quality,source",
    [
        ("Dry Test", 0.0, "TIGHT", "rule"),
        ("Seal Failure", 0.0, "TIGHT", "rule"),  # no pressure acquired wins
        ("Seal Failure", 5000.0, "LOST_SEAL", "remark"),
        ("seal-failed", 5000.0, "LOST_SEAL", "remark"),
        ("Lost seal", 5000.0, "LOST_SEAL", "remark"),
        ("No seal", 5000.0, "LOST_SEAL", "remark"),
        ("Supercharged", 5609.0, "SUPERCHARGED", "remark"),
        ("Super-charged?", 5609.0, "SUPERCHARGED", "remark"),
        ("dry test", 100.0, "TIGHT", "remark"),
        ("Tight", 100.0, "TIGHT", "remark"),
        ("probe plugged", 100.0, "TIGHT", "remark"),
        ("Tight - seal failed", 100.0, "LOST_SEAL", "remark"),
        ("Bad test", 100.0, "EXCLUDED", "remark"),
        # low perm: pressure acquired, build-up may not be stabilised -> review only
        ("Low Permeability", 5477.0, "VALID", "remark"),
        ("low perm", 5477.0, "VALID", "remark"),
        ("not stabilized", 5477.0, "VALID", "remark"),
        # negation / no hit
        ("not supercharged", 5000.0, "VALID", None),
        ("No seal failure", 5000.0, "VALID", None),
        ("isn't tight", 5000.0, "VALID", None),
        ("No flow, dry", 5000.0, "TIGHT", "remark"),
        ("", 5000.0, "VALID", None),
        (None, 5000.0, "VALID", None),
        ("good test", 5000.0, "VALID", None),
    ],
)
def test_classify_fpt_remark(remark, pressure, quality, source):
    res = classify_fpt_remark(remark, pressure)
    assert res.quality == quality
    assert res.source == source
    if source:
        assert res.reason


def test_non_positive_or_nan_pressure_is_tight():
    assert classify_fpt_remark("", -1.0).quality == "TIGHT"
    assert classify_fpt_remark("", float("nan")).quality == "TIGHT"


def test_resolve_auto_qc_provenance():
    # blank VALID row gets classified from the remark
    assert resolve_auto_qc("Supercharged", 5000, "VALID", None)[:2] == (
        "SUPERCHARGED",
        "remark",
    )
    # explicit non-VALID import quality is kept untouched
    assert resolve_auto_qc("Supercharged", 5000, "EXCLUDED", None) == (
        "EXCLUDED",
        None,
        None,
    )
    # manual decisions are never overwritten
    assert resolve_auto_qc("Dry Test", 0.0, "VALID", "manual")[:2] == (
        "VALID",
        "manual",
    )
    # auto row round-tripped unchanged stays auto
    assert resolve_auto_qc("Seal Failure", 5000, "LOST_SEAL", "remark")[:2] == (
        "LOST_SEAL",
        "remark",
    )
    # user changed an auto row's quality in the grid -> manual
    assert resolve_auto_qc("Seal Failure", 5000, "VALID", "remark")[:2] == (
        "VALID",
        "manual",
    )
    # user edited the remark of an untouched auto row -> re-classified from the new remark
    assert resolve_auto_qc(
        "Dry test", 5000, "SUPERCHARGED", "remark", prev_remark="Supercharged"
    )[:2] == ("TIGHT", "remark")
    # remark cleared on an untouched auto row -> back to VALID, flag removed
    assert resolve_auto_qc(
        "", 5000, "SUPERCHARGED", "remark", prev_remark="Supercharged"
    ) == (
        "VALID",
        None,
        None,
    )


def test_add_pressure_tests_applies_and_preserves_remark_qc():
    from quick_pp.database import objects as db_objects
    from quick_pp.database.db_connector import DBConnector

    db = DBConnector(db_url="sqlite:///:memory:")
    db.setup_db()
    with db.get_session() as session:
        proj = db_objects.Project(session, name="FPT-QC")
        proj.save()
        well = db_objects.Well(
            session, project_id=proj.project_id, name="W1", uwi="W1-UWI"
        )
        well.save()
        well.add_pressure_tests(
            [
                {"depth": 3000.0, "pressure": 0.0, "remarks": "Dry Test"},
                {"depth": 3010.0, "pressure": 4400.0, "remarks": "Supercharged"},
                {"depth": 3020.0, "pressure": 4410.0, "remarks": "Low Permeability"},
                {"depth": 3030.0, "pressure": 4420.0, "remarks": ""},
            ]
        )
        df = well.get_pressure_tests().set_index("depth")
        assert df.loc[3000.0, "test_quality"] == "TIGHT"
        assert df.loc[3000.0, "qc_source"] == "rule"
        assert df.loc[3010.0, "test_quality"] == "SUPERCHARGED"
        assert df.loc[3010.0, "qc_source"] == "remark"
        assert df.loc[3020.0, "test_quality"] == "VALID"
        assert df.loc[3020.0, "qc_source"] == "remark"  # review only
        assert df.loc[3030.0, "qc_source"] == ""

        # user accepts the supercharged flag -> manual, survives a re-save without provenance
        sc_id = int(df.loc[3010.0, "test_id"])
        well.update_pressure_test_interpretations(
            [{"test_id": sc_id, "test_quality": "SUPERCHARGED"}]
        )
        well.add_pressure_tests(
            [
                {
                    "depth": 3010.0,
                    "pressure": 4400.0,
                    "remarks": "Supercharged",
                    "test_quality": "SUPERCHARGED",
                }
            ]
        )
        df2 = well.get_pressure_tests().set_index("depth")
        assert df2.loc[3010.0, "qc_source"] == "manual"
        assert df2.loc[3010.0, "test_quality"] == "SUPERCHARGED"
