"""Project Archive + Interpretation Package export and merge-on-import round trip."""

import io
import json
import zipfile

import lasio
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from quick_pp.database.models import Base
from quick_pp.database.objects import Project
from quick_pp.deliverables.context import DeliverablesOptions
from quick_pp.handover import (
    build_handover_archive_bytes,
    import_handover_archive,
    inspect_handover_archive,
    select_interpretation_columns,
)
from quick_pp.las_handler import merge_well_curves_with_dedup


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()


def _bundle(phit_shift: float = 0.0, with_perm: bool = False) -> dict:
    depth = np.round(np.arange(2500.0, 2510.5, 0.5), 2)
    n = len(depth)
    df = pd.DataFrame(
        {
            "DEPTH": depth,
            "GR": np.linspace(40, 90, n),
            "RHOB": np.linspace(2.2, 2.5, n),
            "NPHI": np.linspace(0.30, 0.15, n),
            "VSHALE": np.linspace(0.1, 0.5, n),
            "VSH_GR": np.linspace(0.1, 0.5, n),
            "PHIT": np.round(np.linspace(0.25, 0.10, n) + phit_shift, 4),
            "SWT": np.linspace(0.3, 0.9, n),
        }
    )
    if with_perm:
        df["PERM"] = np.linspace(500, 1, n)
    return {
        "name": "RT-1",
        "uwi": "RT-1",
        "depth_uom": "m",
        "header": {},
        "config": {"sw_m": 2.0},
        "data": df,
        "formation_tops": pd.DataFrame({"name": ["Top_A"], "depth": [2501.0]}),
        "fluid_contacts": pd.DataFrame({"name": ["OWC"], "depth": [2508.0]}),
        "well_surveys": pd.DataFrame(
            {"md": [0.0, 3000.0], "inc": [0.0, 0.0], "azim": [0.0, 0.0]}
        ),
        "pressure_tests": pd.DataFrame(
            {"depth": [2502.0], "pressure": [3500.0], "pressure_uom": ["psi"]}
        ),
    }


def _names(zip_bytes: bytes) -> list:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        return zf.namelist()


def _read(zip_bytes: bytes, suffix: str) -> str:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        return zf.read(next(n for n in zf.namelist() if n.endswith(suffix))).decode()


def test_select_interpretation_columns_drops_raw_logs():
    df = _bundle(with_perm=True)["data"]
    df["GR_1"] = df["GR"]
    df["PRESSURE_TVDSS"] = 1.0
    cols = select_interpretation_columns(df)
    assert cols[0] == "DEPTH"
    for raw in ("GR", "RHOB", "NPHI", "GR_1", "PRESSURE_TVDSS"):
        assert raw not in cols
    for interp in ("VSHALE", "VSH_GR", "PHIT", "SWT", "PERM"):
        assert interp in cols


def test_merge_replace_mode_overwrites_instead_of_suffixing():
    base = pd.DataFrame({"DEPTH": [1.0, 2.0], "PHIT": [0.1, 0.2], "GR": [50.0, 60.0]})
    inc = pd.DataFrame({"DEPTH": [1.0, 2.0], "PHIT": [0.15, 0.25]})
    merged, summary = merge_well_curves_with_dedup(base, inc, on_conflict="replace")
    assert "PHIT_1" not in merged.columns
    assert merged["PHIT"].tolist() == [0.15, 0.25]
    assert merged["GR"].tolist() == [50.0, 60.0]
    assert summary["replaced_curves"] == ["PHIT"]
    # Default stays backward compatible
    merged_s, _ = merge_well_curves_with_dedup(base, inc)
    assert "PHIT_1" in merged_s.columns


def test_archive_and_interpretation_package_contents():
    arch = build_handover_archive_bytes(
        "RT_Proj",
        "",
        [_bundle()],
        options=DeliverablesOptions(profile="project_archive"),
    )
    names = _names(arch)
    assert all(n.startswith("RT_Proj_Project_Archive/") for n in names)
    assert any(n.endswith("01_well_logs_las/RT-1.las") for n in names)
    assert any(n.endswith("03_surveys/well_surveys.csv") for n in names)
    assert any(n.endswith("Master_Workbook.xlsx") for n in names)
    assert not any("07_static_model/" in n or "08_dynamic_model/" in n for n in names)
    assert not any(n.endswith("eclipse_swof.inc") for n in names)
    man = json.loads(_read(arch, "CPI_Parameters_Manifest.json"))
    assert man["package_type"] == "project_archive"
    assert man["merge_policy"]["curves"] == "replace"
    arch_las = lasio.read(io.StringIO(_read(arch, "RT-1.las")))
    assert "GR" in {c.mnemonic for c in arch_las.curves}

    interp = build_handover_archive_bytes(
        "RT_Proj",
        "",
        [_bundle()],
        options=DeliverablesOptions(profile="interpretation"),
    )
    names = _names(interp)
    assert all(n.startswith("RT_Proj_Interpretation/") for n in names)
    for absent in (
        "well_surveys.csv",
        "core_rca_points.csv",
        "pressure_tests_mdt.csv",
        "perforations.csv",
        "scal_capillary_pressure.csv",
        "eclipse_swof.inc",
        "_MDT.las",
    ):
        assert not any(n.endswith(absent) for n in names), absent
    for present in (
        "formation_tops.csv",
        "fluid_contacts.csv",
        "well_headers_and_datum.csv",
        "Interpretation_Workbook.xlsx",
    ):
        assert any(n.endswith(present) for n in names), present
    interp_curves = {
        c.mnemonic for c in lasio.read(io.StringIO(_read(interp, "RT-1.las"))).curves
    }
    assert {"PHIT", "SWT", "VSHALE", "VSH_GR"} <= interp_curves
    assert not {"GR", "RHOB", "NPHI"} & interp_curves
    assert inspect_handover_archive(interp)["package_type"] == "interpretation"


def test_archive_then_interpretation_merge_into_same_project(db_session):
    arch = build_handover_archive_bytes(
        "RT_Proj",
        "",
        [_bundle()],
        project_config={"shf": {"fwl": 2508.0}},
        options=DeliverablesOptions(profile="project_archive"),
    )
    res1 = import_handover_archive(db_session, arch)
    assert res1["package_type"] == "project_archive"

    # Updated interpretation (PHIT revised, PERM added) from a selected-wells export
    interp = build_handover_archive_bytes(
        "RT_Proj",
        "",
        [_bundle(phit_shift=0.02, with_perm=True)],
        project_config={"shf": {"fwl": 9999.0}, "rock_typing": {"n": 3}},
        options=DeliverablesOptions(
            profile="interpretation", scope="wells", project_well_count=5
        ),
    )
    res2 = import_handover_archive(db_session, interp)
    assert res2["project_id"] == res1["project_id"]
    assert res2["curve_conflict"] == "replace"
    assert "PHIT" in res2["replaced_curves"].get("RT-1", [])

    proj = Project.load(db_session, project_id=res1["project_id"])
    assert proj.get_well_names() == ["RT-1"]
    data = proj.get_well_data("RT-1")
    assert "GR" in data.columns  # raw logs from the archive are untouched
    assert "PERM" in data.columns  # new interpreted curve appended
    assert not any(str(c).startswith("PHIT_") for c in data.columns)
    expected_phit = _bundle(phit_shift=0.02)["data"]["PHIT"].to_numpy()
    got = data.sort_values("DEPTH")["PHIT"].to_numpy(dtype=float)
    assert got == pytest.approx(expected_phit, abs=1e-4)

    # Wells-scope package fills missing project keys but never overwrites existing ones
    cfg = proj._orm_project.config_data
    assert cfg["shf"]["fwl"] == 2508.0
    assert cfg["rock_typing"] == {"n": 3}
