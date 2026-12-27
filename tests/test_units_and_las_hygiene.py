"""Tests for Energistics UoM normalization, 5-stage LAS ingestion hygiene, and gap-capped DZ_CELL."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quick_pp.core.units import (
    CANONICAL_UNITS,
    UnrecognizedUnitError,
    convert_unit,
    convert_values_to_canonical,
    get_uom_registry_payload,
    validate_unit_map,
)
from quick_pp.las_handler import (
    apply_las_ingestion_hygiene,
    compute_gap_capped_dz,
    standardize_curve_units,
)
from quick_pp.ressum import calc_reservoir_summary


def test_energistics_uom_conversions_and_unrecognized_rejection():
    assert CANONICAL_UNITS["length"] == "m"
    assert CANONICAL_UNITS["porosity"] == "v/v"
    assert CANONICAL_UNITS["density"] == "g/cm3"
    assert CANONICAL_UNITS["resistivity"] == "ohm.m"
    assert CANONICAL_UNITS["permeability"] == "mD"
    assert CANONICAL_UNITS["slowness"] == "us/ft"
    assert CANONICAL_UNITS["temperature"] == "degC"
    assert CANONICAL_UNITS["pressure"] == "psi"
    assert CANONICAL_UNITS["salinity"] == "ppm_wt"

    # Length: ft & 0.1 in -> m
    val_m, _ = convert_values_to_canonical([1000.0], "FT", "length", curve_name="DEPTH")
    assert val_m[0] == pytest.approx(304.8)
    val_01in, _ = convert_values_to_canonical(
        [100.0], "0.1 IN", "length", curve_name="DEPTH"
    )
    assert val_01in[0] == pytest.approx(0.254)

    # Porosity: % / PU -> v/v
    por, _ = convert_values_to_canonical([22.5], "P.U.", "porosity", curve_name="NPHI")
    assert por[0] == pytest.approx(0.225)

    # Density: kg/m3 & ppg -> g/cm3
    rho, _ = convert_values_to_canonical(
        [2650.0], "kg/m3", "density", curve_name="RHOB"
    )
    assert rho[0] == pytest.approx(2.65)
    mw_gcc, _ = convert_values_to_canonical([8.345404452], "ppg", "density")
    assert mw_gcc[0] == pytest.approx(1.0, rel=1e-6)

    # Resistivity: conductivity mS/m -> ohm.m (1000 / 200 mS/m = 5 ohm.m)
    rt, _ = convert_values_to_canonical(
        [200.0, 0.0], "mS/m", "resistivity", curve_name="RT"
    )
    assert rt[0] == pytest.approx(5.0)
    assert np.isnan(rt[1])

    # Permeability: D & uD -> mD
    k_d, _ = convert_values_to_canonical([0.5], "D", "permeability", curve_name="PERM")
    assert k_d[0] == pytest.approx(500.0)
    k_ud, _ = convert_values_to_canonical(
        [500.0], "uD", "permeability", curve_name="PERM"
    )
    assert k_ud[0] == pytest.approx(0.5)

    # Sonic slowness: us/m -> us/ft
    dt, _ = convert_values_to_canonical(
        [328.0839895], "US/M", "slowness", curve_name="DTC"
    )
    assert dt[0] == pytest.approx(100.0, rel=1e-6)

    # Temperature: degF & K -> degC
    tc_f, _ = convert_values_to_canonical([77.0], "degF", "temperature")
    assert tc_f[0] == pytest.approx(25.0)
    tc_k, _ = convert_values_to_canonical([298.15], "K", "temperature")
    assert tc_k[0] == pytest.approx(25.0)

    # Pressure: bar & MPa -> psi
    p_bar, _ = convert_values_to_canonical([100.0], "bar", "pressure")
    assert p_bar[0] == pytest.approx(1450.377377, rel=1e-5)
    p_mpa = convert_unit([10.0], "MPa", "psi", "pressure")
    assert p_mpa[0] == pytest.approx(1450.377377, rel=1e-5)

    # Salinity: wt% & kppm -> ppm_wt
    sal, _ = convert_values_to_canonical([3.5], "wt%", "salinity")
    assert sal[0] == pytest.approx(35000.0)

    # Unrecognized unit raises structured UnrecognizedUnitError
    with pytest.raises(UnrecognizedUnitError) as exc_info:
        convert_values_to_canonical([100.0], "furlongs", "length", curve_name="DEPTH")
    err_d = exc_info.value.to_dict()
    assert err_d["error_code"] == "UNRECOGNIZED_UNIT"
    assert err_d["curve_name"] == "DEPTH"
    assert err_d["canonical_unit"] == "m"
    assert "m" in err_d["suggested_units"] and "ft" in err_d["suggested_units"]

    # validate_unit_map collects issues for UI mapping prompt
    norm_u, issues = validate_unit_map(
        {"DEPTH": "FT", "RHOB": "weird_density", "NPHI": ""},
        require_declared_units=True,
    )
    assert norm_u["DEPTH"] == "ft"
    assert len(issues) == 2
    assert {i["curve_name"] for i in issues} == {"RHOB", "NPHI"}

    reg = get_uom_registry_payload()
    assert "length" in reg["dimensions"]
    assert reg["canonical_units"]["slowness"] == "us/ft"


def test_standardize_curve_units_strict_gatekeeper_rejects_unknown_units():
    df = pd.DataFrame(
        {
            "DEPTH": [1000.0, 1000.5, 1001.0],
            "RHOB": [2.45, 2.50, 2.55],
            "NPHI": [20.0, 22.0, 18.0],
        }
    )
    # Valid explicit units convert deterministically
    out_df, units, conv = standardize_curve_units(
        df,
        curve_units={"DEPTH": "FT", "RHOB": "g/cc", "NPHI": "%"},
        target_depth_uom="m",
        strict_units=True,
    )
    assert out_df["DEPTH"].iloc[0] == pytest.approx(304.8)
    assert out_df["NPHI"].iloc[0] == pytest.approx(0.20)
    assert units["DEPTH"] == "m"
    assert "NPHI" in conv

    # Unrecognized unit must raise UnrecognizedUnitError in strict_units=True mode
    with pytest.raises(UnrecognizedUnitError) as exc_info:
        standardize_curve_units(
            df,
            curve_units={"DEPTH": "cubits", "RHOB": "g/cc", "NPHI": "%"},
            target_depth_uom="m",
            strict_units=True,
        )
    assert exc_info.value.curve_name == "DEPTH"


def test_meta_units_http_endpoint():
    from quick_pp.app.backend.main import app

    client = TestClient(app)
    r1 = client.get("/api/v1/meta/units")
    r2 = client.get("/quick_pp/meta/units")
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json() == r2.json()
    assert r1.json()["canonical_units"]["length"] == "m"


def test_five_stage_las_hygiene_and_gap_capped_ressum():
    # Two logged runs separated by a 50 m unlogged casing/run gap, unsorted,
    # with duplicate casing-shoe depth (1000.5) and multi-vendor sentinels
    run1_depths = [1000.5, 1000.0, 1000.5, 1001.0, 1001.5, 1002.0]
    run2_depths = [1052.0, 1052.5, 1053.0, 1053.5]
    raw_df = pd.DataFrame(
        {
            "DEPTH": run1_depths + run2_depths + [np.nan],
            "GR": [
                np.nan,
                -999.25,
                45.0,
                -9999.25,
                -999.0,
                50.0,
                42.0,
                999.25,
                44.0,
                -32768.0,
                40.0,
            ],
            "PHIT": [0.22, 0.20, 0.22, 0.21, 0.20, 0.19, 0.23, 0.22, 0.21, 0.20, 0.20],
        }
    )

    clean_df, report = apply_las_ingestion_hygiene(
        raw_df, header_null=-32768.0, depth_col="DEPTH", gap_cap_factor=1.5
    )

    assert report["non_finite_depths_dropped"] == 1
    assert report["was_unsorted"] is True
    assert report["duplicate_depths_collapsed"] == 1
    assert report["dz_median"] == pytest.approx(0.5)
    assert report["gap_count"] == 1
    assert report["gaps"][0]["span"] == pytest.approx(50.0)

    # Strictly ascending unique depths
    d = clean_df["DEPTH"].to_numpy()
    assert np.all(np.diff(d) > 0)
    # Duplicate 1000.5 collapsed preferring finite GR=45.0 over NaN
    assert clean_df.loc[clean_df["DEPTH"] == 1000.5, "GR"].iloc[0] == pytest.approx(
        45.0
    )
    # Every sentinel null (-999.25, -9999.25, -999.0, 999.25, custom -32768.0) swept to NaN
    assert np.isnan(clean_df.loc[clean_df["DEPTH"] == 1000.0, "GR"].iloc[0])
    assert np.isnan(clean_df.loc[clean_df["DEPTH"] == 1001.0, "GR"].iloc[0])
    assert np.isnan(clean_df.loc[clean_df["DEPTH"] == 1001.5, "GR"].iloc[0])
    assert np.isnan(clean_df.loc[clean_df["DEPTH"] == 1052.5, "GR"].iloc[0])
    assert np.isnan(clean_df.loc[clean_df["DEPTH"] == 1053.5, "GR"].iloc[0])

    # Gap-capped DZ_CELL strictly <= 1.5 * dz_median (never 50 m)
    assert "DZ_CELL" in clean_df.columns
    assert float(clean_df["DZ_CELL"].max()) <= 1.5 * 0.5 + 1e-9
    assert float(clean_df["DZ_CELL"].sum()) == pytest.approx(len(clean_df) * 0.5)

    # End-to-end ressum check: 50 m unlogged gap must not inflate net pay thickness
    n = len(clean_df)
    summary = calc_reservoir_summary(
        depth=clean_df["DEPTH"].to_numpy(),
        vshale=np.full(n, 0.10),
        phit=np.full(n, 0.22),
        swt=np.full(n, 0.25),
        perm=np.full(n, 100.0),
        zones=np.full(n, "SAND_A"),
        cutoffs={"VSHALE": 0.4, "PHIT": 0.08, "SWT": 0.70},
    )
    pay_row = summary[summary["flag"] == "pay"].iloc[0]
    assert float(pay_row["gross"]) == pytest.approx(53.5, abs=0.05)
    assert float(pay_row["net"]) == pytest.approx(n * 0.5, abs=0.05)

    dz_direct, gap_mask, med = compute_gap_capped_dz(
        [100.0, 100.5, 101.0, 151.0, 151.5]
    )
    assert med == pytest.approx(0.5)
    assert int(gap_mask.sum()) == 1
    assert np.all(dz_direct <= 1.5 * med)


def test_lasio_fallback_reader_and_index_consistency(tmp_path):
    import lasio

    from quick_pp.las_handler import (
        check_index_consistent,
        read_las_file_lasio,
        read_las_file_mmap,
        read_las_file_welly,
    )

    assert read_las_file_welly is read_las_file_lasio

    las_path = tmp_path / "fallback_test.las"
    las_path.write_text(
        "\n".join(
            [
                "~Version Information",
                " VERS. 2.0 : CWLS LOG ASCII STANDARD - VERSION 2.0",
                " WRAP. NO : ONE LINE PER DEPTH STEP",
                "~Well Information",
                " STRT.FT 1000.0 : START DEPTH",
                " STOP.FT 1002.0 : STOP DEPTH",
                " STEP.FT 0.5 : STEP",
                " NULL. -999.25 : NULL VALUE",
                " WELL. TEST/WELL 1 : WELL",
                " UWI. 1234567890 : UWI",
                "~Curve Information",
                " DEPT.FT : DEPTH",
                " GR.GAPI : GAMMA RAY",
                " RHOB.G/C3 : BULK DENSITY",
                "~ASCII",
                " 1000.0 45.0 2.35",
                " 1000.5 -999.25 2.36",
                " 1001.0 55.0 2.37",
                " 1001.5 60.0 2.38",
                " 1002.0 65.0 2.39",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with open(las_path, "rb") as fh:
        df, header = read_las_file_lasio(fh, depth_uom="m")

    assert len(df) == 5
    assert df["DEPTH"].iloc[0] == pytest.approx(1000.0 * 0.3048, rel=1e-4)
    assert np.isnan(df["GR"].iloc[1])
    assert df["WELL_NAME"].iloc[0] == "TEST-WELL-1"
    assert str(df["UWI"].iloc[0]) == "1234567890"
    assert isinstance(header, pd.DataFrame) and not header.empty

    with open(las_path, "rb") as fh:
        mmap_df, mmap_header, las_obj = read_las_file_mmap(fh)

    assert isinstance(mmap_df, pd.DataFrame) and len(mmap_df) == 5
    assert isinstance(mmap_header, pd.DataFrame) and not mmap_header.empty
    assert isinstance(las_obj, lasio.LASFile)

    assert check_index_consistent(las_obj) is True
    assert check_index_consistent(df) is True
    assert check_index_consistent([100.0, 100.5, 102.0]) is False
    assert check_index_consistent([102.0, 101.5, 101.0]) is False
    assert check_index_consistent([100.0, np.nan, 101.0]) is False
