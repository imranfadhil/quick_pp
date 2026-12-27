"""LAS 2.0/3.0, DLIS, and LIS Well Log Parsing, Inspection, Normalization, and Export Engine.

This module provides high-performance readers and writers for industry-standard well log
formats (LAS 2.0, LAS 3.0, and binary DLIS RP66), including:
- Fast two-stage hybrid LAS parsing (`fast_read_las`, `read_las_file_fast`)
- LAS 3.0 stream normalization (`normalize_las3_to_las2_stream`)
- DLIS logical file and frame inspection and extraction (`inspect_dlis`, `read_dlis_frame`)
- LIS logical file and log-set inspection and extraction (`inspect_lis`, `read_lis_frame`)
- Well header metadata & datum elevation extraction (`extract_las_metadata`, `extract_well_df_elevation`)
- Curve mnemonic alias resolution, unit standardization, and multi-run splicing (`standardize_curve_units`, `splice_and_regularize_runs`)
- LAS 2.0 export with embedded `~Well` header and `~Parameter` CPI settings (`build_las_object`, `export_to_las_string`, `export_to_las`)
"""

import io
import mmap
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import lasio
import numpy as np
import pandas as pd

from quick_pp import logger
from quick_pp.config import Config


class _LASHeaderDataFrame(pd.DataFrame):
    """DataFrame subclass for LAS headers that also supports dict-like metadata key lookup."""

    _metadata = ["_meta_dict"]

    def __getitem__(self, key):
        if isinstance(key, str) and key not in self.columns:
            meta_d = getattr(self, "_meta_dict", None)
            if isinstance(meta_d, dict) and key in meta_d:
                return meta_d[key]
        return super().__getitem__(key)


def read_las_file_fast(file_object, depth_uom=None):
    """Read a LAS file using the fast two-stage hybrid parser (`fast_read_las`).

    Args:
        file_object: File path, string buffer, or binary file-like object to parse.
        depth_uom (str, optional): Target unit of measurement for the depth column
            (`'m'` or `'ft'`). Converts depth automatically if different from the raw LAS unit.

    Returns:
        tuple[pd.DataFrame, _LASHeaderDataFrame]:
            - DataFrame containing standardized curve data with `WELL_NAME`, `UWI`, and `DEPTH`.
            - Header DataFrame with attached `_meta_dict` dictionary lookup support.
    """
    source = getattr(file_object, "name", None)
    if source and isinstance(source, str) and os.path.exists(source):
        with open(source, "rb") as raw_f:
            head_sample = raw_f.read(32768).decode("utf-8", errors="ignore")
            if len(re.findall(r"^\s*SET\s*\.", head_sample, re.MULTILINE)) > 1:
                raise ValueError("Multi-set LAS file requires mmap reader")
        las_header, df = fast_read_las(source)
    else:
        las_header, df = fast_read_las(file_object)

    if df is None or df.empty:
        raise ValueError("Empty LAS data block")

    well_header = _las_header_to_dataframe(las_header)
    meta_dict = dict(extract_las_metadata(las_header))
    first_col = df.columns[0]
    if first_col != "DEPTH":
        df = df.rename(columns={first_col: "DEPTH"})

    # Convert depth unit if depth_uom requested
    if depth_uom and len(las_header.curves) > 0:
        raw_d_unit = (
            str(getattr(las_header.curves[0], "unit", "") or "").strip().lower()
        )
        target_d_unit = str(depth_uom).strip().lower()
        if raw_d_unit in ("ft", "f", "feet") and target_d_unit in (
            "m",
            "meter",
            "meters",
        ):
            df["DEPTH"] = df["DEPTH"] * 0.3048
            meta_dict["depth_unit"] = "m"
            meta_dict["datum_unit"] = "m"
        elif raw_d_unit in ("m", "meter", "meters") and target_d_unit in (
            "ft",
            "f",
            "feet",
        ):
            df["DEPTH"] = df["DEPTH"] / 0.3048
            meta_dict["depth_unit"] = "ft"
            meta_dict["datum_unit"] = "ft"
        elif target_d_unit in ("m", "ft"):
            meta_dict["depth_unit"] = target_d_unit

    df["DEPTH"] = pd.to_numeric(df["DEPTH"], errors="coerce").round(4)

    well_name = get_wellname_from_header(well_header)
    if "WELL_NAME" not in df.columns:
        df.insert(0, "WELL_NAME", well_name)
    if "UWI" in well_header["mnemonic"].values and "UWI" not in df.columns:
        uwi = get_uwi_from_header(well_header)
        df.insert(0, "UWI", uwi)

    wrapped_header = _LASHeaderDataFrame(well_header)
    wrapped_header._meta_dict = meta_dict
    return df, wrapped_header


def read_las_files(las_files, depth_uom=None):
    """Read and merge data and headers from multiple LAS files.

    This function iterates through a list of LAS file objects, reads each one,
    and concatenates their curve data and header information into respective
    pandas DataFrames. It prioritizes the fast hybrid reader (`read_las_file_fast`),
    then `lasio` (`read_las_file_lasio`), and uses a memory-mapped fallback for
    multi-set robustness.

    Args:
        las_files (list): A list of file-like objects, each opened in binary mode.
        depth_uom (str, optional): Target unit of measurement for the depth column
                                   (`'m'` or `'ft'`). Defaults to None.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]:
            - A DataFrame containing the merged curve data from all LAS files.
            - A DataFrame containing the merged header information from all LAS files.
    """
    data_frames = []
    header_frames = []

    for f in las_files:
        try:
            df, well_header = read_las_file_fast(f, depth_uom)
        except Exception:
            try:
                if hasattr(f, "seek"):
                    f.seek(0)
                df, well_header = read_las_file_lasio(f, depth_uom)
            except Exception as e:
                logger.error(
                    f"[read_las_files] Exception for {getattr(f, 'name', f)} | {e} "
                )
                if hasattr(f, "seek"):
                    f.seek(0)
                df, well_header, _ = read_las_file_mmap(f)
        if df is not None and not df.empty:
            data_frames.append(df)
        if well_header is not None and not well_header.empty:
            header_frames.append(well_header)

    merged_data = (
        pd.concat(data_frames, ignore_index=True) if data_frames else pd.DataFrame()
    )
    header_data = (
        pd.concat(header_frames, ignore_index=True) if header_frames else pd.DataFrame()
    )
    merged_data.reset_index(inplace=True, drop=True)

    return merged_data, header_data


def read_las_file_mmap(file_object, required_sets=["PEP"]):  # noqa
    """Read a single LAS file using a memory-mapped approach for multi-set data.

    This function parses LAS files, particularly those containing multiple data
    sets (e.g., from different logging runs), which standard parsers might
    mishandle. It employs memory-mapping for efficient file access and allows
    for the selective extraction of specified data sets.

    Args:
        file_object (file): A file-like object opened in binary mode to be read.
        required_sets (list, optional): A list of data set identifiers to extract.
                                        Only data sets matching these identifiers
                                        will be processed. Defaults to ['PEP'].

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, Optional[lasio.LASFile]]: A tuple containing:
            - A DataFrame containing the curve data.
            - A DataFrame containing the header information.
            - The parsed `lasio.LASFile` object (or `None` if no matching set was found).
    """
    fileno = file_object.fileno()  # identifier for files
    parameter_line_numbers = []
    with mmap.mmap(fileno, length=0, access=mmap.ACCESS_READ) as mmap_obj:
        all_text = mmap_obj.read()
        set_count = len(re.findall(r"\b(SET)\s+", all_text.decode(), re.MULTILINE))
        if set_count > 1:
            well_count = 0
            dataset_count = 0
            line_number = 1
            parameter_count = 0
            mmap_obj.seek(0)
            pointer = 0
            while pointer < mmap_obj.size():
                text = mmap_obj.readline()
                pointer = mmap_obj.tell()  # show current position of pointer

                if b"~Well" in text:
                    well_count += 1
                if b"~Curve" in text:
                    dataset_count += 1
                if b"~P" in text or b"~Tops_Parameter" in text:
                    # Record parameter info in tuple:(parameter_count, parameter_set, pointer location, line number)
                    parameter_line_numbers.append(
                        (parameter_count, "", pointer, line_number)
                    )
                    parameter_count += 1
                if re.compile(r"^\b(SET)\s+").search(text.decode()):
                    parameter_set = re.split(
                        r"[\s+,.:]", text.decode().replace(" ", "")
                    )[1]
                    temp_list_from_tuple = list(
                        parameter_line_numbers[parameter_count - 1]
                    )
                    temp_list_from_tuple[1] = parameter_set
                    temp_list_from_tuple = tuple(temp_list_from_tuple)
                    parameter_line_numbers[parameter_count - 1] = temp_list_from_tuple
                line_number += 1

            # Record well header numbers in tuple: (0, '', pointer location, line number)
            well_header_line_numbers = [
                (0, "", 0, 1),
                (
                    0,
                    "",
                    parameter_line_numbers[0][2] - 1,
                    parameter_line_numbers[0][3] - 1,
                ),
            ]

            mmap_obj.seek(0)  # Reset the pointer location
            curves_df, header_df, las_object = concat_datasets(
                file_object=mmap_obj.read(),
                header_line_numbers=well_header_line_numbers,
                parameter_line_numbers=parameter_line_numbers,
                required_sets=required_sets,
            )
        else:
            well_count = 1
            section_dict = {}
            mmap_obj.seek(0)
            file_size = mmap_obj.size()
            rename_set = {
                "V": "VERSION",
                "W": "WELL",
                "P": "PARAMETER",
                "C": "CURVE",
                "O": "OTHER",
                "A": "ASCII",
            }
            while mmap_obj.tell() < file_size:
                text = mmap_obj.readline()
                if not text:
                    break
                if b"~" in text:
                    section = (
                        text.decode().replace("~", "").rstrip().split(" ")[0].upper()
                    )
                    section = rename_set.get(section, section)
                    chunks = [text]
                    while True:
                        line_start = mmap_obj.tell()
                        next_line = mmap_obj.readline()
                        if not next_line:
                            break
                        if b"~" in next_line:
                            mmap_obj.seek(line_start)
                            break
                        chunks.append(next_line)
                    section_dict[section] = b"".join(chunks)

            mmap_obj.seek(0)  # Reset the pointer location
            curves_df, header_df, las_object = extract_dataset(section_dict)

    return curves_df, header_df, las_object


def read_las_file_lasio(file_object, depth_uom=None):
    """Read a LAS file using `lasio` and apply standard ingestion hygiene.

    Args:
        file_object: File path (`str` / `Path`) or readable file-like object.
        depth_uom (str, optional): Target unit of measurement for the depth column
            (`'m'` or `'ft'`). Defaults to None.

    Returns:
        tuple[pd.DataFrame, _LASHeaderDataFrame]:
            - A DataFrame containing the processed curve data.
            - A header DataFrame with attached `_meta_dict` metadata lookup.
    """
    if isinstance(file_object, (str, Path)):
        las_object = lasio.read(str(file_object))
    elif hasattr(file_object, "read"):
        raw = file_object.read()
        text = (
            raw.decode("utf-8", errors="ignore")
            if isinstance(raw, (bytes, bytearray))
            else raw
        )
        las_object = lasio.read(io.StringIO(text))
    else:
        las_object = lasio.read(file_object)

    df, well_header = pre_process(las_object, depth_uom=depth_uom)
    wrapped_header = _LASHeaderDataFrame(well_header)
    wrapped_header._meta_dict = dict(extract_las_metadata(las_object))
    return df, wrapped_header


# Backward-compatible alias for callers previously importing read_las_file_welly
read_las_file_welly = read_las_file_lasio


def pre_process(las_object, depth_uom=None):
    """Pre-process a `lasio.LASFile` object to extract and clean curve/header data.

    Performs the following steps:
    1. Extracts numeric curve data and converts the depth index into a `'DEPTH'` column.
    2. Converts depth units when `depth_uom` is specified.
    3. Replaces the LAS-defined NULL value and vendor sentinels with `np.nan`.
    4. Applies monotonic depth hygiene and inserts `'WELL_NAME'` and `'UWI'` columns.

    Args:
        las_object (lasio.LASFile): The parsed LAS object to process.
        depth_uom (str, optional): Target depth unit (`'m'` or `'ft'`). Defaults to None.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]:
            - A DataFrame containing the processed curve data.
            - A DataFrame containing the header information.
    """
    if isinstance(las_object, lasio.LASFile):
        header_df = _las_header_to_dataframe(las_object)
        try:
            data_df = las_object.df()
        except Exception as e:
            logger.error(f"[las_handler] pre_process: no las data in las_object | {e}")
            return pd.DataFrame(), header_df
        data_df = data_df.apply(pd.to_numeric, errors="coerce")
        raw_d_unit = (
            str(getattr(las_object.curves[0], "unit", "") or "").strip().lower()
            if len(las_object.curves) > 0
            else ""
        )
    else:
        header_df = getattr(las_object, "header", pd.DataFrame())
        try:
            data_df = las_object.las[0].copy()
        except Exception as e:
            logger.error(f"[las_handler] pre_process: no las data in las_object | {e}")
            return pd.DataFrame(), header_df
        raw_d_unit = ""

    data_df.index.rename("DEPTH", inplace=True)
    data_df = data_df.reset_index(drop=False)
    data_df["DEPTH"] = pd.to_numeric(data_df["DEPTH"], errors="coerce")

    if depth_uom and raw_d_unit:
        target_d_unit = str(depth_uom).strip().lower()
        if raw_d_unit in ("ft", "f", "feet") and target_d_unit in (
            "m",
            "meter",
            "meters",
        ):
            data_df["DEPTH"] = data_df["DEPTH"] * 0.3048
        elif raw_d_unit in ("m", "meter", "meters") and target_d_unit in (
            "ft",
            "f",
            "feet",
        ):
            data_df["DEPTH"] = data_df["DEPTH"] / 0.3048

    data_df["DEPTH"] = data_df["DEPTH"].round(4)

    # Safely determine NULL value from header, with sensible default
    try:
        null_rows = header_df[header_df.get("mnemonic", pd.Series()) == "NULL"]["value"]
        nullValue = (
            float(null_rows.values[0])
            if len(null_rows) and pd.notna(null_rows.values[0])
            else -999.25
        )
    except Exception:
        nullValue = -999.25

    # Stage 1 hygiene: replace declared LAS header NULL plus residual vendor sentinels
    sentinel_values = list(SENTINEL_NULLS)
    if np.isfinite(nullValue):
        sentinel_values.append(float(nullValue))
    data_df = _sweep_sentinel_nulls(data_df, sentinel_values, exclude_cols={"DEPTH"})
    # Stage 2 & 3 hygiene: monotonic ascending DEPTH + casing-shoe duplicate collapse
    data_df, _ = apply_las_ingestion_hygiene(
        data_df,
        header_null=nullValue,
        depth_col="DEPTH",
        add_dz_cell=True,
    )
    # Insert well name
    well_name = get_wellname_from_header(header_df)
    if "WELL_NAME" not in data_df.columns:
        data_df.insert(0, "WELL_NAME", well_name)
    # Insert UWI if available
    if "UWI" in header_df["mnemonic"].values:
        uwi = get_uwi_from_header(header_df)
        data_df.insert(0, "UWI", uwi)

    return data_df, header_df


def get_wellname_from_header(header_df):
    """Extract the well name from the LAS header DataFrame.

    Args:
        header_df (pd.DataFrame): The LAS header data.

    Returns:
        str: The well name, with slashes and spaces replaced by hyphens.
    """
    try:
        descr = header_df.get("descr", pd.Series()).fillna("").str.upper()
        mask = (header_df.get("mnemonic", pd.Series()) == "WELL") | (descr == "WELL")
        if mask.any():
            val = header_df.loc[mask, "value"].values[0]
            if pd.isna(val) or str(val).strip() == "":
                return "UNKNOWN_WELL"
            return str(val).replace("/", "-").replace(" ", "-")
    except Exception as e:
        logger.error(f"[las_handler] get_wellname_from_header error | {e}")
    return "UNKNOWN_WELL"


def get_uwi_from_header(header_df):
    """Extract the Unique Well Identifier (UWI) from the LAS header DataFrame.

    If the UWI is not found, it falls back to using the well name.

    Args:
        header_df (pd.DataFrame): The LAS header data.

    Returns:
        str: The UWI or well name, with slashes and spaces replaced by hyphens.
    """
    try:
        descr = header_df.get("descr", pd.Series()).fillna("").str.upper()
        mask = (header_df.get("mnemonic", pd.Series()) == "UWI") | (
            descr == "UNIQUE WELL ID"
        )
        if mask.any():
            val = header_df.loc[mask, "value"].values[0]
            if pd.isna(val) or str(val).strip() == "":
                return get_wellname_from_header(header_df)
            uwi = str(val).replace("/", "-").replace(" ", "-")
            return uwi
    except Exception as e:
        logger.error(f"[las_handler] get_uwi_from_header error | {e}")
    return get_wellname_from_header(header_df)


def get_unit_from_header(header_df, mnemonic):
    """Extract the unit for a specific curve mnemonic from the LAS header.

    Args:
        header_df (pd.DataFrame): The LAS header data.
        mnemonic (str): The curve mnemonic to look for.

    Returns:
        str or None: The unit of the curve, or None if not found.
    """
    try:
        matches = header_df[
            header_df.get("mnemonic", pd.Series()).str.contains(mnemonic, na=False)
        ]
        return matches["unit"].values[0] if len(matches) else None
    except Exception:
        return None


def get_descr_from_header(header_df, mnemonic):
    """Extract the description for a specific curve mnemonic from the LAS header.

    Args:
        header_df (pd.DataFrame): The LAS header data.
        mnemonic (str): The curve mnemonic to look for.

    Returns:
        str or None: The description of the curve, or None if not found.
    """
    try:
        matches = header_df[
            header_df.get("mnemonic", pd.Series()).str.contains(mnemonic, na=False)
        ]
        return matches["descr"].values[0] if len(matches) else None
    except Exception:
        return None


def extract_dataset(section_dict):
    """Extract a single dataset from a dictionary of LAS file sections.

    This function is designed for LAS files with a single data set. It
    reconstructs the LAS file content from a dictionary of its sections,
    reads it using `lasio`, and then applies pre-processing.

    Args:
        section_dict (dict): A dictionary where keys are LAS section names
                             (e.g., 'WELL', 'CURVE') and values are their content.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, lasio.LASFile]: A tuple containing the
            processed curve data, header data, and the `lasio.LASFile` object.
    """
    header_bytes = section_dict["WELL"]
    data_bytes = b""
    for k, v in section_dict.items():
        if k in ["PARAMETER", "CURVE", "ASCII"]:
            data_bytes = data_bytes + v

    file_object = header_bytes.decode() + data_bytes.decode()
    las_object = lasio.read(io.StringIO(file_object), read_policy=())

    # Fix las_object
    df = las_object.df()
    df = df.apply(pd.to_numeric, errors="coerce")
    las_object.set_data_from_df(df)

    well_df, header_df = pre_process(las_object)

    return well_df, header_df, las_object


def concat_datasets(
    file_object, header_line_numbers, parameter_line_numbers, required_sets=None
):
    """Extract and concatenate specified datasets from a multi-set LAS file.

    This function iterates through the parameter sections identified in a LAS file.
    For each section that matches the `required_sets`, it reconstructs a temporary
    single-set LAS file in memory, reads it, and concatenates the resulting data.

    Args:
        file_object (bytes): The complete content of the LAS file as a bytes object.
        header_line_numbers (list): A list of tuples defining the start and end pointers
                                    for the main well header section.
        parameter_line_numbers (list): A list of tuples, each containing metadata
                                       about a `~Parameter` section, including its
                                       set identifier and pointer location.
        required_sets (list, optional): A list of data set identifiers to extract and
                                        concatenate. Defaults to ['PEP'].

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, Optional[lasio.LASFile]]: A tuple containing
            the concatenated curve data, the last header data, and the last `lasio.LASFile`.
    """
    required_sets = required_sets or ["PEP"]
    well_df = pd.DataFrame()
    header_df = pd.DataFrame()
    las_object = None
    for i, (_, param_set, pointer, _) in enumerate(parameter_line_numbers):
        # Currently only extracting one dataset: PEP
        if param_set in required_sets:
            well_info = file_object[
                header_line_numbers[0][2] : header_line_numbers[1][2] + 1
            ].decode()
            if i < len(parameter_line_numbers) - 1:
                temp_file_object = file_object[
                    pointer : parameter_line_numbers[i + 1][2]
                ].decode()
            else:
                temp_file_object = file_object[pointer:].decode()
            temp_file_object = well_info + temp_file_object
            las_object = lasio.read(io.StringIO(temp_file_object), read_policy=())

            # Fix las_object
            df = las_object.df()
            df = df.apply(pd.to_numeric, errors="coerce")
            las_object.set_data_from_df(df)

            temp_well_df, header_df = pre_process(las_object)
            well_df = pd.concat([well_df, temp_well_df], axis=1)

    return well_df, header_df, las_object


def check_index_consistent(las_or_df):
    """Check if the depth index of a LAS object, DataFrame, or 1D array is consistent.

    A consistent index means it is monotonically increasing with a constant step.

    Args:
        las_or_df: A `lasio.LASFile`, `pd.DataFrame` (with `'DEPTH'` column or
            depth index), or 1D array-like of depths.

    Returns:
        bool: True if the index is consistent, False otherwise.
    """
    try:
        if isinstance(las_or_df, lasio.LASFile):
            index_vals = np.asarray(las_or_df.index, dtype=float)
        elif isinstance(las_or_df, pd.DataFrame):
            index_vals = (
                las_or_df["DEPTH"].to_numpy(dtype=float)
                if "DEPTH" in las_or_df.columns
                else np.asarray(las_or_df.index, dtype=float)
            )
        elif hasattr(las_or_df, "las"):
            index_vals = np.asarray(las_or_df.las[0].index, dtype=float)
        else:
            index_vals = np.asarray(las_or_df, dtype=float)
        if index_vals.size < 2:
            return False
        index_diff = np.diff(index_vals)
        return bool(
            np.all(np.isfinite(index_diff))
            and np.all(index_diff > 0)
            and np.allclose(index_diff, index_diff[0])
        )
    except Exception as e:
        logger.error(f"[las_handler] `check_index_consistent` Error | {e}")
        return False


_LAS_HEADER_VALUE_MAX_LEN = 64


def _sanitize_las_header_value(
    val: Any, max_len: int = _LAS_HEADER_VALUE_MAX_LEN
) -> Any:
    """Make a header value safe for a fixed-layout LAS 2.0 ``~Params``/``~Well`` line.

    lasio right-aligns every value in a section to the width of the longest one, so a
    single long or multi-line value (e.g. a WKT CRS string or free-text note) pads every
    other line with hundreds of spaces. Strings are collapsed to a single line and capped
    at ``max_len``; numbers and booleans pass through unchanged.
    """
    if val is None or isinstance(val, (bool, int, float, np.number)):
        return val
    text = re.sub(r"\s+", " ", str(val)).strip()
    if len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return text


def build_las_object(
    well_data: pd.DataFrame,
    well_name: str,
    vars_units: Optional[Dict[str, str]] = None,
    vars_descr: Optional[Dict[str, str]] = None,
    uwi: Optional[str] = None,
    depth_uom: str = "m",
    parameters: Optional[Dict[str, Any]] = None,
    well_header: Optional[Dict[str, Any]] = None,
) -> lasio.LASFile:
    """Build a LAS 2.0 `lasio.LASFile` object from a DataFrame of well data.

    Preserves only numeric curves for LAS 2.0 compatibility, converts any
    categorical `ZONES` column into a numeric `ZONE_ID` curve (recording the
    zone index table in `~Parameter`), and populates `~Well`, `~Curve`, and
    `~Parameter` metadata for seamless import into Techlog, Geolog, IP, and Petrel.

    Args:
        well_data (pd.DataFrame): DataFrame containing well log curves and a `DEPTH` column.
        well_name (str): Name of the well.
        vars_units (Optional[Dict[str, str]]): Optional mapping of curve mnemonics to units.
        vars_descr (Optional[Dict[str, str]]): Optional mapping of curve mnemonics to descriptions.
        uwi (Optional[str]): Unique Well Identifier. Defaults to `well_name` if omitted.
        depth_uom (str): Depth unit of measurement (`'m'` or `'ft'`). Defaults to `'m'`.
        parameters (Optional[Dict[str, Any]]): Petrophysical evaluation parameters to write into `~Parameter`.
        well_header (Optional[Dict[str, Any]]): Optional well header metadata dict (e.g. `kb_elev`,
            `df_elev`, `gl_elev`, `x_coord`, `y_coord`, `latitude`, `longitude`, `field`, `company`,
            `country`, `crs`) to populate standard `~Well` header items.

    Returns:
        lasio.LASFile: Populated LAS 2.0 file object ready for serialization.
    """
    from .config import Config

    df = well_data.copy()
    # Normalize depth column name
    if "DEPTH" not in df.columns:
        depth_col = next((c for c in df.columns if str(c).upper() == "DEPTH"), None)
        if depth_col:
            df.rename(columns={depth_col: "DEPTH"}, inplace=True)
        elif df.index.name and str(df.index.name).upper() == "DEPTH":
            df = df.reset_index()
            df.rename(columns={df.columns[0]: "DEPTH"}, inplace=True)
        else:
            raise ValueError("well_data must contain a 'DEPTH' column or index.")

    df["DEPTH"] = pd.to_numeric(df["DEPTH"], errors="coerce")
    df = df.dropna(subset=["DEPTH"]).sort_values("DEPTH").reset_index(drop=True)

    extra_params: Dict[str, Any] = dict(parameters or {})

    # Extract UWI from column if not explicitly passed
    if not uwi and "UWI" in df.columns:
        valid_uwi = df["UWI"].dropna()
        if not valid_uwi.empty:
            uwi = str(valid_uwi.iloc[0])

    # If ZONES column is present as text, create a numeric ZONE_ID curve and record zone names in ~Parameter
    zone_col = next(
        (c for c in df.columns if str(c).upper() in ("ZONES", "ZONE")), None
    )
    if zone_col and "ZONE_ID" not in df.columns:
        zone_series = df[zone_col].dropna().astype(str).str.strip()
        unique_zones = [
            z for z in zone_series.unique() if z and z.lower() not in ("nan", "none")
        ]
        if unique_zones:
            zone_map = {z: idx + 1 for idx, z in enumerate(unique_zones)}
            df["ZONE_ID"] = (
                df[zone_col].astype(str).str.strip().map(zone_map).astype(float)
            )
            for z_name, z_id in zone_map.items():
                extra_params[f"ZONE_{z_id}"] = z_name

    # Drop non-curve identifier/string metadata columns
    drop_cols = {
        "WELL_NAME",
        "UWI",
        "ZONES",
        "ZONE",
        "TOP_NAME",
        "CONTACT_NAME",
        "CORE_SAMPLE_NAME",
        "SAMPLE_NAME",
        "DESCRIPTION",
        "REMARK",
    }
    keep_cols = ["DEPTH"]
    for c in df.columns:
        c_up = str(c).upper()
        if c == "DEPTH" or c_up in drop_cols:
            continue
        # Attempt numeric conversion; keep if at least one non-null numeric value exists or column is numeric dtype
        num_s = pd.to_numeric(df[c], errors="coerce")
        if pd.api.types.is_numeric_dtype(df[c]) or num_s.notna().any():
            df[c] = num_s
            keep_cols.append(c)

    df = df[keep_cols]
    units_map = {**Config.vars_units(df), **(vars_units or {})}
    descr_map = {**Config.vars_descriptions(df), **(vars_descr or {})}

    las_file = lasio.LASFile()
    las_file.well.WELL = str(well_name)
    las_file.well.UWI = str(uwi or well_name)
    las_file.well.NULL = -999.25

    # Populate optional ~Well header items from well_header if provided
    if well_header:
        try:
            meta_h = dict(extract_las_metadata(well_header))
        except Exception:
            meta_h = dict(well_header) if isinstance(well_header, dict) else {}
        ovr_h = (
            well_header.get("header_overrides")
            if isinstance(well_header, dict)
            and isinstance(well_header.get("header_overrides"), dict)
            else {}
        )
        merged_h = {**meta_h, **ovr_h}
        d_unit = str(merged_h.get("datum_unit") or depth_uom or "m")

        for las_mnem, keys, descr in (
            ("COMP", ("company", "COMP"), "COMPANY"),
            ("FLD", ("field", "field_name", "FLD"), "FIELD"),
            ("LOC", ("location", "LOC"), "LOCATION"),
            ("CTRY", ("country", "CTRY"), "COUNTRY"),
            ("SRVC", ("service_company", "SRVC"), "SERVICE COMPANY"),
            ("DATE", ("log_date", "spud_date", "DATE"), "LOG DATE"),
            ("API", ("api", "API"), "API NUMBER"),
        ):
            val_s = next(
                (
                    str(merged_h[k]).strip()
                    for k in keys
                    if _is_meaningful_header_val(merged_h.get(k))
                ),
                None,
            )
            if val_s:
                las_file.well[las_mnem] = lasio.HeaderItem(
                    las_mnem, value=val_s, descr=descr
                )

        for las_mnem, keys, unit_val, descr in (
            (
                "EKB",
                ("kb_elev", "kb_elevation", "EKB"),
                d_unit,
                "KELLY BUSHING ELEVATION",
            ),
            (
                "EDF",
                ("df_elev", "dfe_elevation", "EDF"),
                d_unit,
                "DRILL FLOOR ELEVATION",
            ),
            (
                "EGL",
                ("gl_elev", "ground_elevation", "EGL"),
                d_unit,
                "GROUND LEVEL ELEVATION",
            ),
            ("WDEP", ("water_depth", "WDEP"), d_unit, "WATER DEPTH"),
            ("X", ("x_coord", "X"), "m", "X COORDINATE"),
            ("Y", ("y_coord", "Y"), "m", "Y COORDINATE"),
            ("LATI", ("latitude", "LATI"), "deg", "LATITUDE"),
            ("LONG", ("longitude", "LONG"), "deg", "LONGITUDE"),
        ):
            val_f = next(
                (
                    _parse_float_safe(merged_h.get(k))
                    for k in keys
                    if _is_meaningful_header_val(merged_h.get(k))
                ),
                None,
            )
            if val_f is not None:
                las_file.well[las_mnem] = lasio.HeaderItem(
                    las_mnem, unit=unit_val, value=round(float(val_f), 6), descr=descr
                )

        crs_val = merged_h.get("crs") or merged_h.get("GDAT")
        if _is_meaningful_header_val(crs_val):
            las_file.well["GDAT"] = lasio.HeaderItem(
                "GDAT",
                value=_sanitize_las_header_value(crs_val),
                descr="GEODETIC DATUM / CRS",
            )

    depths = df["DEPTH"].to_numpy(dtype=float)
    if len(depths) > 0:
        las_file.well.STRT = lasio.HeaderItem(
            "STRT",
            unit=depth_uom,
            value=round(float(depths[0]), 4),
            descr="START DEPTH",
        )
        las_file.well.STOP = lasio.HeaderItem(
            "STOP",
            unit=depth_uom,
            value=round(float(depths[-1]), 4),
            descr="STOP DEPTH",
        )
        if len(depths) > 1:
            diffs = np.diff(depths)
            step_val = (
                round(float(diffs[0]), 4)
                if np.allclose(diffs, diffs[0], atol=1e-3)
                else 0.0
            )
        else:
            step_val = 0.0
        las_file.well.STEP = lasio.HeaderItem(
            "STEP", unit=depth_uom, value=step_val, descr="STEP"
        )

    # Add curves
    las_file.append_curve(
        "DEPTH",
        depths,
        unit=depth_uom,
        descr=descr_map.get("DEPTH", "Measured Depth"),
    )
    for col in keep_cols:
        if col == "DEPTH":
            continue
        col_up = str(col).upper()
        arr = df[col].to_numpy(dtype=float)
        unit_str = units_map.get(col) or units_map.get(col_up) or ""
        descr_str = descr_map.get(col) or descr_map.get(col_up) or col_up
        las_file.append_curve(col_up, arr, unit=unit_str, descr=descr_str)

    # Populate ~Parameter section with CPI parameters & metadata
    for p_key, p_val in extra_params.items():
        if p_val is None:
            continue
        mnemonic = re.sub(r"[^A-Z0-9_]", "_", str(p_key).upper()).strip("_")
        if not mnemonic:
            continue
        if isinstance(p_val, (list, tuple)):
            val_str = _sanitize_las_header_value(
                ", ".join(str(x) for x in p_val if x is not None)
            )
            las_file.params[mnemonic] = lasio.HeaderItem(
                mnemonic, value=val_str, descr=f"quick_pp parameter {p_key}"
            )
        elif isinstance(p_val, dict):
            for sub_k, sub_v in p_val.items():
                if sub_v is not None:
                    sub_mnem = re.sub(
                        r"[^A-Z0-9_]", "_", f"{mnemonic}_{sub_k}".upper()
                    ).strip("_")
                    las_file.params[sub_mnem] = lasio.HeaderItem(
                        sub_mnem,
                        value=_sanitize_las_header_value(sub_v),
                        descr=f"quick_pp {p_key}.{sub_k}",
                    )
        else:
            las_file.params[mnemonic] = lasio.HeaderItem(
                mnemonic,
                value=_sanitize_las_header_value(p_val),
                descr=f"quick_pp parameter {p_key}",
            )

    return las_file


def export_to_las_string(
    well_data: pd.DataFrame,
    well_name: str,
    vars_units: Optional[Dict[str, str]] = None,
    vars_descr: Optional[Dict[str, str]] = None,
    uwi: Optional[str] = None,
    depth_uom: str = "m",
    parameters: Optional[Dict[str, Any]] = None,
    well_header: Optional[Dict[str, Any]] = None,
) -> str:
    """Serialize a DataFrame of well data to a LAS 2.0 formatted string.

    Args:
        well_data (pd.DataFrame): DataFrame containing well log curves and a `DEPTH` column.
        well_name (str): Name of the well.
        vars_units (Optional[Dict[str, str]]): Optional mapping of curve mnemonics to units.
        vars_descr (Optional[Dict[str, str]]): Optional mapping of curve mnemonics to descriptions.
        uwi (Optional[str]): Unique Well Identifier. Defaults to `well_name` if omitted.
        depth_uom (str): Depth unit of measurement (`'m'` or `'ft'`). Defaults to `'m'`.
        parameters (Optional[Dict[str, Any]]): Petrophysical evaluation parameters to write into `~Parameter`.
        well_header (Optional[Dict[str, Any]]): Optional well header metadata dict to populate `~Well` items.

    Returns:
        str: Complete LAS 2.0 formatted text string.
    """
    las_file = build_las_object(
        well_data=well_data,
        well_name=well_name,
        vars_units=vars_units,
        vars_descr=vars_descr,
        uwi=uwi,
        depth_uom=depth_uom,
        parameters=parameters,
        well_header=well_header,
    )
    # High-performance path: format header via lasio and ASCII data section via vectorized NumPy
    try:
        data_arr = getattr(las_file, "data", None)
        if data_arr is not None and len(las_file.curves) > 0 and len(data_arr) > 20:
            strt_val = (
                round(float(las_file.well.STRT.value), 4)
                if hasattr(las_file.well, "STRT")
                else 0.0
            )
            stop_val = (
                round(float(las_file.well.STOP.value), 4)
                if hasattr(las_file.well, "STOP")
                else 0.0
            )
            step_val = (
                round(float(las_file.well.STEP.value), 4)
                if hasattr(las_file.well, "STEP")
                else 0.0
            )

            hdr_buf = io.StringIO()
            las_file.data = data_arr[:1]
            las_file.write(
                hdr_buf, version=2.0, STRT=strt_val, STOP=stop_val, STEP=step_val
            )
            las_file.data = data_arr

            hdr_str = hdr_buf.getvalue()
            ascii_idx = hdr_str.find("~A")
            if ascii_idx != -1:
                hdr_end = hdr_str.find("\n", ascii_idx)
                header_part = hdr_str[: hdr_end + 1]
                null_val = (
                    float(las_file.well.NULL.value)
                    if hasattr(las_file.well, "NULL")
                    else -999.25
                )
                mat = np.nan_to_num(data_arr, nan=null_val)
                data_buf = io.BytesIO()
                np.savetxt(data_buf, mat, fmt=" %11.5f")
                return header_part + data_buf.getvalue().decode("ascii")
    except Exception as e:
        logger.debug(f"Fast LAS serialization fallback to lasio standard writer: {e}")

    buf = io.StringIO()
    las_file.write(buf, version=2.0)
    return buf.getvalue()


def export_to_las(
    well_data: pd.DataFrame,
    well_name: str,
    folder: str = "",
    vars_units: Optional[Dict[str, str]] = None,
    vars_descr: Optional[Dict[str, str]] = None,
    uwi: Optional[str] = None,
    depth_uom: str = "m",
    parameters: Optional[Dict[str, Any]] = None,
    well_header: Optional[Dict[str, Any]] = None,
) -> str:
    """Export a DataFrame of well data to a LAS 2.0 file.

    This function takes a pandas DataFrame containing well log data, sets the
    'DEPTH' column as the first curve, and writes the data and optional
    petrophysical parameters to a LAS 2.0 file without mutating `well_data`.

    Args:
        well_data (pd.DataFrame): The DataFrame containing the well log data.
                                  It must include a 'DEPTH' column.
        well_name (str): The name of the well, used for the output filename.
        folder (str, optional): The directory to save the LAS file in. Defaults to ''.
        vars_units (dict, optional): A dictionary mapping curve mnemonics to their units.
                                     If not provided, units are inferred from the configuration.
        vars_descr (dict, optional): Optional dictionary mapping curve mnemonics to descriptions.
        uwi (str, optional): Optional Unique Well Identifier.
        depth_uom (str, optional): Depth unit of measurement ('m' or 'ft'). Defaults to 'm'.
        parameters (dict, optional): Optional dictionary of well evaluation parameters to write to `~Parameter`.
        well_header (dict, optional): Optional well header metadata dict to populate `~Well` items.

    Returns:
        str: Path to the written LAS file.
    """
    if folder:
        os.makedirs(folder, exist_ok=True)
    well_path = (
        os.path.join(folder, f"{well_name}.las") if folder else f"{well_name}.las"
    )
    las_str = export_to_las_string(
        well_data=well_data,
        well_name=well_name,
        vars_units=vars_units,
        vars_descr=vars_descr,
        uwi=uwi,
        depth_uom=depth_uom,
        parameters=parameters,
        well_header=well_header,
    )
    with open(well_path, "w", encoding="ascii") as f:
        f.write(las_str)
    return well_path


# ==============================================================================
# Next-Gen Import & Ingestion Engine (Fast Hybrid LAS 2.0/3.0, DLIS, QA/QC)
# ==============================================================================

SENTINEL_NULLS = (-999.25, -9999.0, -999.2500, 999.25, -999.0, -9999.25, 9999.25)


def _sweep_sentinel_nulls(
    df: pd.DataFrame,
    sentinel_values: Iterable[float] = SENTINEL_NULLS,
    *,
    exclude_cols: Optional[set] = None,
    atol: float = 1e-4,
) -> pd.DataFrame:
    """Replace declared header NULL and residual multi-vendor sentinels with NaN."""
    if df is None or df.empty:
        return df
    out = df.copy()
    excl = {str(c).upper() for c in (exclude_cols or set())}
    sentinels = [
        float(v) for v in sentinel_values if v is not None and np.isfinite(float(v))
    ]
    if not sentinels:
        return out
    for col in out.columns:
        if str(col).upper() in excl:
            continue
        if not pd.api.types.is_numeric_dtype(out[col]):
            continue
        arr = out[col].to_numpy(dtype=np.float64, copy=True)
        mask = ~np.isfinite(arr)
        for sv in sentinels:
            mask |= np.isclose(arr, sv, rtol=0.0, atol=atol)
        if mask.any():
            arr[mask] = np.nan
            out[col] = arr
    return out


def compute_gap_capped_dz(
    depths: Any,
    *,
    max_gap_factor: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute per-sample cell thickness ``DZ_CELL`` capped across unlogged run gaps.

    For monotonic ascending depths, nominal step ``dz_median`` is the median of
    strictly positive finite differences. Any step exceeding
    ``max_gap_factor * dz_median`` is flagged in ``gap_mask`` and capped to
    ``dz_median`` so unlogged casing/run gaps never inflate net pay or HCPV.

    Returns ``(dz_cell, gap_mask, dz_median)``.
    """
    arr = np.asarray(depths, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=bool), 0.0
    if n == 1:
        return np.ones(1, dtype=np.float64), np.zeros(1, dtype=bool), 1.0

    diffs = np.diff(arr)
    pos = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    dz_median = float(np.median(pos)) if len(pos) > 0 else 1.0
    max_dz = float(max_gap_factor) * dz_median

    dz = np.empty(n, dtype=np.float64)
    gap_mask = np.zeros(n, dtype=bool)
    dz[0] = dz_median
    for i in range(1, n):
        d = diffs[i - 1]
        if not np.isfinite(d) or d <= 0.0:
            dz[i] = 0.0
        elif d > max_dz:
            dz[i] = dz_median
            gap_mask[i] = True
        else:
            dz[i] = d
    return dz, gap_mask, dz_median


def apply_las_ingestion_hygiene(
    df: pd.DataFrame,
    *,
    header_null: Optional[float] = None,
    depth_col: str = "DEPTH",
    gap_cap_factor: float = 1.5,
    add_dz_cell: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Apply deterministic 5-stage LAS/DLIS ingestion hygiene to a well-log DataFrame.

    Stages executed:
      1. Sweep declared ``header_null`` plus residual multi-vendor sentinels to ``NaN``.
      2. Drop non-finite depth rows and sort monotonically ascending by ``depth_col``.
      3. Collapse casing-shoe splice duplicate depths (last finite value wins per curve).
      4. Compute gap-capped ``DZ_CELL`` (``<= gap_cap_factor * dz_median``) and flag unlogged gaps.
    """
    report: Dict[str, Any] = {
        "rows_in": int(len(df)) if df is not None else 0,
        "rows_out": 0,
        "non_finite_depths_dropped": 0,
        "duplicate_depths_collapsed": 0,
        "was_unsorted": False,
        "dz_median": None,
        "gap_count": 0,
        "gaps": [],
    }
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy(), report

    sentinels = list(SENTINEL_NULLS)
    if header_null is not None and np.isfinite(float(header_null)):
        sentinels.append(float(header_null))
    out = _sweep_sentinel_nulls(df, sentinels, exclude_cols={depth_col})

    if depth_col not in out.columns:
        report["rows_out"] = int(len(out))
        return out, report

    out[depth_col] = pd.to_numeric(out[depth_col], errors="coerce")
    valid_d = np.isfinite(out[depth_col].to_numpy(dtype=np.float64))
    dropped = int((~valid_d).sum())
    if dropped > 0:
        out = out.loc[valid_d].copy()
        report["non_finite_depths_dropped"] = dropped

    if out.empty:
        return out.reset_index(drop=True), report

    d_vals = out[depth_col].to_numpy(dtype=np.float64)
    if len(d_vals) > 1 and np.any(np.diff(d_vals) < 0):
        report["was_unsorted"] = True
        out = out.sort_values(depth_col, kind="mergesort").reset_index(drop=True)
    else:
        out = out.reset_index(drop=True)

    # Stage 3: Collapse duplicate casing-shoe splice depths preferring finite values over NaN
    dup_mask = out[depth_col].duplicated(keep=False)
    if dup_mask.any():
        before_n = len(out)
        # Group only when duplicates exist to keep fast path O(N)
        collapsed = (
            out.groupby(depth_col, sort=True, as_index=False)
            .last()
            .reset_index(drop=True)
        )
        report["duplicate_depths_collapsed"] = int(before_n - len(collapsed))
        out = collapsed

    # Stage 4: Compute gap-capped DZ_CELL (<= gap_cap_factor * dz_median)
    d_clean = out[depth_col].to_numpy(dtype=np.float64)
    dz_cell, gap_mask, dz_median = compute_gap_capped_dz(
        d_clean, max_gap_factor=gap_cap_factor
    )
    report["dz_median"] = float(dz_median)
    report["gap_count"] = int(gap_mask.sum())
    if gap_mask.any():
        gap_indices = np.flatnonzero(gap_mask)
        report["gaps"] = [
            {
                "top": float(d_clean[idx - 1]),
                "bottom": float(d_clean[idx]),
                "span": float(d_clean[idx] - d_clean[idx - 1]),
            }
            for idx in gap_indices
            if idx > 0
        ]
    if add_dz_cell:
        out["DZ_CELL"] = dz_cell.astype(np.float64)

    report["rows_out"] = int(len(out))
    return out, report


class MetadataDict(dict):
    """Dict subclass supporting both dict key and attribute access (plus alias properties)."""

    _ALIASES = {
        "depth_unit": "datum_unit",
        "kb_elevation": "kb_elev",
        "ground_elevation": "gl_elev",
        "dfe_elevation": "df_elev",
        "field_name": "field",
    }

    def __getattr__(self, name: str) -> Any:
        if name in self:
            return self[name]
        mapped = self._ALIASES.get(name)
        if mapped and mapped in self:
            return self[mapped]
        raise AttributeError(f"'MetadataDict' object has no attribute '{name}'")


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays and NaN/Inf to JSON-safe Python primitives."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return None if (np.isnan(fval) or np.isinf(fval)) else fval
    if isinstance(obj, np.ndarray):
        return [_sanitize_json_value(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_json_value(x) for x in obj]
    return obj


def _parse_float_safe(val: Any) -> Optional[float]:
    """Safely parse a numeric value or return None."""
    if val is None:
        return None
    if isinstance(val, (int, float, np.number)):
        fval = float(val)
        return None if (np.isnan(fval) or np.isinf(fval)) else fval
    s = str(val).strip()
    if not s or s.lower() in ("none", "nan", "null", "n/a", "-"):
        return None
    try:
        return float(s)
    except ValueError:
        m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
        if m:
            try:
                return float(m.group(0))
            except ValueError:
                return None
    return None


_PLACEHOLDER_HEADER_STRS = {
    "",
    "none",
    "null",
    "nan",
    "n/a",
    "na",
    "unknown",
    "undefined",
    "-",
    "--",
    "---",
    ".",
}


def _is_meaningful_header_val(val: Any) -> bool:
    """Return True if a header value is non-empty and not a placeholder or sentinel null."""
    if val is None:
        return False
    if isinstance(val, (float, np.floating)):
        if np.isnan(val) or np.isinf(val) or float(val) in SENTINEL_NULLS:
            return False
        return True
    s = str(val).strip()
    if s.lower() in _PLACEHOLDER_HEADER_STRS:
        return False
    try:
        if float(s) in SENTINEL_NULLS:
            return False
    except ValueError:
        pass
    return True


def _parse_coordinate_value(val: Any) -> Optional[float]:
    """Parse decimal degree or DMS/DM coordinate string (e.g., `058 26' 29.807" N DMS` or `56 41 57.80 N`) to float."""
    if not _is_meaningful_header_val(val):
        return None
    if isinstance(val, (int, float, np.number)):
        fval = float(val)
        return (
            None
            if (np.isnan(fval) or np.isinf(fval) or fval in SENTINEL_NULLS)
            else fval
        )
    s = str(val).strip()
    if not s:
        return None
    # Try simple float first if no DMS indicators
    try:
        fval = float(s)
        return (
            None
            if (np.isnan(fval) or np.isinf(fval) or fval in SENTINEL_NULLS)
            else fval
        )
    except ValueError:
        pass
    # Extract numbers for DMS / DM / decimal+hemisphere patterns
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", s)]
    if not nums:
        return None
    hemi_match = re.search(
        r"(?:^|[\s\d°'\".,:-])([NSEW])(?:\b|(?=\s*DMS)|$)", s.upper()
    )
    hemi = hemi_match.group(1) if hemi_match else None
    sign = -1.0 if (hemi in ("S", "W") or nums[0] < 0) else 1.0
    if len(nums) >= 3:
        deg = abs(nums[0])
        minutes = abs(nums[1]) if len(nums) > 1 else 0.0
        seconds = abs(nums[2]) if len(nums) > 2 else 0.0
        val_deg = deg + (minutes / 60.0) + (seconds / 3600.0)
        return round(sign * val_deg, 7)
    if len(nums) == 2:
        deg = abs(nums[0])
        minutes = abs(nums[1])
        val_deg = deg + (minutes / 60.0)
        return round(sign * val_deg, 7)
    if nums[0] in SENTINEL_NULLS:
        return None
    return round(sign * abs(nums[0]), 7) if hemi else nums[0]


def _las_header_to_dataframe(las_header: lasio.LASFile) -> pd.DataFrame:
    """Convert `lasio.LASFile` header sections into a welly-compatible header DataFrame."""
    rows = []
    for section_name, section in (
        ("Version", getattr(las_header, "version", [])),
        ("Well", getattr(las_header, "well", [])),
        ("Curves", getattr(las_header, "curves", [])),
        ("Parameter", getattr(las_header, "params", [])),
    ):
        for item in section:
            raw_m = getattr(item, "original_mnemonic", None) or getattr(
                item, "mnemonic", ""
            )
            clean_m = (
                str(raw_m).split(":")[0].strip()
                if section_name != "Curves"
                else str(getattr(item, "mnemonic", "")).strip()
            )
            rows.append(
                {
                    "section": section_name,
                    "mnemonic": clean_m,
                    "unit": str(getattr(item, "unit", "") or "").strip(),
                    "value": getattr(item, "value", None),
                    "descr": str(getattr(item, "descr", "") or "").strip(),
                }
            )
    return pd.DataFrame(rows, columns=["section", "mnemonic", "unit", "value", "descr"])


def extract_las_metadata(
    las_source: Any,
    fallback_well_name: str = "UNKNOWN_WELL",
    filename: Optional[str] = None,
) -> MetadataDict:
    """Extract standardized `~Well` and `~Parameter` metadata into a `WellHeaderMetadata`-compatible dict.

    Supports `lasio.LASFile`, `welly` header `pd.DataFrame`, or raw dict.
    """
    from quick_pp.app.backend.schemas.well_metadata import WellHeaderMetadata

    if filename and fallback_well_name == "UNKNOWN_WELL":
        fallback_well_name = Path(filename).stem

    well_items: Dict[str, Dict[str, Any]] = {}
    param_items: Dict[str, Dict[str, Any]] = {}
    direct_meta: Dict[str, Any] = {}

    def _put_item(
        target: Dict[str, Dict[str, Any]],
        key: str,
        val: Any,
        unit: str = "",
        descr: str = "",
    ) -> None:
        if not key:
            return
        k_up = key.strip().upper().split(":")[0].strip()
        if not k_up:
            return
        existing = target.get(k_up)
        if (
            existing is not None
            and _is_meaningful_header_val(existing.get("value"))
            and not _is_meaningful_header_val(val)
        ):
            return
        target[k_up] = {
            "value": val,
            "unit": str(unit or "").strip(),
            "descr": str(descr or "").strip(),
        }

    def _populate_from_df(df_hdr: pd.DataFrame) -> None:
        for _, row in df_hdr.iterrows():
            sec = str(row.get("section", "Well")).strip().lower()
            k = str(row.get("mnemonic", "")).strip().upper()
            if not k:
                continue
            val = row.get("value")
            unit = str(row.get("unit") or "").strip()
            descr = str(row.get("descr") or "").strip()
            if "param" in sec:
                _put_item(param_items, k, val, unit, descr)
            elif "curve" not in sec and "vers" not in sec:
                _put_item(well_items, k, val, unit, descr)

    if isinstance(las_source, lasio.LASFile):
        for item in getattr(las_source, "well", []):
            _put_item(
                well_items,
                str(item.mnemonic),
                item.value,
                str(item.unit or ""),
                str(item.descr or ""),
            )
        for item in getattr(las_source, "params", []):
            _put_item(
                param_items,
                str(item.mnemonic),
                item.value,
                str(item.unit or ""),
                str(item.descr or ""),
            )
    elif isinstance(las_source, pd.DataFrame) and not las_source.empty:
        _populate_from_df(las_source)
    elif isinstance(las_source, dict):
        # 1. Columnar DataFrame dict from header_df.to_dict()
        if (
            "mnemonic" in las_source
            and "value" in las_source
            and isinstance(las_source.get("mnemonic"), dict)
            and isinstance(las_source.get("value"), dict)
        ):
            try:
                df_reconstructed = pd.DataFrame(
                    {
                        col: las_source[col]
                        for col in ("section", "mnemonic", "unit", "value", "descr")
                        if col in las_source and isinstance(las_source[col], dict)
                    }
                )
                _populate_from_df(df_reconstructed)
            except Exception:
                pass

        # 2. Nested well_metadata / raw_well_header / raw_parameters
        nested_meta = las_source.get("well_metadata")
        if isinstance(nested_meta, dict):
            direct_meta.update(nested_meta)
            if isinstance(nested_meta.get("raw_well_header"), dict):
                for rk, rv in nested_meta["raw_well_header"].items():
                    _put_item(well_items, str(rk), rv)
            if isinstance(nested_meta.get("raw_parameters"), dict):
                for rk, rv in nested_meta["raw_parameters"].items():
                    _put_item(param_items, str(rk), rv)

        if isinstance(las_source.get("raw_well_header"), dict):
            for rk, rv in las_source["raw_well_header"].items():
                _put_item(well_items, str(rk), rv)
        if isinstance(las_source.get("raw_parameters"), dict):
            for rk, rv in las_source["raw_parameters"].items():
                _put_item(param_items, str(rk), rv)

        # 3. Direct key-value pairs on las_source
        skip_top_keys = {
            "section",
            "mnemonic",
            "unit",
            "value",
            "descr",
            "well_metadata",
            "raw_well_header",
            "raw_parameters",
        }
        for k, v in las_source.items():
            if str(k) in skip_top_keys:
                continue
            direct_meta[str(k)] = v
            if isinstance(v, dict) and "value" in v:
                _put_item(
                    well_items,
                    str(k),
                    v.get("value"),
                    str(v.get("unit") or ""),
                    str(v.get("descr") or ""),
                )
            elif isinstance(v, list):
                tgt = param_items if "param" in str(k).lower() else well_items
                for elem in v:
                    if isinstance(elem, dict) and "mnemonic" in elem:
                        _put_item(
                            tgt,
                            str(elem.get("mnemonic") or ""),
                            elem.get("value"),
                            str(elem.get("unit") or ""),
                            str(elem.get("descr") or ""),
                        )
            elif not isinstance(v, (dict, list)):
                _put_item(well_items, str(k), v)

    combined = {**param_items, **well_items}

    def _find_str(aliases: List[str], disallow_zero: bool = False) -> Optional[str]:
        for a in aliases:
            item = well_items.get(a.upper()) or param_items.get(a.upper())
            if item is not None:
                v = item.get("value")
                if _is_meaningful_header_val(v):
                    s = re.split(r"\s{2,}:\s*", str(v).strip())[0].strip()
                    if not _is_meaningful_header_val(s):
                        continue
                    if disallow_zero and s in ("0", "0.0", "00"):
                        continue
                    return s
            # Also check direct_meta (case-insensitive)
            dm_val = (
                direct_meta.get(a) if a in direct_meta else direct_meta.get(a.lower())
            )
            if _is_meaningful_header_val(dm_val):
                s = re.split(r"\s{2,}:\s*", str(dm_val).strip())[0].strip()
                if not _is_meaningful_header_val(s):
                    continue
                if disallow_zero and s in ("0", "0.0", "00"):
                    continue
                return s
        return None

    def _find_float(aliases: List[str]) -> Tuple[Optional[float], Optional[str]]:
        for a in aliases:
            item = well_items.get(a.upper()) or param_items.get(a.upper())
            if item is not None:
                fval = _parse_float_safe(item.get("value"))
                if fval is not None and fval not in SENTINEL_NULLS:
                    return fval, (item.get("unit") or None)
            dm_val = (
                direct_meta.get(a) if a in direct_meta else direct_meta.get(a.lower())
            )
            if dm_val is not None and not isinstance(dm_val, (dict, list)):
                fval = _parse_float_safe(dm_val)
                if fval is not None and fval not in SENTINEL_NULLS:
                    return fval, None
        return None, None

    def _find_coord(aliases: List[str]) -> Optional[float]:
        for a in aliases:
            item = well_items.get(a.upper()) or param_items.get(a.upper())
            if item is not None:
                cval = _parse_coordinate_value(item.get("value"))
                if cval is not None and cval not in SENTINEL_NULLS:
                    return cval
            dm_val = (
                direct_meta.get(a) if a in direct_meta else direct_meta.get(a.lower())
            )
            if dm_val is not None and not isinstance(dm_val, (dict, list)):
                cval = _parse_coordinate_value(dm_val)
                if cval is not None and cval not in SENTINEL_NULLS:
                    return cval
        return None

    raw_well_name = (
        _find_str(
            [
                "WELL",
                "WN",
                "WELL_NAME",
                "WELL-NAME",
                "WELLNAME",
                "HOLE_NAME",
                "ORIGINALWELLNAME",
                "LGWN",
                "SHWN",
            ]
        )
        or fallback_well_name
    )
    clean_well_name = (
        str(raw_well_name).replace("/", "-").replace(" ", "-").strip()
        or fallback_well_name
    )
    raw_uwi = _find_str(["UWI", "API", "WELL_ID", "UWID", "UWI_NO", "UNIQUE_WELL_ID"])
    clean_uwi = (
        str(raw_uwi).replace("/", "-").replace(" ", "-").strip()
        if raw_uwi
        else clean_well_name
    )
    api_val = _find_str(["API", "APIN", "API_NO"])
    lic_val = _find_str(["LIC", "LICENSE", "LICENCE", "PERMIT"])

    kb_elev, kb_unit = _find_float(
        [
            "KB",
            "EK",
            "EREF",
            "EKB",
            "RKB",
            "KB_ELEV",
            "KBE",
            "ELEV_KB",
            "kb_elevation",
            "kb_elev",
        ]
    )
    df_elev, df_unit = _find_float(
        [
            "DF",
            "EDF",
            "DFE",
            "DF_ELEV",
            "ELEV_DF",
            "dfe_elevation",
            "df_elev",
            "ERD",
            "ERT",
            "RTE",
            "DFL",
        ]
    )
    gl_elev, gl_unit = _find_float(
        ["GL", "EGL", "GLE", "GL_ELEV", "ELEV_GL", "ground_elevation"]
    )
    water_depth, wd_unit = _find_float(
        ["WD", "WDEP", "WATER_DEPTH", "WTRD", "SEA_DEPTH", "SEABED"]
    )
    apd, apd_unit = _find_float(["APD", "ELZ", "EPD"])

    start_d, start_unit = _find_float(["STRT", "START", "START_DEPTH"])
    stop_d, _ = _find_float(["STOP", "STOP_DEPTH"])
    step_d, _ = _find_float(["STEP"])
    null_v, _ = _find_float(["NULL", "NULL_VAL"])
    if null_v is None:
        raw_null = combined.get("NULL", {}).get("value")
        null_v = _parse_float_safe(raw_null) if raw_null is not None else -999.25

    datum_unit = (
        (
            kb_unit
            or df_unit
            or gl_unit
            or wd_unit
            or start_unit
            or _find_str(["datum_unit", "depth_unit"])
            or "m"
        )
        .strip()
        .lower()
    )
    if datum_unit in ("ft", "f", "feet", "foot"):
        datum_unit = "ft"
    else:
        datum_unit = "m"

    def _conv_to_datum(
        val: Optional[float], src_unit: Optional[str]
    ) -> Optional[float]:
        if val is None or not src_unit:
            return val
        u_norm = src_unit.strip().lower()
        is_ft = u_norm in ("ft", "f", "feet", "foot")
        is_m = u_norm in ("m", "meter", "meters", "metre", "metres")
        if is_ft and datum_unit == "m":
            return round(float(val) * 0.3048, 4)
        if is_m and datum_unit == "ft":
            return round(float(val) / 0.3048, 4)
        return val

    kb_elev = _conv_to_datum(kb_elev, kb_unit)
    df_elev = _conv_to_datum(df_elev, df_unit)
    gl_elev = _conv_to_datum(gl_elev, gl_unit)
    water_depth = _conv_to_datum(water_depth, wd_unit)

    # Infer offshore water_depth when LAS stores seabed in GL:
    # 1) Subsea elevation below MSL (gl_elev < 0, e.g. -255 ft -> WD = 255 ft)
    # 2) Positive depth exceeding rig datum KB/DFE (physically impossible onshore, e.g. KB=109 ft, GL=117 ft)
    if water_depth is None and gl_elev is not None:
        rig_ref = df_elev if df_elev is not None else kb_elev
        if gl_elev < 0:
            water_depth = round(abs(float(gl_elev)), 4)
        elif rig_ref is not None and rig_ref > 0 and gl_elev > rig_ref:
            water_depth = round(float(gl_elev), 4)

    bht, bht_u = _find_float(["BHT", "BHWT", "BLI", "TEMP", "MAX_BHT", "BHTEMP"])
    bht_unit = bht_u or _find_str(["bht_unit"]) or "degC"
    bht_depth, _ = _find_float(["BHT_DEPTH", "BHTD", "TEMP_DEPTH", "TD_BHT", "TDL"])
    surface_temp, _ = _find_float(
        ["ST", "SUFT", "MST", "SURF_TEMP", "SURFACE_TEMP", "BHT_SURF"]
    )
    seabed_temp_c, _ = _find_float(
        ["SEABED_TEMP", "SEABED_TEMP_C", "SBT", "MUDLINE_TEMP"]
    )
    bit_size, _ = _find_float(["BS", "BIT", "BITSIZE", "BIT_SIZE"])
    rm, _ = _find_float(["RM", "RMS", "MUD_RES"])
    rm_temp, rm_t_u = _find_float(["RMT", "RM_TEMP", "RMST", "MUD_TEMP"])
    if rm_temp is not None and (
        str(rm_t_u or "").strip().lower() in ("f", "degf", "deg f", "°f")
        or (not rm_t_u and rm_temp > 60.0)
    ):
        rm_temp = round((rm_temp - 32.0) * 5.0 / 9.0, 2)
    rmf, _ = _find_float(["RMF", "RMFS"])
    rmf_temp, rmf_t_u = _find_float(["RMFT", "RMF_TEMP", "RMFST"])
    if rmf_temp is not None and (
        str(rmf_t_u or "").strip().lower() in ("f", "degf", "deg f", "°f")
        or (not rmf_t_u and rmf_temp > 60.0)
    ):
        rmf_temp = round((rmf_temp - 32.0) * 5.0 / 9.0, 2)
    rmc, _ = _find_float(["RMC", "RMCS"])
    rmc_temp, rmc_t_u = _find_float(["RMCT", "RMC_TEMP", "RMCST"])
    if rmc_temp is not None and (
        str(rmc_t_u or "").strip().lower() in ("f", "degf", "deg f", "°f")
        or (not rmc_t_u and rmc_temp > 60.0)
    ):
        rmc_temp = round((rmc_temp - 32.0) * 5.0 / 9.0, 2)
    mud_density, _ = _find_float(
        ["MW", "FD", "DFD", "MDEN", "MUD_WEIGHT", "MUD_DENSITY", "MUDW", "MUDD"]
    )
    mud_filtrate_salinity, _ = _find_float(
        ["MF_SALINITY", "MUD_FILTRATE_SALINITY", "MFSAL", "MFSS", "MFS"]
    )
    mud_filtrate_density, _ = _find_float(
        ["MF_DENSITY", "MUD_FILTRATE_DENSITY", "MFDEN", "MF_RHO", "MFRHO"]
    )
    mud_type_raw = _find_str(["MUD_TYPE", "MUDTYPE", "MUD_SYSTEM", "MUDSYS", "MUD"])
    mud_type = None
    if mud_type_raw:
        _mt = str(mud_type_raw).strip().upper()
        if "SBM" in _mt or "SYNTH" in _mt:
            mud_type = "SBM"
        elif "OBM" in _mt or "OIL" in _mt:
            mud_type = "OBM"
        elif "WBM" in _mt or "WATER" in _mt or "FRESH" in _mt or "BRINE" in _mt:
            mud_type = "WBM"
    obm_base_density, _ = _find_float(
        ["OBM_DENSITY", "OBM_BASE_DENSITY", "BASE_OIL_DENSITY", "SBM_DENSITY"]
    )
    kcl_pct, _ = _find_float(["KCL", "KCL_PCT", "MUD_KCL", "POTASSIUM", "MUD_K"])
    barite_raw = _find_str(
        ["BARITE", "BARITE_MUD", "WEIGHTING_AGENT", "MUD_WEIGHT_AGENT"]
    )
    barite: Optional[bool] = None
    if barite_raw:
        _br = str(barite_raw).strip().lower()
        if any(tok in _br for tok in ("barite", "baso4", "true", "yes", "1")):
            barite = True
        elif _br in ("false", "no", "0", "none", "unweighted"):
            barite = False
    elif mud_type_raw and "BARITE" in str(mud_type_raw).upper():
        barite = True

    lat_aliases = ["LATI", "LAT", "LATITUDE", "SURF_LAT", "SLAT", "Y_LAT"]
    lon_aliases = [
        "LONG",
        "LON",
        "LONGITUDE",
        "LNG",
        "SURF_LON",
        "SURF_LONG",
        "SLON",
        "X_LON",
    ]
    lat_val = _find_coord(lat_aliases)
    lon_val = _find_coord(lon_aliases)
    lat_raw = _find_str(lat_aliases)
    lon_raw = _find_str(lon_aliases)

    ns_hemi = _find_str(["NS", "LAT_NS"])
    if lat_val is not None and ns_hemi and ns_hemi.strip().upper().startswith("S"):
        lat_val = -abs(lat_val)
    ew_hemi = _find_str(["EW", "LON_EW", "LONG_EW"])
    if lon_val is not None and ew_hemi and ew_hemi.strip().upper().startswith("W"):
        lon_val = -abs(lon_val)

    county_val = _find_str(["CNTY", "COUNTY"])
    state_val = _find_str(["STAT", "STATE"])
    province_val = (
        _find_str(["PROV", "PROVINCE", "BLOCK", "DISTRICT", "REGION"])
        or state_val
        or county_val
    )

    meta = WellHeaderMetadata(
        uwi=clean_uwi,
        well_name=clean_well_name,
        field=_find_str(
            ["FLD", "FIELD", "FN", "FIELD_NAME", "FIELD-NAME", "FIELDNAME"]
        ),
        company=_find_str(
            ["COMP", "COMPANY", "OPERATOR", "OPER", "CN", "COMPANY_NAME"]
        ),
        service_company=_find_str(
            [
                "SRVC",
                "SERVICE",
                "SERVICE_COMPANY",
                "SRV",
                "LOGGING_COMPANY",
                "PRODUCER-NAME",
                "PRODUCER_NAME",
            ]
        ),
        country=_find_str(["CTRY", "COUNTRY", "NATI", "NATION"]),
        province=province_val,
        county=county_val,
        state=state_val,
        location=_find_str(["LOC", "LOCATION", "SURF_LOC", "SURFACE_LOCATION"]),
        api=api_val,
        license=lic_val,
        spud_date=_find_str(
            ["SPUD", "SPUD_DATE", "SPUD-DATE", "SPDA"], disallow_zero=True
        ),
        log_date=_find_str(
            [
                "DATE",
                "LOG_DATE",
                "LOG-DATE",
                "DATT",
                "DATF",
                "SERVICE_DATE",
                "CREATION-TIME",
                "CREA",
                "RUN_DATE",
            ],
            disallow_zero=True,
        ),
        latitude=lat_val,
        longitude=lon_val,
        latitude_raw=lat_raw,
        longitude_raw=lon_raw,
        x_coord=_find_coord(
            [
                "X",
                "XCOORD",
                "X_COORD",
                "EASTING",
                "EAST",
                "LOC_X",
                "SURF_X",
                "UTMX",
                "XWELL",
            ]
        ),
        y_coord=_find_coord(
            [
                "Y",
                "YCOORD",
                "Y_COORD",
                "NORTHING",
                "NORTH",
                "LOC_Y",
                "SURF_Y",
                "UTMY",
                "YWELL",
            ]
        ),
        crs=_find_str(
            [
                "GDAT",
                "HZCS",
                "CRS",
                "PDAT",
                "PD",
                "DATUM",
                "GEODETIC_DATUM",
                "PROJECTION",
                "UTM_ZONE",
                "ZONE_UTM",
            ]
        ),
        kb_elev=kb_elev,
        df_elev=df_elev,
        gl_elev=gl_elev,
        water_depth=water_depth,
        apd=apd,
        datum_unit=datum_unit,
        start_depth=start_d,
        stop_depth=stop_d,
        step=step_d,
        null_val=null_v if null_v is not None else -999.25,
        bht=bht,
        bht_unit=bht_unit,
        bht_depth=bht_depth,
        surface_temp=surface_temp,
        seabed_temp_c=seabed_temp_c,
        bit_size=bit_size,
        bs=bit_size,
        rm=rm,
        rm_temp=rm_temp,
        rmf=rmf,
        rmf_temp=rmf_temp,
        rmc=rmc,
        rmc_temp=rmc_temp,
        mud_density=mud_density,
        mud_weight=mud_density,
        mud_filtrate_salinity=mud_filtrate_salinity,
        mud_filtrate_density=mud_filtrate_density,
        mud_type=mud_type,
        obm_base_density=obm_base_density,
        kcl_pct=kcl_pct,
        barite=barite,
        raw_well_header=_sanitize_json_value(
            {
                k: v.get("value")
                for k, v in well_items.items()
                if _is_meaningful_header_val(v.get("value"))
            }
        ),
        raw_parameters=_sanitize_json_value(
            {
                k: v.get("value")
                for k, v in param_items.items()
                if _is_meaningful_header_val(v.get("value"))
            }
        ),
    )
    out_d = _sanitize_json_value(meta.model_dump())
    out_d["depth_unit"] = out_d.get("datum_unit", "m")
    out_d["kb_elevation"] = out_d.get("kb_elev")
    out_d["ground_elevation"] = out_d.get("gl_elev")
    out_d["dfe_elevation"] = out_d.get("df_elev")
    out_d["field_name"] = out_d.get("field")
    return MetadataDict(out_d)


def build_default_hole_section_from_metadata(
    meta: Optional[Dict[str, Any]],
    df: Optional[pd.DataFrame] = None,
    depth_uom: Optional[str] = None,
    section_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Build a default HoleSection dict from extracted LAS/DLIS header metadata and log depth span.

    Returns ``None`` only when no valid depth interval ``[top, bottom]`` can be determined.
    """
    m = dict(meta or {})

    def _f(val: Any) -> Optional[float]:
        if val is None or str(val).strip() in ("", "nan", "None"):
            return None
        try:
            fv = float(val)
            return fv if np.isfinite(fv) else None
        except (TypeError, ValueError):
            return None

    top_v: Optional[float] = None
    bot_v: Optional[float] = None
    if isinstance(df, pd.DataFrame) and not df.empty:
        d_col = (
            "DEPTH"
            if "DEPTH" in df.columns
            else ("DEPT" if "DEPT" in df.columns else None)
        )
        if d_col is not None:
            d_ser = pd.to_numeric(df[d_col], errors="coerce").dropna()
            if not d_ser.empty:
                top_v = round(float(d_ser.min()), 2)
                bot_v = round(float(d_ser.max()), 2)

    if top_v is None or bot_v is None:
        sd = _f(m.get("start_depth"))
        ed = _f(m.get("stop_depth"))
        if sd is not None and ed is not None:
            src_u = str(m.get("source_depth_unit") or m.get("datum_unit") or "").lower()
            tgt_u = str(depth_uom or "").lower()
            if src_u.startswith("f") and tgt_u.startswith("m"):
                sd *= 0.3048
                ed *= 0.3048
            elif src_u.startswith("m") and tgt_u.startswith("f"):
                sd /= 0.3048
                ed /= 0.3048
            top_v = round(min(sd, ed), 2)
            bot_v = round(max(sd, ed), 2)

    if (
        top_v is None
        or bot_v is None
        or not (np.isfinite(top_v) and np.isfinite(bot_v))
    ):
        return None
    if bot_v < top_v:
        top_v, bot_v = bot_v, top_v

    bs = _f(m.get("bit_size") if m.get("bit_size") is not None else m.get("bs"))
    if bs is None and isinstance(df, pd.DataFrame) and "BS" in df.columns:
        bs_ser = pd.to_numeric(df["BS"], errors="coerce").dropna()
        bs_pos = bs_ser[(bs_ser > 1.0) & (bs_ser < 40.0)]
        if not bs_pos.empty:
            bs = round(float(bs_pos.median()), 3)
    if bs is not None and bs > 40.0:
        # Millimetres -> inches
        bs = round(bs / 25.4, 3)

    mt_raw = str(m.get("mud_type") or "WBM").strip().upper()
    if mt_raw in ("OBM", "OIL", "OIL-BASED", "OIL_BASED"):
        mud_type = "OBM"
    elif mt_raw in ("SBM", "SYNTHETIC", "SOBM"):
        mud_type = "SBM"
    else:
        mud_type = "WBM"

    mw = _f(
        m.get("mud_weight") if m.get("mud_weight") is not None else m.get("mud_density")
    )
    if mw is not None:
        if 0 < mw <= 3.0:
            mw = round(mw * 8.3454, 2)  # g/cc -> ppg
        elif mw > 500.0:
            mw = round((mw / 1000.0) * 8.3454, 2)  # kg/m3 -> ppg
        else:
            mw = round(mw, 2)

    bht = _f(m.get("bht"))
    if bht is not None:
        bht_u = str(m.get("bht_unit") or "degC").strip().lower()
        if bht_u in ("degf", "f", "°f", "deg f", "fahrenheit"):
            bht = round((bht - 32.0) * 5.0 / 9.0, 2)
        else:
            bht = round(bht, 2)

    bht_depth = _f(m.get("bht_depth"))
    if bht_depth is not None:
        src_u = str(m.get("source_depth_unit") or m.get("datum_unit") or "").lower()
        tgt_u = str(depth_uom or "").lower()
        if src_u.startswith("f") and tgt_u.startswith("m"):
            bht_depth *= 0.3048
        elif src_u.startswith("m") and tgt_u.startswith("f"):
            bht_depth /= 0.3048
        bht_depth = round(bht_depth, 2)
    elif bht is not None:
        bht_depth = bot_v

    def _temp_c(val: Any) -> Optional[float]:
        tv = _f(val)
        if tv is None:
            return None
        if tv > 60.0:
            return round((tv - 32.0) * 5.0 / 9.0, 2)
        return round(tv, 2)

    rmf = _f(m.get("rmf"))
    rmf_temp = _temp_c(m.get("rmf_temp"))
    rm = _f(m.get("rm"))
    rm_temp = _temp_c(m.get("rm_temp"))
    rmc = _f(m.get("rmc"))
    rmc_temp = _temp_c(m.get("rmc_temp"))
    sal = _f(m.get("mud_filtrate_salinity"))
    if sal is None and rmf is not None and rmf > 0 and mud_type == "WBM":
        try:
            from quick_pp.porosity import salinity_from_rmf

            sal = round(
                float(
                    salinity_from_rmf(rmf, rmf_temp if rmf_temp is not None else 25.0)
                ),
                0,
            )
        except Exception:
            sal = None

    filt_den = _f(
        m.get("obm_base_density")
        if m.get("obm_base_density") is not None
        else m.get("mud_filtrate_density")
    )
    kcl_pct = _f(m.get("kcl_pct"))
    barite_val = m.get("barite")
    barite = bool(barite_val) if isinstance(barite_val, bool) else None

    name = (section_name or "").strip()
    if not name:
        name = f'{bs:g}" Section' if (bs is not None and bs > 0) else "Default Section"

    return {
        "name": name,
        "top": top_v,
        "bottom": bot_v,
        "bit_size": bs,
        "mud_type": mud_type,
        "mud_weight": mw,
        "mud_salinity": sal,
        "rmf": round(rmf, 4) if rmf is not None and rmf > 0 else None,
        "rmf_temp": rmf_temp,
        "bht": bht,
        "bht_depth": bht_depth,
        "rm": round(rm, 4) if rm is not None and rm > 0 else None,
        "rm_temp": rm_temp,
        "rmc": round(rmc, 4) if rmc is not None and rmc > 0 else None,
        "rmc_temp": rmc_temp,
        "filtrate_density": round(filt_den, 4)
        if filt_den is not None and filt_den > 0
        else None,
        "kcl_pct": round(kcl_pct, 2) if kcl_pct is not None and kcl_pct >= 0 else None,
        "barite": barite,
    }


def build_default_hole_sections_from_runs(
    well_runs: List[Dict[str, Any]],
    spliced_df: Optional[pd.DataFrame] = None,
    primary_meta: Optional[Dict[str, Any]] = None,
    depth_uom: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Build initial default HoleSection row(s) for one or more imported runs of a well.

    If multiple runs cover distinct depth intervals or distinct bit sizes, seeds one
    section per distinct run; otherwise consolidates into a single default section.
    """
    if not well_runs or len(well_runs) == 1:
        sec = build_default_hole_section_from_metadata(
            primary_meta or (well_runs[0].get("metadata") if well_runs else {}),
            df=spliced_df
            if spliced_df is not None
            else (well_runs[0].get("well_data") if well_runs else None),
            depth_uom=depth_uom,
        )
        return [sec] if sec else []

    per_run_secs: List[Dict[str, Any]] = []
    for _idx, r in enumerate(well_runs):
        sec = build_default_hole_section_from_metadata(
            r.get("metadata") or primary_meta,
            df=r.get("well_data"),
            depth_uom=depth_uom,
        )
        if sec:
            per_run_secs.append(sec)

    if not per_run_secs:
        sec = build_default_hole_section_from_metadata(
            primary_meta, df=spliced_df, depth_uom=depth_uom
        )
        return [sec] if sec else []

    # Check whether runs actually represent distinct hole sections (non-identical spans or bit sizes)
    unique_secs: List[Dict[str, Any]] = []
    for sec in sorted(per_run_secs, key=lambda x: (x["top"], x["bottom"])):
        merged_into_prev = False
        if unique_secs:
            prev = unique_secs[-1]
            span = max(prev["bottom"] - prev["top"], sec["bottom"] - sec["top"], 1.0)
            overlap = min(prev["bottom"], sec["bottom"]) - max(prev["top"], sec["top"])
            same_bs = (
                prev["bit_size"] is None
                or sec["bit_size"] is None
                or abs(prev["bit_size"] - sec["bit_size"]) < 0.05
            )
            if overlap / span > 0.75 and same_bs:
                # Same interval pass: expand bounds and fill missing fields
                prev["top"] = min(prev["top"], sec["top"])
                prev["bottom"] = max(prev["bottom"], sec["bottom"])
                for k, v in sec.items():
                    if (
                        k not in ("name", "top", "bottom")
                        and prev.get(k) is None
                        and v is not None
                    ):
                        prev[k] = v
                if prev.get("bit_size") and prev["name"] == "Default Section":
                    prev["name"] = f'{prev["bit_size"]:g}" Section'
                merged_into_prev = True
        if not merged_into_prev:
            unique_secs.append(sec)

    # Disambiguate duplicate names
    seen_names: Dict[str, int] = {}
    for sec in unique_secs:
        base_n = sec["name"]
        cnt = seen_names.get(base_n, 0) + 1
        seen_names[base_n] = cnt
        if cnt > 1:
            sec["name"] = f"{base_n} ({cnt})"

    return unique_secs


def extract_well_df_elevation(
    header_data: Any,
    config_data: Any = None,
    target_depth_uom: Optional[str] = "m",
) -> Optional[float]:
    """Extract Drill Floor (DF) or Kelly Bushing (KB) datum elevation from well header/config.

    Follows priority:
    1. Explicit overrides in `header_data['header_overrides']` or `config_data`:
       `df_elev` -> `dfe_elevation` -> `kb_elev` -> `kb_elevation` -> `apd`
    2. Extracted LAS/DLIS well header metadata via `extract_las_metadata(header_data)`:
       `df_elev` -> `kb_elev` -> `apd`
    Converts from feet to meters (or vice-versa) when `datum_unit` differs from `target_depth_uom`.
    """
    hdr_dict = header_data if isinstance(header_data, dict) else {}
    cfg_dict = config_data if isinstance(config_data, dict) else {}
    ovr_dict = (
        hdr_dict.get("header_overrides")
        if isinstance(hdr_dict.get("header_overrides"), dict)
        else {}
    )

    meta_dict: Dict[str, Any] = {}
    if header_data is not None and (
        not isinstance(header_data, dict) or bool(header_data)
    ):
        try:
            meta_dict = dict(extract_las_metadata(header_data))
        except Exception:
            meta_dict = {}

    def _pick_elev(src: Dict[str, Any]) -> Optional[float]:
        if not src:
            return None
        for key in (
            "df_elev",
            "dfe_elevation",
            "EDF",
            "DF",
            "DFE",
            "kb_elev",
            "kb_elevation",
            "EKB",
            "KB",
            "RKB",
            "apd",
            "APD",
        ):
            raw_v = src.get(key)
            if raw_v is not None and not isinstance(raw_v, (dict, list)):
                fv = _parse_float_safe(raw_v)
                if fv is not None and fv not in SENTINEL_NULLS:
                    if key in ("apd", "APD") and fv == 0.0:
                        continue
                    return fv
        return None

    elev_val = _pick_elev(ovr_dict)
    if elev_val is None:
        elev_val = _pick_elev(cfg_dict)
    if elev_val is None:
        elev_val = _pick_elev(meta_dict)
    if elev_val is None:
        elev_val = _pick_elev(hdr_dict)

    if elev_val is None:
        return None

    datum_unit = (
        str(
            ovr_dict.get("datum_unit")
            or ovr_dict.get("depth_unit")
            or cfg_dict.get("datum_unit")
            or cfg_dict.get("depth_unit")
            or meta_dict.get("datum_unit")
            or hdr_dict.get("datum_unit")
            or "m"
        )
        .strip()
        .lower()
    )

    if target_depth_uom:
        target_u = str(target_depth_uom).strip().lower()
        is_src_ft = datum_unit in ("ft", "f", "feet", "foot")
        is_dst_m = target_u in ("m", "meter", "meters", "metre", "metres")
        is_src_m = datum_unit in ("m", "meter", "meters", "metre", "metres")
        is_dst_ft = target_u in ("ft", "f", "feet", "foot")
        if is_src_ft and is_dst_m:
            elev_val = elev_val * 0.3048
        elif is_src_m and is_dst_ft:
            elev_val = elev_val / 0.3048

    return round(float(elev_val), 4)


class LAS3NormalizedStream(str):
    """String subclass representing a normalized LAS 2.0 stream that also exposes extracted LAS 3.0 tables via dict indexing."""

    _info: Dict[str, Any]

    def __new__(cls, full_las2_str: str, info: Dict[str, Any]):
        obj = super().__new__(cls, full_las2_str)
        obj._info = info
        return obj

    def __getitem__(self, key):
        if isinstance(key, str) and hasattr(self, "_info") and key in self._info:
            return self._info[key]
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve an extracted LAS 3.0 metadata or table item by key with a fallback default.

        Args:
            key (str): Metadata key (e.g., `'core_df'`, `'tops_df'`, `'delimiter'`).
            default (Any, optional): Default value if `key` is not found. Defaults to None.

        Returns:
            Any: The requested metadata entry or `default`.
        """
        if hasattr(self, "_info"):
            return self._info.get(key, default)
        return default


def normalize_las3_to_las2_stream(
    text_content: str,
) -> LAS3NormalizedStream:
    """Pre-process a LAS 3.0 file stream into LAS 2.0 compatible header + extracted data sections.

    Handles:
    - `VERS. 3.0`
    - `DELIM` or `DLM` (`COMMA`, `TAB`, `SPACE`)
    - `~Log_Definition` / `~Log_Data`
    - Optional `~Core_Definition` / `~Core_Data` and `~Tops_Definition` / `~Tops_Data`
    """
    delim_match = re.search(
        r"^\s*(?:DELIM|DLM)\s*\.\s*(\S+)",
        text_content,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    delim_code = (
        delim_match.group(1).split(":")[0].strip().upper() if delim_match else "SPACE"
    )
    sep_map = {"COMMA": ",", "TAB": "\t", "SPACE": r"\s+"}
    sep = sep_map.get(delim_code, r"\s+")

    # Split into ~sections
    sections: List[Tuple[str, str]] = []
    current_title = ""
    current_lines: List[str] = []
    for line in text_content.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("~"):
            if current_title:
                sections.append((current_title, "\n".join(current_lines)))
            current_title = stripped
            current_lines = []
        else:
            current_lines.append(line)
    if current_title:
        sections.append((current_title, "\n".join(current_lines)))

    las2_header_blocks: List[str] = []
    log_data_body: Optional[str] = None
    core_def_lines: List[str] = []
    core_data_body: Optional[str] = None
    tops_def_lines: List[str] = []
    tops_data_body: Optional[str] = None

    for title, body in sections:
        t_up = title.upper()
        if t_up.startswith("~V"):
            # Normalize version to 2.0 for lasio header parsing
            fixed_body = re.sub(
                r"(VERS\s*\.\s*)3\.0", r"\g<1>2.0", body, flags=re.IGNORECASE
            )
            las2_header_blocks.append(f"~Version\n{fixed_body}")
        elif t_up.startswith("~W"):
            las2_header_blocks.append(f"~Well\n{body}")
        elif t_up.startswith(("~P", "~LOG_PARAMETER")):
            las2_header_blocks.append(f"~Parameter\n{body}")
        elif t_up.startswith(("~C", "~LOG_DEFINITION")):
            if "~CORE" in t_up:
                core_def_lines = [
                    ln
                    for ln in body.splitlines()
                    if ln.strip() and not ln.strip().startswith("#")
                ]
            else:
                las2_header_blocks.append(f"~Curve\n{body}")
        elif "~CORE_DEFINITION" in t_up:
            core_def_lines = [
                ln
                for ln in body.splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
        elif "~CORE_DATA" in t_up:
            core_data_body = body
        elif "~TOPS_DEFINITION" in t_up:
            tops_def_lines = [
                ln
                for ln in body.splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
        elif "~TOPS_DATA" in t_up:
            tops_data_body = body
        elif t_up.startswith(("~A", "~LOG_DATA")):
            if log_data_body is None:
                log_data_body = body

    def _extract_col_names(def_lines: List[str]) -> List[str]:
        cols = []
        for ln in def_lines:
            m = re.match(r"^\s*([^\s.:]+)", ln)
            if m:
                cols.append(m.group(1).strip().upper())
        return cols

    def _parse_section_table(
        def_lines: List[str], data_body: Optional[str]
    ) -> pd.DataFrame:
        if not data_body or not data_body.strip():
            return pd.DataFrame()
        cols = _extract_col_names(def_lines)
        clean_lines = [
            ln
            for ln in data_body.splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
        if not clean_lines:
            return pd.DataFrame()
        buf = io.StringIO("\n".join(clean_lines))
        try:
            df_sec = pd.read_csv(
                buf,
                sep=sep,
                names=cols if cols else None,
                header=None if cols else 0,
                na_values=list(SENTINEL_NULLS),
                engine="c" if sep in (",", "\t") else "python",
                on_bad_lines="skip",
            )
            return df_sec
        except Exception:
            return pd.DataFrame()

    core_df = _parse_section_table(core_def_lines, core_data_body)
    tops_df = _parse_section_table(tops_def_lines, tops_data_body)

    ascii_rows = []
    for ln in (log_data_body or "").splitlines():
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        if sep in (",", "\t"):
            ascii_rows.append(" ".join(tok.strip() for tok in ln.split(sep)))
        else:
            ascii_rows.append(ln)

    header_str = "\n".join(las2_header_blocks) + "\n~Ascii\n"
    full_las2_str = header_str + "\n".join(ascii_rows) + ("\n" if ascii_rows else "")
    info = {
        "las2_header_str": header_str,
        "log_data_body": log_data_body or "",
        "delimiter": sep,
        "delim_code": delim_code,
        "core_df": core_df,
        "tops_df": tops_df,
    }
    return LAS3NormalizedStream(full_las2_str, info)


def fast_read_las(
    file_path_or_buffer: Union[str, bytes, Path, io.IOBase],
    ignore_data: bool = False,
    filename: Optional[str] = None,
) -> Tuple[lasio.LASFile, Optional[pd.DataFrame]]:
    """Read LAS 2.0 / 3.0 headers via lasio (`ignore_data=True`) in <5ms,
    then parse the `~A` / `~Log_Data` block using pandas C-engine (10x-15x faster)
    when `WRAP == 'NO'`. Falls back to `lasio` for wrapped files.

    Uses `float64` for `DEPTH` (index 0) and `float32` for all petrophysical curves.
    """
    raw_bytes: Optional[bytes] = None
    file_path: Optional[Path] = None

    if isinstance(file_path_or_buffer, (str, Path)):
        p_str = str(file_path_or_buffer)
        if "\n" not in p_str and os.path.exists(p_str):
            file_path = Path(p_str)
            with open(file_path, "rb") as f:
                raw_bytes = f.read()
        else:
            raw_bytes = p_str.encode("utf-8", errors="ignore")
    elif isinstance(file_path_or_buffer, bytes):
        raw_bytes = file_path_or_buffer
    elif hasattr(file_path_or_buffer, "read"):
        if hasattr(file_path_or_buffer, "seek"):
            file_path_or_buffer.seek(0)
        content = file_path_or_buffer.read()
        if hasattr(file_path_or_buffer, "seek"):
            file_path_or_buffer.seek(0)
        raw_bytes = (
            content
            if isinstance(content, bytes)
            else str(content).encode("utf-8", errors="ignore")
        )

    if raw_bytes is None:
        raise ValueError("Unsupported file_path_or_buffer provided to fast_read_las")

    # Quick check for LAS 3.0 header or ~Log_Data section
    header_preview = raw_bytes[:16384].decode("utf-8", errors="ignore")
    is_las3 = bool(
        re.search(r"VERS\s*\.\s*3\.0", header_preview, flags=re.IGNORECASE)
        or re.search(
            r"^\s*~(Log_Data|Log_Definition|Core_Data|Tops_Data)",
            header_preview,
            flags=re.IGNORECASE | re.MULTILINE,
        )
    )

    if is_las3:
        full_text = raw_bytes.decode("utf-8", errors="ignore")
        las3_info = normalize_las3_to_las2_stream(full_text)
        las_header = lasio.read(
            io.StringIO(las3_info["las2_header_str"]), ignore_data=True
        )
        las_header._las3_core_df = las3_info["core_df"]
        las_header._las3_tops_df = las3_info["tops_df"]
        las_header._is_las3 = True
        if ignore_data:
            return las_header, None

        curve_names = [c.mnemonic for c in las_header.curves]
        null_item = getattr(las_header.well, "NULL", None)
        null_val = _parse_float_safe(getattr(null_item, "value", -999.25)) or -999.25
        dtypes = {
            name: (np.float64 if i == 0 else np.float32)
            for i, name in enumerate(curve_names)
        }
        clean_lines = [
            ln
            for ln in las3_info["log_data_body"].splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
        if clean_lines and curve_names:
            sep = las3_info["delimiter"]
            df = pd.read_csv(
                io.StringIO("\n".join(clean_lines)),
                sep=sep,
                names=curve_names,
                dtype=dtypes,
                na_values=list({null_val, *SENTINEL_NULLS}),
                engine="c",
                on_bad_lines="warn",
            )
            return las_header, df
        return las_header, pd.DataFrame(columns=curve_names)

    # Standard LAS 2.0 fast path: slice only header bytes before ~A for ultra-fast header parse (<5ms)
    data_start_offset: Optional[int] = None
    data_line_match = re.search(rb"(?:^|[\r\n])\s*~[Aa][^\r\n]*[\r\n]+", raw_bytes)
    if data_line_match:
        header_only_bytes = raw_bytes[: data_line_match.start()]
        data_start_offset = data_line_match.end()
    else:
        header_only_bytes = raw_bytes

    header_str = header_only_bytes.decode("utf-8", errors="ignore")
    las_header = lasio.read(io.StringIO(header_str), ignore_data=True)
    las_header._is_las3 = False
    if ignore_data:
        return las_header, None

    wrap_item = getattr(las_header.version, "WRAP", None)
    wrap_mode = str(getattr(wrap_item, "value", "NO") or "NO").strip().upper()
    curve_names = [c.mnemonic for c in las_header.curves]
    null_item = getattr(las_header.well, "NULL", None)
    null_val = _parse_float_safe(getattr(null_item, "value", -999.25)) or -999.25

    # Fast C-engine path for unwrapped LAS files (>95% of files)
    if wrap_mode == "NO" and data_start_offset is not None and curve_names:
        try:
            dtypes = {
                name: (np.float64 if i == 0 else np.float32)
                for i, name in enumerate(curve_names)
            }
            data_bio = io.BytesIO(raw_bytes[data_start_offset:])
            df = pd.read_csv(
                data_bio,
                sep=r"\s+",
                names=curve_names,
                dtype=dtypes,
                na_values=list({null_val, *SENTINEL_NULLS}),
                comment="#",
                engine="c",
                on_bad_lines="warn",
            )
            if not df.empty and len(df.columns) == len(curve_names):
                if (
                    df.columns[0].upper() in ("DEPT", "MD", "DEPTH")
                    and df.columns[0] != "DEPTH"
                ):
                    df = df.rename(columns={df.columns[0]: "DEPTH"})
                return las_header, df
        except Exception as e:
            logger.debug(f"[fast_read_las] C-engine fallback to lasio due to: {e}")

    # Fallback for wrapped files or non-standard ASCII blocks
    full_str = raw_bytes.decode("utf-8", errors="ignore")
    las_full = lasio.read(io.StringIO(full_str))
    df = las_full.df().reset_index()
    for i, col in enumerate(df.columns):
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].replace(list({null_val, *SENTINEL_NULLS}), np.nan)
            df[col] = df[col].astype(np.float64 if i == 0 else np.float32)
    if (
        not df.empty
        and df.columns[0].upper() in ("DEPT", "MD", "DEPTH")
        and df.columns[0] != "DEPTH"
    ):
        df = df.rename(columns={df.columns[0]: "DEPTH"})
    return las_full, df


def mnemonic_mapper(
    curves_or_columns: Union[List[str], pd.DataFrame],
    custom_mapping: Optional[Dict[str, str]] = None,
    curve_units: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Map raw vendor curve mnemonics to standard `quick_pp` mnemonics.

    Preserves unique mappings and avoids colliding with an already-present target mnemonic.
    When `curve_units` is provided, disambiguates 4-arm caliper `C1` (in/mm) from mud-gas
    methane `C1` (ppm/%/u).
    """
    if isinstance(curves_or_columns, pd.DataFrame):
        raw_cols = [str(c) for c in curves_or_columns.columns]
    else:
        raw_cols = [str(c) for c in curves_or_columns]

    custom_up = {
        str(k).strip().upper(): str(v).strip().upper()
        for k, v in (custom_mapping or {}).items()
        if k and v
    }
    units_up = {
        str(k).strip().upper(): str(v or "").strip().upper()
        for k, v in (curve_units or {}).items()
    }
    caliper_length_units = {"IN", "IN.", "INCH", "INCHES", "MM", "CM"}
    existing_up = {c.strip().upper() for c in raw_cols}
    assigned_targets: set[str] = set()
    mapping: Dict[str, str] = {}

    # First pass: exact canonical names keep their identity
    # (unless C1 carries caliper length units and no CALI curve exists in the file)
    for col in raw_cols:
        col_up = col.strip().upper()
        if col_up in custom_up:
            target = custom_up[col_up]
            mapping[col] = target
            assigned_targets.add(target)
        elif (
            col_up == "C1"
            and units_up.get(col_up, "") in caliper_length_units
            and "CALI" not in existing_up
            and "CALI" not in assigned_targets
        ):
            mapping[col] = "CALI"
            assigned_targets.add("CALI")
        elif col_up in Config.MNEMONIC_ALIASES:
            mapping[col] = col_up
            assigned_targets.add(col_up)

    # Second pass: resolve vendor aliases if target is not already claimed
    for col in raw_cols:
        if col in mapping:
            continue
        col_up = col.strip().upper()
        resolved = Config.resolve_mnemonic_alias(col_up)
        if (
            resolved != col_up
            and resolved not in assigned_targets
            and resolved not in existing_up
        ):
            mapping[col] = resolved
            assigned_targets.add(resolved)
        else:
            mapping[col] = col_up
            assigned_targets.add(col_up)

    return mapping


def _curves_are_identical(
    series_a: pd.Series,
    series_b: pd.Series,
    rtol: float = 1e-3,
    atol: float = 1e-3,
) -> bool:
    """Return True if two depth-aligned curve Series have identical valid masks and values."""
    if len(series_a) != len(series_b):
        return False

    num_a = (
        pd.to_numeric(series_a, errors="coerce")
        .replace(list(SENTINEL_NULLS), np.nan)
        .to_numpy(dtype=np.float64)
    )
    num_b = (
        pd.to_numeric(series_b, errors="coerce")
        .replace(list(SENTINEL_NULLS), np.nan)
        .to_numpy(dtype=np.float64)
    )
    valid_a = np.isfinite(num_a)
    valid_b = np.isfinite(num_b)

    # Check if either series is genuinely non-numeric text (e.g. FACIES / ZONES)
    is_num_a = pd.api.types.is_numeric_dtype(series_a)
    is_num_b = pd.api.types.is_numeric_dtype(series_b)
    if not is_num_a or not is_num_b:
        if not valid_a.any() and not valid_b.any():
            str_a = series_a.fillna("").astype(str).str.strip()
            str_b = series_b.fillna("").astype(str).str.strip()
            str_a = str_a.replace({"nan": "", "None": "", "null": ""})
            str_b = str_b.replace({"nan": "", "None": "", "null": ""})
            return bool((str_a == str_b).all())

    if not valid_a.any() and not valid_b.any():
        return True
    if not np.array_equal(valid_a, valid_b):
        return False
    return bool(np.allclose(num_a[valid_a], num_b[valid_b], rtol=rtol, atol=atol))


_MERGE_META_COLS = frozenset({"DEPTH", "DEPT", "WELL_NAME", "UWI"})

_DISCRETE_CORE_MNEMONICS = frozenset(
    {
        "CPOR",
        "CPORE",
        "CPORPU",
        "CPOR_OB",
        "CPOR_AMB",
        "CPORE_AMB",
        "CPORE_UNSHIFTED",
        "CPORE_ORI",
        "CPERM",
        "CPERM_H",
        "CPERM_V",
        "CKAH",
        "CKHL",
        "CKHL_NC",
        "CKV",
        "CGD",
        "GDEN",
        "GRAIN_DEN",
        "CSW",
        "CSO",
        "CSG",
        "FZI",
        "RQI",
        "PHIZ",
        "PHIC",
        "K_AIR",
        "K_HORIZ",
        "K_VERT",
        "KLINK",
        "NOBP",
    }
)

_DISCRETE_CORE_PREFIXES = (
    "CPOR",
    "CPERM",
    "CORE_",
    "PLUG_",
    "KLINK",
    "NOBP",
)

_STANDARD_CONTINUOUS_LOG_MNEMONICS = frozenset(
    {
        "GR",
        "GRD",
        "GRL",
        "GRS",
        "GRFDC",
        "CGR",
        "SGR",
        "CALI",
        "SP",
        "SPL",
        "RHOB",
        "DRHO",
        "NPHI",
        "NPHIOH",
        "PEF",
        "DT",
        "DTC",
        "DTS",
        "RT",
        "RS",
        "RSHA",
        "RXO",
        "ILD",
        "ILM",
        "LLD",
        "LLS",
        "MSFL",
        "SFLU",
        "SFL",
        "VSHALE",
        "VSH_GR",
        "VSH_DN",
        "PHIT",
        "PHIE",
        "PHID",
        "SWT",
        "SWE",
        "PERM",
    }
)

# Derived coordinate, bit-size, zone, and flag columns that can be interpolated or
# filled onto every row in a well DataFrame. They must never be treated as primary
# measured wireline logs when detecting off-grid sparse core or ghost rows.
_DERIVED_COORD_OR_FLAG_COLS = frozenset(
    {
        "TVD",
        "TVDSS",
        "DEPT_TVD",
        "DEPTH_TVD",
        "DEPT_TVDSS",
        "DEPTH_TVDSS",
        "TVD_SS",
        "TVDSCS",
        "BS",
        "BIT_SIZE",
        "BADHOLE",
        "BADHOLE_BASE",
        "HC_FLAG",
        "COAL_FLAG",
        "COAL_FLAG_BASE",
        "TIGHT_FLAG",
        "TIGHT_FLAG_BASE",
        "GAS_FLAG",
        "OIL_FLAG",
        "UNC_FLAG",
        "ZONE_ID",
        "ZONES",
        "ZONE",
        "TOP_FAULT_BLOCK",
        "FAULT_BLOCK",
        "PRESSURE_SYSTEM",
        "CORE_SAMPLE_NAME",
        "CORE_FACIES",
        "TEMP_C",
        "TEMP_FL",
        "TEMP_GRAD",
        "PRES_FL",
    }
)


def _is_discrete_core_mnemonic(col_name: str) -> bool:
    """Return True if a curve mnemonic represents discrete core plug data."""
    up = re.sub(r":\d+$", "", str(col_name).strip()).upper()
    if up in _DISCRETE_CORE_MNEMONICS:
        return True
    return any(up.startswith(pref) for pref in _DISCRETE_CORE_PREFIXES)


def _median_positive_step_stats(depths: np.ndarray) -> Tuple[Optional[float], float]:
    """Return `(median_positive_step, regular_fraction)` for sorted finite depths."""
    if len(depths) < 2:
        return None, 0.0
    diffs = np.diff(depths)
    pos = diffs[np.isfinite(diffs) & (diffs > 1e-6)]
    if len(pos) == 0:
        return None, 0.0
    med = float(np.median(pos))
    if med <= 0:
        return None, 0.0
    reg_frac = float(np.mean((pos >= 0.5 * med) & (pos <= 1.5 * med)))
    return med, reg_frac


def _is_sparse_relative_to_dense(
    sparse_df: pd.DataFrame,
    dense_df: pd.DataFrame,
    dense_step: Optional[float],
    dense_reg_frac: float,
    depth_col: str = "DEPTH",
) -> bool:
    """Determine whether `sparse_df` is a sparse/discrete dataset (e.g. core plugs)
    relative to a continuous dense wireline grid in `dense_df`."""
    if (
        dense_step is None
        or dense_step <= 0
        or dense_step > 1.0
        or dense_reg_frac < 0.6
        or len(dense_df) < 5
        or len(sparse_df) == 0
        or len(sparse_df) >= len(dense_df)
    ):
        return False

    sparse_cols = [
        str(c).strip()
        for c in sparse_df.columns
        if str(c).strip().upper() not in _MERGE_META_COLS
    ]
    dense_cols = [
        str(c).strip()
        for c in dense_df.columns
        if str(c).strip().upper() not in _MERGE_META_COLS
    ]
    if not sparse_cols or not dense_cols:
        return False

    sparse_up = {re.sub(r":\d+$", "", c).upper() for c in sparse_cols}
    dense_up = {re.sub(r":\d+$", "", c).upper() for c in dense_cols}

    # Never treat a frame containing standard continuous wireline curves as discrete core-only
    if sparse_up & _STANDARD_CONTINUOUS_LOG_MNEMONICS:
        return False

    sparse_depths = np.sort(
        pd.to_numeric(sparse_df[depth_col], errors="coerce")
        .dropna()
        .to_numpy(dtype=np.float64)
    )
    sparse_step, _ = _median_positive_step_stats(sparse_depths)

    # Case 1: All columns are discrete core (or DEPTH_ORIG companion), and depths are sparser
    non_depth_orig_sparse = sparse_up - {
        "DEPTH_ORIG",
        "CORE_DEPTH",
        "CORE_DEPTH_RAW",
        "CORE_DEPTH_DRILLER",
    }
    if non_depth_orig_sparse and all(
        _is_discrete_core_mnemonic(c) for c in non_depth_orig_sparse
    ):
        if len(sparse_depths) == 1 or (
            sparse_step is not None and sparse_step > 1.25 * dense_step
        ):
            return True

    # Case 2: Statistically sparse non-overlapping dataset (e.g. lab/core curves with custom names)
    if not (sparse_up & dense_up):
        if len(sparse_depths) == 1 or (
            sparse_step is not None and sparse_step > 1.5 * dense_step
        ):
            return True

    return False


def _snap_sparse_frame_to_dense_grid(
    sparse_df: pd.DataFrame,
    dense_depths: np.ndarray,
    dense_step: float,
    depth_col: str = "DEPTH",
) -> Tuple[pd.DataFrame, bool]:
    """Collision-safe 1-to-1 snap of sparse off-grid rows onto a continuous dense grid.

    Each sparse depth `d` snaps to the nearest dense depth only when:
      1. `|d - d_nearest| <= 0.505 * dense_step` (within half a log sample),
      2. If strictly interior to the dense grid, the bracketing dense samples are
         contiguous (`d_right - d_left <= 1.5 * dense_step`) so rows inside real
         unlogged gaps are never moved across gaps, and
      3. No other sparse row already occupies that target dense depth (closest row wins).
    """
    if sparse_df.empty or len(dense_depths) < 2 or dense_step <= 0:
        return sparse_df, False

    src_depths = sparse_df[depth_col].to_numpy(dtype=np.float64)
    snap_tol = 0.505 * dense_step
    max_bracket = 1.5 * dense_step

    idx_r = np.searchsorted(dense_depths, src_depths)
    n_dense = len(dense_depths)

    # Track target dense indices already occupied by exact (<= 1e-4 m) matches in sparse_df
    occupied_targets: set[int] = set()
    candidates: List[Tuple[float, int, int]] = []

    for row_i, d_val in enumerate(src_depths):
        pos = int(idx_r[row_i])
        # Interior gap check: never snap a point sitting inside an unlogged wireline gap
        if 0 < pos < n_dense:
            if (dense_depths[pos] - dense_depths[pos - 1]) > max_bracket:
                continue

        cand_l = pos - 1 if pos > 0 else -1
        cand_r = pos if pos < n_dense else -1
        best_t = -1
        best_dist = float("inf")
        if cand_l >= 0:
            dl = abs(float(dense_depths[cand_l]) - float(d_val))
            if dl < best_dist:
                best_dist = dl
                best_t = cand_l
        if cand_r >= 0:
            dr = abs(float(dense_depths[cand_r]) - float(d_val))
            if dr < best_dist:
                best_dist = dr
                best_t = cand_r

        if best_t < 0:
            continue
        if best_dist <= 1e-4:
            occupied_targets.add(best_t)
        elif best_dist <= snap_tol:
            candidates.append((best_dist, row_i, best_t))

    if not candidates:
        return sparse_df, False

    candidates.sort(key=lambda item: item[0])
    new_depths = src_depths.copy()
    snapped_any = False
    for _, row_i, target_t in candidates:
        if target_t in occupied_targets:
            continue
        new_depths[row_i] = dense_depths[target_t]
        occupied_targets.add(target_t)
        snapped_any = True

    if not snapped_any:
        return sparse_df, False

    out = sparse_df.copy()
    out[depth_col] = new_depths
    out = out.sort_values(depth_col, kind="stable").reset_index(drop=True)
    return out, True


def consolidate_offgrid_sparse_rows(
    df: pd.DataFrame,
    depth_col: Optional[str] = None,
) -> pd.DataFrame:
    """Consolidate interleaved sparse-only rows (e.g. off-grid depth-shifted core plugs)
    onto their nearest contiguous wireline log depth row without data loss.

    When a discrete core LAS file with shifted non-grid depths is union-merged with a
    regular wireline log grid, each off-grid core plug creates a row where all wireline
    curves (`GR`, `CALI`, `RHOB`, `NPHI`, `RT`, `DTC`, etc.) are `NaN`. Those interleaved
    `NaN` rows slice continuous log traces/fills into dashed fragments and perturb
    depth-step integrations.

    This helper preserves 100% of core plug values while restoring the continuous wireline
    grid whenever:
      - A row has values ONLY in sparse/discrete columns (all dense wireline columns are NaN),
      - The row sits within `<= 0.505 * log_step` of a contiguous wireline row (interior
        bracket `<= 1.5 * log_step`, so real unlogged gaps are never bridged), and
      - Transferring its non-null sparse values onto the target wireline row does not
        overwrite any existing non-null value on that target row.
    """
    if df is None or df.empty or len(df) < 6:
        return df

    d_col = depth_col
    if d_col is None or d_col not in df.columns:
        d_col = next(
            (c for c in df.columns if str(c).strip().upper() in ("DEPTH", "DEPT")),
            None,
        )
    if d_col is None:
        return df

    depths = pd.to_numeric(df[d_col], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(depths).all():
        return df

    # Exclude index, metadata, ancillary overlay, and derived coordinate/flag columns
    # so interpolated TVD/TVDSS/flags never mask off-grid core or ghost rows.
    ancillary_skip_prefixes = ("TOP_", "CONTACT_", "PRESSURE_")
    data_cols = [
        c
        for c in df.columns
        if c != d_col
        and str(c).strip().upper() not in _MERGE_META_COLS
        and str(c).strip().upper() not in _DERIVED_COORD_OR_FLAG_COLS
        and not any(
            str(c).strip().upper().startswith(p) for p in ancillary_skip_prefixes
        )
    ]
    if not data_cols:
        return df

    # Pass 1: Measure each column's own non-null sampling density (immune to interleaved rows)
    col_counts: Dict[Any, int] = {}
    col_steps: Dict[Any, Optional[float]] = {}
    col_reg: Dict[Any, float] = {}
    candidate_dense: List[Any] = []

    for c in data_cols:
        valid_mask = df[c].notna().to_numpy()
        cnt = int(valid_mask.sum())
        col_counts[c] = cnt
        if cnt == 0:
            col_steps[c] = None
            col_reg[c] = 0.0
            continue
        c_depths = depths[valid_mask]
        c_step, reg_frac = _median_positive_step_stats(c_depths)
        col_steps[c] = c_step
        col_reg[c] = reg_frac
        if (
            not _is_discrete_core_mnemonic(str(c))
            and cnt >= 5
            and c_step is not None
            and 0 < c_step <= 1.0
        ):
            candidate_dense.append(c)

    if not candidate_dense:
        return df

    max_cnt = max(col_counts[c] for c in candidate_dense)
    ref_dense = [
        c
        for c in candidate_dense
        if col_counts[c] >= max(5, int(0.05 * max_cnt)) and col_reg[c] >= 0.5
    ]
    if not ref_dense:
        return df

    base_step = float(
        np.median([col_steps[c] for c in ref_dense if col_steps[c] is not None])
    )
    if base_step <= 0:
        return df

    dense_cols: List[Any] = []
    sparse_cols: List[Any] = []
    for c in data_cols:
        if col_counts[c] == 0:
            continue
        up = re.sub(r":\d+$", "", str(c).strip()).upper()
        c_step = col_steps[c]
        if _is_discrete_core_mnemonic(str(c)):
            sparse_cols.append(c)
        elif up in _STANDARD_CONTINUOUS_LOG_MNEMONICS:
            dense_cols.append(c)
        elif col_counts[c] < 5 or (c_step is not None and c_step > 1.5 * base_step):
            sparse_cols.append(c)
        else:
            dense_cols.append(c)

    if not dense_cols:
        return df

    has_dense = df[dense_cols].notna().any(axis=1).to_numpy()
    has_sparse = (
        df[sparse_cols].notna().any(axis=1).to_numpy()
        if sparse_cols
        else np.zeros(len(df), dtype=bool)
    )
    sparse_only_indices = np.flatnonzero((~has_dense) & has_sparse)
    ghost_only_indices = np.flatnonzero((~has_dense) & (~has_sparse))
    if len(sparse_only_indices) == 0 and len(ghost_only_indices) == 0:
        return df

    dense_row_indices = np.flatnonzero(has_dense)
    if len(dense_row_indices) < 5:
        return df

    # Ensure depths are monotonically non-decreasing before binary search
    dense_depths = depths[dense_row_indices]
    if np.any(np.diff(dense_depths) < 0):
        return df

    log_step, log_reg = _median_positive_step_stats(dense_depths)
    if log_step is None or log_step <= 0 or log_reg < 0.6:
        return df

    snap_tol = 0.505 * log_step
    max_bracket = 1.5 * log_step
    n_dense = len(dense_depths)

    # 1. Consolidate off-grid sparse-only rows (e.g. shifted core plugs) onto nearest contiguous dense row
    candidates: List[Tuple[float, int, int]] = []
    for r_idx in sparse_only_indices:
        d_val = float(depths[r_idx])
        pos = int(np.searchsorted(dense_depths, d_val))
        if 0 < pos < n_dense:
            if (dense_depths[pos] - dense_depths[pos - 1]) > max_bracket:
                continue
        best_pos = -1
        best_dist = float("inf")
        if pos > 0:
            dl = abs(float(dense_depths[pos - 1]) - d_val)
            if dl < best_dist:
                best_dist = dl
                best_pos = pos - 1
        if pos < n_dense:
            dr = abs(float(dense_depths[pos]) - d_val)
            if dr < best_dist:
                best_dist = dr
                best_pos = pos
        if best_pos >= 0 and best_dist <= snap_tol:
            candidates.append((best_dist, int(r_idx), int(dense_row_indices[best_pos])))

    # 2. Identify strictly-bracketed off-grid ghost rows where ALL measured logs & sparse curves
    # are NaN (only derived coordinates/flags like TVD/TVDSS remain after deleting core curves
    # or from off-grid survey station writes). Because interior bracketing requires adjacent
    # dense samples <= 1.5 * log_step, real unlogged gaps (even 1-sample = 2.0 * log_step)
    # are never dropped.
    ghost_drop_rows: List[int] = []
    for r_idx in ghost_only_indices:
        d_val = float(depths[r_idx])
        pos = int(np.searchsorted(dense_depths, d_val))
        if 0 < pos < n_dense:
            if (dense_depths[pos] - dense_depths[pos - 1]) <= max_bracket:
                min_dist = min(
                    abs(float(dense_depths[pos - 1]) - d_val),
                    abs(float(dense_depths[pos]) - d_val),
                )
                if min_dist <= snap_tol:
                    ghost_drop_rows.append(int(r_idx))

    if not candidates and not ghost_drop_rows:
        return df

    candidates.sort(key=lambda item: item[0])
    out = df.copy()
    col_loc = {c: out.columns.get_loc(c) for c in sparse_cols}
    drop_rows: List[int] = list(ghost_drop_rows)

    for _, r_idx, t_idx in candidates:
        populated: List[Tuple[int, Any]] = []
        collision = False
        for c in sparse_cols:
            ci = col_loc[c]
            val = out.iat[r_idx, ci]
            if pd.notna(val):
                if pd.notna(out.iat[t_idx, ci]):
                    collision = True
                    break
                populated.append((ci, val))
        if collision or not populated:
            continue
        for ci, val in populated:
            out.iat[t_idx, ci] = val
        drop_rows.append(r_idx)

    if not drop_rows:
        return df

    keep_mask = np.ones(len(out), dtype=bool)
    keep_mask[drop_rows] = False
    return out.iloc[keep_mask].reset_index(drop=True)


def merge_well_curves_with_dedup(
    existing_df: Optional[pd.DataFrame],
    incoming_df: pd.DataFrame,
    incoming_units: Optional[Dict[str, str]] = None,
    on_conflict: str = "suffix",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Merge incoming well curves into an existing well DataFrame for the same well.

    Rules:
    - New curves not present in `existing_df` are appended.
    - Curves with the same name as an existing curve are inspected:
      - If the incoming curve is identical to the existing curve (or an existing suffixed
        variant `CURVE_1`, `CURVE_2`, ...), it is skipped.
      - If the incoming curve is different and ``on_conflict="suffix"`` (default), it is
        assigned a unique suffix (`CURVE_1`, `CURVE_2`, ...) and appended.
      - If the incoming curve is different and ``on_conflict="replace"``, it overwrites the
        existing curve of the same name (used when re-importing quick_pp packages, whose
        curves are authoritative). Replaced curves are listed in ``replaced_curves`` and
        also in ``appended_curves`` so callers rewrite their stored values.

    Returns:
        Tuple of `(merged_df, summary)` where `summary` contains:
        - `appended_curves`: List of curve names added (including suffixed ones)
        - `skipped_curves`: List of incoming curve names skipped because they were identical
        - `renamed_curves`: Dict mapping `{original_incoming_name: suffixed_name}`
        - `resolved_curves`: Dict mapping each incoming curve to its final stored name,
          including the matching existing curve when a duplicate is skipped.
    """
    summary: Dict[str, Any] = {
        "appended_curves": [],
        "skipped_curves": [],
        "renamed_curves": {},
        "resolved_curves": {},
        "replaced_curves": [],
        "realigned_curves": [],
    }
    replace_on_conflict = str(on_conflict or "suffix").strip().lower() == "replace"
    if incoming_df is None or incoming_df.empty:
        return (
            existing_df.copy() if existing_df is not None else pd.DataFrame(),
            summary,
        )

    def _clean_depth_frame(df_in: pd.DataFrame) -> pd.DataFrame:
        d_col = next(
            (c for c in df_in.columns if str(c).strip().upper() in ("DEPTH", "DEPT")),
            None,
        )
        if d_col is None:
            return pd.DataFrame()
        df_c = df_in.copy()
        if d_col != "DEPTH":
            df_c.rename(columns={d_col: "DEPTH"}, inplace=True)
        # Handle case where duplicate DEPTH columns exist
        if isinstance(df_c["DEPTH"], pd.DataFrame):
            df_c_depth = pd.to_numeric(df_c["DEPTH"].iloc[:, 0], errors="coerce")
            df_c = df_c.loc[:, ~df_c.columns.duplicated()]
            df_c["DEPTH"] = df_c_depth
        else:
            df_c["DEPTH"] = pd.to_numeric(df_c["DEPTH"], errors="coerce")
        df_c = df_c.dropna(subset=["DEPTH"]).copy()
        df_c["DEPTH"] = np.round(df_c["DEPTH"].to_numpy(dtype=np.float64), 4)
        df_c = (
            df_c.sort_values("DEPTH")
            .drop_duplicates(subset=["DEPTH"], keep="last")
            .reset_index(drop=True)
        )
        return df_c

    inc_clean = _clean_depth_frame(incoming_df)
    if inc_clean.empty:
        return (
            existing_df.copy() if existing_df is not None else pd.DataFrame(),
            summary,
        )

    has_existing = existing_df is not None and not existing_df.empty
    base_clean = _clean_depth_frame(existing_df) if has_existing else pd.DataFrame()
    realigned_base_curves: List[str] = []

    if not base_clean.empty:
        exist_depths = base_clean["DEPTH"].to_numpy(dtype=np.float64)
        inc_depths = inc_clean["DEPTH"].to_numpy(dtype=np.float64)
        # Snap incoming depths that are within 1e-3 m of an existing depth to avoid sub-millimeter row splits
        if len(exist_depths) > 0 and len(inc_depths) > 0:
            idx_right = np.clip(
                np.searchsorted(exist_depths, inc_depths), 0, len(exist_depths) - 1
            )
            idx_left = np.clip(idx_right - 1, 0, len(exist_depths) - 1)
            dist_r = np.abs(exist_depths[idx_right] - inc_depths)
            dist_l = np.abs(exist_depths[idx_left] - inc_depths)
            use_l = dist_l <= dist_r
            nearest_idx = np.where(use_l, idx_left, idx_right)
            nearest_dist = np.where(use_l, dist_l, dist_r)
            snap_mask = nearest_dist <= 1e-3
            if np.any(snap_mask):
                snapped_d = inc_depths.copy()
                snapped_d[snap_mask] = exist_depths[nearest_idx[snap_mask]]
                inc_clean["DEPTH"] = snapped_d
                inc_clean = (
                    inc_clean.sort_values("DEPTH")
                    .drop_duplicates(subset=["DEPTH"], keep="last")
                    .reset_index(drop=True)
                )
                inc_depths = inc_clean["DEPTH"].to_numpy(dtype=np.float64)

            # Snap sparse/discrete off-grid core datasets onto the continuous wireline grid
            # (within half a log step, 1-to-1 collision-safe) so union-merging never injects
            # interleaved NaN-wireline rows that slice continuous logs and fills.
            exist_step, exist_reg = _median_positive_step_stats(exist_depths)
            inc_step, inc_reg = _median_positive_step_stats(inc_depths)
            if _is_sparse_relative_to_dense(
                inc_clean, base_clean, exist_step, exist_reg, depth_col="DEPTH"
            ):
                inc_clean, _ = _snap_sparse_frame_to_dense_grid(
                    inc_clean, exist_depths, float(exist_step), depth_col="DEPTH"
                )
                inc_depths = inc_clean["DEPTH"].to_numpy(dtype=np.float64)
            elif _is_sparse_relative_to_dense(
                base_clean, inc_clean, inc_step, inc_reg, depth_col="DEPTH"
            ):
                base_clean, base_snapped = _snap_sparse_frame_to_dense_grid(
                    base_clean, inc_depths, float(inc_step), depth_col="DEPTH"
                )
                if base_snapped:
                    exist_depths = base_clean["DEPTH"].to_numpy(dtype=np.float64)
                    realigned_base_curves = [
                        str(c).strip()
                        for c in base_clean.columns
                        if str(c).strip().upper() not in _MERGE_META_COLS
                    ]

        union_depths = np.union1d(exist_depths, inc_depths)
        base_indexed = base_clean.set_index("DEPTH").reindex(union_depths)
        inc_indexed = inc_clean.set_index("DEPTH").reindex(union_depths)
    else:
        union_depths = inc_clean["DEPTH"].to_numpy(dtype=np.float64)
        base_indexed = pd.DataFrame(index=pd.Index(union_depths, name="DEPTH"))
        inc_indexed = inc_clean.set_index("DEPTH")

    # Preserve WELL_NAME / UWI metadata columns across all union depths
    for meta_col in ("WELL_NAME", "UWI"):
        val = None
        if meta_col in base_indexed.columns:
            non_na = base_indexed[meta_col].dropna()
            if not non_na.empty:
                val = non_na.iloc[0]
        if val is None and meta_col in inc_indexed.columns:
            inc_meta = inc_indexed[meta_col]
            if isinstance(inc_meta, pd.DataFrame):
                inc_meta = inc_meta.iloc[:, 0]
            non_na = inc_meta.dropna()
            if not non_na.empty:
                val = non_na.iloc[0]
        if val is not None:
            base_indexed[meta_col] = val

    existing_upper_map: Dict[str, str] = {
        str(c).strip().upper(): str(c) for c in base_indexed.columns
    }

    for col_idx in range(len(inc_indexed.columns)):
        raw_col_name = str(inc_indexed.columns[col_idx]).strip()
        # Strip lasio duplicate suffix like ':1', ':2' if present
        base_col_name = re.sub(r":\d+$", "", raw_col_name).strip() or raw_col_name
        col_up = base_col_name.upper()
        if col_up in ("DEPTH", "DEPT", "WELL_NAME", "UWI"):
            continue

        inc_series = inc_indexed.iloc[:, col_idx]
        if col_up not in existing_upper_map:
            base_indexed[base_col_name] = inc_series
            existing_upper_map[col_up] = base_col_name
            summary["appended_curves"].append(base_col_name)
            summary["resolved_curves"][raw_col_name] = base_col_name
        elif replace_on_conflict:
            target_col = existing_upper_map[col_up]
            if _curves_are_identical(base_indexed[target_col], inc_series):
                summary["skipped_curves"].append(base_col_name)
            else:
                base_indexed[target_col] = inc_series
                summary["replaced_curves"].append(target_col)
                if target_col not in summary["appended_curves"]:
                    summary["appended_curves"].append(target_col)
            summary["resolved_curves"][raw_col_name] = target_col
        else:
            # Inspect against existing curve of same name (and any existing suffixed variants CURVE_1, CURVE_2, ...)
            candidate_cols = [existing_upper_map[col_up]]
            suffix_pat = re.compile(rf"^{re.escape(col_up)}_\d+$")
            for k_up, actual_col in existing_upper_map.items():
                if suffix_pat.match(k_up) and actual_col not in candidate_cols:
                    candidate_cols.append(actual_col)

            identical = next(
                (
                    cand
                    for cand in candidate_cols
                    if _curves_are_identical(base_indexed[cand], inc_series)
                ),
                None,
            )
            if identical is not None:
                summary["skipped_curves"].append(base_col_name)
                summary["resolved_curves"][raw_col_name] = identical
            else:
                suffix_num = 1
                while f"{col_up}_{suffix_num}" in existing_upper_map:
                    suffix_num += 1
                suffixed_name = f"{base_col_name}_{suffix_num}"
                base_indexed[suffixed_name] = inc_series
                existing_upper_map[suffixed_name.upper()] = suffixed_name
                summary["renamed_curves"][base_col_name] = suffixed_name
                summary["appended_curves"].append(suffixed_name)
                summary["resolved_curves"][raw_col_name] = suffixed_name
                if incoming_units is not None:
                    u_val = incoming_units.get(raw_col_name) or incoming_units.get(
                        base_col_name
                    )
                    if u_val is not None:
                        incoming_units[suffixed_name] = u_val

    if realigned_base_curves:
        summary["realigned_curves"] = list(realigned_base_curves)
        for rc in realigned_base_curves:
            if rc not in summary["appended_curves"] and rc in base_indexed.columns:
                summary["appended_curves"].append(rc)

    merged_out = base_indexed.reset_index()
    # Keep DEPTH, WELL_NAME, UWI at the front
    front_cols = [c for c in ("WELL_NAME", "UWI", "DEPTH") if c in merged_out.columns]
    other_cols = [c for c in merged_out.columns if c not in front_cols]
    merged_out = merged_out[front_cols + other_cols]
    return merged_out, summary


_LAS_RCA_PORO_ALIASES = (
    "CPORE",
    "CPOR",
    "CORE_POR",
    "CORE_POROSITY",
    "POR_CORE",
    "PHIC",
)
_LAS_RCA_PERM_ALIASES = (
    "CPERM",
    "CKHL",
    "CKHG",
    "CKAH",
    "CORE_PERM",
    "CORE_PERMEABILITY",
    "KLOGH",
    "PERM_CORE",
)
_LAS_RCA_PERMV_ALIASES = ("CPERMV", "CKV", "KV", "PERM_V", "PERMEABILITY_VERTICAL")
_LAS_RCA_CGD_ALIASES = ("CGD", "GDEN", "GRAIN_DEN", "RHOG", "CGRAIN_DENSITY")
_LAS_RCA_CSW_ALIASES = ("CSW", "SW_CORE", "CSAT_WATER")
_LAS_RCA_CSO_ALIASES = ("CSO", "SO_CORE", "CSAT_OIL")
_LAS_RCA_QV_ALIASES = ("QV_CORE", "CORE_QV", "CEC_QV")
_LAS_RCA_RAW_DEPTH_ALIASES = ("DEPTH_ORIG", "CORE_DEPTH_RAW", "CORE_DEPTH_DRILLER")


def _collapse_consecutive_core_duplicates(
    depths: np.ndarray,
    arrays: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Collapse legacy 2-to-4 row merge_asof duplicate runs jointly across core arrays."""
    n = len(depths)
    if n <= 1 or not arrays:
        return arrays
    keys = list(arrays.keys())
    cleaned = {k: arr.copy() for k, arr in arrays.items()}

    def _same_row(i: int, j: int) -> bool:
        for k in keys:
            a = cleaned[k][i]
            b = cleaned[k][j]
            af = bool(np.isfinite(a))
            bf = bool(np.isfinite(b))
            if af != bf:
                return False
            if af and abs(a - b) > 1e-6:
                return False
        return True

    def _any_valid(i: int) -> bool:
        return any(bool(np.isfinite(cleaned[k][i])) for k in keys)

    i = 0
    while i < n:
        if not _any_valid(i):
            i += 1
            continue
        j = i + 1
        while (
            j < n
            and _any_valid(j)
            and _same_row(i, j)
            and abs(float(depths[j]) - float(depths[j - 1])) <= 0.35
        ):
            j += 1
        run_len = j - i
        if 2 <= run_len <= 4:
            keep_idx = i + (run_len // 2)
            for idx_k in range(i, j):
                if idx_k != keep_idx:
                    for k in keys:
                        cleaned[k][idx_k] = np.nan
        i = j
    return cleaned


def extract_discrete_rca_samples_from_df(
    df: pd.DataFrame,
    depth_col: Optional[str] = None,
    max_plugs: int = 2000,
) -> List[Dict[str, Any]]:
    """Extract discrete RCA core plug records from LAS-imported core curves.

    Applies strict discreteness guards so continuous/interpolated logs never bloat
    `core_samples`, collapses legacy 2-4 row `merge_asof` duplicates, normalizes
    porosity/saturation percentages to v/v, and converts feet-indexed `DEPTH_ORIG`
    to meters when `DEPTH` is in meters.
    """
    if df is None or df.empty:
        return []

    d_col = depth_col
    if d_col is None or d_col not in df.columns:
        d_col = next(
            (c for c in df.columns if str(c).strip().upper() in ("DEPTH", "DEPT")),
            None,
        )
    if d_col is None:
        return []

    work = df.copy()
    work[d_col] = pd.to_numeric(work[d_col], errors="coerce")
    work = work.dropna(subset=[d_col]).sort_values(d_col).reset_index(drop=True)
    if work.empty:
        return []

    depths = work[d_col].to_numpy(dtype=np.float64)
    n_rows = len(depths)
    col_by_upper = {str(c).strip().upper(): c for c in work.columns if c != d_col}

    def _pick_col(aliases: Tuple[str, ...]) -> Optional[str]:
        for alias in aliases:
            if alias in col_by_upper:
                col_name = col_by_upper[alias]
                s = pd.to_numeric(work[col_name], errors="coerce")
                if s.notna().any():
                    return col_name
        return None

    matched_cols = {
        "porosity": _pick_col(_LAS_RCA_PORO_ALIASES),
        "permeability": _pick_col(_LAS_RCA_PERM_ALIASES),
        "permeability_vertical": _pick_col(_LAS_RCA_PERMV_ALIASES),
        "grain_density": _pick_col(_LAS_RCA_CGD_ALIASES),
        "sw": _pick_col(_LAS_RCA_CSW_ALIASES),
        "so": _pick_col(_LAS_RCA_CSO_ALIASES),
        "qv": _pick_col(_LAS_RCA_QV_ALIASES),
    }
    primary_fields = {k: v for k, v in matched_cols.items() if v is not None}
    if not primary_fields:
        return []

    raw_depth_col = _pick_col(_LAS_RCA_RAW_DEPTH_ALIASES)

    # Determine whether the DataFrame contains continuous wireline logs for discreteness gating
    has_wireline = any(u in _STANDARD_CONTINUOUS_LOG_MNEMONICS for u in col_by_upper)
    log_step, _ = _median_positive_step_stats(depths)

    raw_arrays: Dict[str, np.ndarray] = {}
    for field_key, col_name in primary_fields.items():
        arr = pd.to_numeric(work[col_name], errors="coerce").to_numpy(dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        raw_arrays[field_key] = arr

    dedup_arrays = _collapse_consecutive_core_duplicates(depths, raw_arrays)

    # Discreteness guard per matched field: reject continuous/interpolated logs
    valid_arrays: Dict[str, np.ndarray] = {}
    for field_key, arr in dedup_arrays.items():
        fin_mask = np.isfinite(arr)
        if field_key in ("porosity", "permeability", "permeability_vertical"):
            fin_mask = fin_mask & (arr > 0)
        elif field_key == "grain_density":
            fin_mask = fin_mask & (arr >= 1.5) & (arr <= 4.0)
        elif field_key in ("sw", "so", "qv"):
            fin_mask = fin_mask & (arr >= 0)
        cnt = int(fin_mask.sum())
        if cnt == 0 or cnt > max_plugs:
            continue

        if has_wireline and n_rows >= 20:
            col_step, _ = _median_positive_step_stats(depths[fin_mask])
            is_sparse_fraction = cnt < 0.5 * n_rows
            is_coarser_than_log = (
                col_step is not None
                and log_step is not None
                and log_step > 0
                and col_step > 1.25 * log_step
            )
            if not is_sparse_fraction and not is_coarser_than_log:
                continue

        clean_arr = np.where(fin_mask, arr, np.nan)
        valid_arrays[field_key] = clean_arr

    if not valid_arrays:
        return []

    any_valid = np.zeros(n_rows, dtype=bool)
    for arr in valid_arrays.values():
        any_valid |= np.isfinite(arr)
    plug_indices = np.flatnonzero(any_valid)
    if len(plug_indices) == 0 or len(plug_indices) > max_plugs:
        return []

    raw_depth_arr: Optional[np.ndarray] = None
    raw_depth_is_ft = False
    if raw_depth_col is not None:
        rd_vals = pd.to_numeric(work[raw_depth_col], errors="coerce").to_numpy(
            dtype=np.float64
        )
        valid_rd = np.isfinite(rd_vals[plug_indices]) & (rd_vals[plug_indices] > 0)
        if np.any(valid_rd):
            raw_depth_arr = rd_vals
            ratios = depths[plug_indices][valid_rd] / rd_vals[plug_indices][valid_rd]
            med_ratio = float(np.median(ratios))
            raw_depth_is_ft = 0.28 <= med_ratio <= 0.33

    samples: List[Dict[str, Any]] = []
    for seq, idx in enumerate(plug_indices, start=1):
        d_m = round(float(depths[idx]), 4)
        entry: Dict[str, Any] = {
            "sample_name": f"LAS-{seq}",
            "depth": d_m,
            "remark": "Extracted from LAS core curves",
        }
        if "porosity" in valid_arrays and np.isfinite(valid_arrays["porosity"][idx]):
            p_v = float(valid_arrays["porosity"][idx])
            p_v = p_v / 100.0 if p_v > 1.0 else p_v
            if 0 < p_v <= 0.65:
                entry["porosity"] = round(p_v, 5)
        if "permeability" in valid_arrays and np.isfinite(
            valid_arrays["permeability"][idx]
        ):
            entry["permeability"] = round(float(valid_arrays["permeability"][idx]), 4)
        if "permeability_vertical" in valid_arrays and np.isfinite(
            valid_arrays["permeability_vertical"][idx]
        ):
            entry["permeability_vertical"] = round(
                float(valid_arrays["permeability_vertical"][idx]), 4
            )
        if "grain_density" in valid_arrays and np.isfinite(
            valid_arrays["grain_density"][idx]
        ):
            entry["grain_density"] = round(float(valid_arrays["grain_density"][idx]), 4)
        if "sw" in valid_arrays and np.isfinite(valid_arrays["sw"][idx]):
            sw_v = float(valid_arrays["sw"][idx])
            sw_v = sw_v / 100.0 if sw_v > 1.0 else sw_v
            if 0.0 <= sw_v <= 1.0:
                entry["sw"] = round(sw_v, 5)
        if "so" in valid_arrays and np.isfinite(valid_arrays["so"][idx]):
            so_v = float(valid_arrays["so"][idx])
            so_v = so_v / 100.0 if so_v > 1.0 else so_v
            if 0.0 <= so_v <= 1.0:
                entry["so"] = round(so_v, 5)
        if "qv" in valid_arrays and np.isfinite(valid_arrays["qv"][idx]):
            entry["qv"] = round(float(valid_arrays["qv"][idx]), 5)

        if raw_depth_arr is not None and np.isfinite(raw_depth_arr[idx]):
            rd_val = float(raw_depth_arr[idx])
            rd_m = round(rd_val * 0.3048 if raw_depth_is_ft else rd_val, 4)
            entry["raw_depth"] = rd_m
            entry["shift_m"] = round(d_m - rd_m, 3)

        if any(
            k in entry
            for k in (
                "porosity",
                "permeability",
                "permeability_vertical",
                "grain_density",
                "sw",
                "so",
                "qv",
            )
        ):
            samples.append(entry)

    return samples


def standardize_curve_units(
    df: pd.DataFrame,
    curve_units: Optional[Dict[str, str]] = None,
    target_depth_uom: str = "m",
    custom_mnemonic_map: Optional[Dict[str, str]] = None,
    curve_lineage: Optional[List[Dict[str, Any]]] = None,
    strict_units: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, Dict[str, Any]]]:
    """Apply mnemonic aliasing and automated petrophysical unit conversions.

    When `curve_lineage` is provided, populate it with source-to-output mappings
    and retain unconverted copies of renamed non-index curves.

    Standardizes:
    - `DEPTH`, `TVD`, `TVDSS`: `FT`/`F` -> `M` (`* 0.3048`), `0.1 IN` -> `M` (`* 0.00254`), `IN` -> `M` (`* 0.0254`)
    - Porosity (`NPHI`, `PHIT`, `PHIE`, `CPOR`, `CPORE`): `%`, `PU`, `P.U.` or `nanpercentile(x, 95) > 1.5` -> `/ 100.0` (`v/v`)
    - Bulk Density (`RHOB`): `KG/M3`, `KGM3` or `nanmedian(x) > 500` -> `/ 1000.0` (`g/cc`)
    - Sonic (`DT`, `DTC`, `DTS`): `US/M`, `USEC/M` -> `* 0.3048` (`us/ft`)
    """
    if df is None or df.empty:
        return pd.DataFrame(), {}, {}

    out_df = df.copy()
    units_in = {
        str(k).strip().upper(): str(v or "").strip()
        for k, v in (curve_units or {}).items()
    }
    col_map = mnemonic_mapper(
        out_df, custom_mapping=custom_mnemonic_map, curve_units=units_in
    )

    # Map units and handle any duplicate target mnemonics within the same file
    std_units: Dict[str, str] = {}
    new_col_names: List[str] = []
    seen_series_by_base: Dict[str, List[Tuple[str, pd.Series]]] = {}
    keep_col_indices: List[int] = []
    lineage_sources: List[Tuple[int, str, str, str]] = []

    for col_idx, orig_col in enumerate(out_df.columns):
        orig_str = str(orig_col)
        mapped_raw = col_map.get(orig_str, orig_str)
        base_target = (
            re.sub(r":\d+$", "", str(mapped_raw).strip()).strip()
            or str(mapped_raw).strip()
        )
        target_up = base_target.upper()
        s_col = out_df.iloc[:, col_idx]
        u_str = units_in.get(orig_str.strip().upper(), units_in.get(target_up, ""))

        if target_up in ("DEPTH", "DEPT", "WELL_NAME", "UWI"):
            if target_up not in seen_series_by_base:
                seen_series_by_base[target_up] = [(base_target, s_col)]
                new_col_names.append(base_target)
                std_units[base_target] = u_str
                keep_col_indices.append(col_idx)
                lineage_sources.append((col_idx, orig_str, base_target, u_str))
            continue

        if target_up not in seen_series_by_base:
            seen_series_by_base[target_up] = [(base_target, s_col)]
            new_col_names.append(base_target)
            std_units[base_target] = u_str
            keep_col_indices.append(col_idx)
            lineage_sources.append((col_idx, orig_str, base_target, u_str))
        else:
            # Check if identical to an already-seen column with the same base mnemonic in this file
            identical = next(
                (
                    name
                    for name, prev_s in seen_series_by_base[target_up]
                    if _curves_are_identical(prev_s, s_col)
                ),
                None,
            )
            if identical is not None:
                lineage_sources.append((col_idx, orig_str, identical, u_str))
                continue
            suffix_idx = len(seen_series_by_base[target_up])
            existing_names_up = {n.upper() for n in new_col_names}
            while f"{target_up}_{suffix_idx}" in existing_names_up:
                suffix_idx += 1
            suffixed_target = f"{base_target}_{suffix_idx}"
            seen_series_by_base[target_up].append((suffixed_target, s_col))
            new_col_names.append(suffixed_target)
            std_units[suffixed_target] = u_str
            keep_col_indices.append(col_idx)
            lineage_sources.append((col_idx, orig_str, suffixed_target, u_str))

    out_df = out_df.iloc[:, keep_col_indices].copy()
    out_df.columns = new_col_names

    conversions: Dict[str, Dict[str, Any]] = {}
    target_uom_clean = (target_depth_uom or "m").strip().lower()

    # Normalize sentinel nulls across all numeric columns first
    out_df = _sweep_sentinel_nulls(
        out_df, SENTINEL_NULLS, exclude_cols={"DEPTH", "DEPT"}
    )

    # Stage 5 Gatekeeper: validate curve units against Energistics UoM registry when strict_units=True
    from quick_pp.core.units import (
        UnrecognizedUnitError,
        convert_unit,
        convert_values_to_canonical,
        normalize_unit_symbol,
        resolve_dimension_for_mnemonic,
    )

    if strict_units:
        for col in out_df.columns:
            col_up = str(col).strip().upper()
            if col_up in ("WELL_NAME", "UWI", "DZ_CELL"):
                continue
            dim = resolve_dimension_for_mnemonic(col_up)
            if dim is None:
                continue
            raw_u = std_units.get(col, "").strip()
            if not raw_u:
                raise UnrecognizedUnitError(
                    raw_unit="",
                    curve_name=col,
                    expected_dimension=dim,
                )
            normalize_unit_symbol(raw_u, dim, curve_name=col)

    # 1. Depth conversion via Energistics UoM registry
    for dcol in ("DEPTH", "TVD", "TVDSS"):
        if dcol not in out_df.columns:
            continue
        raw_u = std_units.get(dcol, "").strip()
        s = pd.to_numeric(out_df[dcol], errors="coerce")
        target_u = "m" if target_uom_clean.startswith("m") else "ft"
        if raw_u:
            try:
                spec = normalize_unit_symbol(raw_u, "length", curve_name=dcol)
                if spec.canonical_symbol != target_u:
                    converted = convert_unit(
                        s.to_numpy(dtype=np.float64),
                        raw_u,
                        target_u,
                        "length",
                        curve_name=dcol,
                    )
                    out_df[dcol] = converted.astype(np.float64)
                    factor = (
                        float(spec.linear_scale)
                        if target_u == "m" and spec.linear_scale is not None
                        else float(spec.linear_scale / 0.3048)
                        if spec.linear_scale is not None
                        else None
                    )
                    conversions[dcol] = {
                        "curve": dcol,
                        "from_unit": raw_u.upper(),
                        "to_unit": target_u,
                        "factor": factor,
                        "badge": f"{dcol}: {raw_u.upper()} -> {target_u}",
                    }
                    std_units[dcol] = target_u
                else:
                    out_df[dcol] = s.astype(np.float64)
                    std_units[dcol] = target_u
                continue
            except UnrecognizedUnitError:
                if strict_units:
                    raise
        out_df[dcol] = s.astype(np.float64)
        std_units[dcol] = std_units.get(dcol) or target_u

    # 2. Porosity conversion (% / PU -> v/v)
    por_bases = {"NPHI", "PHIT", "PHIE", "CPOR", "CPORE", "CORE_POR"}
    for pcol in list(out_df.columns):
        base_pcol = re.sub(r"_\d+$", "", str(pcol).strip().upper())
        if base_pcol not in por_bases:
            continue
        raw_u = std_units.get(pcol, "").strip()
        s = pd.to_numeric(out_df[pcol], errors="coerce")
        valid = s.dropna()
        if valid.empty:
            continue
        if raw_u:
            try:
                converted, meta = convert_values_to_canonical(
                    s.to_numpy(dtype=np.float64), raw_u, "porosity", curve_name=pcol
                )
                out_df[pcol] = converted.astype(np.float32)
                if meta["converted"]:
                    conversions[pcol] = {
                        "curve": pcol,
                        "from_unit": raw_u.upper(),
                        "to_unit": "v/v",
                        "factor": meta["factor"],
                        "badge": f"{pcol}: {raw_u.upper()} -> v/v",
                    }
                std_units[pcol] = "v/v"
                continue
            except UnrecognizedUnitError:
                if strict_units:
                    raise
        p95 = float(np.nanpercentile(valid, 95))
        if not strict_units and p95 > 1.5:
            out_df[pcol] = (s / 100.0).astype(np.float32)
            conversions[pcol] = {
                "curve": pcol,
                "from_unit": raw_u.upper() or "%",
                "to_unit": "v/v",
                "factor": 0.01,
                "badge": f"{pcol}: {raw_u.upper() or '%'} -> v/v",
            }
        else:
            out_df[pcol] = s.astype(np.float32)
        std_units[pcol] = "v/v"

    # 3. Bulk Density conversion (kg/m3, lb/gal -> g/cc)
    for rcol in list(out_df.columns):
        base_rcol = re.sub(r"_\d+$", "", str(rcol).strip().upper())
        if base_rcol != "RHOB":
            continue
        raw_u = std_units.get(rcol, "").strip()
        s = pd.to_numeric(out_df[rcol], errors="coerce")
        valid = s.dropna()
        if valid.empty:
            continue
        if raw_u:
            try:
                converted, meta = convert_values_to_canonical(
                    s.to_numpy(dtype=np.float64), raw_u, "density", curve_name=rcol
                )
                out_df[rcol] = converted.astype(np.float32)
                if meta["converted"]:
                    conversions[rcol] = {
                        "curve": rcol,
                        "from_unit": raw_u.upper(),
                        "to_unit": "g/cc",
                        "factor": meta["factor"],
                        "badge": f"{rcol}: {raw_u.upper()} -> g/cc",
                    }
                std_units[rcol] = "g/cc"
                continue
            except UnrecognizedUnitError:
                if strict_units:
                    raise
        med = float(np.nanmedian(valid))
        if not strict_units and med > 500.0:
            out_df[rcol] = (s / 1000.0).astype(np.float32)
            conversions[rcol] = {
                "curve": rcol,
                "from_unit": raw_u.upper() or "kg/m3",
                "to_unit": "g/cc",
                "factor": 0.001,
                "badge": f"{rcol}: {raw_u.upper() or 'kg/m3'} -> g/cc",
            }
        else:
            out_df[rcol] = s.astype(np.float32)
        std_units[rcol] = "g/cc"

    # 4. Sonic conversion (us/m, s/m, ms/m -> us/ft)
    sonic_bases = {"DT", "DTC", "DTS"}
    for scol in list(out_df.columns):
        base_scol = re.sub(r"_\d+$", "", str(scol).strip().upper())
        if base_scol not in sonic_bases:
            continue
        raw_u = std_units.get(scol, "").strip()
        s = pd.to_numeric(out_df[scol], errors="coerce")
        if raw_u:
            try:
                converted, meta = convert_values_to_canonical(
                    s.to_numpy(dtype=np.float64), raw_u, "slowness", curve_name=scol
                )
                out_df[scol] = converted.astype(np.float32)
                if meta["converted"]:
                    conversions[scol] = {
                        "curve": scol,
                        "from_unit": raw_u.upper(),
                        "to_unit": "us/ft",
                        "factor": meta["factor"],
                        "badge": f"{scol}: {raw_u.upper()} -> us/ft",
                    }
                std_units[scol] = "us/ft"
                continue
            except UnrecognizedUnitError:
                if strict_units:
                    raise
        out_df[scol] = s.astype(np.float32)
        std_units[scol] = std_units.get(scol) or "us/ft"

    # 4b. Resistivity / Conductivity & Permeability canonical conversions when explicitly declared
    res_bases = {"RT", "RM", "RS", "RXO"}
    perm_bases = {"PERM", "CPERM", "KLOG"}
    for ccol in list(out_df.columns):
        base_c = re.sub(r"_\d+$", "", str(ccol).strip().upper())
        dim = (
            "resistivity"
            if base_c in res_bases
            else ("permeability" if base_c in perm_bases else None)
        )
        if dim is None:
            continue
        raw_u = std_units.get(ccol, "").strip()
        if not raw_u:
            continue
        s = pd.to_numeric(out_df[ccol], errors="coerce")
        try:
            converted, meta = convert_values_to_canonical(
                s.to_numpy(dtype=np.float64), raw_u, dim, curve_name=ccol
            )
            if meta["converted"]:
                out_df[ccol] = converted.astype(np.float32)
                conversions[ccol] = {
                    "curve": ccol,
                    "from_unit": raw_u.upper(),
                    "to_unit": meta["to_unit"],
                    "factor": meta["factor"],
                    "badge": meta["badge"],
                }
                std_units[ccol] = meta["to_unit"]
        except UnrecognizedUnitError:
            if strict_units:
                raise

    # 5. Mud-gas concentration standardization (% / fraction -> ppm)
    mud_gas_bases = {"TGAS", "C1", "C2", "C3", "IC4", "NC4", "C4", "IC5", "NC5", "C5"}
    for gcol in list(out_df.columns):
        base_gcol = re.sub(r"_\d+$", "", str(gcol).strip().upper())
        if base_gcol not in mud_gas_bases:
            continue
        raw_u = std_units.get(gcol, "").strip().upper()
        s = pd.to_numeric(out_df[gcol], errors="coerce")
        if raw_u in ("%", "PCT", "PERCENT", "VOL%", "MOL%", "%VOL", "%MOL"):
            out_df[gcol] = (s * 10_000.0).astype(np.float32)
            conversions[gcol] = {
                "curve": gcol,
                "from_unit": raw_u,
                "to_unit": "ppm",
                "factor": 10_000.0,
                "badge": f"{gcol}: {raw_u} -> ppm",
            }
            std_units[gcol] = "ppm"
        elif raw_u in ("V/V", "FRAC", "MOL/MOL", "VOL/VOL"):
            out_df[gcol] = (s * 1_000_000.0).astype(np.float32)
            conversions[gcol] = {
                "curve": gcol,
                "from_unit": raw_u,
                "to_unit": "ppm",
                "factor": 1_000_000.0,
                "badge": f"{gcol}: {raw_u} -> ppm",
            }
            std_units[gcol] = "ppm"
        elif raw_u in ("PPM", "PPMV", "PPMM", "PPM_V", "PPM_M"):
            out_df[gcol] = s.astype(np.float32)
            std_units[gcol] = "ppm"
        else:
            out_df[gcol] = s.astype(np.float32)
            if not std_units.get(gcol):
                std_units[gcol] = "ppm"

    # Downcast remaining numeric petrophysical curves to float32 (keep DEPTH, TVD, TVDSS as float64)
    for col in out_df.columns:
        if col in ("DEPTH", "TVD", "TVDSS", "WELL_NAME", "UWI"):
            continue
        if pd.api.types.is_numeric_dtype(out_df[col]):
            out_df[col] = out_df[col].astype(np.float32)

    if curve_lineage is not None:
        used_names = {str(c).upper() for c in out_df.columns}
        for col_idx, original, target, unit in lineage_sources:
            raw_name = None
            if original.strip().upper() != target.upper() and target.upper() not in (
                "DEPTH",
                "DEPT",
                "WELL_NAME",
                "UWI",
            ):
                base = re.sub(r":(\d+)$", r"_\1", original.strip().upper())
                if base in used_names or base in ("DEPTH", "DEPT", "WELL_NAME", "UWI"):
                    base = f"RAW_{base}"
                raw_name = base
                suffix = 1
                while raw_name.upper() in used_names:
                    raw_name = f"{base}_{suffix}"
                    suffix += 1
                out_df[raw_name] = df.iloc[:, col_idx].to_numpy()
                std_units[raw_name] = unit
                used_names.add(raw_name.upper())
            curve_lineage.append(
                {
                    "source_mnemonic": original,
                    "source_unit": unit,
                    "stored_curve": target,
                    "raw_curve": raw_name,
                }
            )

    return out_df, std_units, conversions


def compute_curve_qaqc(
    df: pd.DataFrame, curve_units: Optional[Dict[str, str]] = None
) -> Dict[str, Dict[str, Any]]:
    """Run Pre-Import QA/QC Health Check on all curves in a DataFrame.

    Checks:
    - Sentinel null normalization (`-999.25`, `-9999`, `999.25`, `-999`)
    - Flatlined curves (`std(x) == 0` over `>10 m`)
    - Out-of-bounds physics (`RHOB < 1.0` or `> 3.5 g/cc`, `RT <= 0 ohmm`, `GR < 0 gAPI`)
    - Completeness % (non-null percentage across the logged interval)
    """
    if df is None or df.empty:
        return {}

    total_rows = len(df)
    depths = (
        pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
        if "DEPTH" in df.columns
        else np.arange(total_rows, dtype=float) * 0.1524
    )
    step_m = 0.1524
    if len(depths) > 1:
        diffs = np.abs(np.diff(depths[np.isfinite(depths)]))
        if len(diffs) > 0 and np.median(diffs) > 0:
            step_m = float(np.median(diffs))
    window_pts = max(int(round(10.0 / max(step_m, 0.01))), 5)

    physics_bounds = {
        "RHOB": (1.0, 3.5, "g/cc"),
        "RT": (1e-6, 1e6, "ohmm"),
        "GR": (0.0, 500.0, "gAPI"),
        "NPHI": (-0.15, 1.0, "v/v"),
        "DT": (20.0, 260.0, "us/ft"),
        "DTC": (20.0, 260.0, "us/ft"),
    }

    diagnostics: Dict[str, Dict[str, Any]] = {}
    for col in df.columns:
        if col in ("WELL_NAME", "UWI"):
            continue
        s = pd.to_numeric(df[col], errors="coerce").replace(
            list(SENTINEL_NULLS), np.nan
        )
        valid = s.dropna()
        valid_count = int(len(valid))
        null_count = int(total_rows - valid_count)
        completeness = (
            round((valid_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
        )

        warnings: List[str] = []
        min_v = round(float(valid.min()), 4) if valid_count > 0 else None
        max_v = round(float(valid.max()), 4) if valid_count > 0 else None

        # Flatline check (>10m constant value) on continuous logs (skip binary flags)
        col_up = str(col).upper()
        if col_up != "DEPTH" and "FLAG" not in col_up and valid_count >= window_pts:
            roll_std = s.rolling(window=window_pts, min_periods=window_pts).std()
            flat_count = int((roll_std == 0.0).sum())
            if flat_count > 0 or (valid_count > 10 and float(valid.std()) == 0.0):
                warnings.append("Flatlined interval detected (>10m constant value)")

        # Physics bounds check
        if col_up in physics_bounds and valid_count > 0:
            lo, hi, u_lbl = physics_bounds[col_up]
            if col_up == "RT":
                oob = int((valid <= 0.0).sum())
                if oob > 0:
                    warnings.append(
                        f"Out-of-bounds physics: {oob} pts with RT <= 0 {u_lbl}"
                    )
            else:
                oob = int(((valid < lo) | (valid > hi)).sum())
                if oob > 0:
                    warnings.append(
                        f"Out-of-bounds physics: {oob} pts outside [{lo}, {hi}] {u_lbl}"
                    )

        diagnostics[col] = {
            "mnemonic": col,
            "unit": (curve_units or {}).get(col, ""),
            "min": min_v,
            "max": max_v,
            "null_count": null_count,
            "completeness_pct": completeness,
            "warnings": warnings,
        }

    return diagnostics


def splice_and_regularize_runs(
    runs: List[pd.DataFrame],
    step: float = 0.1524,
    conflict_mode: str = "keep_last",
    overlap_mode: Optional[str] = None,
    target_step: Optional[float] = None,
    interpolate_gaps: bool = False,
) -> pd.DataFrame:
    """Splice multiple log runs onto a unified regular depth grid (`step = 0.1524 m`).

    Args:
        runs: List of DataFrames, each containing a `DEPTH` column.
        step: Regular depth step in meters (default `0.1524`).
        conflict_mode: Overlap conflict resolution (`keep_last`, `keep_first`, or `mean`).
        interpolate_gaps: Whether to linearly interpolate across missing (`NaN`) curve intervals.
            Defaults to `False` so missing log intervals remain `NaN`.
    """
    if overlap_mode is not None:
        conflict_mode = overlap_mode
    if target_step is not None:
        step = target_step
    valid_runs = [
        r.dropna(subset=["DEPTH"]).sort_values("DEPTH").reset_index(drop=True)
        for r in runs
        if r is not None and not r.empty and "DEPTH" in r.columns
    ]
    if not valid_runs:
        return pd.DataFrame()
    if len(valid_runs) == 1 and step <= 0:
        return valid_runs[0].copy()

    min_d = min(float(r["DEPTH"].min()) for r in valid_runs)
    max_d = max(float(r["DEPTH"].max()) for r in valid_runs)
    step_val = float(step) if step and step > 0 else 0.1524
    n_steps = int(np.floor((max_d - min_d) / step_val)) + 1
    target_grid = np.round(min_d + np.arange(n_steps, dtype=np.float64) * step_val, 4)

    all_curves: List[str] = []
    meta_Values: Dict[str, Any] = {}
    for r in valid_runs:
        for c in r.columns:
            if c == "DEPTH":
                continue
            if c in ("WELL_NAME", "UWI"):
                valid_m = r[c].dropna()
                if not valid_m.empty:
                    meta_Values[c] = valid_m.iloc[-1]
                continue
            if c not in all_curves:
                all_curves.append(c)

    # Resample each run onto the target depth grid within its logged interval
    interp_runs: List[pd.DataFrame] = []
    for r in valid_runs:
        r_depths = pd.to_numeric(r["DEPTH"], errors="coerce").to_numpy(dtype=np.float64)
        finite_d = r_depths[np.isfinite(r_depths)]
        if len(finite_d) < 2:
            continue
        d_diffs = np.diff(finite_d)
        pos_diffs = d_diffs[d_diffs > 1e-6]
        native_step = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else step_val
        max_valid_span = max(step_val, native_step) * 1.75
        snap_tol = max(step_val, native_step) * 0.55

        r_min, r_max = float(finite_d[0]), float(finite_d[-1])
        in_range = (target_grid >= r_min - 1e-6) & (target_grid <= r_max + 1e-6)
        run_grid_df = pd.DataFrame({"DEPTH": target_grid})
        for c in all_curves:
            if c not in r.columns or not pd.api.types.is_numeric_dtype(r[c]):
                run_grid_df[c] = np.nan
                continue
            vals = pd.to_numeric(r[c], errors="coerce").to_numpy(dtype=np.float64)
            valid_mask = np.isfinite(r_depths) & np.isfinite(vals)
            if valid_mask.sum() < 2:
                run_grid_df[c] = np.nan
                continue
            v_d = r_depths[valid_mask]
            v_y = vals[valid_mask]
            interp_y = np.full(len(target_grid), np.nan, dtype=np.float32)
            local_mask = in_range & (target_grid >= v_d[0]) & (target_grid <= v_d[-1])
            if np.any(local_mask):
                tg_local = target_grid[local_mask]
                y_local = np.interp(tg_local, v_d, v_y).astype(np.float32)
                if not interpolate_gaps:
                    right_idx = np.clip(
                        np.searchsorted(v_d, tg_local, side="right"), 1, len(v_d) - 1
                    )
                    left_idx = right_idx - 1
                    spans = v_d[right_idx] - v_d[left_idx]
                    dist_to_nearest = np.minimum(
                        np.abs(tg_local - v_d[left_idx]),
                        np.abs(v_d[right_idx] - tg_local),
                    )
                    gap_mask = (spans > max_valid_span) & (dist_to_nearest > snap_tol)
                    y_local[gap_mask] = np.nan
                interp_y[local_mask] = y_local
            run_grid_df[c] = interp_y
        interp_runs.append(run_grid_df)

    mode = (conflict_mode or "keep_last").strip().lower()
    out_df = pd.DataFrame({"DEPTH": target_grid})
    for k, v in meta_Values.items():
        out_df[k] = v

    for c in all_curves:
        stacked = np.column_stack(
            [ir[c].to_numpy(dtype=np.float64) for ir in interp_runs]
        )
        if mode == "keep_first":
            merged_c = np.full(len(target_grid), np.nan, dtype=np.float32)
            for col_idx in range(stacked.shape[1]):
                col_vals = stacked[:, col_idx]
                fill_mask = np.isnan(merged_c) & np.isfinite(col_vals)
                merged_c[fill_mask] = col_vals[fill_mask].astype(np.float32)
            out_df[c] = merged_c
        elif mode == "mean":
            with np.errstate(invalid="ignore"):
                out_df[c] = np.nanmean(stacked, axis=1).astype(np.float32)
        else:  # keep_last (default)
            merged_c = np.full(len(target_grid), np.nan, dtype=np.float32)
            for col_idx in range(stacked.shape[1]):
                col_vals = stacked[:, col_idx]
                valid_m = np.isfinite(col_vals)
                merged_c[valid_m] = col_vals[valid_m].astype(np.float32)
            out_df[c] = merged_c

    return out_df


def inspect_dlis(
    file_path: Union[str, Path, bytes], filename: Optional[str] = None
) -> Dict[str, Any]:
    """Inspect a binary DLIS (RP66) file and extract header metadata, frames, and channel definitions.

    Opens a binary `.dlis` file via `dlisio.dlis.load()`, iterates over Logical Files and Frames,
    and extracts `WellHeaderMetadata`, frame index ranges, and 1D scalar vs. multi-dimensional array channels.

    Args:
        file_path (Union[str, Path, bytes]): File system path or raw bytes of the `.dlis` file.
        filename (Optional[str]): Optional original filename used as fallback well name when
            `file_path` is passed as bytes or a temporary file.

    Returns:
        Dict[str, Any]: Dictionary containing `'metadata'` (`WellHeaderMetadata`),
        `'frames'` (`List[DlisFrameInfo]`), and `'curves'` (`List[CurveInspectionItem]`).
    """
    import tempfile

    from dlisio import dlis

    from quick_pp.app.backend.schemas.well_metadata import (
        CurveInspectionItem,
        DlisFrameInfo,
        WellHeaderMetadata,
    )

    tmp_path: Optional[Path] = None
    if isinstance(file_path, bytes):
        tf = tempfile.NamedTemporaryFile(delete=False, suffix=".dlis")
        tf.write(file_path)
        tf.close()
        tmp_path = Path(tf.name)
        p = tmp_path
    else:
        p = Path(file_path)
    frames_info: List[DlisFrameInfo] = []
    curves_info: List[CurveInspectionItem] = []
    seen_curves: set[str] = set()

    well_meta_dict: Dict[str, Any] = {}
    raw_params: Dict[str, Any] = {}
    raw_origin: Dict[str, Any] = {}

    with dlis.load(str(p)) as logical_files:
        for lf_idx, lf in enumerate(logical_files):
            # Extract ORIGIN metadata
            for origin in getattr(lf, "origins", []):
                if getattr(origin, "well_name", None):
                    raw_origin["WELL"] = str(origin.well_name).strip()
                if getattr(origin, "well_id", None):
                    raw_origin["UWI"] = str(origin.well_id).strip()
                if getattr(origin, "field_name", None):
                    raw_origin["FLD"] = str(origin.field_name).strip()
                if getattr(origin, "company", None):
                    raw_origin["COMP"] = str(origin.company).strip()
                if getattr(origin, "producer_name", None):
                    raw_origin["SRVC"] = str(origin.producer_name).strip()
                if getattr(origin, "creation_time", None):
                    raw_origin["DATE"] = str(origin.creation_time).strip()

            # Extract PARAMETER objects
            for param in getattr(lf, "parameters", []):
                p_name = str(getattr(param, "name", "")).strip().upper()
                if not p_name:
                    continue
                vals = getattr(param, "values", None)
                val = vals[0] if (vals is not None and len(vals) > 0) else None
                if val is not None:
                    if isinstance(val, (np.generic, np.ndarray)):
                        val = val.item() if val.ndim == 0 else str(val.tolist())
                    p_unit = str(getattr(param, "units", "") or "").strip()
                    p_descr = str(getattr(param, "long_name", "") or "").strip()
                    raw_params[p_name] = {
                        "value": val,
                        "unit": p_unit,
                        "descr": p_descr,
                    }

            # Iterate over Frames
            for fr in getattr(lf, "frames", []):
                fr_name = str(getattr(fr, "name", "0"))
                idx_type = str(
                    getattr(fr, "index_type", "BOREHOLE-DEPTH") or "BOREHOLE-DEPTH"
                )
                idx_ch_name = str(getattr(fr, "index", "DEPTH") or "DEPTH")

                scalar_chs: List[str] = []
                array_chs: List[str] = []
                depth_raw_unit = "m"

                for ch in getattr(fr, "channels", []):
                    ch_name = str(getattr(ch, "name", "")).strip()
                    ch_unit = str(getattr(ch, "units", "") or "").strip()
                    dim = [int(x) for x in (getattr(ch, "dimension", [1]) or [1])]
                    is_array = len(dim) > 1 or (len(dim) == 1 and dim[0] > 1)
                    if is_array:
                        array_chs.append(ch_name)
                    else:
                        scalar_chs.append(ch_name)
                    if ch_name.upper() == idx_ch_name.upper():
                        depth_raw_unit = ch_unit or "m"

                    if ch_name not in seen_curves:
                        seen_curves.add(ch_name)
                        target_mnem = Config.resolve_mnemonic_alias(ch_name)
                        auto_conv = None
                        t_unit = ch_unit
                        u_up = ch_unit.upper()
                        if target_mnem == "DEPTH" and u_up in (
                            "0.1 IN",
                            "0.1IN",
                            "FT",
                            "F",
                        ):
                            t_unit = "m"
                            auto_conv = f"{ch_unit} -> m"
                        elif target_mnem in ("NPHI", "PHIT", "PHIE") and u_up in (
                            "%",
                            "PU",
                            "P.U.",
                        ):
                            t_unit = "v/v"
                            auto_conv = f"{ch_unit} -> v/v"
                        elif target_mnem == "RHOB" and u_up in ("KG/M3", "KGM3"):
                            t_unit = "g/cc"
                            auto_conv = f"{ch_unit} -> g/cc"

                        curves_info.append(
                            CurveInspectionItem(
                                raw_mnemonic=ch_name,
                                target_mnemonic=target_mnem,
                                raw_unit=ch_unit,
                                target_unit=t_unit,
                                description=str(getattr(ch, "long_name", "") or ""),
                                auto_conversion=auto_conv,
                                is_array_channel=is_array,
                                dimensions=dim,
                                include=not is_array,
                            )
                        )

                # Determine depth range & step in meters
                u_up = depth_raw_unit.upper()
                d_scale = (
                    0.00254
                    if u_up in ("0.1 IN", "0.1IN")
                    else 0.3048
                    if u_up in ("FT", "F")
                    else 0.0254
                    if u_up in ("IN", "INCHES")
                    else 1.0
                )
                start_d = _parse_float_safe(getattr(fr, "index_min", None))
                stop_d = _parse_float_safe(getattr(fr, "index_max", None))
                step_d = _parse_float_safe(getattr(fr, "spacing", None))

                if start_d is None or stop_d is None:
                    try:
                        c_arr = fr.curves()
                        for fld in c_arr.dtype.names or ():
                            if fld.upper() == idx_ch_name.upper():
                                idx_vals = np.asarray(c_arr[fld], dtype=float)
                                if len(idx_vals) > 0:
                                    start_d = float(idx_vals[0])
                                    stop_d = float(idx_vals[-1])
                                    if step_d is None and len(idx_vals) > 1:
                                        step_d = float(idx_vals[1] - idx_vals[0])
                                break
                    except Exception:
                        pass

                frames_info.append(
                    DlisFrameInfo(
                        logical_file_index=lf_idx,
                        frame_name=fr_name,
                        index_type=idx_type,
                        index_channel=idx_ch_name,
                        start_depth=round(start_d * d_scale, 4)
                        if start_d is not None
                        else None,
                        stop_depth=round(stop_d * d_scale, 4)
                        if stop_d is not None
                        else None,
                        step=round(step_d * d_scale, 4) if step_d is not None else None,
                        depth_unit="m" if d_scale != 1.0 else depth_raw_unit,
                        scalar_channels=scalar_chs,
                        array_channels=array_chs,
                        selected=False,
                    )
                )

    # Select longest BOREHOLE-DEPTH frame by default
    if frames_info:
        best_idx = 0
        best_span = -1.0
        for idx, fi in enumerate(frames_info):
            span = (
                abs((fi.stop_depth or 0.0) - (fi.start_depth or 0.0))
                if (fi.start_depth is not None and fi.stop_depth is not None)
                else float(len(fi.scalar_channels))
            )
            if "DEPTH" in fi.index_type.upper():
                span += 10000.0
            if span > best_span:
                best_span = span
                best_idx = idx
        frames_info[best_idx].selected = True

    combined_header = _sanitize_json_value(
        {
            **raw_params,
            **raw_origin,
            "raw_well_header": raw_origin,
            "raw_parameters": {
                k: (v.get("value") if isinstance(v, dict) else v)
                for k, v in raw_params.items()
            },
        }
    )
    fallback_stem = Path(filename).stem if filename else p.stem
    well_meta_dict = extract_las_metadata(
        combined_header, fallback_well_name=fallback_stem
    )
    if frames_info:
        sel = next((f for f in frames_info if f.selected), frames_info[0])
        well_meta_dict["start_depth"] = sel.start_depth
        well_meta_dict["stop_depth"] = sel.stop_depth
        well_meta_dict["step"] = sel.step

    if tmp_path is not None and tmp_path.exists():
        try:
            tmp_path.unlink()
        except Exception:
            pass

    return {
        "metadata": WellHeaderMetadata(**well_meta_dict),
        "frames": frames_info,
        "curves": curves_info,
    }


def inspect_lis(
    file_path: Union[str, Path], filename: Optional[str] = None
) -> Dict[str, Any]:
    """Inspect LIS79 headers and index samples to identify populated log sets."""
    from dlisio import lis

    from quick_pp.app.backend.schemas.well_metadata import (
        CurveInspectionItem,
        DlisFrameInfo,
        WellHeaderMetadata,
    )

    p = Path(file_path)
    fallback_name = Path(filename).stem if filename else p.stem
    raw_header: Dict[str, str] = {}
    metadata_values: Dict[str, Any] = {"well_name": fallback_name, "uwi": fallback_name}
    frames: List[DlisFrameInfo] = []
    curves: List[CurveInspectionItem] = []
    frame_sample_counts: List[int] = []
    seen_curves: set[str] = set()

    info_record_methods = (
        "job_identification",
        "tool_string_info",
        "wellsite_data",
    )
    metadata_aliases = {
        "WN": "well_name",
        "WELL": "well_name",
        "WELL_NAME": "well_name",
        "WID": "uwi",
        "WELL_ID": "uwi",
        "UWI": "uwi",
        "API": "api",
        "FN": "field",
        "FLD": "field",
        "FIELD": "field",
        "CN": "company",
        "COMP": "company",
        "COMPANY": "company",
        "SRVC": "service_company",
    }

    def text_value(value: Any) -> str:
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace").strip()
        return str(value).strip()

    logical_files, index_warnings = _load_lis_file(lis, p)
    with logical_files:
        for lf_idx, logical_file in enumerate(logical_files):
            for method_name in info_record_methods:
                record_method = getattr(logical_file, method_name, None)
                if not callable(record_method):
                    continue
                for record in record_method():
                    if not record.isstructured():
                        continue
                    table = record.table(simple=True)
                    field_names = {
                        str(name).strip().upper(): name
                        for name in table.dtype.names or ()
                    }
                    if "MNEM" not in field_names or "VALU" not in field_names:
                        continue
                    for row in table:
                        mnemonic = text_value(row[field_names["MNEM"]]).upper()
                        value = text_value(row[field_names["VALU"]])
                        if not mnemonic or not value:
                            continue
                        raw_header[mnemonic] = value
                        target = metadata_aliases.get(mnemonic)
                        if target and (
                            target not in metadata_values
                            or metadata_values[target] == fallback_name
                        ):
                            metadata_values[target] = value

            for dfsr_idx, dfsr in enumerate(logical_file.data_format_specs()):
                frame_name = f"LIS-LF{lf_idx}-DFSR{dfsr_idx}"
                index_mnemonic = str(dfsr.index_mnem).strip()
                index_unit = str(dfsr.index_units or "").strip()
                scalar_channels: List[str] = []
                step = _parse_float_safe(getattr(dfsr, "spacing", None))
                unit_upper = index_unit.upper()
                is_depth_index = (
                    Config.resolve_mnemonic_alias(index_mnemonic) == "DEPTH"
                )
                depth_scale = (
                    0.00254
                    if unit_upper in (".1IN", ".1 IN", "0.1IN", "0.1 IN")
                    else 0.3048
                    if unit_upper in ("FT", "F", "FEET", "FOOT")
                    else 0.0254
                    if unit_upper in ("IN", "IN.", "INCH", "INCHES")
                    else 1.0
                )
                sample_rates = sorted(dfsr.sample_rates()) or [None]
                overview = lis.curves(logical_file, dfsr, sample_rate=sample_rates[0])
                index_field = next(
                    (
                        field
                        for field in overview.dtype.names or ()
                        if field.strip().upper() == index_mnemonic.upper()
                    ),
                    None,
                )
                index_values = (
                    pd.to_numeric(
                        pd.Series(overview[index_field]), errors="coerce"
                    ).to_numpy(dtype=np.float64)
                    if index_field is not None
                    else np.empty(0, dtype=np.float64)
                )
                index_values = index_values[np.isfinite(index_values)]
                absent_value = getattr(dfsr, "absent_value", None)
                if absent_value is not None:
                    index_values = index_values[
                        ~np.isclose(index_values, float(absent_value), atol=1e-3)
                    ]
                sample_count = len(index_values)
                frame_sample_counts.append(sample_count)
                if sample_count:
                    start_depth = float(np.min(index_values))
                    stop_depth = float(np.max(index_values))
                    if step is None and sample_count > 1:
                        positive_steps = np.abs(np.diff(index_values))
                        positive_steps = positive_steps[positive_steps > 1e-8]
                        if len(positive_steps):
                            step = float(np.median(positive_steps))
                else:
                    start_depth = stop_depth = None

                for channel in dfsr.specs:
                    raw_mnemonic = str(
                        getattr(channel, "mnem", getattr(channel, "mnemonic", ""))
                    ).strip()
                    raw_unit = str(channel.units or "").strip()
                    scalar_channels.append(raw_mnemonic)
                    if raw_mnemonic in seen_curves:
                        continue
                    seen_curves.add(raw_mnemonic)
                    target_mnemonic = Config.resolve_mnemonic_alias(raw_mnemonic)
                    target_unit = raw_unit
                    auto_conversion = None
                    unit_upper = raw_unit.upper()
                    if target_mnemonic == "DEPTH" and unit_upper in (
                        ".1IN",
                        ".1 IN",
                        "0.1IN",
                        "0.1 IN",
                        "FT",
                        "F",
                        "FEET",
                        "FOOT",
                    ):
                        target_unit = "m"
                        auto_conversion = f"{raw_unit} -> m"
                    elif target_mnemonic in ("NPHI", "PHIT", "PHIE") and unit_upper in (
                        "%",
                        "PU",
                        "P.U.",
                        "PERCENT",
                        "PCT",
                    ):
                        target_unit = "v/v"
                        auto_conversion = f"{raw_unit} -> v/v"
                    elif target_mnemonic == "RHOB" and unit_upper in ("KG/M3", "KGM3"):
                        target_unit = "g/cc"
                        auto_conversion = f"{raw_unit} -> g/cc"
                    curves.append(
                        CurveInspectionItem(
                            raw_mnemonic=raw_mnemonic,
                            target_mnemonic=target_mnemonic,
                            raw_unit=raw_unit,
                            target_unit=target_unit,
                            description=str(
                                getattr(channel, "long_name", "") or ""
                            ).strip(),
                            auto_conversion=auto_conversion,
                        )
                    )

                frames.append(
                    DlisFrameInfo(
                        logical_file_index=lf_idx,
                        frame_name=frame_name,
                        index_type="BOREHOLE-DEPTH"
                        if is_depth_index
                        else index_mnemonic,
                        index_channel=index_mnemonic,
                        start_depth=(
                            round(start_depth * depth_scale, 4)
                            if start_depth is not None and is_depth_index
                            else start_depth
                        ),
                        stop_depth=(
                            round(stop_depth * depth_scale, 4)
                            if stop_depth is not None and is_depth_index
                            else stop_depth
                        ),
                        step=round(step * depth_scale, 4) if step is not None else None,
                        depth_unit="m" if depth_scale != 1.0 else index_unit or "m",
                        scalar_channels=scalar_channels,
                        selected=False,
                    )
                )

    if not frames:
        if index_warnings:
            issue_summary = "; ".join(
                re.sub(r"\s+", " ", warning)
                .strip()
                .split(" Where:")[0]
                .replace("Problem:", "")
                .strip()
                for warning in index_warnings
            )
            raise ValueError(
                "The LIS79 file has no readable log sets after a critical indexing "
                f"issue ({issue_summary}). No curves could be recovered."
            )
        raise ValueError(
            "The LIS79 file contains no readable log sets. Its index is incomplete, "
            "and no curves could be recovered. The file may use an unsupported layout "
            "or contain an error before its log data."
        )

    if frames:
        best_idx = max(
            range(len(frames)),
            key=lambda index: (
                frame_sample_counts[index] > 0,
                "DEPTH" in frames[index].index_type.upper(),
                frame_sample_counts[index],
            ),
        )
        selected_frame = frames[best_idx]
        selected_frame.selected = True
        metadata_values["step"] = selected_frame.step
        metadata_values["start_depth"] = selected_frame.start_depth
        metadata_values["stop_depth"] = selected_frame.stop_depth

    metadata_values["raw_well_header"] = raw_header
    qaqc_warnings = []
    if index_warnings:
        issue_summary = "; ".join(
            re.sub(r"\s+", " ", warning)
            .strip()
            .split(" Where:")[0]
            .replace("Problem:", "")
            .strip()
            for warning in index_warnings
        )
        qaqc_warnings.append(
            "LIS79 indexing stopped early after a critical file issue "
            f"({issue_summary}). Recovered {len(frames)} log set(s), but additional "
            "data may not have been indexed. Check the imported depth range and curves "
            "before using the results."
        )
    return {
        "metadata": WellHeaderMetadata(**metadata_values),
        "frames": frames,
        "curves": curves,
        "qaqc_warnings": qaqc_warnings,
    }


def _load_lis_file(lis_module: Any, file_path: Path):
    from dlisio.common import ErrorHandler

    warnings: List[str] = []

    try:
        logical_files = lis_module.load(
            str(file_path), error_handler=ErrorHandler(critical=warnings.append)
        )
    except RuntimeError as exc:
        message = str(exc)
        if "physical record truncated" in message.lower():
            match = re.search(r"physical tell\s+(\d+)", message, flags=re.IGNORECASE)
            offset = f" at byte {match.group(1)}" if match else ""
            raise ValueError(
                f"The LIS79 file is truncated{offset}. Request a complete re-export "
                "of the file; the remaining log data cannot be read."
            ) from exc
        raise ValueError(f"Could not index the LIS79 file: {message}") from exc

    unsupported_warnings = [
        warning
        for warning in warnings
        if not any(
            known_issue in warning.lower()
            for known_issue in (
                "physical record truncated",
                "predecessor/successor inconsistency",
            )
        )
    ]
    if unsupported_warnings:
        logical_files.close()
        raise ValueError(
            "Could not safely recover the LIS79 file after a critical indexing issue: "
            + "; ".join(unsupported_warnings)
        )
    return logical_files, warnings


def read_lis_frame(
    file_path: Union[str, Path],
    frame_name: Optional[str] = None,
    target_depth_uom: str = "m",
    custom_mnemonic_map: Optional[Dict[str, str]] = None,
    unit_overrides: Optional[Dict[str, str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    filename: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, str]]:
    """Read one LIS79 log set, combining its channels across their sample rates."""
    from dlisio import lis

    p = Path(file_path)
    if frame_name:
        match = re.fullmatch(r"LIS-LF(\d+)-DFSR(\d+)", frame_name)
        if not match:
            raise ValueError(f"Invalid LIS log-set identifier: {frame_name}")
        logical_file_idx, dfsr_idx = (int(value) for value in match.groups())
    else:
        logical_file_idx, dfsr_idx = 0, 0

    logical_files, _ = _load_lis_file(lis, p)
    with logical_files:
        if logical_file_idx >= len(logical_files):
            raise ValueError(
                f"LIS logical file index {logical_file_idx} is out of range"
            )
        logical_file = logical_files[logical_file_idx]
        dfsrs = list(logical_file.data_format_specs())
        if dfsr_idx >= len(dfsrs):
            raise ValueError(f"LIS log-set index {dfsr_idx} is out of range")
        dfsr = dfsrs[dfsr_idx]
        index_mnemonic = str(dfsr.index_mnem).strip()
        sample_rates = sorted(dfsr.sample_rates()) or [None]
        merged_df: Optional[pd.DataFrame] = None
        curve_units: Dict[str, str] = {}

        for channel in dfsr.specs:
            mnemonic = str(
                getattr(channel, "mnem", getattr(channel, "mnemonic", ""))
            ).strip()
            curve_units[mnemonic] = str(channel.units or "").strip()
        curve_units[index_mnemonic] = str(dfsr.index_units or "").strip()
        curve_units.update(
            {
                str(key).strip().upper(): str(value or "").strip()
                for key, value in (unit_overrides or {}).items()
            }
        )

        absent_value = getattr(dfsr, "absent_value", None)
        for sample_rate in sample_rates:
            raw_curves = lis.curves(logical_file, dfsr, sample_rate=sample_rate)
            current_df = pd.DataFrame.from_records(raw_curves)
            current_df.columns = [str(column).strip() for column in current_df.columns]
            current_df = current_df.loc[:, ~current_df.columns.duplicated()]
            index_col = next(
                (
                    column
                    for column in current_df.columns
                    if column.upper() == index_mnemonic.upper()
                ),
                None,
            )
            if index_col is None:
                raise ValueError(
                    f"LIS log set {frame_name or dfsr_idx} does not contain index channel "
                    f"{index_mnemonic!r}"
                )
            current_df = current_df.rename(columns={index_col: index_mnemonic})
            if absent_value is not None:
                current_df = current_df.replace(absent_value, np.nan)
            current_df = current_df.replace(list(SENTINEL_NULLS), np.nan)
            current_df = current_df.drop_duplicates(
                subset=[index_mnemonic], keep="last"
            )

            if merged_df is None:
                merged_df = current_df
                continue
            duplicate_curves = [
                column
                for column in current_df.columns
                if column != index_mnemonic and column in merged_df.columns
            ]
            if duplicate_curves:
                current_df = current_df.drop(columns=duplicate_curves)
            merged_df = merged_df.merge(
                current_df, on=index_mnemonic, how="outer", sort=False
            )

    if merged_df is None or merged_df.empty:
        raise ValueError(f"No log data found in {filename or p.name}")

    merged_df = merged_df.sort_values(index_mnemonic, kind="stable").reset_index(
        drop=True
    )
    df, std_units, _ = standardize_curve_units(
        merged_df,
        curve_units=curve_units,
        target_depth_uom=target_depth_uom,
        custom_mnemonic_map=custom_mnemonic_map,
    )
    if "DEPTH" not in df.columns:
        raise ValueError(
            f"LIS log set {frame_name or dfsr_idx} has no depth index; map its index curve to DEPTH"
        )

    fallback_name = Path(filename).stem if filename else p.stem
    if metadata is None:
        metadata = inspect_lis(p, filename=filename)["metadata"].model_dump()
    else:
        metadata = dict(metadata)
    if "WELL_NAME" not in df.columns:
        df.insert(0, "WELL_NAME", metadata.get("well_name") or fallback_name)
    if metadata.get("uwi") and "UWI" not in df.columns:
        df.insert(0, "UWI", metadata["uwi"])
    valid_depth = pd.to_numeric(df["DEPTH"], errors="coerce").dropna()
    if not valid_depth.empty:
        metadata["start_depth"] = float(valid_depth.min())
        metadata["stop_depth"] = float(valid_depth.max())
        if len(valid_depth) > 1:
            diffs = np.diff(np.sort(valid_depth.to_numpy(dtype=np.float64)))
            positive_diffs = diffs[diffs > 1e-8]
            if len(positive_diffs):
                metadata["step"] = float(np.median(positive_diffs))
    return df, metadata, std_units


def read_dlis_frame(
    file_path: Union[str, Path, bytes],
    logical_file_idx: int = 0,
    frame_name: Optional[str] = None,
    skip_array_channels: bool = True,
    target_depth_uom: str = "m",
    custom_mnemonic_map: Optional[Dict[str, str]] = None,
    filename: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, str]]:
    """Extract a DLIS frame's curves into a standardized DataFrame with unit and mnemonic normalization.

    Replaces DLIS absent/sentinel values (`-999.25`, etc.) with `NaN`, filters out multi-dimensional
    acoustic/image array channels when `skip_array_channels=True`, and standardizes units and mnemonics.

    Args:
        file_path (Union[str, Path, bytes]): File system path or raw bytes of the `.dlis` file.
        logical_file_idx (int): Zero-based index of the DLIS Logical File to read. Defaults to 0.
        frame_name (Optional[str]): Name of the DLIS frame to extract. Defaults to the first frame.
        skip_array_channels (bool): Whether to exclude multi-dimensional array channels. Defaults to True.
        target_depth_uom (str): Target depth unit (`'m'` or `'ft'`). Defaults to `'m'`.
        custom_mnemonic_map (Optional[Dict[str, str]]): Optional user-specified raw-to-target mnemonic overrides.
        filename (Optional[str]): Optional original filename for fallback well naming.

    Returns:
        Tuple[pd.DataFrame, Dict[str, Any], Dict[str, str]]:
            - Standardized curve DataFrame including `WELL_NAME`, `UWI`, and `DEPTH`.
            - Extracted well header metadata dictionary.
            - Dictionary mapping standardized curve mnemonics to their units.
    """
    import tempfile

    from dlisio import dlis

    tmp_path: Optional[Path] = None
    if isinstance(file_path, bytes):
        tf = tempfile.NamedTemporaryFile(delete=False, suffix=".dlis")
        tf.write(file_path)
        tf.close()
        tmp_path = Path(tf.name)
        p = tmp_path
    else:
        p = Path(file_path)
    inspect_res = inspect_dlis(p, filename=filename)
    meta_dict = inspect_res["metadata"].model_dump()

    with dlis.load(str(p)) as logical_files:
        if logical_file_idx >= len(logical_files):
            logical_file_idx = 0
        lf = logical_files[logical_file_idx]
        frames = list(getattr(lf, "frames", []))
        if not frames:
            raise ValueError(f"No frames found in DLIS file {p.name}")

        target_frame = None
        if frame_name is not None:
            target_frame = next(
                (fr for fr in frames if str(fr.name) == str(frame_name)), None
            )
        if target_frame is None:
            target_frame = frames[0]

        raw_curves = target_frame.curves()
        ch_units: Dict[str, str] = {}
        scalar_cols: Dict[str, np.ndarray] = {}

        for ch in getattr(target_frame, "channels", []):
            ch_name = str(ch.name).strip()
            ch_unit = str(getattr(ch, "units", "") or "").strip()
            dim = list(getattr(ch, "dimension", [1]) or [1])
            is_array = len(dim) > 1 or (len(dim) == 1 and dim[0] > 1)
            if is_array and skip_array_channels:
                continue
            if ch_name in (raw_curves.dtype.names or ()):
                arr = np.asarray(raw_curves[ch_name])
                if arr.ndim == 1:
                    is_idx = ch_name.upper() in (
                        "DEPTH",
                        "DEPT",
                        str(target_frame.index).upper(),
                    )
                    arr_f = arr.astype(np.float64 if is_idx else np.float32)
                    for nv in SENTINEL_NULLS:
                        arr_f[np.isclose(arr_f, nv, atol=1e-3)] = np.nan
                    scalar_cols[ch_name] = arr_f
                    ch_units[ch_name] = ch_unit

        df = pd.DataFrame(scalar_cols)
        df, std_units, _ = standardize_curve_units(
            df,
            curve_units=ch_units,
            target_depth_uom=target_depth_uom,
            custom_mnemonic_map=custom_mnemonic_map,
        )
        if "WELL_NAME" not in df.columns:
            df.insert(
                0,
                "WELL_NAME",
                meta_dict.get("well_name")
                or (Path(filename).stem if filename else p.stem),
            )
        if meta_dict.get("uwi") and "UWI" not in df.columns:
            df.insert(0, "UWI", meta_dict["uwi"])

    if tmp_path is not None and tmp_path.exists():
        try:
            tmp_path.unlink()
        except Exception:
            pass

    return df, meta_dict, std_units
