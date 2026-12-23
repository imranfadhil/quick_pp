import hashlib
import io
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sqlalchemy import bindparam, delete, select, text
from sqlalchemy.orm import Session, selectinload

import quick_pp.las_handler as las
from quick_pp import logger
from quick_pp.config import Config
from quick_pp.database.models import (
    PERFORATION_TEST_COLUMNS,
)
from quick_pp.database.models import (
    CapillaryPressure as ORMCapillaryPressure,
)
from quick_pp.database.models import (
    CoreMeasurement as ORMCoreMeasurement,
)
from quick_pp.database.models import (
    CoreSample as ORMCoreSample,
)
from quick_pp.database.models import (
    Curve as ORMCurve,
)
from quick_pp.database.models import (
    CurveData as ORMCurveData,
)
from quick_pp.database.models import (
    ElectricalZone as ORMElectricalZone,
)
from quick_pp.database.models import (
    FluidContact as ORMFluidContact,
)
from quick_pp.database.models import (
    FluidSystem as ORMFluidSystem,
)
from quick_pp.database.models import (
    FormationTop as ORMFormationTop,
)
from quick_pp.database.models import (
    HoleSection as ORMHoleSection,
)
from quick_pp.database.models import (
    MudGasPeak as ORMMudGasPeak,
)
from quick_pp.database.models import (
    Perforation as ORMPerforation,
)
from quick_pp.database.models import (
    PressureTest as ORMPressureTest,
)
from quick_pp.database.models import (
    Project as ORMProject,
)
from quick_pp.database.models import (
    RelativePermeability as ORMRelativePermeability,
)
from quick_pp.database.models import (
    RelpermConditions as ORMRelpermConditions,
)
from quick_pp.database.models import (
    Well as ORMWell,
)
from quick_pp.database.models import (
    WellSurvey as ORMWellSurvey,
)
from quick_pp.fpt_remarks import QC_SOURCE_MANUAL, resolve_auto_qc

# curve_data.value_numeric is REAL (float4). PostgreSQL rejects values that
# underflow to zero or overflow to infinity in float4 ("out of range for type real").
_FLOAT4_TINY = float(np.finfo(np.float32).tiny)  # ~1.175e-38, smallest normal float4
_FLOAT4_MAX = float(np.finfo(np.float32).max)  # ~3.403e38


def _sanitize_float4(vals: np.ndarray, mnemonic: str = "") -> np.ndarray:
    """Make a float64 array safe for a float4 (REAL) column.

    Magnitudes below the smallest normal float4 are flushed to 0.0 and
    magnitudes above the float4 max become NaN (so they are skipped as nulls).
    """
    vals = np.asarray(vals, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        abs_vals = np.abs(vals)
        tiny_mask = (abs_vals < _FLOAT4_TINY) & (vals != 0.0)
        huge_mask = abs_vals > _FLOAT4_MAX
    n_tiny = int(tiny_mask.sum())
    n_huge = int(huge_mask.sum())
    if not (n_tiny or n_huge):
        return vals
    vals = vals.copy()
    if n_tiny:
        vals[tiny_mask] = 0.0
    if n_huge:
        vals[huge_mask] = np.nan
    logger.warning(
        f"Curve '{mnemonic}': {n_tiny} value(s) below float4 range flushed to 0, "
        f"{n_huge} value(s) above float4 range set to null before saving."
    )
    return vals


# Controlled vocabularies for formation pressure test (FPT) interpretation
FPT_FLUID_TYPES = ("GAS", "OIL", "WATER", "UNASSIGNED")
FPT_TEST_QUALITIES = ("VALID", "TIGHT", "SUPERCHARGED", "LOST_SEAL", "EXCLUDED")
_FPT_FLUID_ALIASES = {
    "G": "GAS",
    "GAS": "GAS",
    "CONDENSATE": "GAS",
    "O": "OIL",
    "OIL": "OIL",
    "W": "WATER",
    "WTR": "WATER",
    "WATER": "WATER",
    "AQUIFER": "WATER",
    "BRINE": "WATER",
}
_FPT_QUALITY_ALIASES = {
    "VALID": "VALID",
    "GOOD": "VALID",
    "OK": "VALID",
    "NORMAL": "VALID",
    "TIGHT": "TIGHT",
    "DRY": "TIGHT",
    "NO_SEAL": "LOST_SEAL",
    "LOST_SEAL": "LOST_SEAL",
    "LOSTSEAL": "LOST_SEAL",
    "SEAL_FAILURE": "LOST_SEAL",
    "SUPERCHARGED": "SUPERCHARGED",
    "SUPERCHARGE": "SUPERCHARGED",
    "SC": "SUPERCHARGED",
    "EXCLUDED": "EXCLUDED",
    "EXCLUDE": "EXCLUDED",
    "INVALID": "EXCLUDED",
    "BAD": "EXCLUDED",
}


class WellIdentityConflictError(ValueError):
    """Raised when a project UWI is submitted for a differently named well."""

    def __init__(
        self, project_id: int, uwi: str, existing_name: str, incoming_name: str
    ) -> None:
        super().__init__(
            f"UWI '{uwi}' already belongs to well '{existing_name}' in project "
            f"{project_id}, but the incoming well name is '{incoming_name}'. "
            "No data was imported. Correct the incoming well name or UWI and retry."
        )


def ensure_well_uwi_matches_name(
    project_id: int, well_name: str, uwi: str, existing_name: Optional[str]
) -> None:
    if existing_name is not None and existing_name != well_name:
        raise WellIdentityConflictError(project_id, uwi, existing_name, well_name)


def normalize_fpt_fluid_type(value: Any) -> str:
    """Normalize a fluid phase label to GAS / OIL / WATER / UNASSIGNED."""
    if value is None:
        return "UNASSIGNED"
    key = re.sub(r"[^A-Z_]", "", str(value).strip().upper().replace(" ", "_"))
    return _FPT_FLUID_ALIASES.get(key, "UNASSIGNED")


def normalize_fpt_test_quality(value: Any) -> str:
    """Normalize a pre-test quality flag to VALID / TIGHT / SUPERCHARGED / LOST_SEAL / EXCLUDED."""
    if value is None:
        return "VALID"
    key = re.sub(
        r"[^A-Z_]", "", str(value).strip().upper().replace(" ", "_").replace("-", "_")
    )
    if not key:
        return "VALID"
    return _FPT_QUALITY_ALIASES.get(key, "VALID")


class Project(object):
    def __init__(
        self,
        db_session: Session,
        project_id: Optional[int] = None,
        name: str = "",
        description: str = "",
        created_by_user_id: Optional[int] = None,
    ):
        """Initializes or loads a Project.

        If a `project_id` is provided, it loads an existing project from the database.
        If a `name` is provided, it first checks if a project with that name already
        exists and loads it. If not, it creates a new project instance.

        At least one of `project_id` or `name` must be provided.

        Args:
            db_session (Session): The SQLAlchemy session for database interaction.
            project_id (Optional[int]): The ID of an existing project to load.
            name (str): The name of the project to load or create.
            description (str): A description for a new project.
            created_by_user_id (Optional[int]): The ID of the user creating the project.

        Raises:
            ValueError: If the project_id is not found, or if neither project_id nor name is provided.
        """
        self.db_session = db_session
        self._orm_project: Optional[ORMProject] = None

        if project_id:
            self._orm_project = self.db_session.get(ORMProject, project_id)
            if not self._orm_project:
                raise ValueError(f"Project with ID {project_id} not found.")
            logger.info(f"Project '{self.name}' loaded from DB.")
        elif name:
            # Check if a project with this name already exists
            existing_project = self.db_session.scalar(
                select(ORMProject).filter_by(name=name)
            )
            if existing_project:
                self._orm_project = existing_project
                logger.info(f"Project '{name}' already exists, loaded from DB.")
            else:
                self._orm_project = ORMProject(
                    name=name, description=description, created_by=created_by_user_id
                )
                self.db_session.add(self._orm_project)
                self.db_session.flush()
                logger.info(f"New project '{name}' initialized and added to session.")
        else:
            raise ValueError(
                "Either project_id or name must be provided to initialize a Project."
            )

        # Ensure output path exists for exports (not persisted in DB)
        self.output_path = os.path.join("data", "04_project", self.name, "outputs")
        os.makedirs(self.output_path, exist_ok=True)

    @property
    def project_id(self) -> int:
        return self._orm_project.project_id

    @property
    def name(self) -> str:
        return self._orm_project.name

    @name.setter
    def name(self, value: str):
        self._orm_project.name = value

    @property
    def description(self) -> Optional[str]:
        return self._orm_project.description

    @description.setter
    def description(self, value: Optional[str]):
        self._orm_project.description = value

    def save(self):
        """Persists the project and its associated wells/curves to the database."""
        self.db_session.add(self._orm_project)
        logger.info(f"Project '{self.name}' saved to database.")

    @classmethod
    def load(cls, db_session: Session, project_id: int):
        """Loads a project from the database by its ID.

        Args:
            db_session (Session): The SQLAlchemy session for database interaction.
            project_id (int): The ID of the project to load.

        Returns:
            Project: An instance of the loaded Project.
        """
        return cls(db_session=db_session, project_id=project_id)

    def read_las(
        self,
        file_paths: List[str],
        depth_uom: Optional[str] = None,
        max_workers: int = 4,
    ):
        """Reads one or more LAS files and adds or updates wells in the project.

        Optimized version that:
        - Parses LAS files in parallel using thread pool
        - Batches database lookups to avoid N+1 queries
        - Single flush operation at the end

        For each file, it checks if a well with the same name already exists in the
        project. If it does, the existing well's data is updated using the
        `update_data_from_las_parse` method (full replacement). If not, a new well
        is created and added to the project.

        Args:
            file_paths (List[str]): A list of file paths to the LAS files.
            depth_uom (Optional[str]): The unit of measurement for depth to be used if not
                                       specified in the LAS file.
            max_workers (int): Maximum number of threads for parallel file parsing. Defaults to 4.
        """
        logger.info(
            f"Reading {len(file_paths)} LAS files for project '{self.name}' (ID: {self.project_id})"
        )

        # Optimization 1: Parse LAS files in parallel
        def parse_las_file(file_path: str):
            """Parse a single LAS file and return parsed data."""
            try:
                logger.debug(f"Parsing LAS file: {file_path}")
                with open(file_path, "rb") as f:
                    well_data, header_data = las.read_las_files([f], depth_uom)
                well_name = las.get_wellname_from_header(header_data)
                uwi = las.get_uwi_from_header(header_data)
                header_data_dict = las._sanitize_json_value(header_data.to_dict())
                return {
                    "file_path": file_path,
                    "well_name": well_name,
                    "uwi": uwi,
                    "well_data": well_data,
                    "header_data": header_data,
                    "header_data_dict": header_data_dict,
                    "success": True,
                }
            except Exception as e:
                logger.error(f"Failed to parse LAS file {file_path}: {e}")
                return {"file_path": file_path, "success": False, "error": str(e)}

        parsed_files = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            ordered_futures = [executor.submit(parse_las_file, fp) for fp in file_paths]
            for future in ordered_futures:
                result = future.result()
                if result["success"]:
                    parsed_files.append(result)
                else:
                    logger.warning(
                        f"Skipping file {result['file_path']} due to parse error: {result.get('error')}"
                    )

        if not parsed_files:
            logger.warning("No LAS files were successfully parsed.")
            return {
                "processed_files": 0,
                "new_wells": [],
                "updated_wells": [],
            }

        existing_project_wells = (
            self.db_session.execute(
                select(ORMWell).filter_by(project_id=self.project_id)
            )
            .scalars()
            .all()
        )
        existing_names_by_uwi = {well.uwi: well.name for well in existing_project_wells}
        incoming_names_by_uwi: Dict[str, str] = {}
        for parsed in parsed_files:
            well_name = parsed["well_name"]
            uwi = str(parsed.get("uwi") or well_name)
            ensure_well_uwi_matches_name(
                self.project_id,
                well_name,
                uwi,
                existing_names_by_uwi.get(uwi),
            )
            ensure_well_uwi_matches_name(
                self.project_id,
                well_name,
                uwi,
                incoming_names_by_uwi.get(uwi),
            )
            incoming_names_by_uwi[uwi] = well_name

        # Optimization 2: Batch fetch all existing wells for this project
        well_names = list(dict.fromkeys(pf["well_name"] for pf in parsed_files))
        existing_wells = (
            self.db_session.execute(
                select(ORMWell).filter(
                    ORMWell.project_id == self.project_id, ORMWell.name.in_(well_names)
                )
            )
            .scalars()
            .all()
        )

        # Create lookup dictionary for O(1) access
        wells_by_name = {well.name: well for well in existing_wells}

        # Optimization 3: Process all files and batch database operations
        new_wells = []
        for parsed in parsed_files:
            well_name = parsed["well_name"]
            existing_well = wells_by_name.get(well_name)

            if existing_well:
                logger.warning(
                    f"Well '{well_name}' already exists in project '{self.name}'. Merging curves."
                )
                well_obj = Well(self.db_session, well_id=existing_well.well_id)
                well_obj.update_data_from_las_parse(
                    parsed["well_data"], parsed["header_data"]
                )
            else:
                logger.debug(
                    f"Creating new well '{well_name}' in project '{self.name}'"
                )
                well_obj = Well(
                    self.db_session,
                    project_id=self.project_id,
                    name=well_name,
                    uwi=parsed["uwi"],
                    header_data=parsed["header_data_dict"],
                    depth_uom=depth_uom,
                )
                self.db_session.add(well_obj._orm_well)
                self.db_session.flush()
                well_obj.update_data_from_las_parse(
                    parsed["well_data"], parsed["header_data"]
                )
                wells_by_name[well_name] = well_obj._orm_well
                new_wells.append(well_name)

            logger.debug(f"Processed well '{well_obj.name}' for project '{self.name}'.")

            # Auto-seed a default hole section from LAS metadata if the well has none yet
            try:
                if well_obj.get_hole_sections().empty:
                    extracted_meta = las.extract_las_metadata(
                        parsed["header_data_dict"], fallback_well_name=well_name
                    )
                    seeded_sec = las.build_default_hole_section_from_metadata(
                        extracted_meta,
                        df=parsed["well_data"],
                        depth_uom=depth_uom or well_obj.depth_uom,
                    )
                    if seeded_sec:
                        well_obj.add_hole_sections([seeded_sec])
            except Exception as hs_exc:
                logger.debug(
                    f"Skipping default hole section auto-seed for well '{well_name}': {hs_exc}"
                )

        # Optimization 4: Single flush for all wells at the end
        processed_count = len(parsed_files)
        if new_wells or parsed_files:
            self.db_session.flush()
            logger.info(
                f"Successfully processed {processed_count} LAS files "
                f"({len(new_wells)} new wells, {processed_count - len(new_wells)} updated)"
            )

        return {
            "processed_files": processed_count,
            "new_wells": new_wells,
            "updated_wells": processed_count - len(new_wells),
        }

    def read_dataframe(
        self,
        dataframes: Union[pd.DataFrame, List[pd.DataFrame]],
        well_name_column: str = "WELL_NAME",
        depth_column: str = "DEPTH",
        depth_uom: Optional[str] = None,
    ):
        """Reads one or more pandas DataFrames and adds or updates wells in the project.

        This method processes DataFrames similar to `read_las`, with the following behavior:
        - For each well found in the DataFrame(s), it checks if a well with that name
          already exists in the project.
        - If a well exists, its data is updated using the `Well.update_data` method
          (upsert logic - partial replacement).
        - If a well doesn't exist, a new well is created and the data is added.

        Args:
            dataframes (Union[pd.DataFrame, List[pd.DataFrame]]): A single DataFrame or
                list of DataFrames to read.
            well_name_column (str): The column name in the DataFrame(s) that identifies
                the well. Defaults to "WELL_NAME".
            depth_column (str): The column name that represents depth. Defaults to "DEPTH".
            depth_uom (Optional[str]): The unit of measurement for depth to be used if not
                already in the data.

        Returns:
            Dict[str, Any]: A dictionary containing:
                - 'processed_dataframes': Number of DataFrames processed
                - 'new_wells': List of newly created well names
                - 'updated_wells': Number of wells that were updated
        """
        # Normalize input to a list of DataFrames
        if isinstance(dataframes, pd.DataFrame):
            dataframes = [dataframes]

        logger.info(
            f"Reading {len(dataframes)} DataFrame(s) for project '{self.name}' (ID: {self.project_id})"
        )

        # Collect all wells from all dataframes
        all_well_data = {}
        for df_idx, df in enumerate(dataframes):
            logger.debug(f"Processing DataFrame {df_idx + 1}/{len(dataframes)}")

            # Validate required columns
            if well_name_column not in df.columns:
                logger.error(
                    f"DataFrame {df_idx} missing required column '{well_name_column}'"
                )
                continue
            if depth_column not in df.columns:
                logger.error(
                    f"DataFrame {df_idx} missing required column '{depth_column}'"
                )
                continue

            # Group by well name and accumulate data
            for well_name, well_data in df.groupby(well_name_column):
                if well_name not in all_well_data:
                    all_well_data[well_name] = []
                all_well_data[well_name].append(well_data)

        if not all_well_data:
            logger.warning("No valid well data found in provided DataFrames.")
            return {
                "processed_dataframes": len(dataframes),
                "new_wells": [],
                "updated_wells": 0,
            }

        # Batch fetch all existing wells for this project
        well_names = list(all_well_data.keys())
        existing_wells = (
            self.db_session.execute(
                select(ORMWell).filter(
                    ORMWell.project_id == self.project_id, ORMWell.name.in_(well_names)
                )
            )
            .scalars()
            .all()
        )

        # Create lookup dictionary for O(1) access
        wells_by_name = {well.name: well for well in existing_wells}

        # Process all wells
        new_wells = []
        for well_name, well_dataframes in all_well_data.items():
            logger.debug(
                f"Processing well '{well_name}' with {len(well_dataframes)} DataFrame(s)"
            )

            # Concatenate multiple dataframes for the same well
            combined_well_data = pd.concat(
                well_dataframes, ignore_index=True
            ).drop_duplicates(subset=[depth_column], keep="last")

            existing_well = wells_by_name.get(well_name)

            if existing_well:
                logger.debug(
                    f"Updating existing well '{well_name}' in project '{self.name}'"
                )
                well_obj = Well(self.db_session, well_id=existing_well.well_id)
                well_obj.update_data(combined_well_data)
            else:
                logger.debug(
                    f"Creating new well '{well_name}' in project '{self.name}'"
                )
                well_obj = Well(
                    self.db_session,
                    project_id=self.project_id,
                    name=well_name,
                    uwi=well_name,
                    depth_uom=depth_uom,
                )
                well_obj.update_data(combined_well_data)
                self.db_session.add(well_obj._orm_well)
                new_wells.append(well_name)

            logger.debug(f"Processed well '{well_name}' for project '{self.name}'.")

        # Single flush for all wells at the end
        if new_wells or all_well_data:
            self.db_session.flush()
            logger.info(
                f"Successfully processed {len(dataframes)} DataFrame(s) "
                f"({len(new_wells)} new wells, {len(all_well_data) - len(new_wells)} updated)"
            )

        return {
            "processed_dataframes": len(dataframes),
            "new_wells": new_wells,
            "updated_wells": len(all_well_data) - len(new_wells),
        }

    def update_data(
        self,
        data: pd.DataFrame,
        group_by: str = "WELL_NAME",
        well_configs: Optional[dict] = None,
        clear_nulls: bool = False,
    ):
        """Updates data for multiple wells in the project from a single DataFrame.

        The input DataFrame is grouped by the `group_by` column (typically 'WELL_NAME').
        For each group, it finds the corresponding well in the project and updates its
        data using the `Well.update_data` method (upsert logic).

        Args:
            data (pd.DataFrame): A DataFrame containing the data for multiple wells.
            group_by (str): The column name to group the DataFrame by. Defaults to "WELL_NAME".
            well_configs (Optional[dict]): A dictionary where keys are well names and values
                                           are configuration dictionaries to apply.
            clear_nulls (bool): Remove existing values at explicitly supplied null depths.
        """
        logger.info(
            f"Updating project data with {len(data)} records, grouped by {group_by}"
        )

        # Optimization 1: Batch fetch all wells at once to avoid N+1 queries
        well_names = data[group_by].unique().tolist()
        orm_wells = (
            self.db_session.execute(
                select(ORMWell).filter(
                    ORMWell.project_id == self.project_id, ORMWell.name.in_(well_names)
                )
            )
            .scalars()
            .all()
        )

        # Create a lookup dictionary for O(1) access
        wells_by_name = {well.name: well for well in orm_wells}

        # Optimization 2: Process all wells, but only flush/commit once at the end
        for well_name, well_data in data.groupby(group_by):
            logger.debug(f"Processing well: {well_name} with {len(well_data)} records")
            orm_well = wells_by_name.get(well_name)

            if orm_well:
                well_obj = Well(self.db_session, well_id=orm_well.well_id)
                well_obj.update_data(well_data, clear_nulls=clear_nulls)
                if well_configs is not None:
                    well_obj.update_config(well_configs.get(well_name, {}))
                # Don't call save() here - will flush once at the end
                self.db_session.add(well_obj._orm_well)
            else:
                logger.warning(
                    f"Well '{well_name}' not found in project '{self.name}'. Skipping update."
                )

        # Optimization 3: Single flush for all wells
        self.db_session.flush()
        logger.info(f"Successfully updated {len(wells_by_name)} wells")

    def update_ancillary_data(self, data: Dict[str, Dict[str, List[Dict[str, Any]]]]):
        """Updates ancillary data for multiple wells in the project.

        This method iterates through a dictionary where each key is a well name.
        The value for each well is another dictionary containing the ancillary data
        to be updated, keyed by data type (e.g., 'formation_tops').

        Args:
            data (Dict[str, Dict[str, List[Dict[str, Any]]]]):
                A dictionary where keys are well names. The values are dictionaries
                where keys are the type of ancillary data ('formation_tops',
                'fluid_contacts', 'pressure_tests', 'core_data') and values are
                the data in the format expected by the corresponding 'add_*'
                methods in the Well class.

        Example:
            project.update_ancillary_data({
                "Well-A": {
                    "formation_tops": [{"name": "Top-1", "depth": 1000}],
                    "pressure_tests": [{"depth": 1050, "pressure": 2500}]
                },
                "Well-B": {
                    "fluid_contacts": [{"name": "GOC", "depth": 2100}]
                }
            })
        """
        logger.info(f"Updating ancillary data for {len(data)} wells.")
        for well_name, ancillary_data in data.items():
            logger.debug(f"Processing ancillary data for well: {well_name}")
            try:
                well_obj = self.get_well(well_name)
            except ValueError:
                logger.warning(
                    f"Well '{well_name}' not found in project '{self.name}'. Skipping ancillary data update."
                )
                continue

            if "formation_tops" in ancillary_data:
                well_obj.add_formation_tops(ancillary_data["formation_tops"])
            if "fluid_contacts" in ancillary_data:
                well_obj.add_fluid_contacts(ancillary_data["fluid_contacts"])
            if "pressure_tests" in ancillary_data:
                well_obj.add_pressure_tests(ancillary_data["pressure_tests"])
            if "well_surveys" in ancillary_data:
                well_obj.add_well_surveys(ancillary_data["well_surveys"])
            if "perforations" in ancillary_data:
                well_obj.add_perforations(ancillary_data["perforations"])
            if "hole_sections" in ancillary_data:
                well_obj.add_hole_sections(ancillary_data["hole_sections"])
            if "mud_gas_peaks" in ancillary_data:
                well_obj.add_mud_gas_peaks(ancillary_data["mud_gas_peaks"])
            if "core_data" in ancillary_data:
                for core_sample_data in ancillary_data["core_data"]:
                    well_obj.add_core_sample_with_measurements(**core_sample_data)

            # Persist the changes for the well
            well_obj.save()

        logger.info("Ancillary data update process completed.")

    def get_all_data(self) -> pd.DataFrame:
        """Retrieves all data from all wells in the project into a single DataFrame.

        Returns:
            pd.DataFrame: A concatenated DataFrame containing data from all wells,
                          or an empty DataFrame if the project has no data.
        """
        logger.debug(f"Retrieving all data from project '{self.name}'")
        all_wells_data = []
        for orm_well in self._orm_project.wells:
            well_obj = Well(self.db_session, well_id=orm_well.well_id)
            all_wells_data.append(well_obj.get_data())

        if all_wells_data:
            combined_data = pd.concat(all_wells_data, ignore_index=True)
            logger.debug(f"Total data retrieved: {len(combined_data)} records")
            return combined_data
        logger.debug("No data found for this project.")
        return pd.DataFrame()

    def get_well_names(self) -> List[str]:
        """Retrieves a list of all well names in the project.

        Returns:
            List[str]: A list of well names.
        """
        well_names = [well.name for well in self._orm_project.wells]
        logger.debug(f"Retrieving well names: {well_names}")
        return well_names

    def _find_orm_well(self, well_name: str) -> Optional[ORMWell]:
        """Find ORMWell by exact name, with fallback to canonical delimiter-insensitive matching."""
        if not well_name:
            return None
        orm_well = self.db_session.scalar(
            select(ORMWell).filter_by(project_id=self.project_id, name=well_name)
        )
        if orm_well:
            return orm_well
        import re

        target_tok = re.sub(
            r"(?<![0-9])0+([1-9])", r"\1", str(well_name).strip().lower()
        )
        target_tok = re.sub(r"[^a-z0-9]", "", target_tok)
        if not target_tok:
            return None
        for w in getattr(self._orm_project, "wells", []) or []:
            w_tok = re.sub(
                r"(?<![0-9])0+([1-9])", r"\1", str(w.name or "").strip().lower()
            )
            w_tok = re.sub(r"[^a-z0-9]", "", w_tok)
            if w_tok and w_tok == target_tok:
                return w
            uwi_tok = re.sub(
                r"(?<![0-9])0+([1-9])",
                r"\1",
                str(getattr(w, "uwi", "") or "").strip().lower(),
            )
            uwi_tok = re.sub(r"[^a-z0-9]", "", uwi_tok)
            if uwi_tok and uwi_tok == target_tok:
                return w
        return None

    def get_well_data(self, well_name: str) -> pd.DataFrame:
        """Retrieves all data for a specific well in the project.

        Args:
            well_name (str): The name of the well to retrieve data for.

        Returns:
            pd.DataFrame: A DataFrame containing the data for the specified well.

        Raises:
            ValueError: If the well is not found in the project.
        """
        logger.debug(f"Retrieving data for well: {well_name} in project '{self.name}'")
        orm_well = self._find_orm_well(well_name)
        if orm_well:
            well_obj = Well(self.db_session, well_id=orm_well.well_id)
            return well_obj.get_data()
        raise ValueError(f"Well '{well_name}' not found in project '{self.name}'.")

    def get_well_data_optimized(
        self, well_name: str, columns: Optional[Sequence[str]] = None
    ) -> pd.DataFrame:
        """Optimized version of get_well_data using Parquet read-through + raw SQL.

        Args:
            well_name (str): The name of the well to retrieve data for.
            columns (Optional[Sequence[str]]): Optional curve mnemonic subset for
                selective column pushdown (``DEPTH`` and ``WELL_NAME`` are always included).

        Returns:
            pd.DataFrame: A DataFrame containing the data for the specified well.

        Raises:
            ValueError: If the well is not found in the project.
        """
        logger.debug(
            f"Retrieving data (optimized) for well: {well_name} in project '{self.name}'"
        )
        orm_well = self._find_orm_well(well_name)
        if orm_well:
            well_obj = Well(self.db_session, well_id=orm_well.well_id)
            return well_obj.get_data_optimized(columns=columns)
        raise ValueError(f"Well '{well_name}' not found in project '{self.name}'.")

    def get_well_ancillary_data(self, well_name: str) -> Dict[str, Any]:
        """Retrieves all ancillary (non-curve) data for a specific well.

        Args:
            well_name (str): The name of the well to retrieve ancillary data for.

        Returns:
            Dict[str, Any]: A dictionary containing ancillary data like formation
                            tops, core data, etc.

        Raises:
            ValueError: If the well is not found in the project.
        """
        logger.debug(
            f"Retrieving ancillary data for well: {well_name} in project '{self.name}'"
        )
        orm_well = self._find_orm_well(well_name)
        if orm_well:
            well_obj = Well(self.db_session, well_id=orm_well.well_id)
            return well_obj.get_ancillary_data()
        raise ValueError(f"Well '{well_name}' not found in project '{self.name}'.")

    # ------------------------------------------------------------------
    # Project-level fluid systems (one row per pressure system)
    # ------------------------------------------------------------------
    FLUID_SYSTEM_FIELDS = (
        "formation_water_salinity_ppm",
        "rw_ref",
        "rw_ref_temp_c",
        "salinity_source",
        "oil_api",
        "gor_scf_stb",
        "gas_sg",
    )
    FLUID_SYSTEM_STR_FIELDS = ("salinity_source",)

    def get_fluid_systems(self, include_tops_systems: bool = True) -> pd.DataFrame:
        """Returns fluid properties per pressure system.

        Args:
            include_tops_systems: When True, pressure system names used by any
                well's formation tops but without a stored row are appended with
                empty properties (not persisted), so existing projects show every
                system without a data migration.
        """
        cols = ["name", *self.FLUID_SYSTEM_FIELDS]
        rows = self.db_session.scalars(
            select(ORMFluidSystem).filter_by(project_id=self.project_id)
        ).all()
        data = [
            {"name": r.name, **{f: getattr(r, f) for f in self.FLUID_SYSTEM_FIELDS}}
            for r in rows
        ]
        if include_tops_systems:
            known = {str(d["name"]).strip().lower() for d in data}
            tops_systems = self.db_session.scalars(
                select(ORMFormationTop.pressure_system)
                .join(ORMWell, ORMWell.well_id == ORMFormationTop.well_id)
                .where(
                    ORMWell.project_id == self.project_id,
                    ORMFormationTop.pressure_system.is_not(None),
                )
                .distinct()
            ).all()
            for s in sorted({str(x).strip() for x in tops_systems if str(x).strip()}):
                if s.lower() not in known:
                    known.add(s.lower())
                    data.append({"name": s, **dict.fromkeys(self.FLUID_SYSTEM_FIELDS)})
        if not data:
            return pd.DataFrame(columns=cols)
        return (
            pd.DataFrame(data, columns=cols)
            .sort_values(by="name", key=lambda s: s.str.lower())
            .reset_index(drop=True)
        )

    def add_fluid_systems(self, systems: List[Dict[str, Any]], replace: bool = False):
        """Adds or updates fluid systems keyed by (case-insensitive) name.

        Args:
            systems: Dicts with ``name`` plus any of ``FLUID_SYSTEM_FIELDS``.
            replace: If True, deletes all existing fluid systems for the project first.
        """

        def _opt_float(val: Any) -> Optional[float]:
            if val is None or (isinstance(val, str) and not val.strip()):
                return None
            try:
                f = float(val)
            except (TypeError, ValueError):
                return None
            return f if np.isfinite(f) else None

        def _opt_str(val: Any) -> Optional[str]:
            if val is None:
                return None
            s = str(val).strip()
            if not s or s.lower() in ("nan", "none", "null"):
                return None
            return s[:50]

        parsed: Dict[str, Dict[str, Any]] = {}
        for item in systems or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("pressure_system") or "").strip()
            if not name or name.lower() in ("nan", "none", "null"):
                continue
            parsed[name.lower()] = {
                "name": name,
                **{
                    f: (
                        _opt_str(item.get(f))
                        if f in self.FLUID_SYSTEM_STR_FIELDS
                        else _opt_float(item.get(f))
                    )
                    for f in self.FLUID_SYSTEM_FIELDS
                },
            }

        if replace:
            self.db_session.query(ORMFluidSystem).filter_by(
                project_id=self.project_id
            ).delete(synchronize_session="fetch")
            self.db_session.flush()
            existing: Dict[str, ORMFluidSystem] = {}
        else:
            existing = {
                str(r.name).strip().lower(): r
                for r in self.db_session.scalars(
                    select(ORMFluidSystem).filter_by(project_id=self.project_id)
                ).all()
            }

        for key, vals in parsed.items():
            row = existing.get(key)
            if row is None:
                self.db_session.add(
                    ORMFluidSystem(
                        project_id=self.project_id,
                        name=vals["name"],
                        **{f: vals[f] for f in self.FLUID_SYSTEM_FIELDS},
                    )
                )
            else:
                row.name = vals["name"]
                for f in self.FLUID_SYSTEM_FIELDS:
                    setattr(row, f, vals[f])
        self.db_session.flush()

    def delete_fluid_system(self, name: str) -> bool:
        """Deletes a stored fluid system row by name. Returns True if a row existed."""
        row = self.db_session.scalar(
            select(ORMFluidSystem).filter_by(project_id=self.project_id, name=name)
        )
        if row is None:
            return False
        self.db_session.delete(row)
        self.db_session.flush()
        return True

    ELECTRICAL_ZONE_NUMERIC_FIELDS = (
        "a",
        "m",
        "m_slope",
        "m_intercept",
        "n",
        "net_stress_psi",
    )
    ELECTRICAL_ZONE_STR_FIELDS = (
        "m_mode",
        "m_source",
        "n_source",
        "exponent_basis",
        "wettability",
        "remarks",
    )
    ELECTRICAL_ZONE_FIELDS = (
        "a",
        "m_mode",
        "m",
        "m_slope",
        "m_intercept",
        "n",
        "m_source",
        "n_source",
        "exponent_basis",
        "wettability",
        "net_stress_psi",
        "remarks",
    )

    def get_electrical_zones(self, include_tops_zones: bool = True) -> pd.DataFrame:
        """Returns project-level electrical rock properties per stratigraphic zone.

        Args:
            include_tops_zones: When True, zone names present on any well's formation
                tops that lack a stored row are appended with empty properties (not
                persisted), so existing projects show every zone automatically.
        """
        cols = ["zone_name", *self.ELECTRICAL_ZONE_FIELDS]
        rows = self.db_session.scalars(
            select(ORMElectricalZone).filter_by(project_id=self.project_id)
        ).all()
        data = [
            {
                "zone_name": r.zone_name,
                **{f: getattr(r, f) for f in self.ELECTRICAL_ZONE_FIELDS},
            }
            for r in rows
        ]
        if include_tops_zones:
            known = {str(d["zone_name"]).strip().lower() for d in data}
            tops_zones = self.db_session.scalars(
                select(ORMFormationTop.name)
                .join(ORMWell, ORMWell.well_id == ORMFormationTop.well_id)
                .where(
                    ORMWell.project_id == self.project_id,
                    ORMFormationTop.name.is_not(None),
                )
                .distinct()
            ).all()
            for z in sorted({str(x).strip() for x in tops_zones if str(x).strip()}):
                if z.lower() not in known:
                    known.add(z.lower())
                    data.append(
                        {"zone_name": z, **dict.fromkeys(self.ELECTRICAL_ZONE_FIELDS)}
                    )
        if not data:
            return pd.DataFrame(columns=cols)
        return (
            pd.DataFrame(data, columns=cols)
            .sort_values(by="zone_name", key=lambda s: s.str.lower())
            .reset_index(drop=True)
        )

    def add_electrical_zones(self, zones: List[Dict[str, Any]], replace: bool = False):
        """Adds or updates electrical zone parameters keyed by (case-insensitive) zone_name.

        Empty/all-null rows are skipped (and deleted if they existed under replace=True)
        so unset zones stay sparse and inherit well fallback parameters.
        """

        def _opt_float(val: Any) -> Optional[float]:
            if val is None or (isinstance(val, str) and not val.strip()):
                return None
            try:
                f = float(val)
            except (TypeError, ValueError):
                return None
            return f if np.isfinite(f) else None

        def _opt_str(val: Any, max_len: int = 50) -> Optional[str]:
            if val is None:
                return None
            s = str(val).strip()
            if not s or s.lower() in ("nan", "none", "null"):
                return None
            return s[:max_len] if max_len > 0 else s

        parsed: Dict[str, Dict[str, Any]] = {}
        for item in zones or []:
            if not isinstance(item, dict):
                continue
            zname = str(
                item.get("zone_name") or item.get("zone") or item.get("name") or ""
            ).strip()
            if not zname or zname.lower() in ("nan", "none", "null"):
                continue
            vals: Dict[str, Any] = {}
            for f in self.ELECTRICAL_ZONE_FIELDS:
                if f in self.ELECTRICAL_ZONE_STR_FIELDS:
                    vals[f] = _opt_str(item.get(f), max_len=0 if f == "remarks" else 50)
                else:
                    vals[f] = _opt_float(item.get(f))
            # Persist only rows that actually specify at least one property
            if not any(v is not None for v in vals.values()):
                continue
            parsed[zname.lower()] = {"zone_name": zname, **vals}

        if replace:
            self.db_session.query(ORMElectricalZone).filter_by(
                project_id=self.project_id
            ).delete(synchronize_session="fetch")
            self.db_session.flush()
            existing: Dict[str, ORMElectricalZone] = {}
        else:
            existing = {
                str(r.zone_name).strip().lower(): r
                for r in self.db_session.scalars(
                    select(ORMElectricalZone).filter_by(project_id=self.project_id)
                ).all()
            }

        for key, vals in parsed.items():
            row = existing.get(key)
            if row is None:
                self.db_session.add(
                    ORMElectricalZone(
                        project_id=self.project_id,
                        zone_name=vals["zone_name"],
                        **{f: vals[f] for f in self.ELECTRICAL_ZONE_FIELDS},
                    )
                )
            else:
                row.zone_name = vals["zone_name"]
                for f in self.ELECTRICAL_ZONE_FIELDS:
                    setattr(row, f, vals[f])
        self.db_session.flush()

    def delete_electrical_zone(self, zone_name: str) -> bool:
        """Deletes a stored electrical zone row by name (case-insensitive fallback)."""
        row = self.db_session.scalar(
            select(ORMElectricalZone).filter_by(
                project_id=self.project_id, zone_name=zone_name
            )
        )
        if row is None:
            target = str(zone_name or "").strip().lower()
            all_rows = self.db_session.scalars(
                select(ORMElectricalZone).filter_by(project_id=self.project_id)
            ).all()
            row = next(
                (r for r in all_rows if str(r.zone_name).strip().lower() == target),
                None,
            )
        if row is None:
            return False
        self.db_session.delete(row)
        self.db_session.flush()
        return True

    def get_well(self, well_name: str) -> "Well":
        """Retrieves a Well object for a specific well in the project.

        Args:
            well_name (str): The name of the well to retrieve.

        Returns:
            Well: An instance of the Well class for the specified well.

        Raises:
            ValueError: If the well is not found in the project.
        """
        logger.debug(f"Loading well object: {well_name} in project '{self.name}'")
        orm_well = self._find_orm_well(well_name)
        if orm_well:
            return Well(self.db_session, well_id=orm_well.well_id)
        raise ValueError(f"Well '{well_name}' not found in project '{self.name}'.")

    def export_all_to_parquet(self, folder: Optional[str] = None):
        """Exports all project data to a single Parquet file.

        Args:
            folder (Optional[str]): The directory to save the file in. Defaults to the
                                    project's output path.
        """
        folder = folder or self.output_path
        path = os.path.join(self.output_path, f"{self.name}.parquet")
        logger.info(f"Exporting all project data to parquet: {path}")
        data = self.get_all_data()
        data.to_parquet(path)
        logger.debug(f"Exported {len(data)} records to parquet file")

    def export_all_to_las(self, folder: Optional[str] = None):
        """Exports each well in the project to a separate LAS file.

        Args:
            folder (Optional[str]): The directory to save the files in. Defaults to the
                                    project's output path.
        """
        folder = folder or self.output_path
        os.makedirs(folder, exist_ok=True)
        logger.info("Exporting all project data to LAS files")
        for orm_well in self._orm_project.wells:
            well_obj = Well(self.db_session, well_id=orm_well.well_id)
            well_obj.export_to_las(folder=folder)

    def export_handover_package(
        self,
        output_zip_path: Optional[str] = None,
        well_names: Optional[List[str]] = None,
        include_las: bool = True,
        include_excel: bool = True,
    ) -> str:
        """Exports a complete Techlog/Geolog/IP/Petrel Petrophysical Handover Package (.zip).

        Includes evaluated LAS 2.0 logs (with `~Parameter` CPI settings), multi-well
        formation tops, fluid contacts, deviation surveys, discrete core RCA point
        tables & LAS point-sets, pressure tests, SCAL capillary pressure & relative
        permeability tables, Eclipse SWOF deck, PRMS/SEC zonal reservoir summary,
        master Excel workbook, and Techlog/Geolog auto-import scripts.

        Args:
            output_zip_path (Optional[str]): Path to write the `.zip` archive.
                Defaults to `<project.output_path>/<project.name>_Handover.zip`.
            well_names (Optional[List[str]]): Optional subset of well names to include.
            include_las (bool): Whether to include LAS 2.0 files. Defaults to True.
            include_excel (bool): Whether to include the Master `.xlsx` workbook. Defaults to True.

        Returns:
            str: Path to the generated `.zip` handover package.
        """
        from quick_pp.handover import (
            _sanitize_name,
            build_handover_archive_bytes,
            collect_well_handover_dict,
        )

        allowed = {str(w).strip() for w in well_names} if well_names else None
        wells_bundle = []
        for orm_well in self._orm_project.wells:
            if allowed and orm_well.name not in allowed:
                continue
            well_obj = Well(self.db_session, well_id=orm_well.well_id)
            wells_bundle.append(collect_well_handover_dict(well_obj))

        proj_cfg = dict(getattr(self._orm_project, "config_data", None) or {})
        zip_bytes = build_handover_archive_bytes(
            project_name=self.name,
            project_description=self.description or "",
            wells_bundle=wells_bundle,
            include_las=include_las,
            include_excel=include_excel,
            project_config=proj_cfg,
            fluid_systems=self.get_fluid_systems(include_tops_systems=False),
            electrical_zones=self.get_electrical_zones(include_tops_zones=False),
        )
        if not output_zip_path:
            os.makedirs(self.output_path, exist_ok=True)
            output_zip_path = os.path.join(
                self.output_path, f"{_sanitize_name(self.name)}_Handover.zip"
            )
        else:
            parent_dir = os.path.dirname(os.path.abspath(output_zip_path))
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)

        with open(output_zip_path, "wb") as f:
            f.write(zip_bytes)
        logger.info(
            f"Exported project handover package ({len(wells_bundle)} wells) to {output_zip_path}"
        )
        return output_zip_path

    def __str__(self):
        return f"Project: {self.name} (ID: {self.project_id}) - {self.description}"


class WellConfig(object):
    """
    A configuration object for a well, holding parameters for petrophysical calculations.
    Provides default values which can be updated from a dictionary.
    """

    litho_model: str = "ssc"
    dry_sand_point: tuple = Config.SSC_ENDPOINTS["DRY_SAND_POINT"]
    dry_silt_point: tuple = Config.SSC_ENDPOINTS["DRY_SILT_POINT"]
    dry_clay_point: tuple = Config.SSC_ENDPOINTS["DRY_CLAY_POINT"]
    wet_clay_point: tuple = Config.SSC_ENDPOINTS["WET_CLAY_POINT"]
    fluid_point: tuple = Config.SSC_ENDPOINTS["FLUID_POINT"]
    dry_calc_point: tuple = Config.CARB_NEU_DEN_ENDPOINTS["DRY_CALC_POINT"]
    dry_dolo_point: tuple = Config.CARB_NEU_DEN_ENDPOINTS["DRY_DOLO_POINT"]
    silt_line_angle: float = Config.SSC_ENDPOINTS["SILT_LINE_ANGLE"]
    sw_water_salinity: int = 6000
    sw_m: float = 2.0
    sw_n: float = 2.0
    hc_corr_angle: int = 50
    hc_buffer: float = 0.0
    ressum_cutoffs: dict = Config.RESSUM_CUTOFFS

    def update(self, config: dict):
        """Updates configuration attributes from a dictionary.

        Args:
            config (dict): A dictionary of configuration parameters to update.
        """
        logger.debug(f"Updating well config with {len(config)} parameters")
        for key, value in config.items():
            setattr(self, key, value)
        logger.debug(f"Updated config parameters: {list(config.keys())}")

    def __setattr__(self, name, value):
        # Allow modification of existing attributes and adding new ones if needed for flexibility
        # For persistence, only attributes defined in the ORM model's config_data will be saved.
        super().__setattr__(name, value)


class Well(object):
    def __init__(
        self,
        db_session: Session,
        well_id: Optional[int] = None,
        project_id: Optional[int] = None,
        name: str = "",
        uwi: str = "",
        header_data: Optional[Dict[str, Any]] = None,
        depth_uom: Optional[str] = None,
    ):
        """Initializes or loads a Well.

        If a `well_id` is provided, it loads an existing well from the database.
        If `project_id`, `name`, and `uwi` are provided, it loads a well by name
        within the project. If the UWI belongs to a differently named well in the
        same project, it raises `WellIdentityConflictError` rather than merging.

        At least one of `well_id` or (`project_id`, `name`, `uwi`) must be provided.

        Args:
            db_session (Session): The SQLAlchemy session for database interaction.
            well_id (Optional[int]): The ID of an existing well to load.
            project_id (Optional[int]): The ID of the project this well belongs to.
            name (str): The name of the well.
            uwi (str): The Unique Well Identifier.
            header_data (Optional[Dict[str, Any]]): A dictionary of header data for a new well.
            depth_uom (Optional[str]): The depth unit of measurement for a new well.

        Raises:
            ValueError: If the well_id is not found, or if required parameters are missing.
        """
        self.db_session = db_session
        self._orm_well: Optional[ORMWell] = None
        self._config_instance: WellConfig = WellConfig()

        if well_id:
            self._orm_well = self.db_session.get(ORMWell, well_id)
            if not self._orm_well:
                raise ValueError(f"Well with ID {well_id} not found.")
            self._load_config_from_orm()
            logger.info(f"Well '{self.name}' loaded from DB.")
        elif project_id or name or uwi:
            existing_well = None

            # Prefer match by project + name when both provided
            if project_id and name:
                existing_well = self.db_session.scalar(
                    select(ORMWell).filter_by(project_id=project_id, name=name)
                )

            # Next prefer match by project + uwi when provided
            if not existing_well and project_id and uwi:
                existing_well = self.db_session.scalar(
                    select(ORMWell).filter_by(project_id=project_id, uwi=uwi)
                )
                if existing_well:
                    ensure_well_uwi_matches_name(
                        project_id, name, uwi, existing_well.name
                    )

            # Lastly, check for global match by UWI only
            if not existing_well and uwi:
                global_match = self.db_session.scalar(
                    select(ORMWell).filter_by(uwi=uwi)
                )
                if global_match:
                    logger.warning(
                        "Found existing well with same UWI in a different project; "
                        "creating a separate well record for this project."
                    )

            if existing_well:
                self._orm_well = existing_well
                if depth_uom and not self._orm_well.depth_uom:
                    self._orm_well.depth_uom = depth_uom
                self._load_config_from_orm()
                logger.info(f"Well '{name}' (UWI: {uwi}) loaded from DB.")
            else:
                self._orm_well = ORMWell(
                    project_id=project_id,
                    name=name,
                    uwi=uwi,
                    header_data={} if header_data is None else header_data,
                    config_data=self._config_instance.__dict__,
                    depth_uom=depth_uom,
                )
                self.db_session.add(self._orm_well)
                self.db_session.flush()
                logger.info(
                    f"New well '{name}' (UWI: {uwi}) initialized and added to session."
                )
        else:
            raise ValueError(
                "Either well_id or (project_id, name, uwi) must be provided to initialize a Well."
            )

        # Output path for exports (not persisted in DB)
        self.output_path = os.path.join(
            "data", "04_project", self._orm_well.project.name, "outputs"
        )
        os.makedirs(self.output_path, exist_ok=True)

    @property
    def well_id(self) -> int:
        return self._orm_well.well_id

    @property
    def name(self) -> str:
        return self._orm_well.name

    @name.setter
    def name(self, value: str):
        self._orm_well.name = value

    @property
    def uwi(self) -> str:
        return self._orm_well.uwi

    @uwi.setter
    def uwi(self, value: str):
        self._orm_well.uwi = value

    @property
    def depth_uom(self) -> Optional[str]:
        return self._orm_well.depth_uom if self._orm_well else None

    @depth_uom.setter
    def depth_uom(self, value: Optional[str]):
        if self._orm_well is not None:
            self._orm_well.depth_uom = value

    @property
    def header_data(self) -> Dict[str, Any]:
        return self._orm_well.header_data

    @header_data.setter
    def header_data(self, value: Dict[str, Any]):
        self._orm_well.header_data = value

    @property
    def config(self) -> WellConfig:
        return self._config_instance

    def _load_config_from_orm(self):
        """Loads config from ORM model's JSON into the WellConfig instance."""
        if self._orm_well and self._orm_well.config_data:
            self._config_instance.update(self._orm_well.config_data)

    def save(self):
        """Persists the well and its associated curves to the database."""
        # Update the ORM well's config_data from the in-memory WellConfig instance
        self._orm_well.config_data = self._config_instance.__dict__
        self.db_session.add(self._orm_well)
        # Commit is handled by the session context manager
        logger.info(f"Well '{self.name}' saved to database.")

    @classmethod
    def load(cls, db_session: Session, well_id: int):
        """Loads a well from the database by its ID.

        Args:
            db_session (Session): The SQLAlchemy session for database interaction.
            well_id (int): The ID of the well to load.

        Returns:
            Well: An instance of the loaded Well.
        """
        return cls(db_session=db_session, well_id=well_id)

    def update_data_from_las_parse(
        self,
        parsed_data: pd.DataFrame,
        parsed_header: Union[pd.DataFrame, Dict[str, Any]],
        metadata_override: Optional[Dict[str, Any]] = None,
        curve_conflict: str = "suffix",
    ) -> Dict[str, Any]:
        """Updates the well's data and metadata from a parsed LAS/DLIS file.

        ``curve_conflict="replace"`` overwrites existing curves of the same name instead of
        appending a suffixed copy (see ``merge_well_curves_with_dedup``).

        When the well already contains curves, this method merges incoming curves
        with existing curves:
        1.  Extract and persist rich `WellHeaderMetadata` (`~Well` and `~Parameter`) into `header_data`
            and auto-populate environmental parameters on `WellConfig` (preserving existing non-null fields).
        2.  Append new curves not yet present on the well.
        3.  For curves with the same name as an existing curve:
            - Skip importing if the incoming curve is identical to the existing curve.
            - Assign a suffix (`_1`, `_2`, ...) and append if the incoming curve differs.
        4.  Write the full merged DataFrame to columnar Parquet (`wells/{uwi}.parquet`).

        Args:
            parsed_data (pd.DataFrame): DataFrame containing 'DEPTH' and curve mnemonics.
            parsed_header (Union[pd.DataFrame, Dict[str, Any]]): Header DataFrame or metadata dict.
            metadata_override (Optional[Dict[str, Any]]): Optional user-reviewed metadata overrides.

        Returns:
            Dict[str, Any]: Merge summary (`appended_curves`, `skipped_curves`, `renamed_curves`).
        """
        logger.info(f"Updating well '{self.name}' from LAS/DLIS parse.")
        rich_meta = las.extract_las_metadata(
            parsed_header, fallback_well_name=self.name
        )
        if metadata_override:
            for k, v in metadata_override.items():
                if v is not None:
                    rich_meta[k] = v

        raw_header_dict = las._sanitize_json_value(
            parsed_header.to_dict()
            if isinstance(parsed_header, pd.DataFrame)
            else dict(parsed_header or {})
        )
        rich_meta_clean = dict(las._sanitize_json_value(dict(rich_meta)))
        prev_header = (
            dict(self.header_data) if isinstance(self.header_data, dict) else {}
        )
        prev_meta = (
            dict(prev_header.get("well_metadata"))
            if isinstance(prev_header.get("well_metadata"), dict)
            else {}
        )
        merged_meta = dict(prev_meta)
        for k, v in rich_meta_clean.items():
            if v is not None or k not in merged_meta:
                merged_meta[k] = v

        if isinstance(prev_header.get("header_overrides"), dict):
            cleaned_overrides = {
                ok: ov
                for ok, ov in prev_header["header_overrides"].items()
                if rich_meta_clean.get(ok) is None
            }
            if cleaned_overrides:
                prev_header["header_overrides"] = cleaned_overrides
            else:
                prev_header.pop("header_overrides", None)

        self.header_data = las._sanitize_json_value(
            {
                **prev_header,
                **raw_header_dict,
                "well_metadata": merged_meta,
                **{
                    k: v
                    for k, v in merged_meta.items()
                    if k not in ("raw_well_header", "raw_parameters") and v is not None
                },
            }
        )

        # Auto-populate header & environmental parameters on WellConfig for downstream modules (saturation, shf, qaqc)
        if merged_meta.get("uwi"):
            self.uwi = str(merged_meta["uwi"])
        env_updates = {}
        for env_key in (
            "uwi",
            "well_name",
            "field",
            "company",
            "service_company",
            "country",
            "province",
            "county",
            "state",
            "location",
            "api",
            "license",
            "spud_date",
            "log_date",
            "latitude",
            "longitude",
            "latitude_raw",
            "longitude_raw",
            "x_coord",
            "y_coord",
            "crs",
            "kb_elev",
            "df_elev",
            "gl_elev",
            "water_depth",
            "apd",
            "datum_unit",
            "start_depth",
            "stop_depth",
            "step",
            "bht",
            "bht_unit",
            "surface_temp",
            "bit_size",
            "rmf",
            "rmf_temp",
            "rmc",
            "mud_density",
        ):
            if merged_meta.get(env_key) is not None:
                env_updates[env_key] = merged_meta[env_key]
        if env_updates:
            clean_env = las._sanitize_json_value(env_updates)
            self._config_instance.update(clean_env)
            self._orm_well.config_data = las._sanitize_json_value(
                dict(self._config_instance.__dict__)
            )

        existing_df: Optional[pd.DataFrame] = None
        if self._orm_well.curves:
            if self.well_id is None:
                self.db_session.flush()
            existing_df = self.get_data_optimized()
            if existing_df.empty:
                existing_df = self.get_data()

        merged_df, merge_summary = las.merge_well_curves_with_dedup(
            existing_df, parsed_data, on_conflict=curve_conflict
        )
        if merged_df.empty:
            return merge_summary

        # Auto-derive TVDSS = TVD - DF_elevation (or TVD = TVDSS + DF_elevation) when TVD or TVDSS is present.
        # Normalize negative-down / negative-subsea conventions to positive-down first so derived TVD stays positive-down.
        df_elev_val = (
            las.extract_well_df_elevation(
                self.header_data,
                getattr(self._orm_well, "config_data", None),
                target_depth_uom=self.depth_uom or "m",
            )
            or 0.0
        )
        has_tvd_col = (
            "TVD" in merged_df.columns
            and pd.to_numeric(merged_df["TVD"], errors="coerce").notna().any()
        )
        has_tvdss_col = (
            "TVDSS" in merged_df.columns
            and pd.to_numeric(merged_df["TVDSS"], errors="coerce").notna().any()
        )
        if has_tvdss_col:
            s_tvdss_norm = pd.to_numeric(merged_df["TVDSS"], errors="coerce")
            if (s_tvdss_norm.dropna() < 0).mean() > 0.8:
                merged_df["TVDSS"] = -s_tvdss_norm
        if has_tvd_col:
            s_tvd_norm = pd.to_numeric(merged_df["TVD"], errors="coerce")
            if (s_tvd_norm.dropna() < 0).mean() > 0.8:
                merged_df["TVD"] = (
                    pd.to_numeric(merged_df["TVDSS"], errors="coerce")
                    + float(df_elev_val)
                    if has_tvdss_col
                    else -s_tvd_norm
                )
        appended_list = list(merge_summary.get("appended_curves") or [])
        if has_tvd_col and not has_tvdss_col:
            merged_df["TVDSS"] = pd.to_numeric(
                merged_df["TVD"], errors="coerce"
            ) - float(df_elev_val)
            if "TVDSS" not in appended_list:
                appended_list.append("TVDSS")
                merge_summary["appended_curves"] = appended_list
        elif has_tvdss_col and not has_tvd_col:
            merged_df["TVD"] = pd.to_numeric(
                merged_df["TVDSS"], errors="coerce"
            ) + float(df_elev_val)
            if "TVD" not in appended_list:
                appended_list.append("TVD")
                merge_summary["appended_curves"] = appended_list

        df_work = merged_df.set_index("DEPTH")

        # Save zstd-compressed Parquet to project wells directory for fast columnar access
        try:
            proj_name = (
                self._orm_well.project.name
                if self._orm_well and self._orm_well.project
                else "default"
            )
            wells_parquet_dir = os.path.join("data", "04_project", proj_name, "wells")
            os.makedirs(wells_parquet_dir, exist_ok=True)
            safe_uwi = re.sub(r'[<>:"/\\|?*]+', "_", str(self.uwi or self.name))
            parquet_path = os.path.join(wells_parquet_dir, f"{safe_uwi}.parquet")
            df_work.reset_index().to_parquet(
                parquet_path, compression="zstd", index=False
            )
        except Exception as e:
            logger.debug(f"Could not write well Parquet cache for '{self.name}': {e}")

        # Drop identifier metadata columns before persisting curves to DB
        drop_meta_cols = [
            c for c in df_work.columns if str(c).upper() in ("WELL_NAME", "UWI")
        ]
        if drop_meta_cols:
            df_work = df_work.drop(columns=drop_meta_cols, errors="ignore")

        appended_curves: List[str] = [
            c for c in merge_summary.get("appended_curves", []) if c in df_work.columns
        ]
        if not appended_curves:
            self.db_session.flush()
            logger.info(
                f"Well '{self.name}' LAS parse had no new or modified curves "
                f"(skipped identical: {merge_summary.get('skipped_curves', [])})."
            )
            return merge_summary

        existing_curves_by_mnem = {c.mnemonic: c for c in self._orm_well.curves}
        reverse_renamed = {
            suffixed: orig
            for orig, suffixed in (merge_summary.get("renamed_curves") or {}).items()
        }

        # Delete any pre-existing curve_data rows only for curves in `appended_curves` that already had an ORMCurve record
        reused_curve_ids = [
            existing_curves_by_mnem[m].curve_id
            for m in appended_curves
            if m in existing_curves_by_mnem
            and existing_curves_by_mnem[m].curve_id is not None
        ]
        if reused_curve_ids:
            self.db_session.execute(
                text("DELETE FROM curve_data WHERE curve_id IN :cids").bindparams(
                    bindparam("cids", expanding=True)
                ),
                {"cids": reused_curve_ids},
            )

        # Ensure ORMCurve records exist for all newly appended/suffixed curves and flush once to obtain curve_ids
        curves_map: Dict[str, ORMCurve] = {}
        for mnemonic in appended_curves:
            values = df_work[mnemonic]
            orm_curve = existing_curves_by_mnem.get(mnemonic)
            is_numeric = pd.api.types.is_numeric_dtype(values)
            data_type = "numeric" if is_numeric else "text"
            header_lookup_mnem = reverse_renamed.get(
                mnemonic, re.sub(r"_\d+$", "", mnemonic)
            )
            unit_str = (
                (
                    las.get_unit_from_header(parsed_header, mnemonic)
                    or las.get_unit_from_header(parsed_header, header_lookup_mnem)
                )
                if isinstance(parsed_header, pd.DataFrame)
                else None
            )
            descr_str = (
                (
                    las.get_descr_from_header(parsed_header, mnemonic)
                    or las.get_descr_from_header(parsed_header, header_lookup_mnem)
                )
                if isinstance(parsed_header, pd.DataFrame)
                else None
            )
            if not orm_curve:
                orm_curve = ORMCurve(
                    well_id=self.well_id,
                    mnemonic=mnemonic,
                    unit=unit_str,
                    description=descr_str,
                    data_type=data_type,
                )
                self._orm_well.curves.append(orm_curve)
            else:
                orm_curve.data_type = data_type
                if unit_str:
                    orm_curve.unit = unit_str
            curves_map[mnemonic] = orm_curve

        self.db_session.flush()

        # Vectorized chunked ingestion for newly appended curve_data
        depths_arr = np.asarray(df_work.index, dtype=np.float64)
        # Guard against float32 collisions since PostgreSQL curve_data.depth is REAL (float4)
        depths_f32 = depths_arr.astype(np.float32)
        unique_f32_mask = ~pd.Series(depths_f32).duplicated(keep="last").to_numpy()

        bind = self.db_session.get_bind()
        is_postgres = bool(bind is not None and bind.dialect.name == "postgresql")

        if is_postgres:
            sio = io.StringIO()
            buffered_rows = 0
            COPY_FLUSH_ROWS = 250000
            raw_conn = self.db_session.connection().connection

            def _flush_copy_buffer(buf: io.StringIO) -> None:
                buf.seek(0)
                with raw_conn.cursor() as cur:
                    cur.copy_expert(
                        "COPY curve_data (curve_id, depth, value_numeric, value_text) FROM STDIN",
                        buf,
                    )
                buf.seek(0)
                buf.truncate(0)

            for mnemonic in appended_curves:
                values = df_work[mnemonic]
                orm_curve = curves_map[mnemonic]
                cid = orm_curve.curve_id
                is_numeric = pd.api.types.is_numeric_dtype(values)

                if is_numeric:
                    vals_arr = _sanitize_float4(
                        pd.to_numeric(values, errors="coerce").to_numpy(
                            dtype=np.float64
                        ),
                        mnemonic,
                    )
                    valid_mask = (
                        np.isfinite(depths_arr)
                        & unique_f32_mask
                        & np.isfinite(vals_arr)
                    )
                    if not valid_mask.any():
                        continue
                    v_depths = depths_arr[valid_mask].tolist()
                    v_vals = vals_arr[valid_mask].tolist()
                    sio.writelines(
                        f"{cid}\t{d}\t{v}\t\\N\n"
                        for d, v in zip(v_depths, v_vals, strict=False)
                    )
                    buffered_rows += len(v_depths)
                else:
                    valid_mask = (
                        values.notna().to_numpy()
                        & np.isfinite(depths_arr)
                        & unique_f32_mask
                    )
                    if not valid_mask.any():
                        continue
                    v_depths = depths_arr[valid_mask].tolist()
                    v_vals = (
                        values.iloc[np.flatnonzero(valid_mask)].astype(str).tolist()
                    )
                    for d, v in zip(v_depths, v_vals, strict=False):
                        safe_v = (
                            v.replace("\\", "\\\\")
                            .replace("\t", " ")
                            .replace("\n", " ")
                            .replace("\r", " ")
                        )
                        sio.write(f"{cid}\t{d}\t\\N\t{safe_v}\n")
                    buffered_rows += len(v_depths)

                if buffered_rows >= COPY_FLUSH_ROWS:
                    _flush_copy_buffer(sio)
                    buffered_rows = 0

            if buffered_rows > 0:
                _flush_copy_buffer(sio)
            sio.close()
        else:
            batch_buffer: List[Dict[str, Any]] = []
            BATCH_FLUSH_SIZE = 25000

            for mnemonic in appended_curves:
                values = df_work[mnemonic]
                orm_curve = curves_map[mnemonic]
                cid = orm_curve.curve_id
                is_numeric = pd.api.types.is_numeric_dtype(values)

                if is_numeric:
                    vals_arr = _sanitize_float4(
                        pd.to_numeric(values, errors="coerce").to_numpy(
                            dtype=np.float64
                        ),
                        mnemonic,
                    )
                    valid_mask = (
                        np.isfinite(depths_arr)
                        & unique_f32_mask
                        & np.isfinite(vals_arr)
                    )
                    if not valid_mask.any():
                        continue
                    v_depths = depths_arr[valid_mask].tolist()
                    v_vals = vals_arr[valid_mask].tolist()
                    batch_buffer.extend(
                        {
                            "curve_id": cid,
                            "depth": d,
                            "value_numeric": v,
                            "value_text": None,
                        }
                        for d, v in zip(v_depths, v_vals, strict=False)
                    )
                else:
                    valid_mask = (
                        values.notna().to_numpy()
                        & np.isfinite(depths_arr)
                        & unique_f32_mask
                    )
                    if not valid_mask.any():
                        continue
                    v_depths = depths_arr[valid_mask].tolist()
                    v_vals = (
                        values.iloc[np.flatnonzero(valid_mask)].astype(str).tolist()
                    )
                    batch_buffer.extend(
                        {
                            "curve_id": cid,
                            "depth": d,
                            "value_numeric": None,
                            "value_text": v,
                        }
                        for d, v in zip(v_depths, v_vals, strict=False)
                    )

                while len(batch_buffer) >= BATCH_FLUSH_SIZE:
                    self.db_session.bulk_insert_mappings(
                        ORMCurveData, batch_buffer[:BATCH_FLUSH_SIZE]
                    )
                    del batch_buffer[:BATCH_FLUSH_SIZE]

            if batch_buffer:
                self.db_session.bulk_insert_mappings(ORMCurveData, batch_buffer)
                batch_buffer.clear()

        self._bump_curve_versions(curves_map.values())
        self.db_session.flush()
        self._invalidate_parquet_snapshot()
        logger.info(
            f"Well '{self.name}' data updated from LAS parse. "
            f"Appended: {len(appended_curves)}, Skipped identical: {len(merge_summary.get('skipped_curves', []))}, "
            f"Renamed: {merge_summary.get('renamed_curves', {})}."
        )
        return merge_summary

    def update_data(self, data: pd.DataFrame, clear_nulls: bool = False):
        """Updates or inserts curve data for the well from a DataFrame ("upsert").

        This method performs an "upsert" (update or insert) operation. For each
        curve in the input DataFrame, it updates the values at the specified depths.
        If a curve does not exist, it will be created.

        Unlike `update_data_from_las_parse`, this method does not delete the entire
        curve's data. It only modifies the data points for the depths present in the
        input DataFrame, making it efficient for partial updates.

        Args:
            data (pd.DataFrame): DataFrame containing the data to update. Must include
                                 a 'DEPTH' column to be used as the index.
            clear_nulls (bool): Remove existing values at explicitly supplied null depths.
        """
        logger.debug(f"Updating well data for '{self.name}': {len(data)} records")
        data = data.set_index("DEPTH")

        # Optimization 1: Create a lookup dictionary for existing curves
        curves_by_mnemonic = {c.mnemonic: c for c in self._orm_well.curves}

        # Optimization 2: Batch collect all depths that need deletion across all curves
        all_depths_to_delete = {}
        full_span_delete_curves = {}
        new_curves = []
        sparse_core_mnemonics = {
            "CPORE",
            "CPERM",
            "CPORE_UNSHIFTED",
            "CPERM_UNSHIFTED",
            "CPORE_AMB",
            "CPERM_AIR",
            "CPORE_ORI",
            "CPERM_ORI",
            "CORE_PORO",
            "CORE_PERM",
        }

        for mnemonic, values in data.items():
            # Determine data type from pandas series
            is_numeric = pd.api.types.is_numeric_dtype(values)
            data_type = "numeric" if is_numeric else "text"

            # Find existing curve or create new one
            orm_curve = curves_by_mnemonic.get(mnemonic)

            if not orm_curve:
                logger.debug(
                    f"Creating new curve '{mnemonic}' for well '{self.name}' during data update."
                )
                orm_curve = ORMCurve(
                    well_id=self.well_id, mnemonic=mnemonic, data_type=data_type
                )
                self._orm_well.curves.append(orm_curve)
                self.db_session.flush()  # Flush to get curve_id
                curves_by_mnemonic[mnemonic] = orm_curve
                new_curves.append(mnemonic)
            else:
                orm_curve.data_type = data_type
                if (
                    str(mnemonic).upper() in sparse_core_mnemonics
                    and len(data.index) > 0
                ):
                    valid_idx = [float(d) for d in data.index if pd.notna(d)]
                    if valid_idx:
                        full_span_delete_curves[orm_curve.curve_id] = (
                            min(valid_idx) - 0.01,
                            max(valid_idx) + 0.01,
                        )
                else:
                    # Collect depths for this curve that need deletion
                    depths_to_update = (
                        data.index.tolist()
                        if clear_nulls
                        else data.index[data[mnemonic].notna()].tolist()
                    )
                    if depths_to_update:
                        all_depths_to_delete[orm_curve.curve_id] = depths_to_update

        # Optimization 3: Bulk delete old data points using primary keys after matching rounded depths
        if full_span_delete_curves:
            span_del_stmt = text(
                "DELETE FROM curve_data "
                "WHERE curve_id = :curve_id AND depth >= :min_d AND depth <= :max_d"
            )
            for curve_id, (min_d, max_d) in full_span_delete_curves.items():
                self.db_session.execute(
                    span_del_stmt,
                    {"curve_id": curve_id, "min_d": min_d, "max_d": max_d},
                )

        if all_depths_to_delete:
            sel_stmt = text(
                "SELECT curve_data_id, depth FROM curve_data "
                "WHERE curve_id = :curve_id AND depth >= :min_d AND depth <= :max_d"
            )
            delete_stmt = text(
                "DELETE FROM curve_data WHERE curve_data_id IN :cd_ids"
            ).bindparams(bindparam("cd_ids", expanding=True))
            chunk_size = 900
            for curve_id, depths in all_depths_to_delete.items():
                rounded_set = {round(float(d), 4) for d in depths if pd.notna(d)}
                if not rounded_set:
                    continue
                min_d = min(rounded_set) - 0.01
                max_d = max(rounded_set) + 0.01
                rows = self.db_session.execute(
                    sel_stmt,
                    {"curve_id": curve_id, "min_d": min_d, "max_d": max_d},
                ).fetchall()
                cd_ids = [
                    int(r[0])
                    for r in rows
                    if r[1] is not None and round(float(r[1]), 4) in rounded_set
                ]
                for i in range(0, len(cd_ids), chunk_size):
                    self.db_session.execute(
                        delete_stmt,
                        {"cd_ids": cd_ids[i : i + chunk_size]},
                    )

        # Optimization 4: Batch insert new data points (COPY on PostgreSQL, bulk_insert_mappings otherwise)
        total_inserted = 0
        bind = self.db_session.get_bind()
        is_postgres = bool(bind is not None and bind.dialect.name == "postgresql")
        depths_arr = np.asarray(data.index, dtype=np.float64)
        depths_f32 = depths_arr.astype(np.float32)
        unique_f32_mask = ~pd.Series(depths_f32).duplicated(keep="last").to_numpy()

        if is_postgres:
            sio = io.StringIO()
            raw_conn = self.db_session.connection().connection
            for mnemonic, values in data.items():
                orm_curve = curves_by_mnemonic[mnemonic]
                cid = orm_curve.curve_id
                is_numeric = pd.api.types.is_numeric_dtype(values)

                if is_numeric:
                    vals_arr = _sanitize_float4(
                        pd.to_numeric(values, errors="coerce").to_numpy(
                            dtype=np.float64
                        ),
                        mnemonic,
                    )
                    valid_mask = (
                        np.isfinite(depths_arr)
                        & unique_f32_mask
                        & np.isfinite(vals_arr)
                    )
                    if not valid_mask.any():
                        continue
                    v_depths = depths_arr[valid_mask].tolist()
                    v_vals = vals_arr[valid_mask].tolist()
                    sio.writelines(
                        f"{cid}\t{d}\t{v}\t\\N\n"
                        for d, v in zip(v_depths, v_vals, strict=False)
                    )
                    total_inserted += len(v_depths)
                else:
                    valid_mask = (
                        values.notna().to_numpy()
                        & np.isfinite(depths_arr)
                        & unique_f32_mask
                    )
                    if not valid_mask.any():
                        continue
                    v_depths = depths_arr[valid_mask].tolist()
                    v_vals = (
                        values.iloc[np.flatnonzero(valid_mask)].astype(str).tolist()
                    )
                    for d, v in zip(v_depths, v_vals, strict=False):
                        safe_v = (
                            v.replace("\\", "\\\\")
                            .replace("\t", " ")
                            .replace("\n", " ")
                            .replace("\r", " ")
                        )
                        sio.write(f"{cid}\t{d}\t\\N\t{safe_v}\n")
                    total_inserted += len(v_depths)

            if total_inserted > 0:
                sio.seek(0)
                with raw_conn.cursor() as cur:
                    cur.copy_expert(
                        "COPY curve_data (curve_id, depth, value_numeric, value_text) FROM STDIN",
                        sio,
                    )
            sio.close()
        else:
            for mnemonic, values in data.items():
                orm_curve = curves_by_mnemonic[mnemonic]
                is_numeric = pd.api.types.is_numeric_dtype(values)

                if is_numeric:
                    data_points = [
                        {
                            "curve_id": orm_curve.curve_id,
                            "depth": depth,
                            "value_numeric": float(value),
                            "value_text": None,
                        }
                        for depth, value, u_ok in zip(
                            data.index, values, unique_f32_mask, strict=True
                        )
                        if u_ok and pd.notna(value)
                    ]
                else:
                    data_points = [
                        {
                            "curve_id": orm_curve.curve_id,
                            "depth": depth,
                            "value_numeric": None,
                            "value_text": str(value),
                        }
                        for depth, value, u_ok in zip(
                            data.index, values, unique_f32_mask, strict=True
                        )
                        if u_ok and pd.notna(value)
                    ]
                if data_points:
                    self.db_session.bulk_insert_mappings(ORMCurveData, data_points)
                    total_inserted += len(data_points)

        self._bump_curve_versions(
            curves_by_mnemonic[m] for m in data.columns if m in curves_by_mnemonic
        )
        self._invalidate_parquet_snapshot()
        logger.debug(
            f"Updated {len(data.columns)} curves for well '{self.name}' "
            f"with {total_inserted} total data points."
        )

    def add_curve_data(
        self,
        mnemonic: str,
        depth_value_map: Dict[float, Any],
        unit: Optional[str] = None,
        replace_all: bool = False,
    ):
        """Adds or updates curve data from a dictionary mapping depths to values.

        This is a convenience method for adding curve data when you have
        a dictionary of depth-value pairs (e.g., {100.5: 2500.3, 101.0: 2501.2})
        rather than a full DataFrame.

        Args:
            mnemonic (str): The curve mnemonic (e.g., 'TVD', 'RES_DEPTH')
            depth_value_map (Dict[float, Any]): Dictionary mapping depths to values
            unit (Optional[str]): The unit for this curve (e.g., 'm', 'ft')
            replace_all (bool): When True, delete all existing rows for this curve
                before inserting so stale off-grid depths are fully purged.
        """
        if not depth_value_map:
            logger.warning(f"No data provided for curve '{mnemonic}'")
            return

        logger.debug(
            f"Adding curve data for '{mnemonic}' with {len(depth_value_map)} points"
        )

        # Determine data type
        sample_value = next(iter(depth_value_map.values()))
        is_numeric = isinstance(sample_value, (int, float)) and not isinstance(
            sample_value, bool
        )
        data_type = "numeric" if is_numeric else "text"

        bind = self.db_session.get_bind()
        is_postgres = bool(bind is not None and bind.dialect.name == "postgresql")

        # Deduplicate depths at PostgreSQL REAL (float32) precision so two close float64
        # depths cannot collide on uq_curve_id_depth during bulk insert.
        dedup_map: Dict[float, Any] = {}
        for raw_d, val in depth_value_map.items():
            if raw_d is None:
                continue
            try:
                d_f64 = float(raw_d)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(d_f64):
                continue
            d_key = float(np.float32(d_f64)) if is_postgres else d_f64
            dedup_map[d_key] = val

        if not dedup_map:
            logger.warning(f"No valid finite depths provided for curve '{mnemonic}'")
            return

        # Find or create the curve
        orm_curve = next(
            (c for c in self._orm_well.curves if c.mnemonic == mnemonic), None
        )
        if not orm_curve:
            logger.debug(f"Creating new curve '{mnemonic}' for well '{self.name}'")
            orm_curve = ORMCurve(
                well_id=self.well_id, mnemonic=mnemonic, unit=unit, data_type=data_type
            )
            self._orm_well.curves.append(orm_curve)
            self.db_session.flush()
        else:
            # Update unit if provided
            if unit:
                orm_curve.unit = unit
            orm_curve.data_type = data_type
            if orm_curve.curve_id is not None:
                depths_to_update = list(dedup_map.keys())
                if replace_all:
                    self.db_session.execute(
                        text("DELETE FROM curve_data WHERE curve_id = :cid"),
                        {"cid": orm_curve.curve_id},
                    )
                elif len(depths_to_update) > 800:
                    # Use a float32-safe margin (> 4 ULPs at max depth) so REAL column
                    # endpoints like 3316.224 (float32 -> 3316.224121) are never missed.
                    min_raw = min(depths_to_update)
                    max_raw = max(depths_to_update)
                    ulp_pad = max(
                        1e-3,
                        float(
                            np.spacing(np.float32(max(abs(min_raw), abs(max_raw), 1.0)))
                        )
                        * 4.0,
                    )
                    min_d = min_raw - ulp_pad
                    max_d = max_raw + ulp_pad
                    self.db_session.execute(
                        text(
                            "DELETE FROM curve_data WHERE curve_id = :cid AND depth >= :min_d AND depth <= :max_d"
                        ),
                        {"cid": orm_curve.curve_id, "min_d": min_d, "max_d": max_d},
                    )
                elif depths_to_update:
                    del_stmt = text(
                        "DELETE FROM curve_data WHERE curve_id = :cid AND depth IN :depths"
                    ).bindparams(bindparam("depths", expanding=True))
                    self.db_session.execute(
                        del_stmt,
                        {"cid": orm_curve.curve_id, "depths": depths_to_update},
                    )
                self.db_session.flush()

        # Add new data points using fast bulk insert when curve_id is available
        if orm_curve.curve_id is not None:
            if is_numeric:
                mappings = [
                    {
                        "curve_id": orm_curve.curve_id,
                        "depth": depth,
                        "value_numeric": float(value),
                        "value_text": None,
                    }
                    for depth, value in dedup_map.items()
                    if value is not None and pd.notna(value)
                ]
            else:
                mappings = [
                    {
                        "curve_id": orm_curve.curve_id,
                        "depth": depth,
                        "value_numeric": None,
                        "value_text": str(value),
                    }
                    for depth, value in dedup_map.items()
                    if value is not None
                ]
            if mappings:
                self.db_session.bulk_insert_mappings(ORMCurveData, mappings)
                self._bump_curve_versions([orm_curve])
                self.db_session.flush()
                self._invalidate_parquet_snapshot()
            logger.debug(f"Added {len(mappings)} data points for curve '{mnemonic}'")
            return

        if is_numeric:
            curve_data_points = [
                ORMCurveData(depth=depth, value_numeric=value)
                for depth, value in dedup_map.items()
                if value is not None
            ]
        else:
            curve_data_points = [
                ORMCurveData(depth=depth, value_text=str(value))
                for depth, value in dedup_map.items()
                if value is not None
            ]
        orm_curve.data.extend(curve_data_points)
        self._bump_curve_versions([orm_curve])
        self._invalidate_parquet_snapshot()
        logger.debug(
            f"Added {len(curve_data_points)} data points for curve '{mnemonic}'"
        )

    def update_config(self, config: dict):
        """Updates the in-memory well configuration from a dictionary.

        Note: This only updates the configuration on the Python object.
        You must call the `save()` method to persist these changes to the database.

        Args:
            config (dict): A dictionary of configuration parameters to update.
        """
        logger.debug(f"Updating well configuration with {len(config)} parameters")
        self._config_instance.update(config)
        # The config will be saved to the ORM model when Well.save() is called
        logger.debug(f"Well config for '{self.name}' updated in memory.")

    def get_data(self) -> pd.DataFrame:
        """Retrieves all curve data for the well and returns it as a pandas DataFrame.

        The resulting DataFrame will have 'DEPTH' and 'WELL_NAME' columns, with other
        columns representing the curve mnemonics.
        """
        if not self._orm_well.curves:
            return pd.DataFrame()

        all_curves_data = []
        for curve in self._orm_well.curves:
            if not curve.data:
                continue
            depth = [d.depth for d in curve.data]
            if curve.data_type == "numeric":
                values = [d.value_numeric for d in curve.data]
            else:  # 'text'
                values = [d.value_text for d in curve.data]
            curve_df = pd.DataFrame({curve.mnemonic: values}, index=pd.Index(depth))
            all_curves_data.append(curve_df)

        if not all_curves_data:
            return pd.DataFrame()

        # Join all curve dataframes on their depth index.
        df = pd.concat(all_curves_data, axis=1)
        df.insert(0, "DEPTH", df.index)
        df["WELL_NAME"] = self.name
        df = df.sort_values("DEPTH").reset_index(drop=True)
        df = las.consolidate_offgrid_sparse_rows(df, depth_col="DEPTH")
        logger.debug(f"Retrieved {len(df)} records for well '{self.name}'.")
        return df

    def _parquet_cache_enabled(self) -> bool:
        """Return True when disk-backed Parquet read-through is safe for this session's DB."""
        if os.environ.get("QPP_DISABLE_PARQUET_CACHE", "").strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            return False
        bind = self.db_session.get_bind()
        if bind is None:
            return False
        url_str = str(getattr(bind, "url", "") or "")
        # Never share on-disk snapshots across ephemeral in-memory SQLite test DBs
        return ":memory:" not in url_str

    def _compute_curve_fingerprint(self) -> str:
        """Compute a fast (<1 ms) freshness digest from the well's ``curves`` metadata."""
        bind = self.db_session.get_bind()
        url_str = str(getattr(bind, "url", "") or "")
        rows = self.db_session.execute(
            text(
                "SELECT curve_id, mnemonic, version, updated_at_utc "
                "FROM curves WHERE well_id = :well_id ORDER BY curve_id"
            ),
            {"well_id": self.well_id},
        ).fetchall()
        h = hashlib.sha256()
        h.update(url_str.encode("utf-8"))
        h.update(f"|{self.well_id}|".encode("utf-8"))
        for cid, mnem, ver, upd in rows:
            h.update(f"{cid}:{mnem}:{ver}:{upd}|".encode("utf-8"))
        return h.hexdigest()

    def _bump_curve_versions(self, orm_curves: Iterable[ORMCurve]) -> None:
        """Increment ``version`` and ``updated_at_utc`` on mutated curves for cache freshness."""
        now_utc = datetime.now(timezone.utc)
        for curve in orm_curves:
            if curve is None:
                continue
            curve.version = int(getattr(curve, "version", 0) or 0) + 1
            curve.updated_at_utc = now_utc

    def _invalidate_parquet_snapshot(self) -> None:
        """Remove any cached Parquet read-through file for this well after a write/delete."""
        if not self._parquet_cache_enabled():
            return
        try:
            proj_id = getattr(self._orm_well, "project_id", None)
            if proj_id is None or self.well_id is None:
                return
            from quick_pp.database.parquet_store import get_parquet_curve_store

            get_parquet_curve_store().invalidate_read_cache(
                int(proj_id), int(self.well_id)
            )
        except Exception as exc:
            logger.debug(
                f"Could not invalidate Parquet read cache for well '{self.name}': {exc}"
            )

    def get_data_optimized(
        self, columns: Optional[Sequence[str]] = None
    ) -> pd.DataFrame:
        """Optimized data retrieval using Parquet read-through + selective raw SQL.

        When a fresh columnar Parquet snapshot exists for this well, reads directly
        from Parquet with column pushdown (sub-10 ms for selective columns).
        On cache miss:
        - If ``columns`` is specified, queries ONLY those mnemonics via SQL ``IN``.
        - If ``columns`` is None (full read), queries all curves, pivots, consolidates,
          and writes a fresh Parquet snapshot so subsequent reads bypass the EAV table.

        Args:
            columns (Optional[Sequence[str]]): Optional subset of curve mnemonics to load.
                ``DEPTH`` and ``WELL_NAME`` are always included when non-empty.

        Returns:
            pd.DataFrame: A DataFrame with 'DEPTH' and 'WELL_NAME' columns,
                         plus columns for each requested (or all) curve mnemonic.
        """
        req_cols: Optional[List[str]] = None
        if columns is not None:
            req_cols = []
            seen_u: set[str] = set()
            for col in ("DEPTH", "WELL_NAME", *columns):
                c_str = str(col).strip()
                c_up = c_str.upper()
                if c_str and c_up not in seen_u:
                    req_cols.append(c_str)
                    seen_u.add(c_up)

        use_parquet = self._parquet_cache_enabled()
        proj_id = getattr(self._orm_well, "project_id", None)
        fingerprint: Optional[str] = None
        if use_parquet and proj_id is not None and self.well_id is not None:
            try:
                from quick_pp.database.parquet_store import get_parquet_curve_store

                fingerprint = self._compute_curve_fingerprint()
                cached_df = get_parquet_curve_store().read_cache_if_fresh(
                    int(proj_id),
                    int(self.well_id),
                    fingerprint=fingerprint,
                    columns=req_cols,
                )
                if cached_df is not None:
                    if not cached_df.empty and "WELL_NAME" not in cached_df.columns:
                        cached_df["WELL_NAME"] = self.name
                    logger.debug(
                        f"Retrieved {len(cached_df)} records for well '{self.name}' "
                        f"(Parquet hit, cols={len(cached_df.columns)})."
                    )
                    return cached_df
            except Exception as exc:
                logger.debug(
                    f"Parquet read-through skipped for well '{self.name}': {exc}"
                )

        if req_cols is not None:
            target_mnems = sorted(
                {
                    c.upper()
                    for c in req_cols
                    if c.upper() not in ("DEPTH", "WELL_NAME")
                }
            )
            if not target_mnems:
                return pd.DataFrame()
            sql = text(
                """
                SELECT
                    cd.depth,
                    c.mnemonic,
                    cd.value_numeric,
                    cd.value_text,
                    c.data_type
                FROM curve_data cd
                JOIN curves c ON cd.curve_id = c.curve_id
                WHERE c.well_id = :well_id
                  AND UPPER(c.mnemonic) IN :mnems
                """
            ).bindparams(bindparam("mnems", expanding=True))
            result = self.db_session.execute(
                sql, {"well_id": self.well_id, "mnems": target_mnems}
            )
        else:
            sql = text(
                """
                SELECT
                    cd.depth,
                    c.mnemonic,
                    cd.value_numeric,
                    cd.value_text,
                    c.data_type
                FROM curve_data cd
                JOIN curves c ON cd.curve_id = c.curve_id
                WHERE c.well_id = :well_id
                """
            )
            result = self.db_session.execute(sql, {"well_id": self.well_id})

        rows = result.fetchall()

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(
            rows,
            columns=["depth", "mnemonic", "value_numeric", "value_text", "data_type"],
        )

        num_mask = df["data_type"] == "numeric"
        pivoted_parts = []

        if num_mask.any():
            num_df = df.loc[num_mask, ["depth", "mnemonic", "value_numeric"]]
            pivoted_num = num_df.pivot(
                index="depth", columns="mnemonic", values="value_numeric"
            )
            pivoted_parts.append(pivoted_num)

        if (~num_mask).any():
            txt_df = df.loc[~num_mask, ["depth", "mnemonic", "value_text"]]
            pivoted_txt = txt_df.pivot(
                index="depth", columns="mnemonic", values="value_text"
            )
            pivoted_parts.append(pivoted_txt)

        if not pivoted_parts:
            return pd.DataFrame()

        pivoted = (
            pivoted_parts[0]
            if len(pivoted_parts) == 1
            else pd.concat(pivoted_parts, axis=1)
        )

        # Add standard columns
        pivoted.reset_index(inplace=True)
        pivoted.rename(columns={"depth": "DEPTH"}, inplace=True)
        pivoted["WELL_NAME"] = self.name
        pivoted = pivoted.sort_values("DEPTH").reset_index(drop=True)
        if req_cols is None:
            pivoted = las.consolidate_offgrid_sparse_rows(pivoted, depth_col="DEPTH")

            # Persist clean full snapshot to ParquetCurveStore for fast subsequent reads
            if (
                use_parquet
                and proj_id is not None
                and self.well_id is not None
                and fingerprint is not None
                and not self.db_session.new
                and not self.db_session.dirty
                and not self.db_session.deleted
            ):
                try:
                    from quick_pp.database.parquet_store import (
                        get_parquet_curve_store,
                    )

                    get_parquet_curve_store().write_read_cache(
                        int(proj_id),
                        int(self.well_id),
                        pivoted,
                        fingerprint=fingerprint,
                    )
                except Exception as exc:
                    logger.debug(
                        f"Could not cache Parquet snapshot for well '{self.name}': {exc}"
                    )

        logger.debug(
            f"Retrieved {len(pivoted)} records for well '{self.name}' (optimized)."
        )
        return pivoted

    def get_data_with_eager_loading(self) -> pd.DataFrame:
        """Optimized version of get_data using SQLAlchemy eager loading.

        This method uses selectinload to avoid N+1 queries when loading
        curve data through the ORM.

        Returns:
            pd.DataFrame: A DataFrame with 'DEPTH' and 'WELL_NAME' columns,
                         plus columns for each curve mnemonic.
        """
        # Eager load curves and their data to avoid N+1 queries
        stmt = (
            select(ORMWell)
            .options(selectinload(ORMWell.curves).selectinload(ORMCurve.data))
            .where(ORMWell.well_id == self.well_id)
        )
        orm_well_with_data = self.db_session.execute(stmt).scalar_one()

        if not orm_well_with_data.curves:
            return pd.DataFrame()

        all_curves_data = []
        for curve in orm_well_with_data.curves:
            if not curve.data:
                continue
            depth = [d.depth for d in curve.data]
            if curve.data_type == "numeric":
                values = [d.value_numeric for d in curve.data]
            else:  # 'text'
                values = [d.value_text for d in curve.data]
            curve_df = pd.DataFrame({curve.mnemonic: values}, index=pd.Index(depth))
            all_curves_data.append(curve_df)

        if not all_curves_data:
            return pd.DataFrame()

        # Join all curve dataframes on their depth index.
        df = pd.concat(all_curves_data, axis=1)
        df.insert(0, "DEPTH", df.index)
        df["WELL_NAME"] = self.name
        df = df.sort_values("DEPTH").reset_index(drop=True)
        df = las.consolidate_offgrid_sparse_rows(df, depth_col="DEPTH")
        logger.debug(
            f"Retrieved {len(df)} records for well '{self.name}' (eager loaded)."
        )
        return df

    def get_curve_data(self, mnemonics: List[str]) -> pd.DataFrame:
        """Get data for specific curves only - much faster for plotting.

        This method is optimized for cases where you only need a subset of curves,
        such as for plotting operations that only require NPHI and RHOB.

        Args:
            mnemonics (List[str]): List of curve mnemonics to retrieve.

        Returns:
            pd.DataFrame: DataFrame with depth as index and requested curves as columns.
        """
        if not mnemonics:
            return pd.DataFrame()

        # Create placeholders for IN clause
        mnemonic_params = {
            f"mnemonic_{i}": mnemonic for i, mnemonic in enumerate(mnemonics)
        }
        placeholders = ", ".join([f":mnemonic_{i}" for i in range(len(mnemonics))])

        sql = text(f"""
        SELECT
            cd.depth,
            c.mnemonic,
            COALESCE(CAST(cd.value_numeric AS TEXT), cd.value_text) as value
        FROM curve_data cd
        JOIN curves c ON cd.curve_id = c.curve_id
        WHERE c.well_id = :well_id
        AND c.mnemonic IN ({placeholders})
        ORDER BY cd.depth
        """)

        params = {"well_id": self.well_id, **mnemonic_params}
        result = self.db_session.execute(sql, params)

        rows = result.fetchall()
        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows, columns=["depth", "mnemonic", "value"])
        pivoted = df.pivot(index="depth", columns="mnemonic", values="value")

        # Convert numeric columns back to proper data types
        for col in pivoted.columns:
            pivoted[col] = pd.to_numeric(pivoted[col], errors="coerce")

        pivoted.reset_index(inplace=True)

        logger.debug(
            f"Retrieved {len(pivoted)} records for {len(mnemonics)} curves in well '{self.name}'."
        )
        return pivoted

    def find_curve_mnemonics(self, search_terms: List[str]) -> Dict[str, str]:
        """Find actual curve mnemonics that match search terms (case-insensitive).

        This helper method searches for curve mnemonics that contain the search terms,
        useful for finding NPHI, RHOB, etc. when you don't know the exact naming.

        Args:
            search_terms (List[str]): List of search terms (e.g., ['nphi', 'rhob']).

        Returns:
            Dict[str, str]: Dictionary mapping search terms to actual mnemonics found.
        """
        found_mnemonics = {}

        for term in search_terms:
            sql = text("""
                SELECT mnemonic FROM curves
                WHERE well_id = :well_id
                AND LOWER(mnemonic) LIKE :pattern
                LIMIT 1
            """)

            result = self.db_session.execute(
                sql, {"well_id": self.well_id, "pattern": f"%{term.lower()}%"}
            )

            mnemonic = result.scalar()
            if mnemonic:
                found_mnemonics[term] = mnemonic

        return found_mnemonics

    def get_data_cached(self) -> pd.DataFrame:
        """Cached version of get_data for repeated access.

        This method implements a simple caching mechanism based on the well's
        last update timestamp to avoid repeated expensive database queries.

        Returns:
            pd.DataFrame: Cached or fresh DataFrame with well data.
        """
        # Create cache key based on well and last update time
        cache_key = f"{self.well_id}_{self._orm_well.updated_at}"

        # Initialize cache if not present
        if not hasattr(self, "_data_cache"):
            self._data_cache = {}

        # Return cached data if available, otherwise fetch and cache
        if cache_key not in self._data_cache:
            self._data_cache[cache_key] = self.get_data_optimized()

        return self._data_cache[cache_key]

    def export_to_parquet(self, folder: Optional[str] = None):
        """Exports the well's data to a Parquet file.

        Args:
            folder (Optional[str]): The directory to save the file in. Defaults to the
                                    well's output path.
        """
        folder = folder or self.output_path
        path = os.path.join(folder, f"{self.name}.parquet")
        logger.info(f"Exporting well data to parquet: {path}")
        data_df = self.get_data()
        data_df.to_parquet(path)
        logger.debug(f"Exported {len(data_df)} records to parquet")

    def export_to_las(self, folder: Optional[str] = None) -> str:
        """Exports the well's data and CPI parameters to a LAS 2.0 file.

        Args:
            folder (Optional[str]): The directory to save the file in. Defaults to the
                                    well's output path.

        Returns:
            str: Path to the written LAS file.
        """
        folder = folder or self.output_path
        logger.info(f"Exporting well data to LAS format in folder: {folder}")
        data_df = self.get_data()
        return las.export_to_las(
            well_data=data_df,
            well_name=self.name,
            folder=folder,
            uwi=self.uwi or self.name,
            depth_uom=getattr(self._orm_well, "depth_uom", None) or "m",
            parameters=getattr(self.config, "__dict__", {}),
            well_header=getattr(self, "header_data", None),
        )

    def export_handover_package(
        self,
        output_zip_path: Optional[str] = None,
        include_las: bool = True,
        include_excel: bool = True,
    ) -> str:
        """Exports a complete Techlog/Geolog/IP/Petrel Handover Package (.zip) for this well.

        Args:
            output_zip_path (Optional[str]): Path to write the `.zip` archive.
                Defaults to `<well.output_path>/<well.name>_Handover.zip`.
            include_las (bool): Whether to include LAS 2.0 files. Defaults to True.
            include_excel (bool): Whether to include the Master `.xlsx` workbook. Defaults to True.

        Returns:
            str: Path to the generated `.zip` handover package.
        """
        from quick_pp.handover import (
            _sanitize_name,
            build_handover_archive_bytes,
            collect_well_handover_dict,
        )

        proj_name = (
            self._orm_well.project.name
            if self._orm_well and self._orm_well.project
            else self.name
        )
        proj_cfg = (
            dict(getattr(self._orm_well.project, "config_data", None) or {})
            if self._orm_well and self._orm_well.project
            else {}
        )
        fluid_systems_df = None
        electrical_zones_df = None
        if self._orm_well and self._orm_well.project_id:
            try:
                parent_proj = Project(
                    self.db_session, project_id=self._orm_well.project_id
                )
                fluid_systems_df = parent_proj.get_fluid_systems(
                    include_tops_systems=False
                )
                electrical_zones_df = parent_proj.get_electrical_zones(
                    include_tops_zones=False
                )
            except Exception as e:
                logger.debug(
                    f"Could not load project fluid_systems/electrical_zones for well '{self.name}': {e}"
                )
        zip_bytes = build_handover_archive_bytes(
            project_name=f"{proj_name}_{self.name}",
            project_description=f"Single-well handover package for {self.name}",
            wells_bundle=[collect_well_handover_dict(self)],
            include_las=include_las,
            include_excel=include_excel,
            project_config=proj_cfg,
            fluid_systems=fluid_systems_df,
            electrical_zones=electrical_zones_df,
        )
        if not output_zip_path:
            os.makedirs(self.output_path, exist_ok=True)
            output_zip_path = os.path.join(
                self.output_path, f"{_sanitize_name(self.name)}_Handover.zip"
            )
        else:
            parent_dir = os.path.dirname(os.path.abspath(output_zip_path))
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)

        with open(output_zip_path, "wb") as f:
            f.write(zip_bytes)
        logger.info(
            f"Exported well handover package for '{self.name}' to {output_zip_path}"
        )
        return output_zip_path

    def __str__(self):
        return f"Well: {self.name} (ID: {self.well_id}, UWI: {self.uwi})"

    def add_formation_tops(self, tops: List[Dict[str, Any]], replace: bool = False):
        """Adds or updates a list of formation tops for the well.

        Args:
            tops (List[Dict[str, Any]]): A list of dictionaries, where each dictionary
                                         represents a top and must contain 'name' and 'depth'.
            replace (bool): If True, deletes all existing formation tops for this well before inserting.
        """
        logger.info(
            f"Adding/updating {len(tops)} formation tops for well '{self.name}' (replace={replace})."
        )
        dedup_tops: Dict[Tuple[str, float], Tuple[str, float]] = {}
        for top_data in tops or []:
            if not isinstance(top_data, dict) or not all(
                k in top_data for k in ["name", "depth"]
            ):
                logger.warning(f"Skipping invalid formation top data: {top_data}")
                continue
            t_name = str(top_data["name"]).strip()
            if not t_name:
                continue
            try:
                d_val = float(top_data["depth"])
            except (TypeError, ValueError):
                continue

            def _opt_top_str(val: Any) -> Optional[str]:
                if val is None:
                    return None
                s = str(val).strip()
                if not s or s.lower() in ("nan", "none", "null"):
                    return None
                return s

            fb_val = _opt_top_str(
                top_data.get("fault_block")
                if "fault_block" in top_data
                else top_data.get("block")
            )
            ps_val = _opt_top_str(
                top_data.get("pressure_system")
                if "pressure_system" in top_data
                else top_data.get("system")
            )
            dedup_tops[(t_name.lower(), round(d_val, 4))] = (
                t_name,
                d_val,
                fb_val,
                ps_val,
            )

        if not dedup_tops and not replace:
            return

        if replace:
            self.db_session.query(ORMFormationTop).filter_by(
                well_id=self.well_id
            ).delete(synchronize_session="fetch")
        else:
            existing_tops = list(
                self.db_session.scalars(
                    select(ORMFormationTop).filter_by(well_id=self.well_id)
                ).all()
            )
            for et in existing_tops:
                key = (str(et.name).strip().lower(), round(float(et.depth), 4))
                if key in dedup_tops:
                    self.db_session.delete(et)
        self.db_session.flush()

        for t_name, d_val, fb_val, ps_val in dedup_tops.values():
            orm_top = ORMFormationTop(
                well_id=self.well_id,
                name=t_name,
                depth=d_val,
                fault_block=fb_val,
                pressure_system=ps_val,
            )
            self.db_session.add(orm_top)
        self.db_session.flush()

    def get_formation_tops(self) -> pd.DataFrame:
        """Retrieves all formation tops for the well as a DataFrame."""
        tops = self._orm_well.formation_tops
        if not tops:
            return pd.DataFrame(
                columns=["name", "depth", "fault_block", "pressure_system"]
            )

        data = [
            {
                "name": top.name,
                "depth": top.depth,
                "fault_block": top.fault_block,
                "pressure_system": top.pressure_system,
            }
            for top in tops
        ]
        df = pd.DataFrame(data).sort_values(by="depth").reset_index(drop=True)
        logger.debug(f"Retrieved {len(df)} formation tops for well '{self.name}'.")
        return df

    def delete_fluid_contacts(
        self,
        zones: Optional[List[str]] = None,
        exclude_source_substrings: Optional[List[str]] = None,
    ) -> int:
        """Deletes fluid contacts for the well, optionally filtered by zone(s).

        Args:
            zones (Optional[List[str]]): If provided, only deletes contacts belonging to these zones.
                                         If None, deletes all fluid contacts for this well.
            exclude_source_substrings (Optional[List[str]]): Optional case-insensitive source
                substrings to preserve (e.g. ``["FPT", "MDT", "Manual"]``).

        Returns:
            int: Number of deleted contact records.
        """
        query = self.db_session.query(ORMFluidContact).filter_by(well_id=self.well_id)
        if zones is not None:
            clean_z = [str(z).strip() for z in zones if str(z).strip()]
            if clean_z:
                query = query.filter(ORMFluidContact.zone.in_(clean_z))
        if exclude_source_substrings:
            tokens = [
                str(t).strip().lower()
                for t in exclude_source_substrings
                if str(t).strip()
            ]
            if tokens:
                rows_to_delete = [
                    row
                    for row in query.all()
                    if not any(tok in str(row.source or "").lower() for tok in tokens)
                ]
                deleted_count = 0
                for row in rows_to_delete:
                    self.db_session.delete(row)
                    deleted_count += 1
                self.db_session.flush()
                try:
                    self.db_session.expire(self._orm_well, ["fluid_contacts"])
                except Exception:
                    pass
                logger.info(
                    f"Deleted {deleted_count} fluid contacts for well '{self.name}' "
                    f"(zones={zones}, preserved_tokens={tokens})."
                )
                return deleted_count
        deleted_count = query.delete(synchronize_session="fetch")
        self.db_session.flush()
        try:
            self.db_session.expire(self._orm_well, ["fluid_contacts"])
        except Exception:
            pass
        logger.info(
            f"Deleted {deleted_count} fluid contacts for well '{self.name}' (zones={zones})."
        )
        return deleted_count

    def add_fluid_contacts(
        self,
        contacts: List[Dict[str, Any]],
        replace: bool = False,
        clean_zones: Optional[List[str]] = None,
    ):
        """Adds or updates a list of fluid contacts for the well.

        Provides a clean slate for the zones under purview to maintain consistency.

        Args:
            contacts (List[Dict[str, Any]]): A list of dictionaries, where each
                                              dictionary represents a contact and contains
                                              'name' or 'contact_type', and 'depth' (MDDF).
                                              Optional keys: 'tvdss', 'zone', 'fault_block', 'source', 'remarks'.
                                              'tvdss' should be provided in metres (TVDss); when absent the column
                                              is left NULL (legacy behaviour preserved).
            replace (bool): If True, deletes all existing fluid contacts for this well before inserting.
            clean_zones (Optional[List[str]]): Specific zones under purview to clear before inserting.
                                               If None and replace=False, defaults to cleaning all zones
                                               present in the incoming contacts payload.
        """
        logger.info(
            f"Adding/updating {len(contacts)} fluid contacts for well '{self.name}' (replace={replace}, clean_zones={clean_zones})."
        )
        parsed_contacts: Dict[str, Dict[str, Any]] = {}
        for contact_data in contacts or []:
            if not isinstance(contact_data, dict):
                continue
            raw_c_type = (
                str(contact_data.get("contact_type") or contact_data.get("type") or "")
                .strip()
                .upper()
            )
            raw_name = str(contact_data.get("name") or "").strip()
            zone = str(contact_data.get("zone") or "").strip() or None
            fb = (
                str(
                    contact_data.get("fault_block")
                    or contact_data.get("faultblock")
                    or contact_data.get("block")
                    or ""
                ).strip()
                or None
            )
            source = str(contact_data.get("source") or "").strip() or None
            remarks = (
                str(
                    contact_data.get("remarks")
                    or contact_data.get("remark")
                    or contact_data.get("comment")
                    or ""
                ).strip()
                or None
            )

            c_type = raw_c_type
            if not c_type and raw_name:
                parts = [
                    p.strip().upper() for p in raw_name.replace(":", " - ").split(" - ")
                ]
                c_type = parts[-1] if parts else raw_name.upper()

            c_name = raw_name
            if not c_name:
                c_name = (
                    f"{zone} - {c_type}" if (zone and c_type) else (c_type or "CONTACT")
                )
            elif zone and zone.lower() not in c_name.lower() and c_type:
                c_name = f"{zone} - {c_type}"

            d_raw = contact_data.get("depth")
            if d_raw is None or not c_name:
                continue
            try:
                d_val = float(d_raw)
            except (TypeError, ValueError):
                continue

            tvdss_raw = contact_data.get("tvdss")
            tvdss_val: Optional[float] = None
            if tvdss_raw is not None:
                try:
                    tvdss_val = float(tvdss_raw)
                except (TypeError, ValueError):
                    pass

            parsed_contacts[(c_name, round(d_val, 4))] = {
                "name": c_name,
                "depth": d_val,
                "tvdss": tvdss_val,
                "zone": zone,
                "contact_type": c_type or c_name,
                "fault_block": fb,
                "source": source,
                "remarks": remarks,
            }

        # 1. Clean slate execution:
        if replace:
            self.delete_fluid_contacts()
        elif clean_zones is not None:
            self.delete_fluid_contacts(zones=clean_zones)
        else:
            # Default clean-slate behavior: wipe existing contacts for the zones present in this payload
            zones_to_clean = {
                item["zone"] for item in parsed_contacts.values() if item.get("zone")
            }
            if zones_to_clean:
                self.delete_fluid_contacts(zones=list(zones_to_clean))
            # Also clean matching names for any unassigned general contacts (zone is None)
            unassigned_names = list(
                {
                    item["name"]
                    for item in parsed_contacts.values()
                    if not item.get("zone")
                }
            )
            if unassigned_names:
                self.db_session.query(ORMFluidContact).filter(
                    ORMFluidContact.well_id == self.well_id,
                    ORMFluidContact.name.in_(unassigned_names),
                ).delete(synchronize_session="fetch")
                self.db_session.flush()

        if not parsed_contacts:
            return

        for item in parsed_contacts.values():
            orm_contact = ORMFluidContact(
                well_id=self.well_id,
                name=item["name"],
                depth=item["depth"],
                tvdss=item.get("tvdss"),
                zone=item["zone"],
                contact_type=item["contact_type"],
                fault_block=item["fault_block"],
                source=item["source"],
                remarks=item["remarks"],
            )
            self.db_session.add(orm_contact)
        self.db_session.flush()
        try:
            self.db_session.expire(self._orm_well, ["fluid_contacts"])
        except Exception:
            pass

    def get_fluid_contacts(self) -> pd.DataFrame:
        """Retrieves all fluid contacts for the well as a DataFrame.

        Returns columns: contact_id, name, depth (MDDF), tvdss (TVDss, may be NaN),
        zone, contact_type, fault_block, source, remarks.
        """
        try:
            self.db_session.expire(self._orm_well, ["fluid_contacts"])
        except Exception:
            pass
        contacts = self._orm_well.fluid_contacts
        cols = [
            "name",
            "depth",
            "tvdss",
            "zone",
            "contact_type",
            "fault_block",
            "source",
            "remarks",
        ]
        if not contacts:
            return pd.DataFrame(columns=cols)

        data = [
            {
                "contact_id": c.contact_id,
                "name": c.name,
                "depth": c.depth,
                "tvdss": getattr(c, "tvdss", None),
                "zone": c.zone,
                "contact_type": c.contact_type or c.name,
                "fault_block": c.fault_block,
                "source": c.source,
                "remarks": c.remarks,
            }
            for c in contacts
        ]
        df = pd.DataFrame(data).sort_values(by="depth").reset_index(drop=True)
        logger.debug(f"Retrieved {len(df)} fluid contacts for well '{self.name}'.")
        return df

    def add_pressure_tests(self, tests: List[Dict[str, Any]], replace: bool = False):
        """Adds or updates a list of formation pressure tests for the well.

        Args:
            tests (List[Dict[str, Any]]): A list of dictionaries, where each
                                          dictionary represents a test and must contain
                                          'depth' and 'pressure'. Optional keys:
                                          'pressure_uom', 'mobility' (mD/cP),
                                          'permeability' (mD), 'temperature',
                                          'temperature_uom' (default degC), 'remarks', and the FPT
                                          interpretation keys 'tvdss' (override, m), 'fluid_type'
                                          (GAS/OIL/WATER/UNASSIGNED), 'test_quality'
                                          (VALID/TIGHT/SUPERCHARGED/LOST_SEAL/EXCLUDED) and 'zone'.
            replace (bool): If True, deletes all existing pressure tests for this well before inserting.
        """
        logger.info(
            f"Adding/updating {len(tests)} pressure tests for well '{self.name}' (replace={replace})."
        )

        def _opt_float(v: Any) -> Optional[float]:
            if v is None:
                return None
            if isinstance(v, str) and not v.strip():
                return None
            try:
                f = float(v)
            except (TypeError, ValueError):
                return None
            return f if np.isfinite(f) else None

        dedup_tests: Dict[Tuple[float, float], Dict[str, Any]] = {}
        for test_data in tests or []:
            if not isinstance(test_data, dict) or not all(
                k in test_data for k in ["depth", "pressure"]
            ):
                logger.warning(f"Skipping invalid pressure test data: {test_data}")
                continue
            try:
                d_val = round(float(test_data["depth"]), 4)
                p_val = round(float(test_data["pressure"]), 2)
            except (TypeError, ValueError):
                continue
            if not (np.isfinite(d_val) and np.isfinite(p_val)):
                continue
            uom = str(
                test_data.get("pressure_uom") or test_data.get("pressure_unit") or "psi"
            ).strip()
            t_uom = str(
                test_data.get("temperature_uom")
                or test_data.get("temperature_unit")
                or "degC"
            ).strip()
            remarks_raw = test_data.get("remarks", test_data.get("remark"))
            remarks = (
                str(remarks_raw).strip()
                if remarks_raw is not None
                and str(remarks_raw).strip() not in ("", "nan", "None")
                else None
            )
            dedup_tests[(d_val, p_val)] = {
                "depth": d_val,
                "pressure": p_val,
                "pressure_uom": uom or "psi",
                "mobility": _opt_float(test_data.get("mobility")),
                "permeability": _opt_float(test_data.get("permeability")),
                "temperature": _opt_float(test_data.get("temperature")),
                "temperature_uom": t_uom or "degC",
                "remarks": remarks,
                "tvdss": _opt_float(test_data.get("tvdss")),
                "fluid_type": normalize_fpt_fluid_type(test_data.get("fluid_type")),
                "test_quality": normalize_fpt_test_quality(
                    test_data.get("test_quality")
                ),
                "zone": (
                    str(test_data.get("zone")).strip()
                    if test_data.get("zone") is not None
                    and str(test_data.get("zone")).strip() not in ("", "nan", "None")
                    else None
                ),
                # Provenance supplied by the caller (None = not provided -> keep stored)
                "_qc_source_in": test_data.get("qc_source"),
                "_qc_reason_in": test_data.get("qc_reason"),
            }

        if not dedup_tests and not replace:
            return

        existing_tests = list(
            self.db_session.scalars(
                select(ORMPressureTest).filter_by(well_id=self.well_id)
            ).all()
        )
        stored_qc = {
            (round(float(et.depth), 4), round(float(et.pressure), 2)): (
                et.qc_source,
                et.qc_reason,
                et.remarks,
            )
            for et in existing_tests
        }

        # Remark-driven QC: auto-apply with a review flag; never override manual decisions.
        for key, t_clean in dedup_tests.items():
            src_in = t_clean.pop("_qc_source_in", None)
            reason_in = t_clean.pop("_qc_reason_in", None)
            src_in = str(src_in).strip().lower() if src_in is not None else ""
            stored_src, stored_reason, stored_remark = stored_qc.get(
                key, (None, None, None)
            )
            if src_in in ("", "nan", "none"):
                src, reason = stored_src, stored_reason
            else:
                src, reason = src_in, reason_in
            quality, src, reason = resolve_auto_qc(
                t_clean["remarks"],
                t_clean["pressure"],
                t_clean["test_quality"],
                src,
                reason,
                prev_remark=(stored_remark or "") if key in stored_qc else None,
            )
            t_clean["test_quality"] = quality
            t_clean["qc_source"] = src
            t_clean["qc_reason"] = str(reason)[:255] if reason else None

        if replace:
            self.db_session.query(ORMPressureTest).filter_by(
                well_id=self.well_id
            ).delete(synchronize_session="fetch")
        else:
            for et in existing_tests:
                key = (round(float(et.depth), 4), round(float(et.pressure), 2))
                if key in dedup_tests:
                    self.db_session.delete(et)
        self.db_session.flush()

        for t_clean in dedup_tests.values():
            orm_test = ORMPressureTest(well_id=self.well_id, **t_clean)
            self.db_session.add(orm_test)
        self.db_session.flush()

    def update_pressure_test_interpretations(
        self, updates: List[Dict[str, Any]]
    ) -> int:
        """Batch-update FPT interpretation fields (fluid_type, test_quality, zone, tvdss) by test_id.

        Only keys present in each update dict are modified, so measured values are never touched.

        Returns:
            int: Number of pressure test rows updated.
        """
        by_id: Dict[int, Dict[str, Any]] = {}
        for u in updates or []:
            try:
                by_id[int(u.get("test_id"))] = u
            except (TypeError, ValueError):
                continue
        if not by_id:
            return 0
        rows = list(
            self.db_session.scalars(
                select(ORMPressureTest).filter(
                    ORMPressureTest.well_id == self.well_id,
                    ORMPressureTest.test_id.in_(list(by_id.keys())),
                )
            ).all()
        )
        for row in rows:
            u = by_id[row.test_id]
            if "fluid_type" in u:
                row.fluid_type = normalize_fpt_fluid_type(u.get("fluid_type"))
            if "test_quality" in u:
                row.test_quality = normalize_fpt_test_quality(u.get("test_quality"))
                # Any explicit QC assignment is a user decision (also acknowledges a review flag)
                src = str(u.get("qc_source") or QC_SOURCE_MANUAL).strip().lower()
                row.qc_source = src
                if src == QC_SOURCE_MANUAL:
                    prev = (row.qc_reason or "").strip()
                    if prev and not prev.lower().startswith("reviewed"):
                        prev = f"Reviewed (auto: {prev})"
                    row.qc_reason = prev[:255] or None
                else:
                    row.qc_reason = (str(u.get("qc_reason") or "")[:255]) or None
            if "zone" in u:
                z = u.get("zone")
                row.zone = str(z).strip() if z is not None and str(z).strip() else None
            if "tvdss" in u:
                try:
                    tv = float(u.get("tvdss"))
                    row.tvdss = tv if np.isfinite(tv) else None
                except (TypeError, ValueError):
                    row.tvdss = None
        self.db_session.flush()
        return len(rows)

    def get_pressure_tests(self) -> pd.DataFrame:
        """Retrieves all formation pressure tests for the well as a DataFrame."""
        cols = [
            "test_id",
            "depth",
            "pressure",
            "pressure_uom",
            "mobility",
            "permeability",
            "temperature",
            "temperature_uom",
            "remarks",
            "tvdss",
            "fluid_type",
            "test_quality",
            "zone",
            "qc_source",
            "qc_reason",
        ]
        tests = self._orm_well.pressure_tests
        if not tests:
            return pd.DataFrame(columns=cols)

        data = [
            {
                "test_id": t.test_id,
                "depth": t.depth,
                "pressure": t.pressure,
                "pressure_uom": t.pressure_uom,
                "mobility": t.mobility,
                "permeability": t.permeability,
                "temperature": t.temperature,
                "temperature_uom": t.temperature_uom or "degC",
                "remarks": t.remarks or "",
                "tvdss": t.tvdss,
                "fluid_type": normalize_fpt_fluid_type(t.fluid_type),
                "test_quality": normalize_fpt_test_quality(t.test_quality),
                "zone": t.zone or "",
                "qc_source": t.qc_source or "",
                "qc_reason": t.qc_reason or "",
            }
            for t in tests
        ]
        df = (
            pd.DataFrame(data, columns=cols)
            .sort_values(by="depth")
            .reset_index(drop=True)
        )
        # Keep missing optional measurements as None (JSON-safe) rather than NaN
        for c in ("mobility", "permeability", "temperature", "tvdss"):
            df[c] = df[c].astype(object).where(pd.notna(df[c]), None)
        logger.debug(f"Retrieved {len(df)} pressure tests for well '{self.name}'.")
        return df

    def add_well_surveys(self, surveys: List[Dict[str, Any]], replace: bool = True):
        """Adds or updates a list of well survey points for the well.

        Args:
            surveys (List[Dict[str, Any]]): A list of dictionaries, where each
                                            dictionary represents a survey point and must contain
                                            'md', 'inc', and 'azim'.
            replace (bool): If True, replaces all existing surveys. If False, only replaces
                            surveys at matching MD and appends the rest.
        """
        logger.info(
            f"{'Replacing all' if replace else 'Merging'} survey points for well '{self.name}' with {len(surveys)} points."
        )

        if replace:
            self.db_session.query(ORMWellSurvey).filter_by(well_id=self.well_id).delete(
                synchronize_session="fetch"
            )
            self.db_session.flush()
        else:
            target_mds = [
                round(float(s["md"]), 4)
                for s in (surveys or [])
                if isinstance(s, dict) and "md" in s and s.get("md") is not None
            ]
            if target_mds:
                self.db_session.execute(
                    delete(ORMWellSurvey).where(
                        ORMWellSurvey.well_id == self.well_id,
                        ORMWellSurvey.md.in_(target_mds),
                    )
                )
                self.db_session.flush()

        dedup_surveys: Dict[float, Dict[str, float]] = {}
        for survey_data in surveys or []:
            if not isinstance(survey_data, dict) or not all(
                k in survey_data for k in ["md", "inc", "azim"]
            ):
                logger.warning(f"Skipping invalid well survey data: {survey_data}")
                continue
            try:
                md_v = round(float(survey_data["md"]), 4)
                inc_v = float(survey_data["inc"])
                azim_v = float(survey_data["azim"])
            except (TypeError, ValueError):
                continue
            dedup_surveys[md_v] = {"md": md_v, "inc": inc_v, "azim": azim_v}

        for s_clean in dedup_surveys.values():
            orm_survey = ORMWellSurvey(well_id=self.well_id, **s_clean)
            self.db_session.add(orm_survey)
        self.db_session.flush()

    def get_well_surveys(self) -> pd.DataFrame:
        """Retrieves all well survey points for the well as a DataFrame."""
        surveys = self._orm_well.survey_points
        if not surveys:
            return pd.DataFrame(columns=["md", "inc", "azim"])

        data = [{"md": s.md, "inc": s.inc, "azim": s.azim} for s in surveys]
        df = pd.DataFrame(data).sort_values(by="md").reset_index(drop=True)
        logger.debug(f"Retrieved {len(df)} well survey points for well '{self.name}'.")
        return df

    def _ensure_perforation_schema(self):
        """Ensure the `perforations` table and optional DST / well-test columns exist."""
        try:
            from sqlalchemy import inspect as sa_inspect
            from sqlalchemy import text

            conn = self.db_session.connection()
            inspector = sa_inspect(conn)
            if not inspector.has_table("perforations"):
                ORMPerforation.__table__.create(bind=conn, checkfirst=True)
                return

            existing_cols = {c["name"] for c in inspector.get_columns("perforations")}
            missing = [
                (cn, cd)
                for cn, cd, _ in PERFORATION_TEST_COLUMNS
                if cn not in existing_cols
            ]
            for cn, cd in missing:
                self.db_session.execute(
                    text(f'ALTER TABLE "perforations" ADD COLUMN "{cn}" {cd}')
                )
            if missing:
                self.db_session.flush()
        except Exception:
            pass

    def add_perforations(
        self, perforations: List[Dict[str, Any]], replace: bool = False
    ):
        """Adds or updates a list of perforation intervals for the well.

        Args:
            perforations (List[Dict[str, Any]]): A list of dictionaries, where each
                dictionary represents a perforation interval and contains
                'name' (optional, auto-named if empty), 'top', 'bottom', and optional 'description'.
            replace (bool): If True, deletes all existing perforations for this well before inserting.
        """
        logger.info(
            f"Adding/updating {len(perforations or [])} perforations for well '{self.name}' (replace={replace})."
        )
        self._ensure_perforation_schema()

        dedup_perfs: Dict[tuple, Dict[str, Any]] = {}
        for idx, perf_data in enumerate(perforations or []):
            if not isinstance(perf_data, dict):
                continue
            top_raw = perf_data.get(
                "top",
                perf_data.get(
                    "top_depth", perf_data.get("top_md", perf_data.get("depth"))
                ),
            )
            bot_raw = perf_data.get(
                "bottom",
                perf_data.get(
                    "bottom_depth",
                    perf_data.get("base", perf_data.get("bottom_md", top_raw)),
                ),
            )
            if top_raw is None or bot_raw is None:
                logger.warning(f"Skipping invalid perforation data: {perf_data}")
                continue
            try:
                t_val = round(float(top_raw), 4)
                b_val = round(float(bot_raw), 4)
            except (TypeError, ValueError):
                continue
            if not (np.isfinite(t_val) and np.isfinite(b_val)):
                continue
            if b_val < t_val:
                t_val, b_val = b_val, t_val
            p_name = str(
                perf_data.get("name") or perf_data.get("perf_name") or f"Perf-{idx + 1}"
            ).strip()
            if not p_name:
                p_name = f"Perf-{idx + 1}"
            desc_raw = perf_data.get(
                "description", perf_data.get("remark", perf_data.get("comment"))
            )
            p_desc = (
                str(desc_raw).strip()
                if desc_raw is not None and str(desc_raw).strip() != ""
                else None
            )
            perf_row: Dict[str, Any] = {
                "name": p_name,
                "top": t_val,
                "bottom": b_val,
                "description": p_desc,
            }
            for col_name, _col_def, is_text in PERFORATION_TEST_COLUMNS:
                raw_val = perf_data.get(col_name)
                if raw_val is None or (
                    isinstance(raw_val, str) and raw_val.strip() == ""
                ):
                    perf_row[col_name] = None
                elif is_text:
                    perf_row[col_name] = str(raw_val).strip()
                else:
                    try:
                        f_val = float(raw_val)
                    except (TypeError, ValueError):
                        f_val = None
                    perf_row[col_name] = (
                        f_val if f_val is not None and np.isfinite(f_val) else None
                    )
            dedup_perfs[(p_name, t_val, b_val)] = perf_row

        if not dedup_perfs and not replace:
            return

        if replace:
            self.db_session.query(ORMPerforation).filter_by(
                well_id=self.well_id
            ).delete(synchronize_session="fetch")
        else:
            existing_perfs = list(
                self.db_session.scalars(
                    select(ORMPerforation).filter_by(well_id=self.well_id)
                ).all()
            )
            for ep in existing_perfs:
                key = (
                    str(ep.name).strip(),
                    round(float(ep.top), 4),
                    round(float(ep.bottom), 4),
                )
                if key in dedup_perfs or any(
                    k[0] == str(ep.name).strip() for k in dedup_perfs
                ):
                    self.db_session.delete(ep)
        self.db_session.flush()

        for p_clean in dedup_perfs.values():
            orm_perf = ORMPerforation(well_id=self.well_id, **p_clean)
            self.db_session.add(orm_perf)
        self.db_session.flush()

    def get_perforations(self) -> pd.DataFrame:
        """Retrieves all perforation intervals for the well as a DataFrame."""
        try:
            perfs = self._orm_well.perforations
        except Exception:
            try:
                self.db_session.rollback()
            except Exception:
                pass
            perfs = []

        test_col_names = [c[0] for c in PERFORATION_TEST_COLUMNS]
        if not perfs:
            return pd.DataFrame(
                columns=["name", "top", "bottom", "description"] + test_col_names
            )

        data = []
        for p in perfs:
            row: Dict[str, Any] = {
                "name": p.name,
                "top": float(p.top),
                "bottom": float(p.bottom),
                "description": p.description or "",
            }
            for cn, _cd, is_text in PERFORATION_TEST_COLUMNS:
                v = getattr(p, cn, None)
                row[cn] = v if (is_text or v is None) else float(v)
            data.append(row)
        df = pd.DataFrame(data).sort_values(by=["top", "bottom"]).reset_index(drop=True)
        # Keep missing DST values as None (not NaN) so records stay JSON serialisable.
        for cn in test_col_names:
            df[cn] = df[cn].astype(object).where(df[cn].notna(), None)
        logger.debug(f"Retrieved {len(df)} perforations for well '{self.name}'.")
        return df

    def _ensure_mud_gas_peak_schema(self):
        """Ensure the `mud_gas_peaks` table exists on existing databases."""
        try:
            from sqlalchemy import inspect as sa_inspect

            conn = self.db_session.connection()
            if not sa_inspect(conn).has_table("mud_gas_peaks"):
                ORMMudGasPeak.__table__.create(bind=conn, checkfirst=True)
        except Exception as exc:
            logger.debug(f"Mud gas peak schema check note: {exc}")

    def add_mud_gas_peaks(
        self, peaks: List[Dict[str, Any]], replace: bool = False
    ) -> None:
        """Add, update, or replace discrete mud-gas chromatograph peaks/shows for the well."""
        self._ensure_mud_gas_peak_schema()
        logger.info(
            f"Adding/updating {len(peaks or [])} mud gas peaks for well '{self.name}' (replace={replace})."
        )
        if replace:
            self.db_session.execute(
                delete(ORMMudGasPeak).where(ORMMudGasPeak.well_id == self.well_id)
            )
            self.db_session.flush()

        def _opt_nonneg(val: Any) -> Optional[float]:
            if val is None or val == "":
                return None
            try:
                f = float(val)
                return f if np.isfinite(f) and f >= 0.0 else None
            except (TypeError, ValueError):
                return None

        def _opt_float(val: Any) -> Optional[float]:
            if val is None or val == "":
                return None
            try:
                f = float(val)
                return f if np.isfinite(f) else None
            except (TypeError, ValueError):
                return None

        existing_rows: List[ORMMudGasPeak] = []
        if not replace:
            existing_rows = list(
                self.db_session.scalars(
                    select(ORMMudGasPeak).where(ORMMudGasPeak.well_id == self.well_id)
                )
            )

        for idx, row in enumerate(peaks or []):
            if not isinstance(row, dict):
                continue
            depth_val = _opt_float(
                row.get("depth")
                if row.get("depth") is not None
                else row.get("top", row.get("depth_top", row.get("md")))
            )
            if depth_val is None:
                continue
            bot_val = _opt_float(
                row.get("depth_bottom")
                if row.get("depth_bottom") is not None
                else row.get("bottom", row.get("base"))
            )
            if bot_val is not None and bot_val < depth_val:
                depth_val, bot_val = bot_val, depth_val
            name_raw = str(row.get("name") or row.get("show_name") or "").strip()
            name_val = (
                name_raw
                if name_raw and name_raw.lower() not in ("nan", "none")
                else f"Peak-{idx + 1}"
            )
            rem_raw = str(row.get("remarks") or row.get("remark") or "").strip()
            rem_val = (
                rem_raw if rem_raw and rem_raw.lower() not in ("nan", "none") else None
            )

            fields = {
                "name": name_val,
                "depth": float(depth_val),
                "depth_bottom": float(bot_val) if bot_val is not None else None,
                "tgas": _opt_nonneg(row.get("tgas", row.get("tg"))),
                "c1": _opt_nonneg(row.get("c1")),
                "c2": _opt_nonneg(row.get("c2")),
                "c3": _opt_nonneg(row.get("c3")),
                "ic4": _opt_nonneg(row.get("ic4")),
                "nc4": _opt_nonneg(row.get("nc4")),
                "c4": _opt_nonneg(row.get("c4")),
                "ic5": _opt_nonneg(row.get("ic5")),
                "nc5": _opt_nonneg(row.get("nc5")),
                "c5": _opt_nonneg(row.get("c5")),
                "remarks": rem_val,
            }

            matched = None
            if not replace:
                for ex in existing_rows:
                    if abs(float(ex.depth) - fields["depth"]) <= 1e-3 and (
                        (ex.name or "") == fields["name"]
                    ):
                        matched = ex
                        break
            if matched is not None:
                for k, v in fields.items():
                    setattr(matched, k, v)
            else:
                obj = ORMMudGasPeak(well_id=self.well_id, **fields)
                self.db_session.add(obj)
                existing_rows.append(obj)

        self.db_session.flush()

    def get_mud_gas_peaks(self) -> pd.DataFrame:
        """Retrieves all discrete mud-gas peaks/shows for the well as a DataFrame."""
        cols = [
            "peak_id",
            "name",
            "depth",
            "depth_bottom",
            "tgas",
            "c1",
            "c2",
            "c3",
            "ic4",
            "nc4",
            "c4",
            "ic5",
            "nc5",
            "c5",
            "remarks",
        ]
        try:
            self._ensure_mud_gas_peak_schema()
            peaks = list(
                self.db_session.scalars(
                    select(ORMMudGasPeak)
                    .where(ORMMudGasPeak.well_id == self.well_id)
                    .order_by(ORMMudGasPeak.depth)
                )
            )
        except Exception:
            try:
                self.db_session.rollback()
            except Exception:
                pass
            peaks = []

        if not peaks:
            return pd.DataFrame(columns=cols)

        data = [
            {
                "peak_id": int(p.peak_id),
                "name": p.name or "",
                "depth": float(p.depth),
                "depth_bottom": float(p.depth_bottom)
                if p.depth_bottom is not None
                else None,
                "tgas": float(p.tgas) if p.tgas is not None else None,
                "c1": float(p.c1) if p.c1 is not None else None,
                "c2": float(p.c2) if p.c2 is not None else None,
                "c3": float(p.c3) if p.c3 is not None else None,
                "ic4": float(p.ic4) if p.ic4 is not None else None,
                "nc4": float(p.nc4) if p.nc4 is not None else None,
                "c4": float(p.c4) if p.c4 is not None else None,
                "ic5": float(p.ic5) if p.ic5 is not None else None,
                "nc5": float(p.nc5) if p.nc5 is not None else None,
                "c5": float(p.c5) if p.c5 is not None else None,
                "remarks": p.remarks or "",
            }
            for p in peaks
        ]
        return pd.DataFrame(data).sort_values(by=["depth"]).reset_index(drop=True)

    def _ensure_hole_section_schema(self):
        """Ensure the `hole_sections` table and all extended columns exist."""
        try:
            from sqlalchemy import inspect as sa_inspect
            from sqlalchemy import text

            conn = self.db_session.connection()
            inspector = sa_inspect(conn)
            if not inspector.has_table("hole_sections"):
                ORMHoleSection.__table__.create(bind=conn, checkfirst=True)
                return

            existing_cols = {c["name"] for c in inspector.get_columns("hole_sections")}
            migrations = [
                ("bht", "REAL"),
                ("bht_depth", "REAL"),
                ("rm", "REAL"),
                ("rm_temp", "REAL"),
                ("rmc", "REAL"),
                ("rmc_temp", "REAL"),
                ("filtrate_density", "REAL"),
                ("kcl_pct", "REAL"),
                ("barite", "BOOLEAN"),
            ]
            missing = [(cn, cd) for cn, cd in migrations if cn not in existing_cols]
            if missing:
                for cn, cd in missing:
                    self.db_session.execute(
                        text(f'ALTER TABLE "hole_sections" ADD COLUMN "{cn}" {cd}')
                    )
                self.db_session.flush()
        except Exception:
            pass

    def add_hole_sections(
        self, hole_sections: List[Dict[str, Any]], replace: bool = False
    ):
        """Adds or updates a list of wellbore hole sections / mud program intervals for the well.

        Args:
            hole_sections (List[Dict[str, Any]]): List of hole section dicts containing
                'name' (optional), 'top', 'bottom', 'bit_size', 'mud_type', 'mud_weight',
                'mud_salinity', 'rmf', 'rmf_temp', 'bht', 'bht_depth', 'rm', 'rm_temp',
                'rmc', 'rmc_temp', 'filtrate_density', 'kcl_pct', 'barite'.
            replace (bool): If True, deletes all existing hole sections for this well before inserting.
        """
        logger.info(
            f"Adding/updating {len(hole_sections or [])} hole sections for well '{self.name}' (replace={replace})."
        )
        self._ensure_hole_section_schema()

        def _opt_float(val: Any) -> Optional[float]:
            if val is None or str(val).strip() in ("", "nan", "None"):
                return None
            try:
                f = float(val)
                return round(f, 6) if np.isfinite(f) else None
            except (TypeError, ValueError):
                return None

        def _opt_bool(val: Any) -> Optional[bool]:
            if val is None:
                return None
            if isinstance(val, bool):
                return val
            s = str(val).strip().lower()
            if s in ("", "nan", "none"):
                return None
            if s in ("1", "true", "yes", "y", "barite", "t"):
                return True
            if s in ("0", "false", "no", "n", "f"):
                return False
            return None

        dedup_sections: Dict[tuple, Dict[str, Any]] = {}
        for idx, sec_data in enumerate(hole_sections or []):
            if not isinstance(sec_data, dict):
                continue
            top_raw = sec_data.get(
                "top",
                sec_data.get(
                    "top_depth", sec_data.get("top_md", sec_data.get("depth"))
                ),
            )
            bot_raw = sec_data.get(
                "bottom",
                sec_data.get(
                    "bottom_depth",
                    sec_data.get("base", sec_data.get("bottom_md", top_raw)),
                ),
            )
            if top_raw is None or bot_raw is None:
                logger.warning(f"Skipping invalid hole section data: {sec_data}")
                continue
            try:
                t_val = round(float(top_raw), 4)
                b_val = round(float(bot_raw), 4)
            except (TypeError, ValueError):
                continue
            if not (np.isfinite(t_val) and np.isfinite(b_val)):
                continue
            if b_val < t_val:
                t_val, b_val = b_val, t_val

            bs_val = _opt_float(
                sec_data.get(
                    "bit_size", sec_data.get("bit_size_in", sec_data.get("bs"))
                )
            )
            default_label = (
                f'{bs_val:g}" Section'
                if bs_val and bs_val > 0
                else f"Section-{idx + 1}"
            )
            s_name = str(
                sec_data.get("name") or sec_data.get("section_name") or default_label
            ).strip()
            if not s_name:
                s_name = default_label

            mt_raw = str(sec_data.get("mud_type") or "WBM").strip().upper()
            if mt_raw in ("OBM", "OIL", "OIL-BASED", "OIL_BASED"):
                mt_val = "OBM"
            elif mt_raw in ("SBM", "SYNTHETIC", "SOBM"):
                mt_val = "SBM"
            else:
                mt_val = "WBM"

            mw_val = _opt_float(
                sec_data.get("mud_weight", sec_data.get("mud_weight_ppg"))
            )
            sal_val = _opt_float(
                sec_data.get(
                    "mud_salinity",
                    sec_data.get("salinity_ppm", sec_data.get("salinity")),
                )
            )
            rmf_val = _opt_float(sec_data.get("rmf"))
            rmf_temp_val = _opt_float(
                sec_data.get("rmf_temp", sec_data.get("rmf_temp_c"))
            )
            bht_val = _opt_float(sec_data.get("bht", sec_data.get("bht_c")))
            bht_depth_val = _opt_float(sec_data.get("bht_depth"))
            rm_val = _opt_float(sec_data.get("rm"))
            rm_temp_val = _opt_float(sec_data.get("rm_temp", sec_data.get("rm_temp_c")))
            rmc_val = _opt_float(sec_data.get("rmc"))
            rmc_temp_val = _opt_float(
                sec_data.get("rmc_temp", sec_data.get("rmc_temp_c"))
            )
            filt_den_val = _opt_float(
                sec_data.get(
                    "filtrate_density",
                    sec_data.get(
                        "obm_base_density", sec_data.get("mud_filtrate_density")
                    ),
                )
            )
            kcl_val = _opt_float(
                sec_data.get(
                    "kcl_pct",
                    sec_data.get("mud_potassium_pct", sec_data.get("kcl")),
                )
            )
            barite_val = _opt_bool(sec_data.get("barite", sec_data.get("has_barite")))

            dedup_sections[(s_name, t_val, b_val)] = {
                "name": s_name,
                "top": t_val,
                "bottom": b_val,
                "bit_size": bs_val,
                "mud_type": mt_val,
                "mud_weight": mw_val,
                "mud_salinity": sal_val,
                "rmf": rmf_val,
                "rmf_temp": rmf_temp_val,
                "bht": bht_val,
                "bht_depth": bht_depth_val,
                "rm": rm_val,
                "rm_temp": rm_temp_val,
                "rmc": rmc_val,
                "rmc_temp": rmc_temp_val,
                "filtrate_density": filt_den_val,
                "kcl_pct": kcl_val,
                "barite": barite_val,
            }

        if not dedup_sections and not replace:
            return

        if replace:
            self.db_session.query(ORMHoleSection).filter_by(
                well_id=self.well_id
            ).delete(synchronize_session="fetch")
        else:
            existing_secs = list(
                self.db_session.scalars(
                    select(ORMHoleSection).filter_by(well_id=self.well_id)
                ).all()
            )
            for es in existing_secs:
                key = (
                    str(es.name).strip(),
                    round(float(es.top), 4),
                    round(float(es.bottom), 4),
                )
                if key in dedup_sections or any(
                    k[0] == str(es.name).strip() for k in dedup_sections
                ):
                    self.db_session.delete(es)
        self.db_session.flush()

        for s_clean in dedup_sections.values():
            orm_sec = ORMHoleSection(well_id=self.well_id, **s_clean)
            self.db_session.add(orm_sec)
        self.db_session.flush()

    def get_hole_sections(self) -> pd.DataFrame:
        """Retrieves all hole sections for the well as a DataFrame."""
        try:
            self._ensure_hole_section_schema()
            secs = self._orm_well.hole_sections
        except Exception:
            try:
                self.db_session.rollback()
            except Exception:
                pass
            secs = []

        cols = [
            "name",
            "top",
            "bottom",
            "bit_size",
            "mud_type",
            "mud_weight",
            "mud_salinity",
            "rmf",
            "rmf_temp",
            "bht",
            "bht_depth",
            "rm",
            "rm_temp",
            "rmc",
            "rmc_temp",
            "filtrate_density",
            "kcl_pct",
            "barite",
        ]
        if not secs:
            return pd.DataFrame(columns=cols)

        data = [
            {
                "name": s.name,
                "top": float(s.top),
                "bottom": float(s.bottom),
                "bit_size": float(s.bit_size) if s.bit_size is not None else None,
                "mud_type": (s.mud_type or "WBM").upper(),
                "mud_weight": float(s.mud_weight) if s.mud_weight is not None else None,
                "mud_salinity": float(s.mud_salinity)
                if s.mud_salinity is not None
                else None,
                "rmf": float(s.rmf) if s.rmf is not None else None,
                "rmf_temp": float(s.rmf_temp) if s.rmf_temp is not None else None,
                "bht": float(s.bht) if getattr(s, "bht", None) is not None else None,
                "bht_depth": float(s.bht_depth)
                if getattr(s, "bht_depth", None) is not None
                else None,
                "rm": float(s.rm) if getattr(s, "rm", None) is not None else None,
                "rm_temp": float(s.rm_temp)
                if getattr(s, "rm_temp", None) is not None
                else None,
                "rmc": float(s.rmc) if getattr(s, "rmc", None) is not None else None,
                "rmc_temp": float(s.rmc_temp)
                if getattr(s, "rmc_temp", None) is not None
                else None,
                "filtrate_density": float(s.filtrate_density)
                if getattr(s, "filtrate_density", None) is not None
                else None,
                "kcl_pct": float(s.kcl_pct)
                if getattr(s, "kcl_pct", None) is not None
                else None,
                "barite": bool(s.barite)
                if getattr(s, "barite", None) is not None
                else None,
            }
            for s in secs
        ]
        df = pd.DataFrame(data).sort_values(by=["top", "bottom"]).reset_index(drop=True)
        logger.debug(f"Retrieved {len(df)} hole sections for well '{self.name}'.")
        return df

    def add_core_sample_with_measurements(
        self,
        sample_name: str,
        depth: float,
        measurements: Optional[List[Dict[str, Any]]] = None,
        facies: Optional[str] = None,
        description: Optional[str] = None,
        remark: Optional[str] = None,
        relperm_data: Optional[List[Dict[str, Any]]] = None,
        pc_data: Optional[List[Dict[str, Any]]] = None,
        drying_method: Optional[str] = None,
    ):
        """Adds a core sample and its associated measurements to the well.

        This is a comprehensive method to add a core plug and all its related
        SCAL data (point measurements, rel-perm, and pc curves) in one go.
        Child collections (measurements, relperm_data, pc_data) are only replaced
        when explicitly provided (not None), allowing RCA and SCAL updates to
        coexist on the same core sample without wiping each other.

        Args:
            sample_name (str): The unique name or ID of the core sample.
            depth (float): The depth from which the sample was taken.
            description (Optional[str]): A geological description of the core sample.
            remark (Optional[str]): A remark about data quality, depth shifts, etc.
            measurements (Optional[List[Dict[str, Any]]]): List of point measurements.
                Each dict must contain 'property_name', 'value', and optionally 'unit'.
                Example: [{'property_name': 'POR', 'value': 0.21, 'unit': 'v/v'}]
            relperm_data (Optional[List[Dict[str, Any]]]): List of relative permeability points.
                Each dict must contain 'saturation', 'kr', and 'phase'.
            pc_data (Optional[List[Dict[str, Any]]]): List of capillary pressure points.
                Each dict must contain 'saturation', 'pressure', and optionally 'experiment_type' and 'cycle'.
        """
        logger.info(
            f"Adding core sample '{sample_name}' at depth {depth} for well '{self.name}'."
        )

        # Create or get the core sample by sample_name first, then fallback to approximate depth (handles float32 REAL rounding)
        depth_val = round(float(depth), 4)
        existing_samples = list(
            self.db_session.scalars(
                select(ORMCoreSample).filter_by(well_id=self.well_id)
            ).all()
        )
        # Match sample by exact (sample_name, depth) within tolerance
        orm_sample = next(
            (
                s
                for s in existing_samples
                if s.sample_name == sample_name
                and abs(float(s.depth) - depth_val) < 1e-3
            ),
            None,
        )

        if not orm_sample:
            orm_sample = ORMCoreSample(
                well_id=self.well_id,
                sample_name=sample_name,
                depth=depth_val,
                facies=facies,
                drying_method=drying_method,
                description=description,
                remark=remark,
            )
            self.db_session.add(orm_sample)
            self.db_session.flush()  # Ensure we get the sample_id
        else:
            # Update depth if no other sample already occupies that 32-bit REAL depth
            if abs(float(orm_sample.depth) - depth_val) >= 1e-4:
                target_f32 = float(np.float32(depth_val))
                conflict_depth = any(
                    s.sample_id != orm_sample.sample_id
                    and float(np.float32(s.depth)) == target_f32
                    for s in existing_samples
                )
                if not conflict_depth:
                    orm_sample.depth = depth_val
            if facies is not None:
                orm_sample.facies = facies
            if drying_method is not None:
                orm_sample.drying_method = drying_method
            if description is not None:
                orm_sample.description = description
            if remark is not None:
                orm_sample.remark = remark
            # Clear child collections via delete-orphan cascade (safe for both persistent and pending items)
            if measurements is not None:
                orm_sample.measurements.clear()
            if relperm_data is not None:
                orm_sample.relperm_data.clear()
            if pc_data is not None:
                orm_sample.capillary_pressure_data.clear()
            self.db_session.flush()

        # Add point measurements (deduplicate by property_name)
        if measurements:
            dedup_meas: Dict[str, Dict[str, Any]] = {}
            for m_data in measurements:
                prop_name = str(m_data.get("property_name", "")).strip()
                val = m_data.get("value")
                if not prop_name or val is None:
                    continue
                dedup_meas[prop_name.upper()] = {
                    "property_name": prop_name,
                    "value": float(val),
                    "unit": m_data.get("unit"),
                }
            for m_clean in dedup_meas.values():
                orm_measurement = ORMCoreMeasurement(
                    sample_id=orm_sample.sample_id, **m_clean
                )
                orm_sample.measurements.append(orm_measurement)

        # Add relative permeability data (normalise fluid_system/phase/process; deduplicate)
        if relperm_data:
            dedup_rp: Dict[tuple, Dict[str, Any]] = {}
            for rp_data in relperm_data:
                if not isinstance(rp_data, dict):
                    continue
                sat_val = self._relperm_float(
                    rp_data.get("saturation", rp_data.get("sw", rp_data.get("sg")))
                )
                kr_val = self._relperm_float(rp_data.get("kr"))
                phase_raw = str(rp_data.get("phase") or "").strip().lower()
                phase_val = self._RELPERM_PHASE_ALIASES.get(phase_raw, phase_raw)
                if sat_val is None or kr_val is None or not phase_val:
                    continue
                fs_val = self._normalize_relperm_fluid_system(
                    rp_data.get("fluid_system"),
                    default="gas_oil" if phase_val == "gas" else "water_oil",
                )
                process_val = (
                    self._normalize_relperm_process(rp_data.get("process"))
                    or "drainage"
                )
                dedup_rp[(fs_val, phase_val, round(sat_val, 6), process_val)] = {
                    "fluid_system": fs_val,
                    "saturation": sat_val,
                    "kr": kr_val,
                    "phase": phase_val,
                    "process": process_val,
                    "method": self._normalize_relperm_method(rp_data.get("method")),
                }
            for rp_clean in dedup_rp.values():
                orm_relperm = ORMRelativePermeability(
                    sample_id=orm_sample.sample_id, **rp_clean
                )
                orm_sample.relperm_data.append(orm_relperm)

        # Add capillary pressure data (normalize cycle & deduplicate by (pressure, saturation, experiment_type, cycle))
        if pc_data:
            dedup_pc: Dict[tuple, Dict[str, Any]] = {}
            for pc_point in pc_data:
                sat_raw = pc_point.get("saturation", pc_point.get("sw"))
                pres_raw = pc_point.get("pressure", pc_point.get("pc"))
                if sat_raw is None or pres_raw is None:
                    continue
                try:
                    sat_val = float(sat_raw)
                    pres_val = float(pres_raw)
                except (TypeError, ValueError):
                    continue
                exp_type = (
                    pc_point.get("experiment_type") or pc_point.get("type") or "micp"
                )
                raw_cycle = str(pc_point.get("cycle") or "drainage").strip().lower()
                cycle_val = "imbibition" if raw_cycle.startswith("imb") else "drainage"
                dedup_pc[
                    (round(pres_val, 4), round(sat_val, 6), str(exp_type), cycle_val)
                ] = {
                    "saturation": sat_val,
                    "pressure": pres_val,
                    "experiment_type": str(exp_type),
                    "cycle": cycle_val,
                }
            for pc_clean in dedup_pc.values():
                orm_pc = ORMCapillaryPressure(
                    sample_id=orm_sample.sample_id, **pc_clean
                )
                orm_sample.capillary_pressure_data.append(orm_pc)

        self.db_session.flush()
        logger.debug(
            f"Successfully added/updated data for core sample '{sample_name}'."
        )

    def replace_rca_samples(self, samples: List[Dict[str, Any]], append: bool = False):
        """Replaces or appends RCA point measurements across the well's core samples while preserving SCAL data."""
        dedup_by_key: Dict[Tuple[str, float], Dict[str, Any]] = {}

        for idx, s in enumerate(samples or []):
            if not isinstance(s, dict):
                continue
            depth_raw = s.get("depth")
            if depth_raw is None or str(depth_raw).strip() == "":
                continue
            try:
                depth_val = round(float(depth_raw), 4)
            except (TypeError, ValueError):
                continue
            sname = str(s.get("sample_name") or f"RCA-{idx + 1}").strip()
            if not sname:
                sname = f"RCA-{idx + 1}"

            key = (sname, depth_val)

            meas_list: List[Dict[str, Any]] = list(s.get("measurements") or [])
            poro = s.get("porosity", s.get("cpore"))
            perm = s.get("permeability", s.get("cperm"))
            grain_density = s.get(
                "grain_density", s.get("cgd", s.get("CGD", s.get("rhog")))
            )
            qv_val = s.get(
                "qv", s.get("QV", s.get("qv_core", s.get("QV_CORE", s.get("cec_qv"))))
            )
            poro_amb = s.get("porosity_amb", s.get("cpore_amb", s.get("cpore_ori")))
            perm_air = s.get("perm_air", s.get("cperm_air", s.get("cperm_ori")))
            perm_vert = s.get(
                "permeability_vertical", s.get("cpermv", s.get("CPERMV", s.get("kv")))
            )
            sw_val = s.get("sw", s.get("csat_water", s.get("CSAT_WATER")))
            so_val = s.get("so", s.get("csat_oil", s.get("CSAT_OIL")))
            m_val = s.get("m", s.get("M", s.get("m_core", s.get("M_CORE"))))
            n_val = s.get("n", s.get("N", s.get("n_core", s.get("N_CORE"))))
            raw_depth_val = s.get("raw_depth", s.get("driller_depth"))
            shift_m_val = s.get("shift_m")
            if poro is not None and str(poro).strip() != "":
                try:
                    meas_list.append(
                        {"property_name": "CPORE", "value": float(poro), "unit": "v/v"}
                    )
                except (TypeError, ValueError):
                    pass
            if perm is not None and str(perm).strip() != "":
                try:
                    meas_list.append(
                        {"property_name": "CPERM", "value": float(perm), "unit": "mD"}
                    )
                except (TypeError, ValueError):
                    pass
            if grain_density is not None and str(grain_density).strip() != "":
                try:
                    meas_list.append(
                        {
                            "property_name": "CGRAIN_DENSITY",
                            "value": float(grain_density),
                            "unit": "g/cc",
                        }
                    )
                except (TypeError, ValueError):
                    pass
            if qv_val is not None and str(qv_val).strip() != "":
                try:
                    meas_list.append(
                        {
                            "property_name": "QV",
                            "value": float(qv_val),
                            "unit": "meq/mL",
                        }
                    )
                except (TypeError, ValueError):
                    pass
            if m_val is not None and str(m_val).strip() != "":
                try:
                    meas_list.append(
                        {
                            "property_name": "M_CORE",
                            "value": float(m_val),
                            "unit": "",
                        }
                    )
                except (TypeError, ValueError):
                    pass
            if n_val is not None and str(n_val).strip() != "":
                try:
                    meas_list.append(
                        {
                            "property_name": "N_CORE",
                            "value": float(n_val),
                            "unit": "",
                        }
                    )
                except (TypeError, ValueError):
                    pass
            if poro_amb is not None and str(poro_amb).strip() != "":
                try:
                    meas_list.append(
                        {
                            "property_name": "CPORE_AMB",
                            "value": float(poro_amb),
                            "unit": "v/v",
                        }
                    )
                except (TypeError, ValueError):
                    pass
            if perm_air is not None and str(perm_air).strip() != "":
                try:
                    meas_list.append(
                        {
                            "property_name": "CPERM_AIR",
                            "value": float(perm_air),
                            "unit": "mD",
                        }
                    )
                except (TypeError, ValueError):
                    pass
            if perm_vert is not None and str(perm_vert).strip() != "":
                try:
                    meas_list.append(
                        {
                            "property_name": "CPERMV",
                            "value": float(perm_vert),
                            "unit": "mD",
                        }
                    )
                except (TypeError, ValueError):
                    pass
            if sw_val is not None and str(sw_val).strip() != "":
                try:
                    meas_list.append(
                        {
                            "property_name": "CSAT_WATER",
                            "value": float(sw_val),
                            "unit": "v/v",
                        }
                    )
                except (TypeError, ValueError):
                    pass
            if so_val is not None and str(so_val).strip() != "":
                try:
                    meas_list.append(
                        {
                            "property_name": "CSAT_OIL",
                            "value": float(so_val),
                            "unit": "v/v",
                        }
                    )
                except (TypeError, ValueError):
                    pass
            if raw_depth_val is not None and str(raw_depth_val).strip() != "":
                try:
                    meas_list.append(
                        {
                            "property_name": "RAW_DEPTH",
                            "value": float(raw_depth_val),
                            "unit": "m",
                        }
                    )
                except (TypeError, ValueError):
                    pass
            if shift_m_val is not None and str(shift_m_val).strip() != "":
                try:
                    meas_list.append(
                        {
                            "property_name": "SHIFT_M",
                            "value": float(shift_m_val),
                            "unit": "m",
                        }
                    )
                except (TypeError, ValueError):
                    pass
            raw_facies = s.get(
                "facies",
                s.get("FACIES", s.get("lithofacies", s.get("geological_facies"))),
            )
            facies_val: Optional[str] = None
            if raw_facies is not None:
                f_str = str(raw_facies).strip()
                if f_str and f_str.lower() not in ("nan", "none"):
                    facies_val = f_str
            raw_drying = s.get("drying_method", s.get("DRYING_METHOD", s.get("drying")))
            drying_val: Optional[str] = None
            if raw_drying is not None:
                d_str = str(raw_drying).strip()
                if d_str and d_str.lower() not in ("nan", "none"):
                    drying_val = d_str
            dedup_by_key[key] = {
                "sample_name": sname,
                "depth": depth_val,
                "measurements": meas_list,
                "facies": facies_val,
                "drying_method": drying_val,
                "description": s.get("description"),
                "remark": s.get("remark"),
            }

        parsed_samples = list(dedup_by_key.values())

        if not append:
            # Clear all existing RCA measurements for this well, and remove any core sample that has no SCAL data
            existing_orm_samples = list(
                self.db_session.scalars(
                    select(ORMCoreSample).where(ORMCoreSample.well_id == self.well_id)
                ).all()
            )
            old_poro_depths: List[float] = []
            old_perm_depths: List[float] = []
            for orm_sample in existing_orm_samples:
                try:
                    sd = float(orm_sample.depth)
                except (TypeError, ValueError):
                    sd = None
                if sd is not None and math.isfinite(sd):
                    for m in orm_sample.measurements or []:
                        p_up = str(m.property_name or "").upper()
                        if p_up in ("POR", "CPORE", "POROSITY"):
                            old_poro_depths.append(sd)
                        elif p_up in ("PERM", "CPERM", "PERMEABILITY"):
                            old_perm_depths.append(sd)
                orm_sample.measurements.clear()
                orm_sample.facies = None
                orm_sample.drying_method = None
                if (
                    not orm_sample.capillary_pressure_data
                    and not orm_sample.relperm_data
                    and not orm_sample.relperm_conditions
                ):
                    if orm_sample in self._orm_well.core_samples:
                        self._orm_well.core_samples.remove(orm_sample)
                    else:
                        self.db_session.delete(orm_sample)
            self.db_session.flush()

            # Anti-circularity guard: when a pure-RCA well had CPORE/CPERM curves mirrored to
            # curve_data (e.g. via Core Depth Shift or Overburden) and the user explicitly deletes
            # RCA rows, remove only those deleted depths from non-LAS curve_data so deleted plugs
            # do not resurrect on reload, while never touching LAS-imported CPORE/CPERM curves.
            new_poro_depths = [
                float(item["depth"])
                for item in parsed_samples
                if any(
                    str(m.get("property_name", "")).upper()
                    in ("POR", "CPORE", "POROSITY")
                    for m in (item.get("measurements") or [])
                )
            ]
            new_perm_depths = [
                float(item["depth"])
                for item in parsed_samples
                if any(
                    str(m.get("property_name", "")).upper()
                    in ("PERM", "CPERM", "PERMEABILITY")
                    for m in (item.get("measurements") or [])
                )
            ]
            hdr = self.header_data if isinstance(self.header_data, dict) else {}
            las_lineage_curves = {
                str(entry.get("stored_curve") or entry.get("raw_curve") or "")
                .strip()
                .upper()
                for entry in (hdr.get("curve_lineage") or [])
                if isinstance(entry, dict)
            }
            for mnem, old_ds, new_ds in (
                ("CPORE", old_poro_depths, new_poro_depths),
                ("CPERM", old_perm_depths, new_perm_depths),
            ):
                if not old_ds or mnem in las_lineage_curves:
                    continue
                removed_ds = [
                    d for d in old_ds if all(abs(d - nd) > 0.01 for nd in new_ds)
                ]
                if not removed_ds:
                    continue
                orm_curve = next(
                    (
                        c
                        for c in (self._orm_well.curves or [])
                        if str(c.mnemonic).upper() == mnem
                    ),
                    None,
                )
                if orm_curve is None or orm_curve.curve_id is None:
                    continue
                cd_rows = self.db_session.execute(
                    select(ORMCurveData.curve_data_id, ORMCurveData.depth).where(
                        ORMCurveData.curve_id == orm_curve.curve_id,
                        ORMCurveData.value_numeric.is_not(None),
                    )
                ).all()
                # Only prune when curve_data is a mirror of RCA (not a larger LAS core dataset)
                if not cd_rows or len(cd_rows) > len(old_ds) + 2:
                    continue
                delete_ids = [
                    cid
                    for cid, cd_depth in cd_rows
                    if any(abs(float(cd_depth) - rd) <= 0.5 for rd in removed_ds)
                    and all(abs(float(cd_depth) - nd) > 0.5 for nd in new_ds)
                ]
                if delete_ids:
                    self.db_session.execute(
                        delete(ORMCurveData).where(
                            ORMCurveData.curve_data_id.in_(delete_ids)
                        )
                    )
                    self._bump_curve_versions([orm_curve])
                    self._invalidate_parquet_snapshot()

        for item in parsed_samples:
            self.add_core_sample_with_measurements(
                sample_name=item["sample_name"],
                depth=item["depth"],
                measurements=item["measurements"],
                facies=item["facies"],
                drying_method=item["drying_method"],
                description=item["description"],
                remark=item["remark"],
                relperm_data=None,
                pc_data=None,
            )
        self.db_session.flush()

    def seed_rca_samples_from_las(
        self,
        samples: List[Dict[str, Any]],
        depth_tol_m: float = 0.16,
    ) -> Dict[str, int]:
        """Idempotently seed discrete LAS-extracted core plugs into `core_samples`.

        - Preserves all existing RCA/SCAL samples and their `sample_name`, `pc_data`,
          and `relperm_data`.
        - When an existing sample already sits within `depth_tol_m`, only fills missing
          measurement properties (never overwriting existing RCA/SCAL values).
        - Creates new `CoreSample` records for depths not yet covered.
        """
        if not samples:
            return {"added": 0, "enriched": 0, "total_extracted": 0}

        existing_samples = list(
            self.db_session.scalars(
                select(ORMCoreSample)
                .options(selectinload(ORMCoreSample.measurements))
                .where(ORMCoreSample.well_id == self.well_id)
            ).all()
        )
        existing_names = {str(s.sample_name).strip() for s in existing_samples}
        added = 0
        enriched = 0
        next_seq = 1

        def _build_prop_map(item: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
            props: Dict[str, Dict[str, Any]] = {}
            specs = (
                ("porosity", "CPORE", "v/v"),
                ("permeability", "CPERM", "mD"),
                ("permeability_vertical", "CPERMV", "mD"),
                ("grain_density", "CGRAIN_DENSITY", "g/cc"),
                ("sw", "CSAT_WATER", "v/v"),
                ("so", "CSAT_OIL", "v/v"),
                ("qv", "QV", "meq/mL"),
                ("raw_depth", "RAW_DEPTH", "m"),
                ("shift_m", "SHIFT_M", "m"),
            )
            for key, pname, unit in specs:
                val = item.get(key)
                if val is None or str(val).strip() == "":
                    continue
                try:
                    fv = float(val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv):
                    props[pname] = {
                        "property_name": pname,
                        "value": fv,
                        "unit": unit,
                    }
            return props

        for item in samples:
            if not isinstance(item, dict):
                continue
            try:
                d_val = round(float(item["depth"]), 4)
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(d_val):
                continue
            new_props = _build_prop_map(item)
            if not any(
                k in new_props
                for k in (
                    "CPORE",
                    "CPERM",
                    "CPERMV",
                    "CGRAIN_DENSITY",
                    "CSAT_WATER",
                    "CSAT_OIL",
                    "QV",
                )
            ):
                continue

            # Find closest existing CoreSample within depth_tol_m
            nearest_existing: Optional[ORMCoreSample] = None
            nearest_dist = float("inf")
            for es in existing_samples:
                try:
                    ed = float(es.depth)
                except (TypeError, ValueError):
                    continue
                dist = abs(ed - d_val)
                if dist <= depth_tol_m and dist < nearest_dist:
                    nearest_dist = dist
                    nearest_existing = es

            if nearest_existing is not None:
                present_props = {
                    str(m.property_name).upper()
                    for m in (nearest_existing.measurements or [])
                }
                # Treat POR/POROSITY as covering CPORE and PERM/PERMEABILITY as covering CPERM
                if present_props & {"POR", "CPORE", "POROSITY"}:
                    present_props.add("CPORE")
                if present_props & {"PERM", "CPERM", "PERMEABILITY"}:
                    present_props.add("CPERM")
                missing_meas = [
                    m for pname, m in new_props.items() if pname not in present_props
                ]
                if missing_meas:
                    for m in missing_meas:
                        nearest_existing.measurements.append(
                            ORMCoreMeasurement(
                                property_name=m["property_name"],
                                value=float(m["value"]),
                                unit=m.get("unit"),
                            )
                        )
                    enriched += 1
                continue

            raw_name = str(item.get("sample_name") or "").strip()
            sname = raw_name if raw_name and raw_name not in existing_names else ""
            if not sname:
                while f"LAS-{next_seq}" in existing_names:
                    next_seq += 1
                sname = f"LAS-{next_seq}"
                next_seq += 1
            existing_names.add(sname)

            self.add_core_sample_with_measurements(
                sample_name=sname,
                depth=d_val,
                measurements=list(new_props.values()),
                remark=item.get("remark") or "Extracted from LAS core curves",
                relperm_data=None,
                pc_data=None,
            )
            created = self.db_session.scalar(
                select(ORMCoreSample)
                .options(selectinload(ORMCoreSample.measurements))
                .filter_by(well_id=self.well_id, sample_name=sname)
            )
            if created is not None:
                existing_samples.append(created)
            added += 1

        self.db_session.flush()
        return {
            "added": added,
            "enriched": enriched,
            "total_extracted": len(samples),
        }

    def replace_scal_pc_data(self, pc_rows: List[Dict[str, Any]], append: bool = False):
        """Replaces (or appends) SCAL capillary pressure pairs across the well's core samples while preserving RCA measurements."""
        grouped: Dict[str, Dict[str, Any]] = {}
        for idx, row in enumerate(pc_rows or []):
            if not isinstance(row, dict):
                continue
            depth_raw = row.get("depth")
            if depth_raw is None or str(depth_raw).strip() == "":
                depth_val = 0.0
            else:
                try:
                    depth_val = round(float(depth_raw), 4)
                except (TypeError, ValueError):
                    depth_val = 0.0
            sname = str(row.get("sample_name") or f"SCAL-{idx + 1}").strip()
            if not sname:
                sname = f"SCAL-{idx + 1}"

            # If a sample with the same name was already grouped at a different depth (> 1cm), disambiguate
            if sname in grouped and abs(grouped[sname]["depth"] - depth_val) >= 1e-2:
                sname = f"{sname}@{depth_val:.2f}m"

            def _extract_prop(r: dict, keys: tuple):
                for k in keys:
                    v = r.get(k)
                    if v is not None and str(v).strip() != "":
                        try:
                            fv = float(v)
                            if math.isfinite(fv):
                                return fv
                        except (TypeError, ValueError):
                            pass
                return None

            por_val = _extract_prop(row, ("porosity", "cpore", "CPORE", "POR", "por"))
            if por_val is not None and por_val > 1.0:
                por_val = por_val / 100.0
            perm_val = _extract_prop(
                row, ("permeability", "cperm", "CPERM", "PERM", "perm")
            )

            entry = grouped.setdefault(
                sname,
                {
                    "depth": depth_val,
                    "raw_depth": row.get("raw_depth"),
                    "porosity": por_val,
                    "permeability": perm_val,
                    "pc_data": [],
                    "description": row.get("description"),
                },
            )
            if entry.get("porosity") is None and por_val is not None:
                entry["porosity"] = por_val
            if entry.get("permeability") is None and perm_val is not None:
                entry["permeability"] = perm_val
            if entry.get("raw_depth") is None and row.get("raw_depth") is not None:
                entry["raw_depth"] = row.get("raw_depth")
            # Support both nested `pc_data` and flat `(pc, sw)` row formats
            if isinstance(row.get("pc_data"), list):
                entry["pc_data"].extend(row["pc_data"])
            else:
                pc_val = row.get("pc", row.get("pressure"))
                sw_val = row.get("sw", row.get("saturation"))
                if (
                    pc_val is not None
                    and sw_val is not None
                    and str(pc_val).strip() != ""
                    and str(sw_val).strip() != ""
                ):
                    entry["pc_data"].append(
                        {
                            "pressure": pc_val,
                            "saturation": sw_val,
                            "experiment_type": row.get("experiment_type")
                            or row.get("type")
                            or "porous_plate",
                            "cycle": row.get("cycle") or "drainage",
                        }
                    )

        # Ensure legacy 4-column PostgreSQL constraint missing 'pressure' is dropped
        try:
            bind = self.db_session.get_bind()
            if bind and "postgresql" in bind.dialect.name:
                self.db_session.execute(
                    text(
                        'ALTER TABLE "capillary_pressure" DROP CONSTRAINT IF EXISTS "capillary_pressure_sample_id_saturation_experiment_type_cyc_key"'
                    )
                )
                self.db_session.execute(
                    text(
                        'ALTER TABLE "capillary_pressure" DROP CONSTRAINT IF EXISTS "capillary_pressure_sample_id_saturation_experiment_type_cycle_key"'
                    )
                )
        except Exception:
            pass

        if not append:
            for orm_sample in list(self._orm_well.core_samples):
                orm_sample.capillary_pressure_data.clear()
                if (
                    not orm_sample.measurements
                    and not orm_sample.relperm_data
                    and not orm_sample.relperm_conditions
                ):
                    self.db_session.delete(orm_sample)
            self.db_session.flush()

        for sname, sdata in grouped.items():
            pc_points = sdata["pc_data"]
            orm_existing = self.db_session.scalar(
                select(ORMCoreSample).filter_by(well_id=self.well_id, sample_name=sname)
            )
            if append and orm_existing and orm_existing.capillary_pressure_data:
                existing_pts = [
                    {
                        "saturation": p.saturation,
                        "pressure": p.pressure,
                        "experiment_type": p.experiment_type,
                        "cycle": p.cycle,
                    }
                    for p in orm_existing.capillary_pressure_data
                ]
                seen_pc = {
                    (
                        round(float(p["pressure"]), 4),
                        round(float(p["saturation"]), 6),
                        str(p["experiment_type"]),
                        str(p["cycle"]),
                    )
                    for p in existing_pts
                }
                new_unique_pts = [
                    p
                    for p in pc_points
                    if (
                        round(float(p.get("pressure", p.get("pc", 0))), 4),
                        round(float(p.get("saturation", p.get("sw", 0))), 6),
                        str(p.get("experiment_type") or "micp"),
                        str(p.get("cycle") or "drainage"),
                    )
                    not in seen_pc
                ]
                pc_points = existing_pts + new_unique_pts

            meas_to_pass = None
            has_new_meas = any(
                sdata.get(k) is not None and str(sdata.get(k)).strip() != ""
                for k in ("porosity", "permeability", "raw_depth")
            )
            if has_new_meas:
                existing_meas_map: Dict[str, Dict[str, Any]] = {}
                if orm_existing and orm_existing.measurements:
                    for m in orm_existing.measurements:
                        existing_meas_map[str(m.property_name).upper()] = {
                            "property_name": m.property_name,
                            "value": float(m.value),
                            "unit": m.unit,
                        }
                if (
                    sdata.get("porosity") is not None
                    and str(sdata.get("porosity")).strip() != ""
                ):
                    try:
                        existing_meas_map["CPORE"] = {
                            "property_name": "CPORE",
                            "value": float(sdata["porosity"]),
                            "unit": "v/v",
                        }
                    except (TypeError, ValueError):
                        pass
                if (
                    sdata.get("permeability") is not None
                    and str(sdata.get("permeability")).strip() != ""
                ):
                    try:
                        existing_meas_map["CPERM"] = {
                            "property_name": "CPERM",
                            "value": float(sdata["permeability"]),
                            "unit": "mD",
                        }
                    except (TypeError, ValueError):
                        pass
                if (
                    sdata.get("raw_depth") is not None
                    and str(sdata.get("raw_depth")).strip() != ""
                ):
                    try:
                        existing_meas_map["RAW_DEPTH"] = {
                            "property_name": "RAW_DEPTH",
                            "value": float(sdata["raw_depth"]),
                            "unit": "m",
                        }
                    except (TypeError, ValueError):
                        pass
                meas_to_pass = list(existing_meas_map.values())

            self.add_core_sample_with_measurements(
                sample_name=sname,
                depth=sdata["depth"],
                measurements=meas_to_pass,
                description=sdata.get("description"),
                relperm_data=None,
                pc_data=pc_points,
            )
        self.db_session.flush()

    def get_scal_pc_data(self) -> List[Dict[str, Any]]:
        """Retrieves all SCAL capillary pressure pairs for the well as a flat list of dicts, including CPORE & CPERM."""
        stmt = (
            select(ORMCoreSample)
            .where(ORMCoreSample.well_id == self.well_id)
            .options(
                selectinload(ORMCoreSample.capillary_pressure_data),
                selectinload(ORMCoreSample.measurements),
            )
            .order_by(ORMCoreSample.depth)
        )
        samples = self.db_session.scalars(stmt).all()
        # Build fallback lookup from companion RCA samples by name or depth if measurements are on another sample
        rca_por_by_name: Dict[str, float] = {}
        rca_perm_by_name: Dict[str, float] = {}
        rca_por_by_depth: Dict[float, float] = {}
        rca_perm_by_depth: Dict[float, float] = {}
        for s in samples:
            sn_key = str(s.sample_name or "").strip()
            sd_key = round(float(s.depth), 2)
            for m in s.measurements or []:
                pname = str(m.property_name).upper()
                try:
                    val = float(m.value)
                    if pname in ("CPORE", "POR", "POROSITY") and val > 0:
                        if val > 1.0:
                            val = val / 100.0
                        if sn_key:
                            rca_por_by_name[sn_key] = val
                        rca_por_by_depth[sd_key] = val
                    elif pname in ("CPERM", "PERM", "PERMEABILITY") and val > 0:
                        if sn_key:
                            rca_perm_by_name[sn_key] = val
                        rca_perm_by_depth[sd_key] = val
                except (TypeError, ValueError):
                    pass

        rows: List[Dict[str, Any]] = []
        for sample in samples:
            poro_val = None
            perm_val = None
            for m in sample.measurements or []:
                pname = str(m.property_name).upper()
                try:
                    val = float(m.value)
                    if pname in ("CPORE", "POR", "POROSITY"):
                        poro_val = val / 100.0 if val > 1.0 else val
                    elif pname in ("CPERM", "PERM", "PERMEABILITY"):
                        perm_val = val
                except (TypeError, ValueError):
                    pass

            sn = str(sample.sample_name or "").strip()
            sd = round(float(sample.depth), 2)
            if poro_val is None:
                poro_val = rca_por_by_name.get(sn) or rca_por_by_depth.get(sd)
            if perm_val is None:
                perm_val = rca_perm_by_name.get(sn) or rca_perm_by_depth.get(sd)

            for p in sample.capillary_pressure_data:
                rows.append(
                    {
                        "sample_name": sample.sample_name,
                        "depth": float(sample.depth),
                        "porosity": poro_val,
                        "permeability": perm_val,
                        "pc": float(p.pressure),
                        "sw": float(p.saturation),
                        "experiment_type": p.experiment_type or "porous_plate",
                        "cycle": p.cycle or "drainage",
                    }
                )
        rows.sort(key=lambda r: (r["depth"], r["sample_name"], r["pc"]))
        return rows

    # ------------------------------------------------------------------
    # SCAL relative permeability (measured Kr) helpers
    # ------------------------------------------------------------------
    _RELPERM_PHASE_ALIASES = {
        "water": "water",
        "w": "water",
        "krw": "water",
        "oil": "oil",
        "o": "oil",
        "kro": "oil",
        "krow": "oil",
        "gas": "gas",
        "g": "gas",
        "krg": "gas",
    }
    _RELPERM_PHASE_TO_KEY = {"water": "krw", "oil": "kro", "gas": "krg"}

    @staticmethod
    def _relperm_float(value: Any) -> Optional[float]:
        if value is None or str(value).strip() == "":
            return None
        try:
            fv = float(value)
        except (TypeError, ValueError):
            return None
        return fv if math.isfinite(fv) else None

    @staticmethod
    def _normalize_relperm_process(value: Any) -> Optional[str]:
        raw = str(value or "").strip().lower()
        if not raw or raw in ("nan", "none"):
            return None
        return "imbibition" if raw.startswith("imb") else "drainage"

    @staticmethod
    def _normalize_relperm_method(value: Any) -> Optional[str]:
        raw = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
        if not raw or raw in ("nan", "none"):
            return None
        if raw in ("ss", "steady", "steady_state", "steadystate"):
            return "steady_state"
        if raw in ("us", "unsteady", "unsteady_state", "unsteadystate", "jbn"):
            return "unsteady_state"
        return raw[:50]

    @staticmethod
    def _normalize_relperm_fluid_system(value: Any, default: str = "water_oil") -> str:
        raw = (
            str(value or "")
            .strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
            .replace("/", "_")
        )
        if not raw or raw in ("nan", "none"):
            return default
        if raw in ("gas_oil", "oil_gas", "go", "og", "sgof", "gasoil", "oilgas"):
            return "gas_oil"
        if raw in (
            "gas_water",
            "water_gas",
            "gw",
            "wg",
            "swgf",
            "gaswater",
            "watergas",
        ):
            return "gas_water"
        if raw in (
            "water_oil",
            "oil_water",
            "wo",
            "ow",
            "swof",
            "wateroil",
            "oilwater",
        ):
            return "water_oil"
        return default

    def replace_scal_relperm_data(
        self, relperm_rows: List[Dict[str, Any]], append: bool = False
    ):
        """Replaces (or appends) measured relative permeability points across the well's core samples.

        Supports `water_oil` (`sw`, `krw`, `kro`), `gas_oil` (`sg` or `sl`, `krg`, `krog`/`kro`),
        and `gas_water` (`sw`, `krw`, `krg`), preserving RCA measurements and Pc data on the same plugs.
        """
        to_float = self._relperm_float
        grouped: Dict[Tuple[str, float], Dict[str, Any]] = {}
        for idx, row in enumerate(relperm_rows or []):
            if not isinstance(row, dict):
                continue
            depth_val = to_float(row.get("depth"))
            depth_val = round(depth_val, 4) if depth_val is not None else 0.0
            sname = str(row.get("sample_name") or f"KR-{idx + 1}").strip()
            if not sname or sname.lower() in ("nan", "none"):
                sname = f"KR-{idx + 1}"

            por_val = None
            for k in ("porosity", "cpore", "CPORE", "POR", "por"):
                por_val = to_float(row.get(k))
                if por_val is not None:
                    break
            if por_val is not None and por_val > 1.0:
                por_val /= 100.0
            perm_val = None
            for k in ("permeability", "cperm", "CPERM", "PERM", "perm"):
                perm_val = to_float(row.get(k))
                if perm_val is not None:
                    break

            entry = grouped.setdefault(
                (sname, depth_val),
                {
                    "points": {},
                    "porosity": None,
                    "permeability": None,
                    "method": None,
                    "description": row.get("description"),
                },
            )
            if entry["porosity"] is None:
                entry["porosity"] = por_val
            if entry["permeability"] is None:
                entry["permeability"] = perm_val
            row_process = (
                self._normalize_relperm_process(row.get("process") or row.get("cycle"))
                or "drainage"
            )
            row_method = self._normalize_relperm_method(row.get("method"))
            if entry["method"] is None and row_method:
                entry["method"] = row_method

            # Detect fluid system (explicit column overrides auto-inference)
            krw_v = to_float(row.get("krw"))
            kro_v = to_float(row.get("kro", row.get("krow")))
            krog_v = to_float(row.get("krog"))
            krg_v = to_float(row.get("krg"))
            sg_v = to_float(row.get("sg"))
            sl_v = to_float(row.get("sl"))
            sw_v = to_float(row.get("sw", row.get("saturation")))

            if row.get("fluid_system"):
                row_fs = self._normalize_relperm_fluid_system(row.get("fluid_system"))
            elif sg_v is not None or sl_v is not None or krog_v is not None:
                row_fs = "gas_oil"
            elif krg_v is not None and krw_v is not None and kro_v is None:
                row_fs = "gas_water"
            elif krg_v is not None and krw_v is None:
                row_fs = "gas_oil"
            else:
                row_fs = "water_oil"

            # Resolve canonical saturation (Sg for gas_oil, Sw for water_oil / gas_water)
            if row_fs == "gas_oil":
                if sg_v is not None:
                    sat_val = sg_v / 100.0 if sg_v > 1.0 else sg_v
                elif sl_v is not None:
                    sl_norm = sl_v / 100.0 if sl_v > 1.0 else sl_v
                    sat_val = 1.0 - sl_norm
                elif sw_v is not None:
                    sat_val = sw_v / 100.0 if sw_v > 1.0 else sw_v
                else:
                    sat_val = None
            else:
                sat_val = sw_v
                if sat_val is not None and sat_val > 1.0:
                    sat_val /= 100.0

            if sat_val is None or not (0.0 <= sat_val <= 1.0):
                continue

            phase_pairs = (
                (
                    ("krg", "gas", krg_v),
                    ("krog", "oil", krog_v if krog_v is not None else kro_v),
                )
                if row_fs == "gas_oil"
                else (
                    (("krw", "water", krw_v), ("krg", "gas", krg_v))
                    if row_fs == "gas_water"
                    else (
                        ("krw", "water", krw_v),
                        ("kro", "oil", kro_v),
                        ("krg", "gas", krg_v),
                    )
                )
            )
            for _k, phase, kr_val in phase_pairs:
                if kr_val is None:
                    continue
                if kr_val > 1.0:
                    kr_val /= 100.0
                if kr_val < 0.0 or kr_val > 1.0:
                    continue
                entry["points"][(row_fs, phase, round(sat_val, 6), row_process)] = {
                    "fluid_system": row_fs,
                    "saturation": sat_val,
                    "kr": kr_val,
                    "phase": phase,
                    "process": row_process,
                    "method": row_method,
                }
            # Support nested long format ({"saturation", "kr", "phase"})
            if row.get("kr") is not None and row.get("phase") is not None:
                phase_n = self._RELPERM_PHASE_ALIASES.get(
                    str(row.get("phase")).strip().lower()
                )
                kr_val = to_float(row.get("kr"))
                if phase_n and kr_val is not None and 0.0 <= kr_val <= 1.0:
                    entry["points"][
                        (row_fs, phase_n, round(sat_val, 6), row_process)
                    ] = {
                        "fluid_system": row_fs,
                        "saturation": sat_val,
                        "kr": kr_val,
                        "phase": phase_n,
                        "process": row_process,
                        "method": row_method,
                    }

        if not append:
            for orm_sample in list(
                self.db_session.scalars(
                    select(ORMCoreSample).filter_by(well_id=self.well_id)
                ).all()
            ):
                orm_sample.relperm_data.clear()
                incoming = any(
                    k[0] == orm_sample.sample_name
                    and abs(float(orm_sample.depth) - k[1]) < 1e-3
                    for k in grouped
                )
                if (
                    not incoming
                    and not orm_sample.measurements
                    and not orm_sample.capillary_pressure_data
                    and not orm_sample.relperm_conditions
                ):
                    self.db_session.delete(orm_sample)
            self.db_session.flush()

        for (sname, depth_val), sdata in grouped.items():
            orm_existing = next(
                (
                    s
                    for s in self.db_session.scalars(
                        select(ORMCoreSample).filter_by(
                            well_id=self.well_id, sample_name=sname
                        )
                    ).all()
                    if abs(float(s.depth) - depth_val) < 1e-3
                ),
                None,
            )
            merged: Dict[Tuple[str, str, float, str], Dict[str, Any]] = {}
            prior_method = None
            if append and orm_existing:
                for p in orm_existing.relperm_data:
                    p_fs = getattr(p, "fluid_system", None) or "water_oil"
                    p_proc = getattr(p, "process", None) or "drainage"
                    merged[
                        (p_fs, str(p.phase), round(float(p.saturation), 6), p_proc)
                    ] = {
                        "fluid_system": p_fs,
                        "saturation": float(p.saturation),
                        "kr": float(p.kr),
                        "phase": str(p.phase),
                        "process": p_proc,
                        "method": getattr(p, "method", None),
                    }
                    prior_method = prior_method or getattr(p, "method", None)
            merged.update(sdata["points"])
            fallback_method = sdata["method"] or prior_method
            points = [
                {**p, "method": p.get("method") or fallback_method}
                for p in merged.values()
            ]

            meas_to_pass = None
            if sdata["porosity"] is not None or sdata["permeability"] is not None:
                meas_map: Dict[str, Dict[str, Any]] = {}
                if orm_existing:
                    for m in orm_existing.measurements:
                        meas_map[str(m.property_name).upper()] = {
                            "property_name": m.property_name,
                            "value": float(m.value),
                            "unit": m.unit,
                        }
                if sdata["porosity"] is not None:
                    meas_map["CPORE"] = {
                        "property_name": "CPORE",
                        "value": float(sdata["porosity"]),
                        "unit": "v/v",
                    }
                if sdata["permeability"] is not None:
                    meas_map["CPERM"] = {
                        "property_name": "CPERM",
                        "value": float(sdata["permeability"]),
                        "unit": "mD",
                    }
                meas_to_pass = list(meas_map.values())

            self.add_core_sample_with_measurements(
                sample_name=sname,
                depth=depth_val,
                measurements=meas_to_pass,
                description=sdata.get("description"),
                relperm_data=points,
                pc_data=None,
            )
        self.db_session.flush()

    def get_scal_relperm_data(self) -> List[Dict[str, Any]]:
        """Retrieves measured relative permeability for the well as flat rows (one per saturation).

        Each row carries `sample_name`, `depth`, `porosity`, `permeability`, `fluid_system`,
        `sw` (and `sg`/`sl` for gas_oil), `krw`, `kro`, `krog`, `krg`, `process`, `method`.
        """
        stmt = (
            select(ORMCoreSample)
            .where(ORMCoreSample.well_id == self.well_id)
            .options(
                selectinload(ORMCoreSample.relperm_data),
                selectinload(ORMCoreSample.measurements),
            )
            .order_by(ORMCoreSample.depth)
        )
        samples = self.db_session.scalars(stmt).all()

        def _meas(sample, names):
            for m in sample.measurements or []:
                if str(m.property_name).upper() in names:
                    try:
                        return float(m.value)
                    except (TypeError, ValueError):
                        return None
            return None

        por_by_name: Dict[str, float] = {}
        perm_by_name: Dict[str, float] = {}
        for s in samples:
            p = _meas(s, ("CPORE", "POR", "POROSITY"))
            k = _meas(s, ("CPERM", "PERM", "PERMEABILITY"))
            key = str(s.sample_name or "").strip()
            if p is not None and p > 0:
                por_by_name[key] = p / 100.0 if p > 1.0 else p
            if k is not None and k > 0:
                perm_by_name[key] = k

        rows: List[Dict[str, Any]] = []
        for sample in samples:
            if not sample.relperm_data:
                continue
            key = str(sample.sample_name or "").strip()
            poro = _meas(sample, ("CPORE", "POR", "POROSITY"))
            if poro is not None and poro > 1.0:
                poro /= 100.0
            if poro is None:
                poro = por_by_name.get(key)
            perm = _meas(sample, ("CPERM", "PERM", "PERMEABILITY"))
            if perm is None:
                perm = perm_by_name.get(key)

            by_sat: Dict[Tuple[str, float, str], Dict[str, Any]] = {}
            for p in sample.relperm_data:
                p_fs = getattr(p, "fluid_system", None) or "water_oil"
                p_proc = getattr(p, "process", None) or "drainage"
                sat_f = float(p.saturation)
                sat_key = (p_fs, round(sat_f, 6), p_proc)
                row = by_sat.setdefault(
                    sat_key,
                    {
                        "sample_name": sample.sample_name,
                        "depth": float(sample.depth),
                        "porosity": poro,
                        "permeability": perm,
                        "fluid_system": p_fs,
                        "sw": sat_f,
                        "sg": sat_f
                        if p_fs == "gas_oil"
                        else round(max(0.0, 1.0 - sat_f), 6)
                        if p_fs == "gas_water"
                        else None,
                        "sl": round(max(0.0, 1.0 - sat_f), 6)
                        if p_fs == "gas_oil"
                        else None,
                        "krw": None,
                        "kro": None,
                        "krog": None,
                        "krg": None,
                        "process": p_proc,
                        "method": getattr(p, "method", None),
                    },
                )
                phase_n = self._RELPERM_PHASE_ALIASES.get(
                    str(p.phase).strip().lower(), str(p.phase).strip().lower()
                )
                out_key = self._RELPERM_PHASE_TO_KEY.get(phase_n)
                if out_key:
                    row[out_key] = float(p.kr)
                    if p_fs == "gas_oil" and phase_n == "oil":
                        row["krog"] = float(p.kr)
            rows.extend(by_sat.values())
        rows.sort(
            key=lambda r: (
                r["depth"],
                r["sample_name"],
                r["fluid_system"],
                r["process"],
                r["sw"],
            )
        )
        return rows

    _RELPERM_CONDITION_FIELDS = (
        "fluid_system",
        "base_perm_md",
        "base_perm_type",
        "mu_w_cp",
        "mu_o_cp",
        "mu_g_cp",
        "swc_test",
        "temperature_c",
        "net_stress_psi",
        "amott_index",
        "usbm_index",
        "wettability",
        "remarks",
    )
    _RELPERM_CONDITION_NUMERIC = {
        "base_perm_md",
        "mu_w_cp",
        "mu_o_cp",
        "mu_g_cp",
        "swc_test",
        "temperature_c",
        "net_stress_psi",
        "amott_index",
        "usbm_index",
    }

    def get_relperm_conditions(self) -> List[Dict[str, Any]]:
        """Return per-plug, per-fluid-system rel-perm test conditions and wettability as flat rows."""
        stmt = (
            select(ORMCoreSample)
            .where(ORMCoreSample.well_id == self.well_id)
            .options(selectinload(ORMCoreSample.relperm_conditions))
            .order_by(ORMCoreSample.depth)
        )
        rows: List[Dict[str, Any]] = []
        for sample in self.db_session.scalars(stmt).all():
            conds = sample.relperm_conditions or []
            if not isinstance(conds, list):
                conds = [conds]
            for cond in conds:
                if cond is None:
                    continue
                row = {"sample_name": sample.sample_name, "depth": float(sample.depth)}
                for f in self._RELPERM_CONDITION_FIELDS:
                    row[f] = getattr(cond, f, None)
                if not row.get("fluid_system"):
                    row["fluid_system"] = "water_oil"
                rows.append(row)
        return rows

    def replace_relperm_conditions(self, rows: List[Dict[str, Any]]):
        """Upsert per-plug test conditions keyed by (sample_name, depth, fluid_system).

        A row whose non-key fields are all blank deletes that plug's conditions for that fluid_system.
        """
        to_float = self._relperm_float
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            sname = str(row.get("sample_name") or "").strip()
            depth_val = to_float(row.get("depth"))
            if not sname or depth_val is None:
                continue
            depth_val = round(depth_val, 4)
            fs_val = self._normalize_relperm_fluid_system(row.get("fluid_system"))
            values: Dict[str, Any] = {}
            for f in self._RELPERM_CONDITION_FIELDS:
                if f == "fluid_system":
                    continue
                raw = row.get(f)
                if f in self._RELPERM_CONDITION_NUMERIC:
                    values[f] = to_float(raw)
                else:
                    s = str(raw).strip() if raw is not None else ""
                    values[f] = s[:50] if s and f != "remarks" else (s or None)
            if values.get("swc_test") is not None and values["swc_test"] > 1.0:
                values["swc_test"] /= 100.0
            if values.get("swc_test") is not None and not (
                0.0 <= values["swc_test"] < 1.0
            ):
                raise ValueError(f"swc_test for '{sname}' must be between 0 and 1.")
            if values.get("amott_index") is not None and not (
                -1.0 <= values["amott_index"] <= 1.0
            ):
                raise ValueError(
                    f"Amott-Harvey index for '{sname}' must be between -1 and 1."
                )
            for f in (
                "base_perm_md",
                "mu_w_cp",
                "mu_o_cp",
                "mu_g_cp",
                "net_stress_psi",
            ):
                if values.get(f) is not None and values[f] < 0:
                    raise ValueError(f"{f} for '{sname}' must not be negative.")
            orm_sample = next(
                (
                    s
                    for s in self.db_session.scalars(
                        select(ORMCoreSample).filter_by(
                            well_id=self.well_id, sample_name=sname
                        )
                    ).all()
                    if abs(float(s.depth) - depth_val) < 1e-3
                ),
                None,
            )
            all_blank = all(v is None for v in values.values())
            if orm_sample is None:
                if all_blank:
                    continue
                orm_sample = ORMCoreSample(
                    well_id=self.well_id, sample_name=sname, depth=depth_val
                )
                self.db_session.add(orm_sample)
                self.db_session.flush()
            existing_cond = next(
                (
                    c
                    for c in (orm_sample.relperm_conditions or [])
                    if (getattr(c, "fluid_system", None) or "water_oil") == fs_val
                ),
                None,
            )
            if all_blank:
                if existing_cond is not None:
                    orm_sample.relperm_conditions.remove(existing_cond)
                continue
            if existing_cond is None:
                existing_cond = ORMRelpermConditions(
                    sample_id=orm_sample.sample_id, fluid_system=fs_val
                )
                orm_sample.relperm_conditions.append(existing_cond)
            for f, v in values.items():
                setattr(existing_cond, f, v)
        self.db_session.flush()

    @staticmethod
    def transform_wide_core_df_to_long(
        df: pd.DataFrame,
        id_cols: List[str],
        property_cols: List[str],
        unit_map: Dict[str, str],
        sample_name_col: str = "SAMPLE_NAME",
    ) -> pd.DataFrame:
        """Transforms a wide-format core data DataFrame to a long format.

        This is a static helper method to unpivot a DataFrame where each row is a
        unique core sample and measurements (like porosity and permeability) are in
        separate columns. The output is a long-format DataFrame compatible with
        `prepare_core_data_from_df`.

        Example of a wide DataFrame:
           SAMPLE_NAME   DEPTH  CORE_POROSITY  CORE_PERMEABILITY
        0      Plug-1A  2500.5           15.5              120.3
        1      Plug-1B  2501.0            5.2                0.5

        Args:
            df (pd.DataFrame): The wide-format DataFrame.
            id_cols (List[str]): A list of column names to keep as identifier
                variables (e.g., ['SAMPLE_NAME', 'DEPTH', 'DESCRIPTION']).
            property_cols (List[str]): A list of column names to unpivot. These
                are the columns containing the measurement values.
            unit_map (Dict[str, str]): A dictionary mapping the property column
                names to their corresponding units.
                Example: {'CORE_POROSITY': '%', 'CORE_PERMEABILITY': 'mD'}
            sample_name_col (str): The name of the column in `id_cols` that
                uniquely identifies the core sample. Defaults to 'SAMPLE_NAME'.

        Returns:
            pd.DataFrame: A long-format DataFrame with 'PROPERTY_NAME', 'VALUE',
                          and 'UNIT' columns.
        """
        if not all(col in df.columns for col in id_cols + property_cols):
            raise ValueError("One or more specified columns not found in DataFrame.")

        if sample_name_col not in id_cols:
            raise ValueError(
                f"The sample_name_col '{sample_name_col}' must be in id_cols."
            )

        # Rename sample identifier column to the expected 'SAMPLE_NAME' if different
        if sample_name_col != "SAMPLE_NAME":
            df = df.rename(columns={sample_name_col: "SAMPLE_NAME"})
            id_cols[id_cols.index(sample_name_col)] = "SAMPLE_NAME"

        long_df = pd.melt(
            df,
            id_vars=id_cols,
            value_vars=property_cols,
            var_name="PROPERTY_NAME",
            value_name="VALUE",
        )

        long_df["UNIT"] = long_df["PROPERTY_NAME"].map(unit_map)
        return long_df

    @staticmethod
    def prepare_core_data_from_df(
        df: pd.DataFrame,
    ) -> List[Dict[str, Any]]:
        """Transforms a core data DataFrame into the structured format for loading.

        This is a static helper method to convert a flat DataFrame containing various
        types of core data (measurements, relperm, pc) into the nested list of
        dictionaries required by `add_core_sample_with_measurements` or
        `Project.update_ancillary_data`.

        The input DataFrame should be structured with columns like:
        - 'SAMPLE_NAME': Unique identifier for the core sample.
        - 'DEPTH': Depth of the sample.
        - 'DESCRIPTION', 'REMARK': Optional sample-level information.
        - 'PROPERTY_NAME', 'VALUE', 'UNIT': For point core measurements (e.g., POR, PERM).
        - 'RP_SAT', 'RP_KR', 'RP_PHASE': For relative permeability data.
        - 'PC_SAT', 'PC_PRESSURE', 'PC_TYPE', 'PC_CYCLE': For capillary pressure data.

        Rows with the same 'SAMPLE_NAME' will be grouped together.

        Args:
            df (pd.DataFrame): A DataFrame containing the core data.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries, where each dictionary
                                  represents a core sample and its associated data,
                                  ready to be used with `add_core_sample_with_measurements`.
        """
        core_data_list = []
        required_cols = ["SAMPLE_NAME", "DEPTH"]
        if not all(col in df.columns for col in required_cols):
            raise ValueError(
                f"Input DataFrame must contain required columns: {required_cols}"
            )

        for sample_name, group in df.groupby("SAMPLE_NAME"):
            first_row = group.iloc[0]
            sample_dict = {
                "sample_name": sample_name,
                "depth": first_row["DEPTH"],
                "facies": first_row.get("FACIES"),
                "drying_method": first_row.get("DRYING_METHOD"),
                "description": first_row.get("DESCRIPTION"),
                "remark": first_row.get("REMARK"),
            }

            # Process point measurements
            measurements_df = group[
                group["PROPERTY_NAME"].notna() & group["VALUE"].notna()
            ][["PROPERTY_NAME", "VALUE", "UNIT"]].drop_duplicates()
            sample_dict["measurements"] = [
                {"property_name": r.PROPERTY_NAME, "value": r.VALUE, "unit": r.UNIT}
                for r in measurements_df.itertuples()
            ]

            # Process relative permeability data
            relperm_df = group[group["RP_SAT"].notna() & group["RP_KR"].notna()][
                ["RP_SAT", "RP_KR", "RP_PHASE"]
            ].drop_duplicates()
            sample_dict["relperm_data"] = [
                {"saturation": r.RP_SAT, "kr": r.RP_KR, "phase": r.RP_PHASE}
                for r in relperm_df.itertuples()
            ]

            # Process capillary pressure data
            pc_df = group[group["PC_SAT"].notna() & group["PC_PRESSURE"].notna()][
                ["PC_SAT", "PC_PRESSURE", "PC_TYPE", "PC_CYCLE"]
            ].drop_duplicates()
            sample_dict["pc_data"] = [
                {
                    "saturation": r.PC_SAT,
                    "pressure": r.PC_PRESSURE,
                    "experiment_type": r.PC_TYPE,
                    "cycle": r.PC_CYCLE,
                }
                for r in pc_df.itertuples()
            ]

            core_data_list.append(sample_dict)
        return core_data_list

    def get_core_data(self) -> Dict[str, pd.DataFrame]:
        """Retrieves all core data for the well, organized by sample (eagerly loaded to avoid N+1 queries)."""
        stmt = (
            select(ORMCoreSample)
            .where(ORMCoreSample.well_id == self.well_id)
            .options(
                selectinload(ORMCoreSample.measurements),
                selectinload(ORMCoreSample.relperm_data),
                selectinload(ORMCoreSample.capillary_pressure_data),
            )
            .order_by(ORMCoreSample.depth)
        )
        samples = self.db_session.scalars(stmt).all()
        empty_df = pd.DataFrame()
        core_data = {}
        for sample in samples:
            sample_data = {
                "sample_id": sample.sample_id,
                "sample_name": sample.sample_name,
                "depth": sample.depth,
                "facies": sample.facies,
                "drying_method": sample.drying_method,
                "description": sample.description,
                "remark": sample.remark,
            }
            if sample.measurements:
                measurements = pd.DataFrame(
                    [
                        {"property": m.property_name, "value": m.value, "unit": m.unit}
                        for m in sample.measurements
                    ]
                )
            else:
                measurements = empty_df

            if sample.relperm_data:
                relperm = pd.DataFrame(
                    [
                        {
                            "fluid_system": getattr(rp, "fluid_system", None)
                            or "water_oil",
                            "saturation": rp.saturation,
                            "process": getattr(rp, "process", None) or "drainage",
                            "method": getattr(rp, "method", None),
                            f"kr_{rp.phase}": rp.kr,
                        }
                        for rp in sample.relperm_data
                    ]
                )
                relperm = (
                    relperm.groupby(["fluid_system", "process", "saturation"])
                    .first()
                    .reset_index()
                    .sort_values(["fluid_system", "process", "saturation"])
                )
            else:
                relperm = empty_df

            if sample.capillary_pressure_data:
                pc = pd.DataFrame(
                    [
                        {
                            "saturation": p.saturation,
                            "pressure": p.pressure,
                            "type": p.experiment_type,
                            "experiment_type": p.experiment_type,
                            "cycle": p.cycle,
                        }
                        for p in sample.capillary_pressure_data
                    ]
                )
            else:
                pc = empty_df

            sample_data["measurements"] = measurements
            sample_data["relperm"] = relperm
            sample_data["pc"] = pc

            sample_key = sample.sample_name
            if sample_key in core_data:
                prev_sample = core_data[sample_key]
                if abs(float(prev_sample["depth"]) - float(sample.depth)) >= 1e-3:
                    prev_key = (
                        f"{prev_sample['sample_name']} ({prev_sample['depth']:.1f}m)"
                    )
                    core_data[prev_key] = core_data.pop(sample_key)
                    sample_key = f"{sample.sample_name} ({sample.depth:.1f}m)"
            core_data[sample_key] = sample_data

        logger.debug(
            f"Retrieved core data for {len(core_data)} samples in well '{self.name}'."
        )
        return core_data

    def get_ancillary_data(self) -> Dict[str, Any]:
        """Retrieves all ancillary (non-curve) data for the well.

        This includes formation tops, fluid contacts, pressure tests, and core data,
        returned in a structured dictionary.

        Returns:
            Dict[str, Any]: A dictionary where keys are the data type (e.g.,
                            'formation_tops', 'core_data') and values are the
                            corresponding data, typically as pandas DataFrames or dicts.
        """
        logger.info(f"Retrieving all ancillary data for well '{self.name}'.")
        ancillary_data = {
            "formation_tops": self.get_formation_tops(),
            "fluid_contacts": self.get_fluid_contacts(),
            "pressure_tests": self.get_pressure_tests(),
            "well_surveys": self.get_well_surveys(),
            "perforations": self.get_perforations(),
            "hole_sections": self.get_hole_sections(),
            "mud_gas_peaks": self.get_mud_gas_peaks(),
            "core_data": self.get_core_data(),
        }
        return ancillary_data
