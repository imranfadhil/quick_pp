import base64
import csv
import difflib
import io
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import APIRouter, Body, File, Form, HTTPException, Query, UploadFile
from sqlalchemy import or_, select

from quick_pp.app.backend.schemas.well_metadata import (
    AncillaryColumnMapping,
    AncillaryCommitRequest,
    AncillaryPreviewResponse,
)
from quick_pp.app.backend.services.database import invalidate_well_cache
from quick_pp.app.backend.utils.db import get_db
from quick_pp.core_description import classify_core_descriptions
from quick_pp.database import objects as db_objects

# Project-level router: supports project-based endpoints and accepts optional
# `well_name` as a query parameter or in POST bodies. When a `well_name` is
# provided the handlers delegate to the existing well-based behavior; when
# absent GET endpoints aggregate across all wells in the project.
router = APIRouter(prefix="/database/projects/{project_id}", tags=["Ancillary Data"])
import_ancillary_router = APIRouter(prefix="/import/ancillary", tags=["Ancillary Data"])
direct_ancillary_router = APIRouter(tags=["Well Surveys"])


# ==============================================================================
# Phase 2: Three-Stage Column Resolution & Multi-Sheet Excel/CSV Parser
# ==============================================================================

ANCILLARY_TARGET_SCHEMAS: Dict[str, Dict[str, List[str]]] = {
    "tops": {
        "WELL_NAME": [
            "well",
            "well_name",
            "wellname",
            "uwi",
            "wellbore",
            "well_id",
            "borehole",
        ],
        "TOP_NAME": [
            "name",
            "top",
            "top_name",
            "formation",
            "surface",
            "zone",
            "horizon",
            "strat",
            "marker",
        ],
        "MD": [
            "depth_md",
            "md",
            "measured_depth",
            "top_md",
            "md_m",
            "md_ft",
            "depth",
            "depth_m",
            "depth_ft",
        ],
        "TVD": [
            "depth_tvdss",
            "tvd",
            "tvdss",
            "true_vertical_depth",
            "tvd_m",
            "tvd_ft",
        ],
        "FAULT_BLOCK": [
            "fault_block",
            "faultblock",
            "block",
            "compartment",
            "compartment_block",
            "segment",
            "panel",
        ],
        "PRESSURE_SYSTEM": [
            "pressure_system",
            "pressuresystem",
            "system",
            "hydraulic_system",
            "reservoir_system",
            "sand_group",
        ],
    },
    "surveys": {
        "WELL_NAME": ["well", "well_name", "wellname", "uwi", "wellbore", "well_id"],
        "MD": [
            "md",
            "measured_depth",
            "depth_md",
            "depth",
            "md_m",
            "depth_m",
            "md_ft",
            "depth_ft",
            "measured depth",
        ],
        "INC": [
            "inc",
            "incl",
            "inclination",
            "dip",
            "inc_deg",
            "hole_inc",
            "deviation",
        ],
        "AZIM": ["azim", "azi", "azimuth", "dir", "direction", "azim_deg", "azi_deg"],
        "TVD": [
            "tvd",
            "true_vertical_depth",
            "tvd_m",
            "tvd_ft",
            "depth_tvdss",
            "tvdss",
        ],
    },
    "pressures": {
        "WELL_NAME": ["well", "well_name", "wellname", "uwi", "wellbore", "well_id"],
        "DEPTH": [
            "depth",
            "md",
            "depth_md",
            "tvd",
            "measured_depth",
            "test_depth",
            "depth_m",
            "depth_ft",
        ],
        "PRESSURE": [
            "pressure",
            "pres",
            "form_pressure",
            "formation_pressure",
            "p_psi",
            "p_bar",
            "p_kpa",
            "p_mpa",
            "Shut-in Pressure",
        ],
        "PRESSURE_GRADIENT": [
            "gradient",
            "pressure_gradient",
            "grad",
            "fluid_gradient",
        ],
        "MOBILITY": ["mobility", "mob", "drawdown_mobility", "md_cp", "mobility_md_cp"],
        "PERMEABILITY": [
            "permeability",
            "perm",
            "k",
            "kperm",
            "drawdown_perm",
            "perm_md",
        ],
        "TEMPERATURE": [
            "temperature",
            "temp",
            "form_temp",
            "formation_temperature",
            "tool_temperature",
            "temp_degc",
            "temp_degf",
        ],
        "TEST_TYPE": ["test_type", "tool", "type", "rpt", "mdt", "rdt", "sft"],
        "TVDSS": [
            "tvdss",
            "tvd_ss",
            "depth_tvdss",
            "tvdss_m",
            "tvdss_ft",
            "subsea_depth",
        ],
        "FLUID_TYPE": [
            "fluid_type",
            "fluid",
            "phase",
            "fluid_phase",
            "interpreted_fluid",
        ],
        "TEST_QUALITY": [
            "test_quality",
            "quality",
            "pretest_quality",
            "qc",
            "qc_flag",
            "status",
            "test_status",
        ],
        "ZONE": ["zone", "compartment", "reservoir", "formation", "unit"],
        "REMARK": ["remark", "remarks", "comment", "comments"],
    },
    "contacts": {
        "WELL_NAME": ["well", "well_name", "wellname", "uwi", "wellbore", "well_id"],
        "CONTACT_TYPE": [
            "contact_type",
            "type",
            "contact",
            "fluid_contact",
            "name",
            "fluid",
        ],
        "DEPTH": [
            "depth",
            "md",
            "depth_md",
            "contact_depth",
            "depth_m",
            "depth_ft",
        ],
        "TVDSS": [
            "tvdss",
            "depth_tvdss",
            "tvdss_m",
            "tvd_ss",
            "tvd",
            "depth_tvd",
        ],
        "ZONE": ["zone", "formation", "reservoir", "unit", "compartment"],
        "FAULT_BLOCK": ["fault_block", "faultblock", "block", "compartment_block"],
        "SOURCE": ["source", "method", "determination_method", "lineage", "basis"],
        "REMARKS": ["remarks", "remark", "comment", "comments", "description"],
    },
    "perforations": {
        "WELL_NAME": ["well", "well_name", "wellname", "uwi", "wellbore", "well_id"],
        "PERF_NAME": [
            "name",
            "perf_name",
            "perforation",
            "perf",
            "interval",
            "zone",
            "id",
            "perf_id",
        ],
        "TOP": [
            "top",
            "top_md",
            "depth_top",
            "top_depth",
            "md_top",
            "from",
            "start_depth",
            "start",
            "top_m",
            "top_ft",
        ],
        "BOTTOM": [
            "bottom",
            "base",
            "bot",
            "bottom_md",
            "base_md",
            "depth_bottom",
            "depth_base",
            "bottom_depth",
            "base_depth",
            "md_bottom",
            "to",
            "end_depth",
            "end",
            "bottom_m",
            "bottom_ft",
        ],
        "DESCRIPTION": [
            "description",
            "desc",
            "remark",
            "remarks",
            "comment",
            "comments",
            "notes",
            "status",
            "gun",
            "spf",
            "type",
        ],
        # Optional DST / well-test attributes (fixed units: stb/d, Mscf/d, psi, cP, rb/stb, m, mD, mD.m)
        "TEST_TYPE": ["test_type", "testtype", "test"],
        "TEST_DATE": ["test_date", "testdate", "date"],
        "TEST_QUALITY": ["test_quality", "quality", "test_status"],
        "FLUID_TYPE": ["fluid_type", "fluid", "test_fluid", "phase"],
        "Q_OIL": ["q_oil", "qo", "oil_rate", "oil_rate_stbd", "qo_stbd"],
        "Q_GAS": ["q_gas", "qg", "gas_rate", "gas_rate_mscfd", "qg_mscfd"],
        "Q_WATER": ["q_water", "qw", "water_rate", "water_rate_stbd", "qw_stbd"],
        "PWF": ["pwf", "bhfp", "flowing_pressure", "flowing_bhp", "p_wf"],
        "P_AVG": [
            "p_avg",
            "pavg",
            "pbar",
            "p_bar",
            "avg_pressure",
            "static_pressure",
            "pres",
        ],
        "VISCOSITY": ["viscosity", "mu", "visc", "oil_viscosity"],
        "FVF": ["fvf", "bo", "b_o", "formation_volume_factor"],
        "RW": ["rw", "r_w", "wellbore_radius"],
        "RE": ["re", "r_e", "drainage_radius"],
        "SKIN": ["skin", "s_factor", "skin_factor"],
        "KH_REPORTED": ["kh", "kh_reported", "kh_md_m", "kh_dst", "dst_kh"],
        "K_REPORTED": ["k_reported", "k_dst", "dst_k", "dst_perm", "k_md"],
        "H_REPORTED": ["h_reported", "h_net", "net_thickness", "h_dst"],
    },
    "hole_sections": {
        "WELL_NAME": ["well", "well_name", "wellname", "uwi", "wellbore", "well_id"],
        "SECTION_NAME": [
            "name",
            "section",
            "section_name",
            "hole_section",
            "casing",
            "casing_section",
            "run",
            "interval",
        ],
        "TOP": [
            "top",
            "top_md",
            "depth_top",
            "top_depth",
            "md_top",
            "from",
            "start_depth",
            "start",
            "top_m",
            "top_ft",
        ],
        "BOTTOM": [
            "bottom",
            "base",
            "bot",
            "bottom_md",
            "base_md",
            "depth_bottom",
            "depth_base",
            "bottom_depth",
            "base_depth",
            "md_bottom",
            "to",
            "end_depth",
            "end",
            "bottom_m",
            "bottom_ft",
            "td",
            "shoe_depth",
        ],
        "BIT_SIZE": [
            "bit_size",
            "bitsize",
            "bs",
            "bit_size_in",
            "hole_size",
            "diameter",
            "bit_diam",
            "bit",
        ],
        "MUD_TYPE": [
            "mud_type",
            "mud",
            "mud_system",
            "fluid_system",
            "drilling_fluid",
            "type",
        ],
        "MUD_WEIGHT": [
            "mud_weight",
            "mw",
            "mud_density",
            "mud_weight_ppg",
            "mud_wt",
            "density_mud",
            "rho_mud",
        ],
        "MUD_SALINITY": [
            "mud_salinity",
            "salinity",
            "salinity_ppm",
            "mud_filtrate_salinity",
            "nacl_ppm",
            "chlorides",
        ],
        "RMF": [
            "rmf",
            "r_mf",
            "mud_filtrate_resistivity",
            "filtrate_resistivity",
        ],
        "RMF_TEMP": [
            "rmf_temp",
            "rmf_temp_c",
            "rmf_temperature",
            "meas_temp",
            "temp_rmf",
        ],
        "BHT": [
            "bht",
            "bht_c",
            "bht_f",
            "bottom_hole_temp",
            "bottom_hole_temperature",
            "max_temp",
            "max_recorded_temp",
        ],
        "BHT_DEPTH": [
            "bht_depth",
            "bht_md",
            "temp_depth",
            "bht_depth_m",
            "bht_depth_ft",
        ],
        "RM": [
            "rm",
            "r_m",
            "mud_resistivity",
            "rm_ohm",
        ],
        "RM_TEMP": [
            "rm_temp",
            "rm_temp_c",
            "rm_temperature",
            "temp_rm",
        ],
        "RMC": [
            "rmc",
            "r_mc",
            "mudcake_resistivity",
            "mud_cake_resistivity",
        ],
        "RMC_TEMP": [
            "rmc_temp",
            "rmc_temp_c",
            "rmc_temperature",
            "temp_rmc",
        ],
        "FILTRATE_DENSITY": [
            "filtrate_density",
            "obm_base_density",
            "mud_filtrate_density",
            "base_oil_density",
            "rho_mf",
            "mf_density",
        ],
        "KCL_PCT": [
            "kcl_pct",
            "kcl",
            "kcl_percent",
            "potassium_pct",
            "mud_potassium_pct",
            "k_pct",
        ],
        "BARITE": [
            "barite",
            "has_barite",
            "barite_mud",
            "barite_flag",
            "weighting_agent",
        ],
    },
    "rca": {
        "WELL_NAME": ["well", "well_name", "wellname", "uwi", "wellbore", "well_id"],
        "SAMPLE_NAME": [
            "sample",
            "sample_id",
            "sample_name",
            "plug",
            "plug_id",
            "plug_no",
            "sample_no",
            "id",
            "no",
            "number",
        ],
        "DEPTH": [
            "depth",
            "core_depth",
            "md",
            "depth_md",
            "sample_depth",
            "plug_depth",
            "depth_m",
            "depth_ft",
            "top_depth",
        ],
        "CPORE": [
            "cpore",
            "porosity",
            "por_hor",
            "por_sum",
            "por_vert",
            "por",
            "phi",
            "phit",
            "helium_porosity",
            "porosity_he",
            "core_porosity",
            "por_pct",
            "por_frac",
            "he_porosity",
            "ambient_porosity",
            "ncs_porosity",
        ],
        "CPERM": [
            "cperm",
            "permeability",
            "kl_hor",
            "kg_hor",
            "k_hor",
            "perm",
            "k",
            "kh",
            "kl",
            "kair",
            "klinkenberg",
            "horizontal_permeability",
            "perm_h",
            "k_h",
            "air_permeability",
            "perm_md",
            "permeability_horizontal",
            "permeability_klinkenberg",
            "kh_md",
        ],
        "CPERMV": [
            "cpermv",
            "kl_vert",
            "kg_vert",
            "k_vert",
            "kv",
            "vertical_permeability",
            "perm_v",
            "k_v",
            "permeability_vertical",
        ],
        "CGRAIN_DENSITY": [
            "grain_density",
            "rhog",
            "gd",
            "matrix_density",
            "grain_dens",
            "rhoma",
            "density_grain",
        ],
        "QV": [
            "qv",
            "qv_core",
            "cec_qv",
            "qv_meq_ml",
            "qv_meq_cm3",
            "cec_pv",
            "core_qv",
            "q_v",
        ],
        "CSAT_WATER": [
            "sw",
            "water_saturation",
            "sw_core",
            "dean_stark_sw",
            "sat_water",
        ],
        "CSAT_OIL": ["so", "oil_saturation", "so_core", "sat_oil"],
        "M_CORE": [
            "m",
            "m_core",
            "core_m",
            "cementation",
            "cementation_factor",
            "cementation_exponent",
            "cement_exp",
            "m_exp",
            "m_exponent",
        ],
        "N_CORE": [
            "n",
            "n_core",
            "core_n",
            "saturation_exponent",
            "sat_exponent",
            "sat_exp",
            "n_exp",
            "n_exponent",
        ],
        "DRYING_METHOD": [
            "drying_method",
            "drying",
            "dry_method",
            "core_drying",
            "cleaning_drying",
            "drying_type",
            "dry_type",
            "drying_temp_method",
        ],
        "FACIES": [
            "facies",
            "geological_facies",
            "geologist_facies",
            "geo_facies",
            "core_facies",
            "lithofacies",
            "sedimentary_facies",
            "facies_name",
            "facies_code",
            "facies_class",
            "facies_type",
            "facies_id",
            "rock_facies",
            "depositional_facies",
        ],
        "DESCRIPTION": [
            "description",
            "lithological_description",
            "lithology",
            "rock_type",
            "desc",
        ],
        "REMARK": ["remark", "remarks", "comment", "comments", "note"],
    },
    "scal": {
        "WELL_NAME": ["well", "well_name", "wellname", "uwi", "wellbore", "well_id"],
        "SAMPLE_NAME": ["sample", "sample_id", "sample_name", "plug", "plug_id", "id"],
        "DEPTH": ["depth", "core_depth", "md", "depth_md", "sample_depth"],
        "CPORE": [
            "cpore",
            "porosity",
            "por_hor",
            "por",
            "phi",
            "phit",
            "helium_porosity",
            "core_porosity",
            "por_pct",
            "por_frac",
        ],
        "CPERM": [
            "cperm",
            "permeability",
            "kl_hor",
            "kg_hor",
            "k_hor",
            "perm",
            "k",
            "kh",
            "kl",
            "kair",
            "klinkenberg",
            "perm_md",
        ],
        "PC": [
            "pc",
            "capillary_pressure",
            "pressure",
            "pc_psi",
            "pc_bar",
            "pc_kpa",
            "p_c",
        ],
        "SW": [
            "sw",
            "saturation",
            "water_saturation",
            "sw_frac",
            "sw_pct",
            "wetting_phase_saturation",
        ],
        "EXPERIMENT_TYPE": [
            "experiment_type",
            "experiment",
            "method",
            "type",
            "test_type",
            "micp",
            "porous_plate",
            "centrifuge",
        ],
        "CYCLE": ["cycle", "process", "drainage_imbibition", "displacing_phase"],
        "DESCRIPTION": [
            "description",
            "lithological_description",
            "lithology",
            "facies",
            "rock_type",
        ],
    },
    "relperm": {
        "WELL_NAME": ["well", "well_name", "wellname", "uwi", "wellbore", "well_id"],
        "SAMPLE_NAME": ["sample", "sample_id", "sample_name", "plug", "plug_id", "id"],
        "DEPTH": ["depth", "core_depth", "md", "depth_md", "sample_depth"],
        "CPORE": [
            "cpore",
            "porosity",
            "por_hor",
            "por",
            "phi",
            "helium_porosity",
            "core_porosity",
            "por_pct",
            "por_frac",
        ],
        "CPERM": [
            "cperm",
            "permeability",
            "kl_hor",
            "kg_hor",
            "k_hor",
            "perm",
            "k",
            "kair",
            "klinkenberg",
            "perm_md",
        ],
        "SW": [
            "sw",
            "water_saturation",
            "saturation",
            "sw_frac",
            "sw_pct",
            "wetting_phase_saturation",
        ],
        "SG": [
            "sg",
            "gas_saturation",
            "sg_frac",
            "sg_pct",
        ],
        "SL": [
            "sl",
            "liquid_saturation",
            "s_liq",
            "sl_frac",
            "sl_pct",
            "total_liquid_saturation",
        ],
        "KRW": [
            "krw",
            "kr_w",
            "kr_water",
            "relperm_water",
            "water_relative_permeability",
            "water_relperm",
        ],
        "KRO": [
            "kro",
            "krow",
            "kr_o",
            "kr_oil",
            "relperm_oil",
            "oil_relative_permeability",
            "oil_relperm",
        ],
        "KRG": [
            "krg",
            "kr_g",
            "kr_gas",
            "relperm_gas",
            "gas_relative_permeability",
            "gas_relperm",
        ],
        "KROG": [
            "krog",
            "kr_og",
            "kr_oil_gas",
            "oil_gas_relperm",
        ],
        "FLUID_SYSTEM": [
            "fluid_system",
            "system",
            "fluid_pair",
            "fluids",
            "kr_system",
        ],
        "PROCESS": ["process", "cycle", "drainage_imbibition", "displacement"],
        "METHOD": ["method", "test_type", "experiment_type", "test_method"],
        "BASE_PERM": [
            "base_perm",
            "base_permeability",
            "k_base",
            "kbase",
            "ko_swc",
            "kw_sor",
        ],
        "BASE_PERM_TYPE": [
            "base_perm_type",
            "k_base_type",
            "perm_basis",
            "kr_basis",
        ],
        "MU_W": ["mu_w", "muw", "water_viscosity", "visc_w", "brine_viscosity"],
        "MU_O": ["mu_o", "muo", "oil_viscosity", "visc_o"],
        "MU_G": ["mu_g", "mug", "gas_viscosity", "visc_g"],
        "SWC_TEST": ["swc_test", "swi_test", "connate_sw", "sw_connate", "swc_init"],
        "TEMPERATURE": ["temperature", "test_temperature", "temp"],
        "NET_STRESS": ["net_stress", "net_confining_stress", "ncs", "confining_stress"],
        "AMOTT_INDEX": ["amott_index", "amott", "amott_harvey", "iah"],
        "USBM_INDEX": ["usbm_index", "usbm"],
        "WETTABILITY": ["wettability", "wettability_class", "wetting"],
    },
    "facies": {
        "WELL_NAME": ["well", "well_name", "wellname", "uwi", "wellbore", "well_id"],
        "DEPTH_TOP": [
            "top",
            "depth_top",
            "from",
            "top_depth",
            "start_depth",
            "top_m",
            "md_top",
            "depth",
        ],
        "DEPTH_BASE": [
            "base",
            "bottom",
            "depth_base",
            "to",
            "base_depth",
            "end_depth",
            "bottom_depth",
            "base_m",
            "md_base",
        ],
        "FACIES": [
            "facies",
            "lithofacies",
            "rock_type",
            "lithology",
            "code",
            "facies_name",
            "class",
            "zone",
        ],
    },
    "mud_gas": {
        "WELL_NAME": ["well", "well_name", "wellname", "uwi", "wellbore", "well_id"],
        "SHOW_NAME": [
            "name",
            "show_name",
            "show",
            "peak",
            "peak_name",
            "zone",
            "interval",
            "reservoir",
            "id",
        ],
        "DEPTH": [
            "depth",
            "depth_md",
            "md",
            "top",
            "top_md",
            "depth_top",
            "peak_depth",
            "from",
            "depth_m",
            "depth_ft",
            "start_depth",
        ],
        "DEPTH_BOTTOM": [
            "depth_bottom",
            "bottom",
            "base",
            "bottom_md",
            "base_md",
            "depth_base",
            "to",
            "end_depth",
            "bottom_m",
            "bottom_ft",
        ],
        "TGAS": [
            "tgas",
            "tg",
            "total_gas",
            "totgas",
            "gas_total",
            "gas_tot",
            "tg_ppm",
            "total_gas_ppm",
            "total_gas_pct",
        ],
        "C1": ["c1", "methane", "meth", "ch4", "c1_ppm", "c1_pct", "gas_c1"],
        "C2": ["c2", "ethane", "eth", "c2h6", "c2_ppm", "c2_pct", "gas_c2"],
        "C3": ["c3", "propane", "prop", "c3h8", "c3_ppm", "c3_pct", "gas_c3"],
        "IC4": ["ic4", "ibutane", "ibut", "iso_butane", "i_c4", "ic4h10", "ic4_ppm"],
        "NC4": ["nc4", "nbutane", "nbut", "n_butane", "n_c4", "nc4h10", "nc4_ppm"],
        "C4": ["c4", "butane", "but", "c4h10", "tot_c4", "total_c4", "c4_ppm"],
        "IC5": ["ic5", "ipentane", "ipen", "iso_pentane", "i_c5", "ic5h12", "ic5_ppm"],
        "NC5": ["nc5", "npentane", "npen", "n_pentane", "n_c5", "nc5h12", "nc5_ppm"],
        "C5": ["c5", "pentane", "pent", "c5h12", "tot_c5", "total_c5", "c5_ppm"],
        "REMARKS": [
            "remarks",
            "remark",
            "comment",
            "comments",
            "notes",
            "fluorescence",
            "description",
        ],
    },
}

UNIT_EXTRACT_PATTERN = re.compile(r"[\(\[\{]\s*([a-zA-Z0-9/%.\-\^]+)\s*[\)\]\}]")
WIDE_PC_COL_PATTERN = re.compile(r"^pc[\._\-\s]*(\d+)$", re.IGNORECASE)
WIDE_SW_COL_PATTERN = re.compile(r"^(?:sw|sat|s_w)[\._\-\s]*(\d+)$", re.IGNORECASE)
WIDE_SG_COL_PATTERN = re.compile(r"^(?:sg|s_g)[\._\-\s]*(\d+)$", re.IGNORECASE)
WIDE_SL_COL_PATTERN = re.compile(r"^(?:sl|s_l|s_liq)[\._\-\s]*(\d+)$", re.IGNORECASE)
WIDE_KRW_COL_PATTERN = re.compile(r"^kr[_\-\s]?w[\._\-\s]*(\d+)$", re.IGNORECASE)
WIDE_KRO_COL_PATTERN = re.compile(r"^kr[_\-\s]?o(?:w)?[\._\-\s]*(\d+)$", re.IGNORECASE)
WIDE_KRG_COL_PATTERN = re.compile(r"^kr[_\-\s]?g[\._\-\s]*(\d+)$", re.IGNORECASE)
WIDE_KROG_COL_PATTERN = re.compile(r"^kr[_\-\s]?og[\._\-\s]*(\d+)$", re.IGNORECASE)


def _extract_unit_from_header(header_str: str) -> Optional[str]:
    """Extract embedded unit from column header like 'Porosity (%)' or 'Depth [m]'."""
    m = UNIT_EXTRACT_PATTERN.search(str(header_str))
    if m:
        return m.group(1).strip()
    lower = str(header_str).lower()
    if lower.endswith("_pct") or "%" in lower:
        return "%"
    if lower.endswith("_psi") or "psi" in lower:
        return "psi"
    if lower.endswith("_bar"):
        return "bar"
    if lower.endswith("_kpa"):
        return "kPa"
    if lower.endswith("_ft"):
        return "ft"
    if lower.endswith("_m"):
        return "m"
    return None


def _normalize_header_token(header_str: str) -> str:
    """Strip parenthetical units, punctuation, and extra whitespace for alias matching."""
    cleaned = UNIT_EXTRACT_PATTERN.sub("", str(header_str))
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", cleaned.strip().lower()).strip("_")
    return cleaned


def resolve_ancillary_columns(
    headers: List[str],
    data_type: str,
    unit_row: Optional[Dict[str, str]] = None,
) -> Tuple[List[AncillaryColumnMapping], Dict[str, Optional[str]]]:
    """
    Three-Stage Column Resolution evaluated globally across all headers by match quality:
      1. Exact Match against canonical schema keys across all headers
      2. Exact Alias Lookup in alias-priority order (e.g. 'well' wins over 'well_id', 'depth_md' wins over 'depth_tvdss')
      3. Substring Alias Lookup & Fuzzy Matching (difflib.SequenceMatcher >= 0.75)
    """
    schema = ANCILLARY_TARGET_SCHEMAS.get(
        data_type.lower(), ANCILLARY_TARGET_SCHEMAS["tops"]
    )
    detected: Dict[str, Optional[str]] = {k.lower(): None for k in schema.keys()}
    used_targets: set[str] = set()
    assigned_by_header: Dict[str, Tuple[str, float, str]] = {}

    clean_headers: List[Tuple[str, str]] = []
    for h in headers:
        h_str = str(h).strip()
        if h_str:
            clean_headers.append((h_str, _normalize_header_token(h_str)))

    # Pass 0 (SCAL Wide-Format Series): Detect numbered Pc.1..Pc.N and Sw.1..Sw.N columns
    if data_type.lower() == "scal":
        for h_str, _ in clean_headers:
            if WIDE_PC_COL_PATTERN.match(h_str.strip()):
                used_targets.add("PC")
                if detected.get("pc") is None:
                    detected["pc"] = h_str
                assigned_by_header[h_str] = ("PC", 1.0, "wide_series")
            elif WIDE_SW_COL_PATTERN.match(h_str.strip()):
                used_targets.add("SW")
                if detected.get("sw") is None:
                    detected["sw"] = h_str
                assigned_by_header[h_str] = ("SW", 1.0, "wide_series")

    # Pass 0b (Rel-Perm Wide-Format Series): Sw/Sg/Sl.1..N, Krw/Kro/Krg/Krog.1..N
    if data_type.lower() == "relperm":
        for h_str, _ in clean_headers:
            hs = h_str.strip()
            for pattern, target in (
                (WIDE_SW_COL_PATTERN, "SW"),
                (WIDE_SG_COL_PATTERN, "SG"),
                (WIDE_SL_COL_PATTERN, "SL"),
                (WIDE_KRW_COL_PATTERN, "KRW"),
                (WIDE_KROG_COL_PATTERN, "KROG"),
                (WIDE_KRO_COL_PATTERN, "KRO"),
                (WIDE_KRG_COL_PATTERN, "KRG"),
            ):
                if pattern.match(hs):
                    used_targets.add(target)
                    if detected.get(target.lower()) is None:
                        detected[target.lower()] = h_str
                    assigned_by_header[h_str] = (target, 1.0, "wide_series")
                    break

    # Pass 1 (Stage 1): Exact match against canonical target key
    for h_str, norm in clean_headers:
        if h_str in assigned_by_header:
            continue
        for target_key in schema.keys():
            if target_key not in used_targets and norm == target_key.lower():
                used_targets.add(target_key)
                detected[target_key.lower()] = h_str
                assigned_by_header[h_str] = (target_key, 1.0, "exact")
                break

    # Pass 2 (Stage 2a): Exact alias match in priority order of each target's alias list
    for target_key, aliases in schema.items():
        if target_key in used_targets:
            continue
        norm_aliases = [_normalize_header_token(a) for a in aliases]
        matched_h = None
        for alias_token in norm_aliases:
            for h_str, norm in clean_headers:
                if h_str in assigned_by_header:
                    continue
                if norm == alias_token:
                    matched_h = h_str
                    break
            if matched_h:
                break
        if matched_h:
            used_targets.add(target_key)
            detected[target_key.lower()] = matched_h
            assigned_by_header[matched_h] = (target_key, 0.95, "alias")

    # Pass 3 (Stage 2b): Substring alias match for remaining unmatched headers
    for h_str, norm in clean_headers:
        if h_str in assigned_by_header:
            continue
        for target_key, aliases in schema.items():
            if target_key in used_targets:
                continue
            norm_aliases = [_normalize_header_token(a) for a in aliases]
            if any(len(a) >= 4 and a in norm for a in norm_aliases):
                used_targets.add(target_key)
                detected[target_key.lower()] = h_str
                assigned_by_header[h_str] = (target_key, 0.90, "alias")
                break

    # Pass 4 (Stage 3): Fuzzy Matching (difflib >= 0.75) for remaining unmatched headers
    for h_str, norm in clean_headers:
        if h_str in assigned_by_header:
            continue
        best_score = 0.0
        best_target = None
        for target_key, aliases in schema.items():
            if target_key in used_targets:
                continue
            candidates = [target_key.lower()] + [
                _normalize_header_token(a) for a in aliases
            ]
            for cand in candidates:
                score = difflib.SequenceMatcher(None, norm, cand).ratio()
                if score > best_score:
                    best_score = score
                    best_target = target_key
        if best_score >= 0.75 and best_target:
            used_targets.add(best_target)
            detected[best_target.lower()] = h_str
            assigned_by_header[h_str] = (
                best_target,
                round(float(best_score), 3),
                "fuzzy",
            )

    mappings: List[AncillaryColumnMapping] = []
    for h_str, _ in clean_headers:
        unit = (unit_row or {}).get(h_str) or _extract_unit_from_header(h_str)
        target_col, conf, stg = assigned_by_header.get(h_str, (None, 0.0, "unmatched"))
        mappings.append(
            AncillaryColumnMapping(
                source_column=h_str,
                target_column=target_col,
                source_unit=unit,
                confidence=conf,
                match_stage=stg,
            )
        )

    return mappings, detected


def _is_likely_unit_row(row_values: List[Any]) -> bool:
    """Detect if the row immediately following headers is a unit sub-header row (e.g. '(m)', 'mD', '%')."""
    non_empty = [
        str(v).strip()
        for v in row_values
        if v is not None and str(v).strip() not in ("", "nan", "None")
    ]
    if not non_empty:
        return False
    unit_tokens = {
        "m",
        "ft",
        "md",
        "v/v",
        "%",
        "frac",
        "fraction",
        "g/cc",
        "g/cm3",
        "kg/m3",
        "psi",
        "psia",
        "psig",
        "bar",
        "bara",
        "kpa",
        "mpa",
        "deg",
        "degc",
        "degf",
        "no.",
        "no",
        "(m)",
        "(ft)",
        "(md)",
        "(%)",
        "(g/cm3)",
        "(g/cc)",
        "(psi)",
        "(bar)",
    }
    matches = 0
    numeric_count = 0
    for val in non_empty:
        low = val.lower().strip()
        try:
            float(low)
            numeric_count += 1
        except ValueError:
            pass
        if low in unit_tokens or (
            low.startswith("(") and low.endswith(")") and len(low) <= 12
        ):
            matches += 1
    if numeric_count > len(non_empty) * 0.5:
        return False
    return matches >= max(1, int(len(non_empty) * 0.4))


def _detect_header_row_index(raw_rows: List[List[Any]], data_type: str = "rca") -> int:
    """
    Scan first 15 rows of a spreadsheet/CSV to locate the real header row
    (skipping title blocks like 'Well 15/9-19 A' in Excel workbooks).
    """
    schema = ANCILLARY_TARGET_SCHEMAS.get(
        data_type.lower(), ANCILLARY_TARGET_SCHEMAS["rca"]
    )
    all_keywords = set()
    for k, aliases in schema.items():
        all_keywords.add(k.lower())
        for a in aliases:
            all_keywords.add(_normalize_header_token(a))

    best_idx = 0
    best_score = -1

    for idx, row in enumerate(raw_rows[:15]):
        non_empty = [
            str(c).strip()
            for c in row
            if c is not None and str(c).strip() not in ("", "nan", "None")
        ]
        if len(non_empty) < 2:
            continue
        # Count string cells vs pure numbers
        str_cells = 0
        kw_hits = 0
        for c in non_empty:
            try:
                float(c)
            except ValueError:
                str_cells += 1
                norm = _normalize_header_token(c)
                if norm in all_keywords or any(
                    kw in norm for kw in all_keywords if len(kw) >= 3
                ):
                    kw_hits += 1
        score = kw_hits * 3 + str_cells
        if score > best_score and str_cells >= max(2, len(non_empty) // 2):
            best_score = score
            best_idx = idx

    return best_idx


def parse_tabular_ancillary_file(
    file_bytes: bytes,
    filename: str,
    data_type: str = "tops",
    sheet_name: Optional[str] = None,
    header_row: Optional[int] = None,
) -> Tuple[pd.DataFrame, List[str], Dict[str, str], List[str], int]:
    """
    Parse .csv, .tsv, .txt, .xls, or .xlsx into a cleaned DataFrame, handling:
      - Multi-sheet Excel workbooks
      - Automatic or explicit header_row index (skipping title blocks)
      - Unit sub-header row immediately below header row (e.g. Volve 15-9-19-A_RCA.xls)
    Returns:
      (df, headers, unit_row_map, sheet_names, detected_header_row)
    """
    ext = os.path.splitext(filename or "")[1].lower()
    sheet_names: List[str] = []

    if ext in (".xls", ".xlsx", ".xlsm"):
        excel_file = pd.ExcelFile(io.BytesIO(file_bytes))
        sheet_names = list(excel_file.sheet_names)
        active_sheet = (
            sheet_name if (sheet_name and sheet_name in sheet_names) else sheet_names[0]
        )
        raw_df = pd.read_excel(excel_file, sheet_name=active_sheet, header=None)
        raw_rows = raw_df.values.tolist()
    else:
        text = file_bytes.decode("utf-8", errors="ignore")
        # Detect delimiter
        sample_lines = [line for line in text.splitlines()[:10] if line.strip()]
        delimiter = ","
        if ext == ".tsv" or (
            sample_lines and "\t" in sample_lines[0] and "," not in sample_lines[0]
        ):
            delimiter = "\t"
        elif sample_lines and ";" in sample_lines[0] and "," not in sample_lines[0]:
            delimiter = ";"
        reader = csv.reader(io.StringIO(text), delimiter=delimiter)
        raw_rows = [r for r in reader if any(str(c).strip() for c in r)]

    if not raw_rows:
        return pd.DataFrame(), [], {}, sheet_names, 0

    detected_hdr = (
        header_row
        if header_row is not None
        else _detect_header_row_index(raw_rows, data_type=data_type)
    )
    detected_hdr = max(0, min(detected_hdr, len(raw_rows) - 1))

    raw_headers = raw_rows[detected_hdr]
    headers: List[str] = []
    seen_counts: Dict[str, int] = {}
    for idx, h in enumerate(raw_headers):
        h_clean = (
            re.sub(r"\s+", " ", str(h).strip())
            if (h is not None and str(h).strip() not in ("", "nan", "None"))
            else f"col_{idx}"
        )
        if h_clean in seen_counts:
            seen_counts[h_clean] += 1
            h_clean = f"{h_clean}_{seen_counts[h_clean]}"
        else:
            seen_counts[h_clean] = 0
        headers.append(h_clean)

    data_start_idx = detected_hdr + 1
    unit_row_map: Dict[str, str] = {}
    if data_start_idx < len(raw_rows) and _is_likely_unit_row(raw_rows[data_start_idx]):
        unit_vals = raw_rows[data_start_idx]
        for idx, h in enumerate(headers):
            if idx < len(unit_vals) and unit_vals[idx] is not None:
                u_str = str(unit_vals[idx]).strip().strip("()[]{}")
                if u_str and u_str.lower() not in ("nan", "none"):
                    unit_row_map[h] = u_str
        data_start_idx += 1

    data_rows = []
    for r in raw_rows[data_start_idx:]:
        if not any(
            c is not None and str(c).strip() not in ("", "nan", "None") for c in r
        ):
            continue
        row_dict = {
            headers[i]: (r[i] if i < len(r) and pd.notna(r[i]) else "")
            for i in range(len(headers))
        }
        data_rows.append(row_dict)

    df = pd.DataFrame(data_rows, columns=headers)
    return df, headers, unit_row_map, sheet_names, detected_hdr


# ==============================================================================
# Phase 2.2: Minimum Curvature Trajectory Calculation (TVD, TVDSS, DX, DY, DLS)
# ==============================================================================


def compute_survey_minimum_curvature(
    surveys: List[Dict[str, float]],
    kb_elevation: float = 0.0,
) -> pd.DataFrame:
    """
    Compute full well trajectory via Minimum Curvature from (md, inc, azim) points:
      - TVD (True Vertical Depth)
      - TVDSS = TVD - kb_elevation
      - DX (East/West offset, m)
      - DY (North/South offset, m)
      - DLS (Dogleg Severity, deg/30m)
    """
    if not surveys:
        return pd.DataFrame(
            columns=["md", "inc", "azim", "tvd", "tvdss", "dx", "dy", "dls"]
        )

    df = (
        pd.DataFrame(surveys)
        .sort_values("md")
        .drop_duplicates(subset=["md"], keep="last")
        .reset_index(drop=True)
    )
    mds = df["md"].to_numpy(dtype=np.float64)
    incs = df["inc"].to_numpy(dtype=np.float64)
    azims = df["azim"].to_numpy(dtype=np.float64)

    # Ensure surface tie-in at MD=0 if first survey point > 0
    inserted_zero = False
    if len(mds) == 1 or mds[0] > 0.0:
        mds_calc = np.insert(mds, 0, 0.0)
        incs_calc = np.insert(incs, 0, 0.0)
        azims_calc = np.insert(azims, 0, azims[0] if len(azims) > 0 else 0.0)
        inserted_zero = True
    else:
        mds_calc, incs_calc, azims_calc = mds, incs, azims

    try:
        import wellpathpy as wpp

        dev = wpp.deviation(mds_calc, incs_calc, azims_calc)
        pos = dev.minimum_curvature()
        tvd_calc = np.asarray(pos.depth, dtype=np.float64)
        dy_calc = np.asarray(pos.northing, dtype=np.float64)
        dx_calc = np.asarray(pos.easting, dtype=np.float64)
    except Exception:
        # Pure-numpy Minimum Curvature fallback
        inc_rad = np.deg2rad(incs_calc)
        azi_rad = np.deg2rad(azims_calc)
        dmd = np.diff(mds_calc)
        i1, i2 = inc_rad[:-1], inc_rad[1:]
        a1, a2 = azi_rad[:-1], azi_rad[1:]
        cos_dl = np.clip(
            np.cos(i2 - i1) - np.sin(i1) * np.sin(i2) * (1.0 - np.cos(a2 - a1)),
            -1.0,
            1.0,
        )
        dl = np.arccos(cos_dl)
        rf = np.where(dl > 1e-6, (2.0 / dl) * np.tan(dl / 2.0), 1.0)
        dz = 0.5 * dmd * (np.cos(i1) + np.cos(i2)) * rf
        dn = 0.5 * dmd * (np.sin(i1) * np.cos(a1) + np.sin(i2) * np.cos(a2)) * rf
        de = 0.5 * dmd * (np.sin(i1) * np.sin(a1) + np.sin(i2) * np.sin(a2)) * rf
        tvd_calc = np.concatenate([[0.0], np.cumsum(dz)])
        dy_calc = np.concatenate([[0.0], np.cumsum(dn)])
        dx_calc = np.concatenate([[0.0], np.cumsum(de)])

    # Compute Dogleg Severity (deg / 30m)
    inc_rad = np.deg2rad(incs_calc)
    azi_rad = np.deg2rad(azims_calc)
    dmd = np.diff(mds_calc)
    i1, i2 = inc_rad[:-1], inc_rad[1:]
    a1, a2 = azi_rad[:-1], azi_rad[1:]
    cos_dl = np.clip(
        np.cos(i2 - i1) - np.sin(i1) * np.sin(i2) * (1.0 - np.cos(a2 - a1)), -1.0, 1.0
    )
    dl_deg = np.rad2deg(np.arccos(cos_dl))
    with np.errstate(divide="ignore", invalid="ignore"):
        dls_seg = np.where(dmd > 0, dl_deg * (30.0 / dmd), 0.0)
    dls_calc = np.concatenate([[0.0], dls_seg])

    if inserted_zero:
        tvd_calc = tvd_calc[1:]
        dy_calc = dy_calc[1:]
        dx_calc = dx_calc[1:]
        dls_calc = dls_calc[1:]

    df["tvd"] = tvd_calc
    df["tvdss"] = tvd_calc - float(kb_elevation or 0.0)
    df["dx"] = dx_calc
    df["dy"] = dy_calc
    df["dls"] = dls_calc
    return df


def interpolate_tvd_on_md(
    md_grid: np.ndarray,
    traj_df: pd.DataFrame,
) -> np.ndarray:
    """Interpolate TVD onto an MD grid from a ``compute_survey_minimum_curvature`` result.

    Thin wrapper over :func:`quick_pp.utils.interpolate_tvd_on_md`, which holds the
    shared surface tie-in / linear / extrapolate-below-last-station rules.
    """
    from quick_pp.utils import interpolate_tvd_on_md as _interp

    return _interp(
        md_grid,
        traj_df["md"].to_numpy(dtype=np.float64),
        traj_df["tvd"].to_numpy(dtype=np.float64),
        traj_df["inc"].to_numpy(dtype=np.float64),
    )


def _apply_survey_minimum_curvature_to_well(
    well: Any,
    surveys: List[Dict[str, float]],
    df_elevation_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Interpolate computed TVD and TVDSS (= TVD - DF_elevation) onto the well's log depth grid and store as curves."""
    from quick_pp.las_handler import extract_well_df_elevation

    w_uom = getattr(well, "depth_uom", None) or "m"
    if df_elevation_override is not None:
        df_elev = float(df_elevation_override)
    else:
        raw_hdr = getattr(well, "header_data", None)
        raw_cfg = getattr(getattr(well, "_orm_well", None), "config_data", None)
        df_elev = float(
            extract_well_df_elevation(raw_hdr, raw_cfg, target_depth_uom=w_uom) or 0.0
        )

    traj_df = compute_survey_minimum_curvature(surveys, kb_elevation=df_elev)
    if traj_df.empty:
        return {
            "tvd_points": 0,
            "tvdss_points": 0,
            "df_elev": df_elev,
            "surveys": [],
        }

    from quick_pp.app.backend.utils.json_sanitize import dataframe_to_json_records

    computed_surveys = dataframe_to_json_records(
        traj_df[["md", "inc", "azim", "tvd", "tvdss", "dx", "dy", "dls"]]
    )

    # Use the well's consolidated wireline depth grid (not WELL_NAME, which is stripped on
    # LAS import, and never raw off-grid core/survey depths) so TVD/TVDSS curves align 1:1
    # with continuous wireline logs without injecting off-grid ghost rows into curve_data.
    well_depth = np.array([], dtype=np.float64)
    try:
        full_df = well.get_data_optimized()
        if not full_df.empty and "DEPTH" in full_df.columns:
            well_depth = (
                pd.to_numeric(full_df["DEPTH"], errors="coerce")
                .dropna()
                .to_numpy(dtype=np.float64)
            )
    except Exception:
        well_depth = np.array([], dtype=np.float64)
    if len(well_depth) == 0:
        try:
            curve_df = well.get_curve_data(["WELL_NAME"])
            if "depth" in curve_df.columns and not curve_df.empty:
                well_depth = curve_df["depth"].to_numpy(dtype=np.float64)
        except Exception:
            well_depth = np.array([], dtype=np.float64)

    mds = traj_df["md"].to_numpy(dtype=np.float64)
    tvds = traj_df["tvd"].to_numpy(dtype=np.float64)

    if len(well_depth) > 0:
        # Keep every finite log depth at or above 0; depths below the last station
        # are extrapolated (see interpolate_tvd_on_md).
        target_depths = well_depth[np.isfinite(well_depth) & (well_depth >= 0.0)]
        if len(target_depths) > 0:
            interp_tvd = interpolate_tvd_on_md(target_depths, traj_df)
            interp_tvdss = interp_tvd - df_elev
            tvd_dict = dict(
                zip(target_depths.tolist(), interp_tvd.tolist(), strict=False)
            )
            tvdss_dict = dict(
                zip(target_depths.tolist(), interp_tvdss.tolist(), strict=False)
            )
            well.add_curve_data("TVD", tvd_dict, unit=w_uom, replace_all=True)
            well.add_curve_data("TVDSS", tvdss_dict, unit=w_uom, replace_all=True)
            return {
                "tvd_points": len(tvd_dict),
                "tvdss_points": len(tvdss_dict),
                "df_elev": df_elev,
                "surveys": computed_surveys,
                "tvd_curve": tvd_dict,
                "tvdss_curve": tvdss_dict,
            }

    # Fallback: save both TVD and TVDSS at survey MD stations if well has no log depth grid yet
    tvd_dict = dict(zip(mds.tolist(), tvds.tolist(), strict=False))
    tvdss_dict = dict(zip(mds.tolist(), (tvds - df_elev).tolist(), strict=False))
    well.add_curve_data("TVD", tvd_dict, unit=w_uom, replace_all=True)
    well.add_curve_data("TVDSS", tvdss_dict, unit=w_uom, replace_all=True)
    return {
        "tvd_points": len(tvd_dict),
        "tvdss_points": len(tvdss_dict),
        "df_elev": df_elev,
        "surveys": computed_surveys,
        "tvd_curve": tvd_dict,
        "tvdss_curve": tvdss_dict,
    }


# ==============================================================================
# Phase 2.3: Discrete Core Data (RCA / SCAL) Tolerance Alignment & Depth Shift
# ==============================================================================


def align_and_shift_core_depths(
    core_df: pd.DataFrame,
    well_log_depths: Optional[np.ndarray] = None,
    depth_col: str = "depth",
    shift_table: Optional[List[Tuple[float, float]]] = None,
    tolerance_m: float = 0.08,
    strain_warn_pct: float = 10.0,
) -> pd.DataFrame:
    """
    Align discrete core plug depths to the well's continuous log depth grid:
      1. Preserves immutable original driller depth in `CORE_DEPTH_DRILLER` and `CORE_DEPTH_RAW`.
      2. Validates piecewise linear tie-points for strict monotonicity (`dz_log / dz_core > 0`,
         raising `DepthInversionError` on crossing/inverted tie-points) and records strain
         warnings (>10%) in `out.attrs["tie_point_analysis"]`.
      3. Uses `pd.merge_asof(..., direction='nearest', tolerance=tolerance_m)` to snap core samples
         to the nearest continuous log depth index without interpolating across gaps.
    """
    from quick_pp.depth_alignment import validate_core_tie_points

    if core_df.empty or depth_col not in core_df.columns:
        return core_df

    out = core_df.copy()
    out[depth_col] = pd.to_numeric(out[depth_col], errors="coerce")
    out = out.dropna(subset=[depth_col]).sort_values(depth_col).reset_index(drop=True)
    # Never overwrite raw driller depth if already preserved from a prior shift pass
    if "CORE_DEPTH_DRILLER" not in out.columns:
        out["CORE_DEPTH_DRILLER"] = out[depth_col].astype(np.float64)
    if "CORE_DEPTH_RAW" not in out.columns:
        out["CORE_DEPTH_RAW"] = out["CORE_DEPTH_DRILLER"].astype(np.float64)

    # Apply validated piecewise linear core-to-log depth shift if provided
    tie_analysis: Optional[Dict[str, Any]] = None
    if shift_table and len(shift_table) >= 1:
        tie_analysis = validate_core_tie_points(
            shift_table,
            strain_warn_pct=strain_warn_pct,
            allow_inversion=False,
        )
        pts = tie_analysis["tie_points"]
        core_pts = np.array([float(p[0]) for p in pts], dtype=np.float64)
        log_pts = np.array([float(p[1]) for p in pts], dtype=np.float64)
        shifts = log_pts - core_pts
        interpolated_shifts = np.interp(
            out["CORE_DEPTH_DRILLER"].to_numpy(dtype=np.float64), core_pts, shifts
        )
        out[depth_col] = out["CORE_DEPTH_DRILLER"] + interpolated_shifts
        from quick_pp import logger as _qpp_logger

        for w_msg in tie_analysis.get("warnings") or []:
            _qpp_logger.warning(f"Core depth shift strain warning: {w_msg}")

    # Snap to nearest well log depth index within tolerance_m using pd.merge_asof
    if (
        well_log_depths is not None
        and len(well_log_depths) > 0
        and tolerance_m
        and tolerance_m > 0
    ):
        log_grid = pd.DataFrame(
            {"_LOG_DEPTH": np.sort(np.asarray(well_log_depths, dtype=np.float64))}
        )
        merged = pd.merge_asof(
            out.sort_values(depth_col),
            log_grid,
            left_on=depth_col,
            right_on="_LOG_DEPTH",
            direction="nearest",
            tolerance=float(tolerance_m),
        )
        merged["SNAPPED_LOG_DEPTH"] = merged["_LOG_DEPTH"]
        merged[depth_col] = merged["_LOG_DEPTH"].combine_first(merged[depth_col])
        out = merged.drop(columns=["_LOG_DEPTH"])

    if tie_analysis is not None:
        out.attrs["tie_point_analysis"] = tie_analysis

    return out


# ==============================================================================
# Existing Ancillary Endpoints (Preserved + Upgraded)
# ==============================================================================


@router.get(
    "/formation_tops",
    summary="List formation tops for a project (optional well_name)",
    tags=["Formation Tops"],
)
@router.get(
    "/wells/{well_name}/formation_tops",
    include_in_schema=False,
)
def list_formation_tops_project(project_id: int, well_name: Optional[str] = None):
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if well_name:
                well = proj.get_well(well_name)
                tops_df = well.get_formation_tops()
                clean_df = tops_df.astype(object).where(pd.notna(tops_df), None)
                return {"tops": clean_df.to_dict(orient="records")}

            # aggregate across all wells
            all_rows = []
            for wn in proj.get_well_names():
                try:
                    well = proj.get_well(wn)
                    df = well.get_formation_tops()
                    if not df.empty:
                        clean_df = df.astype(object).where(pd.notna(df), None)
                        for r in clean_df.to_dict(orient="records"):
                            r["well_name"] = wn
                            all_rows.append(r)
                except Exception:
                    continue
            return {"tops": all_rows}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to list formation tops: {e}"
        ) from e


@router.post(
    "/formation_tops",
    summary="Add or update formation tops for a project (requires well_name)",
    tags=["Formation Tops"],
)
@router.post(
    "/wells/{well_name}/formation_tops",
    include_in_schema=False,
)
def add_formation_tops_project(
    project_id: int,
    well_name: Optional[str] = None,
    payload: Dict[str, Any] = Body(...),
):
    if not isinstance(payload, dict) or "tops" not in payload:
        raise HTTPException(
            status_code=400, detail="Payload must be a dict with key 'tops'."
        )

    tops = payload.get("tops") or []
    replace_mode = bool(payload.get("replace", False))
    target_well = well_name or payload.get("well_name")
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name must be provided as query parameter or in payload",
        )

    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            well.add_formation_tops(tops, replace=replace_mode)
        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {
            "created": [
                {
                    "name": t.get("name"),
                    "depth": t.get("depth"),
                    "fault_block": t.get("fault_block"),
                    "pressure_system": t.get("pressure_system"),
                }
                for t in tops
            ]
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to add formation tops: {e}"
        ) from e


@router.delete(
    "/formation_tops/{top_name}",
    summary="Delete a formation top by name (requires well_name)",
    tags=["Formation Tops"],
)
@router.delete(
    "/wells/{well_name}/formation_tops/{top_name}",
    include_in_schema=False,
)
def delete_formation_top_project(
    project_id: int, top_name: str, well_name: Optional[str] = None
):
    target_well = well_name
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name query parameter is required to delete a top",
        )
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            orm_top = session.scalar(
                select(db_objects.ORMFormationTop).filter_by(
                    well_id=well.well_id, name=top_name
                )
            )
            if not orm_top:
                raise ValueError(f"Top '{top_name}' not found")
            session.delete(orm_top)
        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {"deleted": top_name}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to delete formation top: {e}"
        ) from e


@router.post(
    "/formation_tops/preview",
    summary="Upload CSV and return parsed preview for formation tops (optional well_name)",
    tags=["Formation Tops"],
)
@router.post(
    "/wells/{well_name}/formation_tops/preview",
    include_in_schema=False,
)
def formation_tops_preview_project(
    project_id: int,
    well_name: Optional[str] = None,
    file: UploadFile = File(...),
):
    try:
        raw_bytes = file.file.read()
        df, headers, unit_row_map, sheet_names, hdr_idx = parse_tabular_ancillary_file(
            raw_bytes, file.filename or "tops.csv", data_type="tops"
        )
        if df.empty and not headers:
            return {"preview": [], "headers": []}
        mappings, detected_raw = resolve_ancillary_columns(
            headers, "tops", unit_row=unit_row_map
        )
        detected = {
            "name": detected_raw.get("top_name"),
            "depth": detected_raw.get("md") or detected_raw.get("tvd"),
            "well": detected_raw.get("well_name"),
        }
        return {
            "preview": df.head(50).to_dict(orient="records"),
            "headers": headers,
            "detected": detected,
            "column_mappings": [m.model_dump() for m in mappings],
            "sheet_names": sheet_names,
            "detected_header_row": hdr_idx,
        }
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to parse CSV preview: {e}"
        ) from e


@router.get(
    "/fluid_systems",
    summary="List project-level fluid properties per pressure system",
    tags=["Fluid Systems"],
)
def list_fluid_systems_project(project_id: int):
    """Stored rows plus any pressure system named on formation tops that has no row yet."""
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            df = proj.get_fluid_systems()
            clean_df = df.astype(object).where(pd.notna(df), None)
            return {"fluid_systems": clean_df.to_dict(orient="records")}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to list fluid systems: {e}"
        ) from e


@router.post(
    "/fluid_systems",
    summary="Add or update fluid systems (upsert by name)",
    tags=["Fluid Systems"],
)
def add_fluid_systems_project(project_id: int, payload: Dict[str, Any] = Body(...)):
    if not isinstance(payload, dict) or "systems" not in payload:
        raise HTTPException(
            status_code=400, detail="Payload must be a dict with key 'systems'."
        )
    systems = payload.get("systems") or []
    replace_mode = bool(payload.get("replace", False))
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            proj.add_fluid_systems(systems, replace=replace_mode)
        return {"created": systems}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to add fluid systems: {e}"
        ) from e


@router.delete(
    "/fluid_systems/{system_name}",
    summary="Delete a stored fluid system by name",
    tags=["Fluid Systems"],
)
def delete_fluid_system_project(project_id: int, system_name: str):
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if not proj.delete_fluid_system(system_name):
                raise ValueError(f"Fluid system '{system_name}' not found")
        return {"deleted": system_name}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to delete fluid system: {e}"
        ) from e


@router.get(
    "/electrical_zones",
    summary="List project-level electrical rock parameters (a, m, n) per stratigraphic zone",
    tags=["Electrical Zones"],
)
def list_electrical_zones_project(project_id: int):
    """Stored rows plus any stratigraphic zone named on formation tops that has no row yet."""
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            df = proj.get_electrical_zones()
            clean_df = df.astype(object).where(pd.notna(df), None)
            return {"electrical_zones": clean_df.to_dict(orient="records")}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to list electrical zones: {e}"
        ) from e


@router.get(
    "/electrical_zones/core_summary",
    summary="Summarize SCAL core M_CORE and N_CORE measurements by stratigraphic zone across project wells",
    tags=["Electrical Zones"],
)
def core_electrical_summary_project(project_id: int):
    from quick_pp.app.backend.services.electrical_zones import (
        summarize_core_electrical_by_zone,
    )

    try:
        return {"zones": summarize_core_electrical_by_zone(project_id)}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to summarize core electrical properties: {e}",
        ) from e


@router.post(
    "/electrical_zones",
    summary="Add or update project-level electrical zone parameters (upsert by zone_name)",
    tags=["Electrical Zones"],
)
def add_electrical_zones_project(project_id: int, payload: Dict[str, Any] = Body(...)):
    if not isinstance(payload, dict) or "zones" not in payload:
        raise HTTPException(
            status_code=400, detail="Payload must be a dict with key 'zones'."
        )
    zones = payload.get("zones") or []
    replace_mode = bool(payload.get("replace", False))
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            proj.add_electrical_zones(zones, replace=replace_mode)
        return {"created": zones}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save electrical zones: {e}"
        ) from e


@router.delete(
    "/electrical_zones/{zone_name}",
    summary="Delete a stored electrical zone row by zone_name",
    tags=["Electrical Zones"],
)
def delete_electrical_zone_project(project_id: int, zone_name: str):
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if not proj.delete_electrical_zone(zone_name):
                raise ValueError(f"Electrical zone '{zone_name}' not found")
        return {"deleted": zone_name}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to delete electrical zone: {e}"
        ) from e


@router.get(
    "/fluid_contacts",
    summary="List fluid contacts for a project (optional well_name)",
    tags=["Fluid Contacts"],
)
@router.get(
    "/wells/{well_name}/fluid_contacts",
    include_in_schema=False,
)
def list_fluid_contacts_project(project_id: int, well_name: Optional[str] = None):
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if well_name:
                well = proj.get_well(well_name)
                df = well.get_fluid_contacts()
                clean_df = df.astype(object).where(pd.notna(df), None)
                return {"fluid_contacts": clean_df.to_dict(orient="records")}
            all_rows = []
            for wn in proj.get_well_names():
                try:
                    well = proj.get_well(wn)
                    df = well.get_fluid_contacts()
                    clean_df = df.astype(object).where(pd.notna(df), None)
                    for r in clean_df.to_dict(orient="records"):
                        r["well_name"] = wn
                        all_rows.append(r)
                except Exception:
                    continue
            return {"fluid_contacts": all_rows}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to list fluid contacts: {e}"
        ) from e


@router.post(
    "/fluid_contacts",
    summary="Add or update fluid contacts for a project (requires well_name)",
    tags=["Fluid Contacts"],
)
@router.post(
    "/wells/{well_name}/fluid_contacts",
    include_in_schema=False,
)
def add_fluid_contacts_project(
    project_id: int,
    well_name: Optional[str] = None,
    payload: Dict[str, Any] = Body(...),
):
    if not isinstance(payload, dict) or "contacts" not in payload:
        raise HTTPException(
            status_code=400, detail="Payload must be a dict with key 'contacts'."
        )
    contacts = payload.get("contacts") or []
    replace_mode = bool(payload.get("replace", False))
    target_well = well_name or payload.get("well_name")
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name must be provided as query parameter or in payload",
        )
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            well.add_fluid_contacts(contacts, replace=replace_mode)
        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {"created": contacts}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to add fluid contacts: {e}"
        ) from e


@router.delete(
    "/fluid_contacts/{contact_name}",
    summary="Delete a fluid contact by name (requires well_name)",
    tags=["Fluid Contacts"],
)
@router.delete(
    "/wells/{well_name}/fluid_contacts/{contact_name}",
    include_in_schema=False,
)
def delete_fluid_contact_project(
    project_id: int, contact_name: str, well_name: Optional[str] = None
):
    target_well = well_name
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name query parameter is required to delete a fluid contact",
        )
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            orm_contact = session.scalar(
                select(db_objects.ORMFluidContact).filter_by(
                    well_id=well.well_id, name=contact_name
                )
            )
            if not orm_contact:
                raise ValueError(f"Contact '{contact_name}' not found")
            session.delete(orm_contact)
        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {"deleted": contact_name}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to delete fluid contact: {e}"
        ) from e


@router.delete(
    "/fluid_contacts",
    summary="Delete fluid contacts across project or for a well (optionally auto-generated only)",
    tags=["Fluid Contacts"],
)
@router.delete(
    "/wells/{well_name}/fluid_contacts",
    include_in_schema=False,
)
def delete_fluid_contacts_project(
    project_id: int,
    well_name: Optional[str] = None,
    auto_only: bool = True,
    zone: Optional[str] = None,
):
    """Delete fluid contacts. If `auto_only=True` (default), only auto-generated/optimized contacts are deleted."""
    try:
        deleted_count = 0
        wells_affected = set()
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if well_name:
                wells = [proj.get_well(well_name)]
            else:
                wells = [proj.get_well(wn) for wn in proj.get_well_names()]

            for well in wells:
                query = session.query(db_objects.ORMFluidContact).filter_by(
                    well_id=well.well_id
                )
                if zone:
                    query = query.filter(
                        db_objects.ORMFluidContact.zone == str(zone).strip()
                    )

                if auto_only:
                    auto_conditions = [
                        db_objects.ORMFluidContact.source.ilike("%Log Evaluation%"),
                        db_objects.ORMFluidContact.source.ilike("%Calculated%"),
                        db_objects.ORMFluidContact.source.ilike("%Optimizer%"),
                        db_objects.ORMFluidContact.source.ilike("%FPT%"),
                        db_objects.ORMFluidContact.source.ilike("%Auto%"),
                        db_objects.ORMFluidContact.name.in_(
                            ["GUT", "GDT", "OUT", "ODT", "WUT"]
                        ),
                        db_objects.ORMFluidContact.remarks.ilike("%Proved Gas%"),
                        db_objects.ORMFluidContact.remarks.ilike("%Proved Oil%"),
                        db_objects.ORMFluidContact.remarks.ilike("%Proved Water%"),
                        db_objects.ORMFluidContact.remarks.ilike("%bracketed%"),
                        db_objects.ORMFluidContact.remarks.ilike(
                            "%Optimized Free Water Level%"
                        ),
                        db_objects.ORMFluidContact.remarks.ilike(
                            "%Formation Pressure Test%"
                        ),
                    ]
                    query = query.filter(or_(*auto_conditions))

                count = query.delete(synchronize_session="fetch")
                if count > 0:
                    deleted_count += count
                    wells_affected.add(well.name)
                    try:
                        session.expire(well._orm_well, ["fluid_contacts"])
                    except Exception:
                        pass

            session.flush()

        for w_name in wells_affected:
            invalidate_well_cache(project_id=project_id, well_name=str(w_name))

        return {
            "deleted_count": deleted_count,
            "wells_affected": list(wells_affected),
            "auto_only": auto_only,
        }
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to delete fluid contacts: {e}"
        ) from e


@router.get(
    "/pressure_tests",
    summary="List pressure tests for a project (optional well_name)",
    tags=["Pressure Tests"],
)
@router.get(
    "/wells/{well_name}/pressure_tests",
    include_in_schema=False,
)
def list_pressure_tests_project(project_id: int, well_name: Optional[str] = None):
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if well_name:
                well = proj.get_well(well_name)
                df = well.get_pressure_tests()
                return {"pressure_tests": df.to_dict(orient="records")}
            all_rows = []
            for wn in proj.get_well_names():
                try:
                    well = proj.get_well(wn)
                    df = well.get_pressure_tests()
                    for r in df.to_dict(orient="records"):
                        r["well_name"] = wn
                        all_rows.append(r)
                except Exception:
                    continue
            return {"pressure_tests": all_rows}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to list pressure tests: {e}"
        ) from e


@router.post(
    "/pressure_tests",
    summary="Add or update pressure tests for a project (requires well_name)",
    tags=["Pressure Tests"],
)
@router.post(
    "/wells/{well_name}/pressure_tests",
    include_in_schema=False,
)
def add_pressure_tests_project(
    project_id: int,
    well_name: Optional[str] = None,
    payload: Dict[str, Any] = Body(...),
):
    if not isinstance(payload, dict) or "tests" not in payload:
        raise HTTPException(
            status_code=400, detail="Payload must be a dict with key 'tests'."
        )
    tests = payload.get("tests") or []
    replace_mode = bool(payload.get("replace", False))
    target_well = well_name or payload.get("well_name")
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name must be provided as query parameter or in payload",
        )
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            well.add_pressure_tests(tests, replace=replace_mode)
        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {"created": tests}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to add pressure tests: {e}"
        ) from e


@router.get(
    "/core_samples",
    summary="List core samples for a project (optional well_name)",
    tags=["Core Samples"],
)
@router.get(
    "/wells/{well_name}/core_samples",
    include_in_schema=False,
)
def list_core_samples_project(project_id: int, well_name: Optional[str] = None):
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if well_name:
                well = proj.get_well(well_name)
                core_data = well.get_core_data()
                cfg = (
                    getattr(getattr(well, "_orm_well", None), "config_data", None) or {}
                )
                core_basis = cfg.get("core_basis") if isinstance(cfg, dict) else None
                summaries = [
                    {
                        "sample_name": k,
                        "depth": v["depth"],
                        "facies": v.get("facies"),
                        "description": v.get("description"),
                    }
                    for k, v in core_data.items()
                ]
                return {"core_samples": summaries, "core_basis": core_basis}
            all_rows = []
            for wn in proj.get_well_names():
                try:
                    well = proj.get_well(wn)
                    core_data = well.get_core_data()
                    for k, v in core_data.items():
                        all_rows.append(
                            {
                                "well_name": wn,
                                "sample_name": k,
                                "depth": v.get("depth"),
                                "facies": v.get("facies"),
                                "description": v.get("description"),
                            }
                        )
                except Exception:
                    continue
            return {"core_samples": all_rows}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to list core samples: {e}"
        ) from e


@router.post(
    "/core_samples",
    summary="Add or update core sample(s) with RCA measurements and/or SCAL data (requires well_name)",
    tags=["Core Samples"],
)
@router.post(
    "/wells/{well_name}/core_samples",
    include_in_schema=False,
)
def add_core_sample_project(
    project_id: int,
    well_name: Optional[str] = None,
    payload: Dict[str, Any] = Body(...),
):
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Payload must be a JSON object")

    target_well = well_name or payload.get("well_name")
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name must be provided as query parameter or in payload",
        )

    # Validate optional API RP 40 core basis metadata (stress_state & perm_basis)
    from quick_pp.core_analysis import (
        InvalidCoreBasisError,
        normalize_core_basis_metadata,
    )

    core_basis_meta: Optional[Dict[str, Any]] = None
    if "stress_state" in payload or "perm_basis" in payload:
        try:
            core_basis_meta = normalize_core_basis_metadata(
                payload.get("stress_state"),
                payload.get("perm_basis"),
            )
        except InvalidCoreBasisError as e:
            raise HTTPException(status_code=422, detail=e.to_dict()) from e

    # Batch RCA update mode (from InspectorAncillary RCA tab)
    if "samples" in payload and isinstance(payload["samples"], list):
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                well = proj.get_well(target_well)
                well.replace_rca_samples(payload["samples"])
                if (
                    core_basis_meta is not None
                    and getattr(well, "_orm_well", None) is not None
                ):
                    cfg = dict(well._orm_well.config_data or {})
                    existing_basis = dict(cfg.get("core_basis") or {})
                    for k, v in core_basis_meta.items():
                        if v is not None:
                            existing_basis[k] = v
                    cfg["core_basis"] = existing_basis
                    well._orm_well.config_data = cfg
                    session.commit()
            invalidate_well_cache(project_id=project_id, well_name=str(target_well))
            return {
                "samples_updated": len(payload["samples"]),
                "status": "replaced_rca",
                "core_basis": core_basis_meta,
            }
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Failed to update RCA core samples: {e}"
            ) from e

    required = ["sample_name", "depth"]
    if not all(k in payload for k in required):
        raise HTTPException(
            status_code=400, detail=f"Payload must include {required} or 'samples'"
        )

    try:
        meas_list = payload.get("measurements")
        poro = payload.get("porosity", payload.get("cpore"))
        perm = payload.get("permeability", payload.get("cperm"))
        grain_density = payload.get(
            "grain_density", payload.get("cgd", payload.get("CGD", payload.get("rhog")))
        )
        if poro is not None or perm is not None or grain_density is not None:
            meas_list = list(meas_list or [])
            if poro is not None and str(poro).strip() != "":
                meas_list.append(
                    {"property_name": "CPORE", "value": float(poro), "unit": "v/v"}
                )
            if perm is not None and str(perm).strip() != "":
                meas_list.append(
                    {"property_name": "CPERM", "value": float(perm), "unit": "mD"}
                )
            if grain_density is not None and str(grain_density).strip() != "":
                meas_list.append(
                    {
                        "property_name": "CGRAIN_DENSITY",
                        "value": float(grain_density),
                        "unit": "g/cc",
                    }
                )

        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            well.add_core_sample_with_measurements(
                sample_name=payload["sample_name"],
                depth=float(payload["depth"]),
                measurements=meas_list,
                facies=payload.get("facies"),
                drying_method=payload.get("drying_method"),
                description=payload.get("description"),
                remark=payload.get("remark"),
                relperm_data=payload.get("relperm_data"),
                pc_data=payload.get("pc_data"),
            )
        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {
            "sample_name": payload["sample_name"],
            "status": "created_or_updated",
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to add core sample: {e}"
        ) from e


@router.get(
    "/scal_pc",
    summary="List SCAL capillary pressure pairs for a project or well",
    tags=["SCAL Capillary Pressure"],
)
@router.get(
    "/wells/{well_name}/scal_pc",
    include_in_schema=False,
)
def list_scal_pc_project(project_id: int, well_name: Optional[str] = None):
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if well_name:
                well = proj.get_well(well_name)
                return {
                    "scal_pc": well.get_scal_pc_data(),
                    "well_name": well_name,
                }
            all_rows = []
            for wn in proj.get_well_names():
                try:
                    well = proj.get_well(wn)
                    for row in well.get_scal_pc_data():
                        all_rows.append({"well_name": wn, **row})
                except Exception:
                    continue
            return {"scal_pc": all_rows}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to list SCAL capillary pressure data: {e}"
        ) from e


@router.post(
    "/scal_pc",
    summary="Add or replace SCAL capillary pressure (Pc, Sw) pairs for a well",
    tags=["SCAL Capillary Pressure"],
)
@router.post(
    "/wells/{well_name}/scal_pc",
    include_in_schema=False,
)
def add_scal_pc_project(
    project_id: int,
    well_name: Optional[str] = None,
    payload: Dict[str, Any] = Body(...),
):
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Payload must be a JSON object")

    target_well = well_name or payload.get("well_name")
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name must be provided as query parameter or in payload",
        )

    rows = (
        payload.get("pc_data")
        if "pc_data" in payload
        else payload.get("scal_pc")
        if "scal_pc" in payload
        else payload.get("samples")
    )
    if rows is None or not isinstance(rows, list):
        if "sample_name" in payload and "depth" in payload:
            rows = [payload]
        else:
            raise HTTPException(
                status_code=400,
                detail="Payload must include 'pc_data', 'scal_pc', or 'samples' list",
            )

    if ("sample_name" in payload or "depth" in payload) and rows:
        enriched_rows = []
        for r in rows:
            if isinstance(r, dict):
                r_copy = dict(r)
                if "sample_name" in payload and "sample_name" not in r_copy:
                    r_copy["sample_name"] = payload["sample_name"]
                if "depth" in payload and "depth" not in r_copy:
                    r_copy["depth"] = payload["depth"]
                enriched_rows.append(r_copy)
            else:
                enriched_rows.append(r)
        rows = enriched_rows

    append_mode = bool(payload.get("append", False))

    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            well.replace_scal_pc_data(rows, append=append_mode)
            updated_rows = well.get_scal_pc_data()
        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {
            "status": "success",
            "well_name": str(target_well),
            "count": len(updated_rows),
            "scal_pc": updated_rows,
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save SCAL capillary pressure data: {e}"
        ) from e


def _scal_kr_qc(
    rows: List[Dict[str, Any]],
    conditions: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """QC flags and measured end points per test, grouped by (sample, depth, fluid_system, process)."""
    from quick_pp.scal import extract_relperm_endpoints, qc_relperm_sample

    cond_map: Dict[Tuple[str, float, str], Dict[str, Any]] = {}
    for c in conditions or []:
        ck = (
            str(c.get("sample_name") or ""),
            round(float(c.get("depth") or 0.0), 4),
            str(c.get("fluid_system") or "water_oil"),
        )
        cond_map[ck] = c

    groups: Dict[Tuple[str, float, str, str], List[Dict[str, Any]]] = {}
    for r in rows or []:
        fs = str(r.get("fluid_system") or "water_oil")
        key = (
            str(r.get("sample_name") or ""),
            round(float(r.get("depth") or 0.0), 4),
            fs,
            str(r.get("process") or "drainage"),
        )
        groups.setdefault(key, []).append(r)
    out: List[Dict[str, Any]] = []
    for (sname, depth, fs, process), g in groups.items():
        sat_key = "sg" if fs == "gas_oil" else "sw"
        g = sorted(
            g,
            key=lambda x: float(
                x.get(sat_key) if x.get(sat_key) is not None else x.get("sw") or 0.0
            ),
        )
        sat = [
            float(x.get(sat_key) if x.get(sat_key) is not None else x.get("sw") or 0.0)
            for x in g
        ]
        krw = [x.get("krw") for x in g]
        kro = [x.get("kro") for x in g]
        krg = [x.get("krg") for x in g]
        krog = [x.get("krog") if x.get("krog") is not None else x.get("kro") for x in g]
        cond = (
            cond_map.get((sname, depth, fs))
            or cond_map.get((sname, depth, "water_oil"))
            or {}
        )
        swc_test = cond.get("swc_test")
        meth = next((x.get("method") for x in g if x.get("method")), None)
        out.append(
            {
                "sample_name": sname,
                "depth": depth,
                "fluid_system": fs,
                "process": process,
                "n_points": len(g),
                "endpoints": extract_relperm_endpoints(
                    sat,
                    krw=krw,
                    kro=kro,
                    krg=krg,
                    krog=krog,
                    fluid_system=fs,
                    swc_test=swc_test,
                ),
                "flags": qc_relperm_sample(
                    sat,
                    krw=krw,
                    kro=kro,
                    krg=krg,
                    krog=krog,
                    fluid_system=fs,
                    swc_test=swc_test,
                    method=meth,
                    mu_w=cond.get("mu_w_cp"),
                    mu_o=cond.get("mu_o_cp"),
                    net_stress_psi=cond.get("net_stress_psi"),
                    base_perm_type=cond.get("base_perm_type"),
                ),
            }
        )
    return out


@router.get(
    "/scal_kr_conditions",
    summary="List per-plug rel-perm test conditions and wettability for a project or well",
    tags=["SCAL Relative Permeability"],
)
@router.get(
    "/wells/{well_name}/scal_kr_conditions",
    include_in_schema=False,
)
def list_scal_kr_conditions(project_id: int, well_name: Optional[str] = None):
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if well_name:
                return {
                    "conditions": proj.get_well(well_name).get_relperm_conditions(),
                    "well_name": well_name,
                }
            rows: List[Dict[str, Any]] = []
            for wn in proj.get_well_names():
                try:
                    rows.extend(
                        {"well_name": wn, **c}
                        for c in proj.get_well(wn).get_relperm_conditions()
                    )
                except Exception:
                    continue
            return {"conditions": rows}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to list rel-perm test conditions: {e}"
        ) from e


@router.post(
    "/scal_kr_conditions",
    summary="Upsert per-plug rel-perm test conditions (base perm, viscosities, temperature, stress, wettability)",
    tags=["SCAL Relative Permeability"],
)
@router.post(
    "/wells/{well_name}/scal_kr_conditions",
    include_in_schema=False,
)
def save_scal_kr_conditions(
    project_id: int,
    well_name: Optional[str] = None,
    payload: Dict[str, Any] = Body(...),
):
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Payload must be a JSON object")
    target_well = well_name or payload.get("well_name")
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name must be provided as query parameter or in payload",
        )
    rows = payload.get("conditions")
    if not isinstance(rows, list):
        raise HTTPException(
            status_code=400, detail="Payload must include a 'conditions' list"
        )
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            well.replace_relperm_conditions(rows)
            updated = well.get_relperm_conditions()
        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {
            "status": "success",
            "well_name": str(target_well),
            "conditions": updated,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save rel-perm test conditions: {e}"
        ) from e


@router.get(
    "/scal_kr",
    summary="List measured SCAL relative permeability points for a project or well",
    tags=["SCAL Relative Permeability"],
)
@router.get(
    "/wells/{well_name}/scal_kr",
    include_in_schema=False,
)
def list_scal_kr_project(project_id: int, well_name: Optional[str] = None):
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if well_name:
                well = proj.get_well(well_name)
                rows = well.get_scal_relperm_data()
                conds = well.get_relperm_conditions()
                return {
                    "scal_kr": rows,
                    "qc": _scal_kr_qc(rows, conds),
                    "conditions": conds,
                    "well_name": well_name,
                }
            all_rows: List[Dict[str, Any]] = []
            all_qc: List[Dict[str, Any]] = []
            all_cond: List[Dict[str, Any]] = []
            for wn in proj.get_well_names():
                try:
                    well = proj.get_well(wn)
                    w_rows = well.get_scal_relperm_data()
                    w_conds = well.get_relperm_conditions()
                    all_rows.extend({"well_name": wn, **row} for row in w_rows)
                    all_qc.extend(
                        {"well_name": wn, **q} for q in _scal_kr_qc(w_rows, w_conds)
                    )
                    all_cond.extend({"well_name": wn, **c} for c in w_conds)
                except Exception:
                    continue
            return {"scal_kr": all_rows, "qc": all_qc, "conditions": all_cond}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list SCAL relative permeability data: {e}",
        ) from e


@router.post(
    "/scal_kr",
    summary="Add or replace measured SCAL relative permeability (Sw, krw, kro) points for a well",
    tags=["SCAL Relative Permeability"],
)
@router.post(
    "/wells/{well_name}/scal_kr",
    include_in_schema=False,
)
def add_scal_kr_project(
    project_id: int,
    well_name: Optional[str] = None,
    payload: Dict[str, Any] = Body(...),
):
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Payload must be a JSON object")

    target_well = well_name or payload.get("well_name")
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name must be provided as query parameter or in payload",
        )

    rows = (
        payload.get("kr_data")
        if "kr_data" in payload
        else payload.get("scal_kr")
        if "scal_kr" in payload
        else payload.get("samples")
    )
    if rows is None or not isinstance(rows, list):
        raise HTTPException(
            status_code=400,
            detail="Payload must include 'kr_data', 'scal_kr', or 'samples' list",
        )
    append_mode = bool(payload.get("append", False))

    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            well.replace_scal_relperm_data(rows, append=append_mode)
            updated_rows = well.get_scal_relperm_data()
            conditions = well.get_relperm_conditions()
        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {
            "status": "success",
            "well_name": str(target_well),
            "count": len(updated_rows),
            "scal_kr": updated_rows,
            "qc": _scal_kr_qc(updated_rows, conditions),
            "conditions": conditions,
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save SCAL relative permeability data: {e}",
        ) from e


@router.get(
    "/core_samples/{sample_name}",
    summary="Get core sample details by name (requires well_name)",
    tags=["Core Samples"],
)
@router.get(
    "/wells/{well_name}/core_samples/{sample_name}",
    include_in_schema=False,
)
def get_core_sample_project(
    project_id: int, sample_name: str, well_name: Optional[str] = None
):
    target_well = well_name
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name query parameter is required to get a core sample",
        )
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            core_data = well.get_core_data()
            if sample_name not in core_data:
                raise ValueError(f"Sample '{sample_name}' not found")
            sample = core_data[sample_name]
            sample_out = {
                "sample_name": sample_name,
                "depth": sample.get("depth"),
                "facies": sample.get("facies"),
                "description": sample.get("description"),
                "measurements": sample.get("measurements").to_dict(orient="records")
                if hasattr(sample.get("measurements"), "to_dict")
                else [],
                "relperm": sample.get("relperm").to_dict(orient="records")
                if hasattr(sample.get("relperm"), "to_dict")
                else [],
                "pc": sample.get("pc").to_dict(orient="records")
                if hasattr(sample.get("pc"), "to_dict")
                else [],
            }
            return {"core_sample": sample_out}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to get core sample: {e}"
        ) from e


@router.get(
    "/well_surveys",
    summary="List well survey points for a project (optional well_name)",
    tags=["Well Surveys"],
)
def list_well_surveys_project(project_id: int, well_name: Optional[str] = Query(None)):
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if well_name:
                well = proj.get_well(well_name)
                surveys_df = well.get_well_surveys()
                if not surveys_df.empty:
                    surveys_df["well_name"] = well_name
                return {
                    "well_surveys": surveys_df.to_dict(orient="records"),
                    "well_name": well_name,
                }

            # aggregate across all wells
            all_rows = []
            for wn in proj.get_well_names():
                well = proj.get_well(wn)
                surveys_df = well.get_well_surveys()
                if not surveys_df.empty:
                    surveys_df["well_name"] = wn
                    all_rows.extend(surveys_df.to_dict(orient="records"))
            return {"well_surveys": all_rows}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to list well surveys: {e}"
        ) from e


@router.post(
    "/well_surveys",
    summary="Add or update well survey points for a project (requires well_name)",
    tags=["Well Surveys"],
)
@router.post(
    "/wells/{well_name}/well_surveys",
    include_in_schema=False,
)
def add_well_surveys_project(
    project_id: int,
    well_name: Optional[str] = None,
    payload: Dict[str, Any] = Body(...),
):
    if not isinstance(payload, dict) or "surveys" not in payload:
        raise HTTPException(
            status_code=400, detail="Payload must be a dict with key 'surveys'."
        )
    surveys = payload.get("surveys")
    target_well = well_name or payload.get("well_name")
    calculate_tvd = payload.get("calculate_tvd", True)

    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name must be provided as query parameter or in payload",
        )
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            well.add_well_surveys(surveys)

            if calculate_tvd and surveys:
                _apply_survey_minimum_curvature_to_well(well, surveys)

        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {
            "created": [
                {
                    "md": s.get("md"),
                    "inc": s.get("inc"),
                    "azim": s.get("azim"),
                }
                for s in surveys
            ]
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to add well surveys: {e}"
        ) from e


@router.delete(
    "/well_surveys/{md}",
    summary="Delete a well survey point by measured depth (requires well_name)",
    tags=["Well Surveys"],
)
def delete_well_survey_project(
    project_id: int, md: float, well_name: Optional[str] = Query(None)
):
    target_well = well_name
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name query parameter is required to delete a survey",
        )
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            orm_survey = session.scalar(
                select(db_objects.ORMWellSurvey).filter_by(well_id=well.well_id, md=md)
            )
            if not orm_survey:
                raise ValueError(f"Survey point at MD {md} not found")
            session.delete(orm_survey)
            return {"deleted": f"MD {md}"}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to delete well survey: {e}"
        ) from e


@router.post(
    "/well_surveys/preview",
    summary="Upload CSV/Excel and return parsed preview for well surveys (optional well_name)",
    tags=["Well Surveys"],
)
def well_surveys_preview_project(file: UploadFile = File(...)):
    """Return a preview (first 50 rows) and detected columns from uploaded CSV/Excel file."""
    try:
        raw_bytes = file.file.read()
        df, headers, unit_row_map, sheet_names, hdr_idx = parse_tabular_ancillary_file(
            raw_bytes, file.filename or "surveys.csv", data_type="surveys"
        )
        if df.empty and not headers:
            return {"preview": [], "headers": []}
        mappings, detected_raw = resolve_ancillary_columns(
            headers, "surveys", unit_row=unit_row_map
        )
        detected = {
            "md": detected_raw.get("md"),
            "inc": detected_raw.get("inc"),
            "azim": detected_raw.get("azim"),
            "well": detected_raw.get("well_name"),
        }
        return {
            "preview": df.head(50).to_dict(orient="records"),
            "headers": headers,
            "detected": detected,
            "column_mappings": [m.model_dump() for m in mappings],
            "sheet_names": sheet_names,
            "detected_header_row": hdr_idx,
        }
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to preview file: {e}"
        ) from e


@router.post(
    "/well_surveys/upload",
    summary="Upload and parse well survey data from CSV/Excel (requires well_name)",
    tags=["Well Surveys"],
)
def upload_well_surveys_project(
    project_id: int,
    well_name: Optional[str] = Query(None),
    payload: Dict[str, Any] = Body(...),
):
    target_well = well_name
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name query parameter is required to upload surveys",
        )

    required = ["file_content", "md_column", "inc_column", "azim_column"]
    if not all(k in payload for k in required):
        raise HTTPException(status_code=400, detail=f"Payload must include {required}")

    try:
        file_content = payload["file_content"]
        if isinstance(file_content, str) and file_content.startswith("data:"):
            file_content = file_content.split(",", 1)[1]

        decoded = base64.b64decode(file_content)
        content_str = decoded.decode(errors="ignore")

        reader = csv.reader(io.StringIO(content_str))
        rows = list(reader)
        if len(rows) < 2:
            raise ValueError("No data rows in file")

        headers = [h.strip() for h in rows[0]]
        md_col = payload["md_column"]
        inc_col = payload["inc_column"]
        azim_col = payload["azim_column"]
        tvd_col = payload.get("tvd_column")
        calculate_tvd = payload.get("calculate_tvd", True)

        if md_col not in headers:
            raise ValueError(f"Column '{md_col}' not found in file")
        if inc_col not in headers:
            raise ValueError(f"Column '{inc_col}' not found in file")
        if azim_col not in headers:
            raise ValueError(f"Column '{azim_col}' not found in file")

        md_idx = headers.index(md_col)
        inc_idx = headers.index(inc_col)
        azim_idx = headers.index(azim_col)
        tvd_idx = headers.index(tvd_col) if tvd_col and tvd_col in headers else None

        surveys = []
        tvd_data = {}

        for r in rows[1:]:
            if len(r) <= max(md_idx, inc_idx, azim_idx):
                continue
            try:
                md = float(r[md_idx].strip())
                inc = float(r[inc_idx].strip())
                azim = float(r[azim_idx].strip())
                surveys.append({"md": md, "inc": inc, "azim": azim})

                if tvd_idx is not None and len(r) > tvd_idx:
                    try:
                        tvd = float(r[tvd_idx].strip())
                        tvd_data[md] = tvd
                    except (ValueError, IndexError):
                        pass
            except (ValueError, IndexError):
                continue

        if not surveys:
            raise ValueError("No valid survey points found in file")

        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            well.add_well_surveys(surveys)

            tvd_points_stored = 0
            if calculate_tvd:
                res = _apply_survey_minimum_curvature_to_well(well, surveys)
                tvd_points_stored = res.get("tvd_points", 0)
            elif tvd_data:
                from quick_pp.las_handler import extract_well_df_elevation

                w_uom = getattr(well, "depth_uom", None) or "m"
                df_elev = float(
                    extract_well_df_elevation(
                        getattr(well, "header_data", None),
                        getattr(getattr(well, "_orm_well", None), "config_data", None),
                        target_depth_uom=w_uom,
                    )
                    or 0.0
                )
                # Interpolate onto the consolidated wireline log grid when present so raw
                # off-grid survey station MDs do not inject wireline-NaN ghost rows.
                target_tvd_data = tvd_data
                try:
                    full_df = well.get_data_optimized()
                    if (
                        not full_df.empty
                        and "DEPTH" in full_df.columns
                        and len(tvd_data) >= 2
                    ):
                        wl_depths = (
                            pd.to_numeric(full_df["DEPTH"], errors="coerce")
                            .dropna()
                            .to_numpy(dtype=np.float64)
                        )
                        wl_depths = wl_depths[
                            np.isfinite(wl_depths) & (wl_depths >= 0.0)
                        ]
                        if len(wl_depths) > 0:
                            s_items = sorted(tvd_data.items())
                            s_mds = np.array([k for k, _ in s_items], dtype=np.float64)
                            s_tvds = np.array([v for _, v in s_items], dtype=np.float64)
                            interp_vals = np.interp(wl_depths, s_mds, s_tvds)
                            target_tvd_data = dict(
                                zip(
                                    wl_depths.tolist(),
                                    interp_vals.tolist(),
                                    strict=False,
                                )
                            )
                except Exception:
                    target_tvd_data = tvd_data
                well.add_curve_data(
                    "TVD", target_tvd_data, unit=w_uom, replace_all=True
                )
                tvdss_data = {d: v - df_elev for d, v in target_tvd_data.items()}
                well.add_curve_data("TVDSS", tvdss_data, unit=w_uom, replace_all=True)
                tvd_points_stored = len(target_tvd_data)

            invalidate_well_cache(project_id=project_id, well_name=str(target_well))

            return {
                "status": "success",
                "surveys_added": len(surveys),
                "tvd_calculated": calculate_tvd,
                "tvd_points_stored": tvd_points_stored,
            }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to upload well surveys: {e}"
        ) from e


@router.post(
    "/well_surveys/calculate_tvd",
    summary="Calculate TVD from existing survey data and store as well curve (optional well_name)",
    tags=["Well Surveys"],
)
@router.post(
    "/wells/{well_name}/well_surveys/calculate_tvd",
    summary="Calculate TVD from existing survey data and store as well curve for a well",
    tags=["Well Surveys"],
)
def calculate_tvd_project(project_id: int, well_name: Optional[str] = None):
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)

            if well_name:
                well = proj.get_well(well_name)
                surveys_df = well.get_well_surveys()

                if surveys_df.empty:
                    raise ValueError(f"No survey data found for well '{well_name}'")

                surveys = surveys_df[["md", "inc", "azim"]].to_dict(orient="records")
                res = _apply_survey_minimum_curvature_to_well(well, surveys)
                invalidate_well_cache(project_id=project_id, well_name=str(well_name))

                return {
                    "success": True,
                    "tvd_points_saved": res.get("tvd_points", 0),
                    "wells_processed": 1,
                    "wells": [well_name],
                    "df_elev": res.get("df_elev", 0.0),
                    "surveys": res.get("surveys", []),
                    "tvd_curve": res.get("tvd_curve", {}),
                    "tvdss_curve": res.get("tvdss_curve", {}),
                }

            total_tvd_points = 0
            wells_processed = []

            for wn in proj.get_well_names():
                well = proj.get_well(wn)
                surveys_df = well.get_well_surveys()

                if surveys_df.empty:
                    continue

                try:
                    surveys = surveys_df[["md", "inc", "azim"]].to_dict(
                        orient="records"
                    )
                    res = _apply_survey_minimum_curvature_to_well(well, surveys)
                    total_tvd_points += res.get("tvd_points", 0)
                    wells_processed.append(wn)
                except Exception:
                    continue

            if not wells_processed:
                raise ValueError("No wells with survey data found in project")

            return {
                "success": True,
                "tvd_points_saved": total_tvd_points,
                "wells_processed": len(wells_processed),
                "wells": wells_processed,
            }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to calculate TVD: {e}"
        ) from e


@direct_ancillary_router.post(
    "/well_surveys/calculate_tvd",
    summary="Calculate TVD from existing survey data (compat endpoint with project_id in query)",
    tags=["Well Surveys"],
)
def calculate_tvd_direct(
    project_id: int = Query(...),
    well_name: Optional[str] = Query(None),
):
    return calculate_tvd_project(project_id=project_id, well_name=well_name)


# ==============================================================================
# Perforations Endpoints
# ==============================================================================


@router.get(
    "/perforations",
    summary="List perforation intervals for a project (optional well_name)",
    tags=["Perforations"],
)
@router.get(
    "/wells/{well_name}/perforations",
    include_in_schema=False,
)
def list_perforations_project(project_id: int, well_name: Optional[str] = None):
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if well_name:
                well = proj.get_well(well_name)
                df = well.get_perforations()
                return {"perforations": df.to_dict(orient="records")}
            all_rows = []
            for wn in proj.get_well_names():
                try:
                    well = proj.get_well(wn)
                    df = well.get_perforations()
                    for r in df.to_dict(orient="records"):
                        r["well_name"] = wn
                        all_rows.append(r)
                except Exception:
                    continue
            return {"perforations": all_rows}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to list perforations: {e}"
        ) from e


@router.post(
    "/perforations",
    summary="Add or update perforation intervals for a project (requires well_name)",
    tags=["Perforations"],
)
@router.post(
    "/wells/{well_name}/perforations",
    include_in_schema=False,
)
def add_perforations_project(
    project_id: int,
    well_name: Optional[str] = None,
    payload: Dict[str, Any] = Body(...),
):
    if not isinstance(payload, dict) or (
        "perforations" not in payload and "perfs" not in payload
    ):
        raise HTTPException(
            status_code=400,
            detail="Payload must be a dict with key 'perforations' (or 'perfs').",
        )
    perfs = (
        payload.get("perforations")
        if "perforations" in payload
        else payload.get("perfs")
    )
    perfs = perfs or []
    replace_mode = bool(payload.get("replace", False))
    target_well = well_name or payload.get("well_name")
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name must be provided as query parameter or in payload",
        )
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            well.add_perforations(perfs, replace=replace_mode)
        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {"created": perfs}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to add perforations: {e}"
        ) from e


@router.delete(
    "/perforations/{perf_name}",
    summary="Delete a perforation interval by name (requires well_name)",
    tags=["Perforations"],
)
@router.delete(
    "/wells/{well_name}/perforations/{perf_name}",
    include_in_schema=False,
)
def delete_perforation_project(
    project_id: int, perf_name: str, well_name: Optional[str] = None
):
    target_well = well_name
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name query parameter is required to delete a perforation",
        )
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            orm_perfs = list(
                session.scalars(
                    select(db_objects.ORMPerforation).filter_by(
                        well_id=well.well_id, name=perf_name
                    )
                ).all()
            )
            if not orm_perfs:
                raise ValueError(f"Perforation '{perf_name}' not found")
            for p in orm_perfs:
                session.delete(p)
        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {"deleted": perf_name}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to delete perforation: {e}"
        ) from e


# ==============================================================================
# Mud Gas Peaks / Shows (Discrete PDF Mud-Log Transcriptions) Endpoints
# ==============================================================================


@router.get(
    "/mud_gas_peaks",
    summary="List discrete mud-gas peaks/shows for a project (optional well_name)",
    tags=["Mud Gas"],
)
@router.get(
    "/wells/{well_name}/mud_gas_peaks",
    include_in_schema=False,
)
def list_mud_gas_peaks_project(project_id: int, well_name: Optional[str] = None):
    from quick_pp.app.backend.services.workspace import _ephemeral_well_configs
    from quick_pp.app.backend.utils.auth import is_demo_mode

    def _clean_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
        if df is None or df.empty:
            return []
        return [
            {
                k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                for k, v in rec.items()
            }
            for rec in df.to_dict(orient="records")
        ]

    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if well_name:
                if is_demo_mode():
                    eph = _ephemeral_well_configs.get((project_id, well_name))
                    if isinstance(eph, dict) and "mud_gas_peaks" in eph:
                        return {"mud_gas_peaks": list(eph["mud_gas_peaks"])}
                well = proj.get_well(well_name)
                return {"mud_gas_peaks": _clean_records(well.get_mud_gas_peaks())}
            all_rows = []
            for wn in proj.get_well_names():
                try:
                    if is_demo_mode():
                        eph = _ephemeral_well_configs.get((project_id, wn))
                        if isinstance(eph, dict) and "mud_gas_peaks" in eph:
                            for r in eph["mud_gas_peaks"]:
                                all_rows.append({**r, "well_name": wn})
                            continue
                    well = proj.get_well(wn)
                    for r in _clean_records(well.get_mud_gas_peaks()):
                        r["well_name"] = wn
                        all_rows.append(r)
                except Exception:
                    continue
            return {"mud_gas_peaks": all_rows}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to list mud gas peaks: {e}"
        ) from e


@router.post(
    "/mud_gas_peaks",
    summary="Add or replace discrete mud-gas peaks/shows for a well",
    tags=["Mud Gas"],
)
@router.post(
    "/wells/{well_name}/mud_gas_peaks",
    include_in_schema=False,
)
def add_mud_gas_peaks_project(
    project_id: int,
    well_name: Optional[str] = None,
    payload: Dict[str, Any] = Body(...),
):
    from quick_pp.app.backend.services.workspace import _ephemeral_well_configs
    from quick_pp.app.backend.utils.auth import is_demo_mode

    if not isinstance(payload, dict) or (
        "mud_gas_peaks" not in payload and "peaks" not in payload
    ):
        raise HTTPException(
            status_code=400,
            detail="Payload must be a dict with key 'mud_gas_peaks' (or 'peaks').",
        )
    peaks = (
        payload.get("mud_gas_peaks")
        if "mud_gas_peaks" in payload
        else payload.get("peaks")
    )
    peaks = peaks or []
    replace_mode = bool(payload.get("replace", False))
    target_well = well_name or payload.get("well_name")
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name must be provided as query parameter or in payload",
        )
    try:
        if is_demo_mode():
            eph = _ephemeral_well_configs.setdefault((project_id, str(target_well)), {})
            if replace_mode or "mud_gas_peaks" not in eph:
                eph["mud_gas_peaks"] = list(peaks)
            else:
                eph["mud_gas_peaks"] = list(eph["mud_gas_peaks"]) + list(peaks)
            return {"created": peaks}
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(str(target_well))
            well.add_mud_gas_peaks(peaks, replace=replace_mode)
        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {"created": peaks}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save mud gas peaks: {e}"
        ) from e


@router.delete(
    "/mud_gas_peaks/{peak_identifier}",
    summary="Delete a mud-gas peak by ID or name (requires well_name)",
    tags=["Mud Gas"],
)
@router.delete(
    "/wells/{well_name}/mud_gas_peaks/{peak_identifier}",
    include_in_schema=False,
)
def delete_mud_gas_peak_project(
    project_id: int, peak_identifier: str, well_name: Optional[str] = None
):
    from quick_pp.app.backend.services.workspace import _ephemeral_well_configs
    from quick_pp.app.backend.utils.auth import is_demo_mode

    target_well = well_name
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name query parameter is required to delete a mud gas peak",
        )
    try:
        if is_demo_mode():
            eph = _ephemeral_well_configs.get((project_id, str(target_well)))
            if isinstance(eph, dict) and isinstance(eph.get("mud_gas_peaks"), list):
                eph["mud_gas_peaks"] = [
                    p
                    for p in eph["mud_gas_peaks"]
                    if str(p.get("peak_id", "")) != str(peak_identifier)
                    and str(p.get("name", "")) != str(peak_identifier)
                ]
            return {"deleted": peak_identifier}
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(str(target_well))
            well._ensure_mud_gas_peak_schema()
            filters = [db_objects.ORMMudGasPeak.well_id == well.well_id]
            if str(peak_identifier).isdigit():
                filters.append(
                    or_(
                        db_objects.ORMMudGasPeak.peak_id == int(peak_identifier),
                        db_objects.ORMMudGasPeak.name == peak_identifier,
                    )
                )
            else:
                filters.append(db_objects.ORMMudGasPeak.name == peak_identifier)
            orm_peaks = list(
                session.scalars(select(db_objects.ORMMudGasPeak).where(*filters)).all()
            )
            if not orm_peaks:
                raise ValueError(f"Mud gas peak '{peak_identifier}' not found")
            for p in orm_peaks:
                session.delete(p)
        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {"deleted": peak_identifier}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to delete mud gas peak: {e}"
        ) from e


# ==============================================================================
# Hole Sections (Mud Program) Endpoints
# ==============================================================================


@router.get(
    "/hole_sections",
    summary="List wellbore hole sections for a project (optional well_name)",
    tags=["Hole Sections"],
)
@router.get(
    "/wells/{well_name}/hole_sections",
    include_in_schema=False,
)
def list_hole_sections_project(project_id: int, well_name: Optional[str] = None):
    from quick_pp.app.backend.services.workspace import _ephemeral_well_configs
    from quick_pp.app.backend.utils.auth import is_demo_mode

    def _clean_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
        if df is None or df.empty:
            return []
        return [
            {
                k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                for k, v in rec.items()
            }
            for rec in df.to_dict(orient="records")
        ]

    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            if well_name:
                if is_demo_mode():
                    eph = _ephemeral_well_configs.get((project_id, well_name))
                    if isinstance(eph, dict) and "hole_sections" in eph:
                        return {"hole_sections": list(eph["hole_sections"])}
                well = proj.get_well(well_name)
                df = well.get_hole_sections()
                return {"hole_sections": _clean_records(df)}
            all_rows = []
            for wn in proj.get_well_names():
                try:
                    if is_demo_mode():
                        eph = _ephemeral_well_configs.get((project_id, wn))
                        if isinstance(eph, dict) and "hole_sections" in eph:
                            for r in eph["hole_sections"]:
                                all_rows.append({**r, "well_name": wn})
                            continue
                    well = proj.get_well(wn)
                    df = well.get_hole_sections()
                    for r in _clean_records(df):
                        r["well_name"] = wn
                        all_rows.append(r)
                except Exception:
                    continue
            return {"hole_sections": all_rows}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to list hole sections: {e}"
        ) from e


@router.post(
    "/hole_sections",
    summary="Add or update wellbore hole sections for a project (requires well_name)",
    tags=["Hole Sections"],
)
@router.post(
    "/wells/{well_name}/hole_sections",
    include_in_schema=False,
)
def add_hole_sections_project(
    project_id: int,
    well_name: Optional[str] = None,
    payload: Dict[str, Any] = Body(...),
):
    from quick_pp.app.backend.services.workspace import _ephemeral_well_configs
    from quick_pp.app.backend.utils.auth import is_demo_mode

    if not isinstance(payload, dict) or (
        "hole_sections" not in payload and "sections" not in payload
    ):
        raise HTTPException(
            status_code=400,
            detail="Payload must be a dict with key 'hole_sections' (or 'sections').",
        )
    sections = (
        payload.get("hole_sections")
        if "hole_sections" in payload
        else payload.get("sections")
    ) or []
    replace_mode = bool(payload.get("replace", False))
    target_well = well_name or payload.get("well_name")
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name must be provided as query parameter or in payload",
        )
    try:
        if is_demo_mode():
            key = (project_id, str(target_well))
            eph = dict(_ephemeral_well_configs.get(key) or {})
            prev = [] if replace_mode else list(eph.get("hole_sections") or [])
            merged = prev + list(sections)
            eph["hole_sections"] = merged
            _ephemeral_well_configs[key] = eph
            return {"created": sections}
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            well.add_hole_sections(sections, replace=replace_mode)
        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {"created": sections}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to add hole sections: {e}"
        ) from e


@router.delete(
    "/hole_sections/{section_name}",
    summary="Delete a hole section by name (requires well_name)",
    tags=["Hole Sections"],
)
@router.delete(
    "/wells/{well_name}/hole_sections/{section_name}",
    include_in_schema=False,
)
def delete_hole_section_project(
    project_id: int, section_name: str, well_name: Optional[str] = None
):
    target_well = well_name
    if not target_well:
        raise HTTPException(
            status_code=400,
            detail="well_name query parameter is required to delete a hole section",
        )
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well = proj.get_well(target_well)
            orm_secs = list(
                session.scalars(
                    select(db_objects.ORMHoleSection).filter_by(
                        well_id=well.well_id, name=section_name
                    )
                ).all()
            )
            if not orm_secs:
                raise ValueError(f"Hole section '{section_name}' not found")
            for s in orm_secs:
                session.delete(s)
        invalidate_well_cache(project_id=project_id, well_name=str(target_well))
        return {"deleted": section_name}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to delete hole section: {e}"
        ) from e


# ==============================================================================
# Phase 2 & 3: Unified Interactive Ancillary Preview & Commit Endpoints
# ==============================================================================


@import_ancillary_router.post(
    "/preview",
    response_model=AncillaryPreviewResponse,
    summary="Parse CSV/TSV/Excel ancillary file, detect header/unit rows, and resolve column mappings",
)
@router.post(
    "/ancillary/preview",
    response_model=AncillaryPreviewResponse,
    summary="Parse CSV/TSV/Excel ancillary file, detect header/unit rows, and resolve column mappings",
)
async def preview_ancillary_file(
    file: UploadFile = File(...),
    data_type: str = Form("tops"),
    sheet_name: Optional[str] = Form(None),
    header_row: Optional[int] = Form(None),
    project_id: Optional[int] = None,
):
    try:
        import asyncio

        raw_bytes = await file.read()

        def _parse_and_resolve():
            df_local, hdrs, unit_map, sheets, det_hdr = parse_tabular_ancillary_file(
                raw_bytes,
                filename=file.filename or "ancillary.csv",
                data_type=data_type,
                sheet_name=sheet_name,
                header_row=header_row,
            )
            maps, det = resolve_ancillary_columns(hdrs, data_type, unit_row=unit_map)
            rows = (
                df_local.head(50).fillna("").to_dict(orient="records")
                if not df_local.empty
                else []
            )
            return hdrs, unit_map, sheets, det_hdr, maps, det, rows, len(df_local)

        (
            headers,
            unit_row_map,
            sheet_names,
            detected_hdr,
            mappings,
            detected,
            preview_rows,
            total_rows,
        ) = await asyncio.to_thread(_parse_and_resolve)

        return AncillaryPreviewResponse(
            filename=file.filename or "ancillary.csv",
            data_type=data_type,
            sheet_names=sheet_names,
            active_sheet=sheet_name or (sheet_names[0] if sheet_names else None),
            detected_header_row=detected_hdr,
            detected_unit_row=(detected_hdr + 1) if unit_row_map else None,
            headers=headers,
            column_mappings=mappings,
            detected=detected,
            preview=preview_rows,
            total_rows=total_rows,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to preview ancillary file: {e}"
        ) from e


def _clean_text(val: Any) -> Optional[str]:
    """Return stripped text, or None for missing values (None, NaN, 'nan', 'none')."""
    if val is None or (not isinstance(val, str) and pd.isna(val)):
        return None
    text = str(val).strip()
    return None if not text or text.lower() in ("nan", "none") else text


def _convert_ancillary_numeric(
    val: Any, source_unit: Optional[str], target_col: str
) -> Optional[float]:
    """Convert numeric value based on source unit and target canonical property."""
    if val is None or str(val).strip() in (
        "",
        "nan",
        "None",
        "-999.25",
        "-999",
        "-9999",
    ):
        return None
    try:
        clean_str = (
            str(val).strip().replace(",", ".")
            if isinstance(val, str) and "," in str(val) and "." not in str(val)
            else str(val).strip()
        )
        num = float(clean_str)
    except (ValueError, TypeError):
        return None

    u = (source_unit or "").strip().lower()
    t = target_col.upper()

    if t in (
        "MD",
        "TVD",
        "DEPTH",
        "DEPTH_TOP",
        "DEPTH_BASE",
        "DEPTH_BOTTOM",
        "TOP",
        "BOTTOM",
        "BHT_DEPTH",
    ) and u in ("ft", "feet"):
        return num * 0.3048
    if t in ("TGAS", "C1", "C2", "C3", "IC4", "NC4", "C4", "IC5", "NC5", "C5"):
        if u in ("%", "pct", "percent", "vol%", "mol%", "%vol", "%mol"):
            return num * 10_000.0
        if u in ("v/v", "frac", "mol/mol", "vol/vol"):
            return num * 1_000_000.0
        return num
    if t in ("CPORE", "SW", "CSAT_WATER", "CSAT_OIL", "KRW", "KRO"):
        if u in ("%", "pct", "percent") or (not u and num > 1.0 and num <= 100.0):
            return num / 100.0
    if (
        t in ("CGRAIN_DENSITY", "FILTRATE_DENSITY")
        and u in ("kg/m3", "kg/m^3")
        or (t in ("CGRAIN_DENSITY", "FILTRATE_DENSITY") and num > 500)
    ):
        return num / 1000.0
    if t in ("PRESSURE", "PC"):
        if u in ("bar", "bara", "barg"):
            return num * 14.5038
        if u in ("kpa",):
            return num * 0.145038
        if u in ("mpa",):
            return num * 145.038
    if t in ("TEMPERATURE", "RMF_TEMP", "BHT", "RM_TEMP", "RMC_TEMP"):
        if u in ("degf", "f", "°f", "deg f", "fahrenheit"):
            return (num - 32.0) * 5.0 / 9.0
        if u in ("k", "kelvin"):
            return num - 273.15
    if t == "BIT_SIZE" and u in ("mm", "millimeter", "millimetre"):
        return num / 25.4
    if t == "MUD_WEIGHT":
        if u in ("g/cc", "g/cm3", "g/cm^3", "sg", "s.g.") or (not u and 0 < num <= 3.0):
            return num * 8.3454
        if u in ("kg/m3", "kg/m^3") or (not u and num > 500):
            return (num / 1000.0) * 8.3454
    if t == "MUD_SALINITY" and u in ("kppm", "g/l", "kg/m3"):
        return num * 1000.0
    return num


def _canonical_well_token(s: str) -> str:
    """Normalize a well name/UWI for flexible matching (e.g. '30/07a- 8' == '30-7a-8')."""
    if not s:
        return ""
    # Strip leading zeros inside numeric groups (07 -> 7) and remove non-alphanumerics
    dezeroed = re.sub(r"(?<![0-9])0+([1-9])", r"\1", str(s).strip().lower())
    return re.sub(r"[^a-z0-9]", "", dezeroed)


def _match_project_well(proj: Any, raw_well_str: str) -> Optional[str]:
    """Match a well identifier from CSV/Excel against project well names and UWIs."""
    well_names = proj.get_well_names()
    if not raw_well_str or not well_names:
        return None
    raw_clean = str(raw_well_str).strip()
    if raw_clean in ("", "nan", "None"):
        return None
    if raw_clean in well_names:
        return raw_clean

    norm = _canonical_well_token(raw_clean)
    if not norm:
        return None

    # Exact canonical token match on well name
    for wn in well_names:
        if _canonical_well_token(wn) == norm:
            return wn

    # Check ORM wells for UWI match as well
    for orm_w in getattr(proj._orm_project, "wells", []) or []:
        if _canonical_well_token(getattr(orm_w, "uwi", "")) == norm:
            return orm_w.name

    # Substring containment match for longer identifiers
    for wn in well_names:
        wn_norm = _canonical_well_token(wn)
        if (
            len(norm) >= 4
            and len(wn_norm) >= 4
            and (norm in wn_norm or wn_norm in norm)
        ):
            return wn

    return None


@import_ancillary_router.post(
    "/commit",
    summary="Commit mapped ancillary rows (or file) with unit conversions, Minimum Curvature TVD, and core depth alignment",
)
@router.post(
    "/ancillary/commit",
    summary="Commit mapped ancillary rows (or file) with unit conversions, Minimum Curvature TVD, and core depth alignment",
)
def commit_ancillary_data(
    request: AncillaryCommitRequest = Body(...),
    project_id: Optional[int] = None,
):
    effective_project_id = project_id if project_id is not None else request.project_id
    dtype = request.data_type.lower()
    import_mode = getattr(request, "import_mode", "merge") or "merge"
    should_replace = import_mode == "replace"
    should_append = import_mode != "replace"

    # Build lookup from target_column -> (source_column, source_unit)
    col_map: Dict[str, Tuple[str, Optional[str]]] = {}
    for cm in request.column_mappings:
        if cm.target_column:
            col_map[cm.target_column.upper()] = (cm.source_column, cm.source_unit)

    rows = list(request.rows or [])
    if not rows and request.file_content_base64:
        b64 = request.file_content_base64
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        raw_bytes = base64.b64decode(b64)
        df, headers, unit_row_map, _, _ = parse_tabular_ancillary_file(
            raw_bytes,
            filename=request.filename or "upload.csv",
            data_type=dtype,
            sheet_name=request.sheet_name,
            header_row=request.header_row,
        )
        rows = df.to_dict(orient="records")
        if not col_map:
            auto_mappings, _ = resolve_ancillary_columns(
                headers, dtype, unit_row=unit_row_map
            )
            for cm in auto_mappings:
                if cm.target_column:
                    col_map[cm.target_column.upper()] = (
                        cm.source_column,
                        cm.source_unit,
                    )

    if not rows:
        raise HTTPException(status_code=400, detail="No rows provided to commit.")

    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=effective_project_id)
            project_wells = proj.get_well_names()
            if not project_wells:
                raise ValueError(
                    f"Project '{proj.name}' has no wells yet. Please import well logs (.las/.dlis) first."
                )

            well_symbol_col, _ = col_map.get("WELL_NAME", (None, None))
            # Secondary fallback well columns in case CSV has both 'well_id' and 'well'
            fallback_well_cols = [
                k
                for k in (rows[0].keys() if rows else [])
                if k != well_symbol_col
                and _normalize_header_token(k)
                in ("well", "well_name", "wellname", "uwi", "well_id", "wellbore")
            ]

            explicit_target_well = (
                (_match_project_well(proj, request.well_name) or request.well_name)
                if request.well_name
                else None
            )

            grouped_rows: Dict[str, List[Dict[str, Any]]] = {}
            unmatched_csv_wells: set[str] = set()

            for r in rows:
                matched_w: Optional[str] = None
                raw_candidates: List[str] = []
                if well_symbol_col and r.get(well_symbol_col) is not None:
                    raw_candidates.append(str(r.get(well_symbol_col)).strip())
                for fc in fallback_well_cols:
                    if r.get(fc) is not None:
                        raw_candidates.append(str(r.get(fc)).strip())

                for cand in raw_candidates:
                    if cand and cand not in ("", "nan", "None"):
                        m = _match_project_well(proj, cand)
                        if m:
                            matched_w = m
                            break
                        unmatched_csv_wells.add(cand)

                # If user explicitly chose a Target Well in the UI:
                if explicit_target_well:
                    if matched_w == explicit_target_well:
                        grouped_rows.setdefault(explicit_target_well, []).append(r)
                    elif not raw_candidates:
                        grouped_rows.setdefault(explicit_target_well, []).append(r)
                elif matched_w:
                    grouped_rows.setdefault(matched_w, []).append(r)

            # If user selected an explicit Target Well and no rows matched by name in a single-well or custom file,
            # assign all rows to the user's selected Target Well
            if not grouped_rows and explicit_target_well:
                grouped_rows[explicit_target_well] = rows
            # If project has only 1 well and CSV has only 1 unique well identifier, auto-match to that well
            elif (
                not grouped_rows
                and len(project_wells) == 1
                and len(unmatched_csv_wells) <= 1
            ):
                grouped_rows[project_wells[0]] = rows

            if not grouped_rows:
                sample_csv_wells = sorted(unmatched_csv_wells)[:8]
                raise ValueError(
                    f"Could not match CSV well(s) {sample_csv_wells} to project wells {project_wells}. "
                    f"Select a 'Target Well' from the dropdown above to import into a specific well, or import the matching well logs first."
                )

            summary_by_well: Dict[str, int] = {}

            for wn, w_rows in grouped_rows.items():
                well = proj.get_well(wn)

                if dtype == "tops":
                    name_col, _ = col_map.get("TOP_NAME", ("name", None))
                    md_col, md_unit = col_map.get(
                        "MD", col_map.get("TVD", ("depth", None))
                    )
                    fb_col, _ = col_map.get("FAULT_BLOCK", ("fault_block", None))
                    ps_col, _ = col_map.get(
                        "PRESSURE_SYSTEM", ("pressure_system", None)
                    )
                    tops_payload = []
                    for r in w_rows:
                        t_name = str(r.get(name_col, "")).strip()
                        d_val = _convert_ancillary_numeric(r.get(md_col), md_unit, "MD")
                        if t_name and d_val is not None:
                            fb_raw = (
                                str(r.get(fb_col, "")).strip() if fb_col in r else ""
                            )
                            ps_raw = (
                                str(r.get(ps_col, "")).strip() if ps_col in r else ""
                            )
                            tops_payload.append(
                                {
                                    "name": t_name,
                                    "depth": d_val,
                                    "fault_block": fb_raw
                                    if fb_raw
                                    and fb_raw.lower() not in ("nan", "none", "null")
                                    else None,
                                    "pressure_system": ps_raw
                                    if ps_raw
                                    and ps_raw.lower() not in ("nan", "none", "null")
                                    else None,
                                }
                            )
                    if tops_payload:
                        well.add_formation_tops(tops_payload, replace=should_replace)
                        summary_by_well[wn] = len(tops_payload)

                elif dtype == "surveys":
                    md_col, md_unit = col_map.get("MD", ("md", None))
                    inc_col, _ = col_map.get("INC", ("inc", None))
                    azi_col, _ = col_map.get("AZIM", ("azim", None))
                    surveys_payload = []
                    for r in w_rows:
                        md_v = _convert_ancillary_numeric(r.get(md_col), md_unit, "MD")
                        inc_v = _convert_ancillary_numeric(r.get(inc_col), None, "INC")
                        azi_v = _convert_ancillary_numeric(r.get(azi_col), None, "AZIM")
                        if md_v is not None and inc_v is not None and azi_v is not None:
                            surveys_payload.append(
                                {"md": md_v, "inc": inc_v, "azim": azi_v}
                            )
                    if surveys_payload:
                        well.add_well_surveys(surveys_payload, replace=should_replace)
                        if request.calculate_tvd:
                            _apply_survey_minimum_curvature_to_well(
                                well,
                                surveys_payload,
                                df_elevation_override=request.kb_elev_override,
                            )
                        summary_by_well[wn] = len(surveys_payload)

                elif dtype == "pressures":
                    d_col, d_unit = col_map.get("DEPTH", ("depth", None))
                    p_col, p_unit = col_map.get("PRESSURE", ("pressure", None))
                    mob_col, _ = col_map.get("MOBILITY", (None, None))
                    perm_col, _ = col_map.get("PERMEABILITY", (None, None))
                    temp_col, temp_unit = col_map.get("TEMPERATURE", (None, None))
                    if temp_col and not temp_unit and "degf" in str(temp_col).lower():
                        temp_unit = "degF"
                    rem_col, _ = col_map.get("REMARK", (None, None))
                    tvdss_col, tvdss_unit = col_map.get("TVDSS", (None, None))
                    fluid_col, _ = col_map.get("FLUID_TYPE", (None, None))
                    qual_col, _ = col_map.get("TEST_QUALITY", (None, None))
                    zone_col, _ = col_map.get("ZONE", (None, None))

                    def _opt_str(
                        row: Dict[str, Any], col: Optional[str]
                    ) -> Optional[str]:
                        if not col:
                            return None
                        v = row.get(col)
                        if v is None or str(v).strip() in ("", "nan", "None"):
                            return None
                        return str(v).strip()

                    tests_payload = []
                    for r in w_rows:
                        d_v = _convert_ancillary_numeric(r.get(d_col), d_unit, "DEPTH")
                        p_v = _convert_ancillary_numeric(
                            r.get(p_col), p_unit, "PRESSURE"
                        )
                        if d_v is not None and p_v is not None:
                            rem_v = _opt_str(r, rem_col)
                            tvdss_v = (
                                _convert_ancillary_numeric(
                                    r.get(tvdss_col), tvdss_unit, "TVD"
                                )
                                if tvdss_col
                                else None
                            )
                            if tvdss_v is not None:
                                tvdss_v = abs(tvdss_v)
                            tests_payload.append(
                                {
                                    "depth": d_v,
                                    "pressure": p_v,
                                    "pressure_uom": "psi",
                                    "tvdss": tvdss_v,
                                    "fluid_type": _opt_str(r, fluid_col),
                                    "test_quality": _opt_str(r, qual_col),
                                    "zone": _opt_str(r, zone_col),
                                    "mobility": _convert_ancillary_numeric(
                                        r.get(mob_col), None, "MOBILITY"
                                    )
                                    if mob_col
                                    else None,
                                    "permeability": _convert_ancillary_numeric(
                                        r.get(perm_col), None, "PERMEABILITY"
                                    )
                                    if perm_col
                                    else None,
                                    "temperature": _convert_ancillary_numeric(
                                        r.get(temp_col), temp_unit, "TEMPERATURE"
                                    )
                                    if temp_col
                                    else None,
                                    "temperature_uom": "degC",
                                    "remarks": rem_v,
                                }
                            )
                    if tests_payload:
                        well.add_pressure_tests(tests_payload, replace=should_replace)
                        summary_by_well[wn] = len(tests_payload)

                elif dtype == "contacts":
                    c_col, _ = col_map.get("CONTACT_TYPE", ("contact_type", None))
                    d_col, d_unit = col_map.get("DEPTH", ("depth", None))
                    tvdss_col, tvdss_unit = col_map.get("TVDSS", (None, None))
                    z_col, _ = col_map.get("ZONE", ("zone", None))
                    fb_col, _ = col_map.get("FAULT_BLOCK", ("fault_block", None))
                    src_col, _ = col_map.get("SOURCE", ("source", None))
                    rem_col, _ = col_map.get("REMARKS", ("remarks", None))
                    contacts_payload = []
                    for r in w_rows:
                        c_type = str(r.get(c_col, "")).strip().upper()
                        d_v = _convert_ancillary_numeric(r.get(d_col), d_unit, "DEPTH")
                        # Resolve TVDSS: prefer the dedicated TVDSS column; fall back to None.
                        tvdss_v: Optional[float] = None
                        if tvdss_col and tvdss_col in r:
                            tvdss_v = _convert_ancillary_numeric(
                                r.get(tvdss_col), tvdss_unit, "TVD"
                            )
                            if tvdss_v is not None:
                                tvdss_v = abs(tvdss_v)
                        if c_type and d_v is not None:
                            contacts_payload.append(
                                {
                                    "name": str(r.get("name") or c_type).strip(),
                                    "contact_type": c_type,
                                    "depth": d_v,
                                    "tvdss": tvdss_v,
                                    "zone": str(r.get(z_col, "")).strip() or None
                                    if z_col in r
                                    else None,
                                    "fault_block": str(r.get(fb_col, "")).strip()
                                    or None
                                    if fb_col in r
                                    else None,
                                    "source": str(r.get(src_col, "")).strip() or None
                                    if src_col in r
                                    else None,
                                    "remarks": str(r.get(rem_col, "")).strip() or None
                                    if rem_col in r
                                    else None,
                                }
                            )
                    if contacts_payload:
                        well.add_fluid_contacts(
                            contacts_payload, replace=should_replace
                        )
                        summary_by_well[wn] = len(contacts_payload)

                elif dtype in ("perforations", "perfs"):
                    name_col, _ = col_map.get("PERF_NAME", ("name", None))
                    top_col, top_unit = col_map.get("TOP", ("top", None))
                    bot_col, bot_unit = col_map.get("BOTTOM", ("bottom", None))
                    desc_col, _ = col_map.get("DESCRIPTION", ("description", None))
                    perfs_payload = []
                    for idx, r in enumerate(w_rows):
                        top_v = _convert_ancillary_numeric(
                            r.get(top_col), top_unit, "TOP"
                        )
                        bot_v = _convert_ancillary_numeric(
                            r.get(bot_col), bot_unit, "BOTTOM"
                        )
                        if top_v is None and bot_v is None:
                            continue
                        if top_v is None:
                            top_v = bot_v
                        if bot_v is None:
                            bot_v = top_v
                        if bot_v < top_v:
                            top_v, bot_v = bot_v, top_v
                        p_name = (
                            str(r.get(name_col, "")).strip()
                            if name_col and r.get(name_col) is not None
                            else ""
                        )
                        if not p_name or p_name.lower() in ("nan", "none"):
                            p_name = f"Perf-{idx + 1}"
                        desc_val = (
                            str(r.get(desc_col, "")).strip()
                            if desc_col and r.get(desc_col) is not None
                            else ""
                        )
                        if desc_val.lower() in ("nan", "none"):
                            desc_val = ""
                        perf_item = {
                            "name": p_name,
                            "top": top_v,
                            "bottom": bot_v,
                            "description": desc_val,
                        }
                        for dst_key, dst_field, dst_is_text in (
                            ("TEST_TYPE", "test_type", True),
                            ("TEST_DATE", "test_date", True),
                            ("TEST_QUALITY", "test_quality", True),
                            ("FLUID_TYPE", "fluid_type", True),
                            ("Q_OIL", "q_oil", False),
                            ("Q_GAS", "q_gas", False),
                            ("Q_WATER", "q_water", False),
                            ("PWF", "pwf", False),
                            ("P_AVG", "p_avg", False),
                            ("VISCOSITY", "viscosity", False),
                            ("FVF", "fvf", False),
                            ("RW", "rw", False),
                            ("RE", "re", False),
                            ("SKIN", "skin", False),
                            ("KH_REPORTED", "kh_reported", False),
                            ("K_REPORTED", "k_reported", False),
                            ("H_REPORTED", "h_reported", False),
                        ):
                            dst_col = col_map.get(dst_key, (None, None))[0]
                            raw_dst = r.get(dst_col) if dst_col else None
                            if raw_dst is None or str(raw_dst).strip().lower() in (
                                "",
                                "nan",
                                "none",
                            ):
                                continue
                            if dst_is_text:
                                perf_item[dst_field] = str(raw_dst).strip()
                            else:
                                try:
                                    perf_item[dst_field] = float(raw_dst)
                                except (TypeError, ValueError):
                                    continue
                        perfs_payload.append(perf_item)
                    if perfs_payload:
                        well.add_perforations(perfs_payload, replace=should_replace)
                        summary_by_well[wn] = len(perfs_payload)

                elif dtype in ("mud_gas", "mud_gas_peaks", "gas_peaks"):
                    name_col, _ = col_map.get("SHOW_NAME", ("name", None))
                    depth_col, depth_unit = col_map.get("DEPTH", ("depth", None))
                    bot_col, bot_unit = col_map.get(
                        "DEPTH_BOTTOM", ("depth_bottom", None)
                    )
                    tgas_col, tgas_unit = col_map.get("TGAS", ("tgas", None))
                    c1_col, c1_unit = col_map.get("C1", ("c1", None))
                    c2_col, c2_unit = col_map.get("C2", ("c2", None))
                    c3_col, c3_unit = col_map.get("C3", ("c3", None))
                    ic4_col, ic4_unit = col_map.get("IC4", ("ic4", None))
                    nc4_col, nc4_unit = col_map.get("NC4", ("nc4", None))
                    c4_col, c4_unit = col_map.get("C4", ("c4", None))
                    ic5_col, ic5_unit = col_map.get("IC5", ("ic5", None))
                    nc5_col, nc5_unit = col_map.get("NC5", ("nc5", None))
                    c5_col, c5_unit = col_map.get("C5", ("c5", None))
                    rem_col, _ = col_map.get("REMARKS", ("remarks", None))

                    peaks_payload = []
                    for idx, r in enumerate(w_rows):
                        d_v = _convert_ancillary_numeric(
                            r.get(depth_col), depth_unit, "DEPTH"
                        )
                        if d_v is None:
                            continue
                        b_v = (
                            _convert_ancillary_numeric(
                                r.get(bot_col), bot_unit, "DEPTH_BOTTOM"
                            )
                            if bot_col in r
                            else None
                        )
                        p_name = (
                            str(r.get(name_col, "")).strip()
                            if name_col in r and r.get(name_col) is not None
                            else ""
                        )
                        if not p_name or p_name.lower() in ("nan", "none"):
                            p_name = f"Show-{idx + 1}"
                        rem_val = (
                            str(r.get(rem_col, "")).strip()
                            if rem_col in r and r.get(rem_col) is not None
                            else ""
                        )
                        if rem_val.lower() in ("nan", "none"):
                            rem_val = ""
                        peaks_payload.append(
                            {
                                "name": p_name,
                                "depth": d_v,
                                "depth_bottom": b_v,
                                "tgas": _convert_ancillary_numeric(
                                    r.get(tgas_col), tgas_unit, "TGAS"
                                )
                                if tgas_col in r
                                else None,
                                "c1": _convert_ancillary_numeric(
                                    r.get(c1_col), c1_unit, "C1"
                                )
                                if c1_col in r
                                else None,
                                "c2": _convert_ancillary_numeric(
                                    r.get(c2_col), c2_unit, "C2"
                                )
                                if c2_col in r
                                else None,
                                "c3": _convert_ancillary_numeric(
                                    r.get(c3_col), c3_unit, "C3"
                                )
                                if c3_col in r
                                else None,
                                "ic4": _convert_ancillary_numeric(
                                    r.get(ic4_col), ic4_unit, "IC4"
                                )
                                if ic4_col in r
                                else None,
                                "nc4": _convert_ancillary_numeric(
                                    r.get(nc4_col), nc4_unit, "NC4"
                                )
                                if nc4_col in r
                                else None,
                                "c4": _convert_ancillary_numeric(
                                    r.get(c4_col), c4_unit, "C4"
                                )
                                if c4_col in r
                                else None,
                                "ic5": _convert_ancillary_numeric(
                                    r.get(ic5_col), ic5_unit, "IC5"
                                )
                                if ic5_col in r
                                else None,
                                "nc5": _convert_ancillary_numeric(
                                    r.get(nc5_col), nc5_unit, "NC5"
                                )
                                if nc5_col in r
                                else None,
                                "c5": _convert_ancillary_numeric(
                                    r.get(c5_col), c5_unit, "C5"
                                )
                                if c5_col in r
                                else None,
                                "remarks": rem_val,
                            }
                        )
                    if peaks_payload:
                        well.add_mud_gas_peaks(peaks_payload, replace=should_replace)
                        summary_by_well[wn] = len(peaks_payload)

                elif dtype in ("hole_sections", "mud_program"):
                    name_col, _ = col_map.get("SECTION_NAME", ("name", None))
                    top_col, top_unit = col_map.get("TOP", ("top", None))
                    bot_col, bot_unit = col_map.get("BOTTOM", ("bottom", None))
                    bs_col, bs_unit = col_map.get("BIT_SIZE", ("bit_size", None))
                    mt_col, _ = col_map.get("MUD_TYPE", ("mud_type", None))
                    mw_col, mw_unit = col_map.get("MUD_WEIGHT", ("mud_weight", None))
                    sal_col, sal_unit = col_map.get(
                        "MUD_SALINITY", ("mud_salinity", None)
                    )
                    rmf_col, rmf_unit = col_map.get("RMF", ("rmf", None))
                    rmft_col, rmft_unit = col_map.get("RMF_TEMP", ("rmf_temp", None))
                    bht_col, bht_unit = col_map.get("BHT", ("bht", None))
                    bhtd_col, bhtd_unit = col_map.get("BHT_DEPTH", ("bht_depth", None))
                    rm_col, rm_unit = col_map.get("RM", ("rm", None))
                    rmt_col, rmt_unit = col_map.get("RM_TEMP", ("rm_temp", None))
                    rmc_col, rmc_unit = col_map.get("RMC", ("rmc", None))
                    rmct_col, rmct_unit = col_map.get("RMC_TEMP", ("rmc_temp", None))
                    fden_col, fden_unit = col_map.get(
                        "FILTRATE_DENSITY", ("filtrate_density", None)
                    )
                    kcl_col, kcl_unit = col_map.get("KCL_PCT", ("kcl_pct", None))
                    barite_col, _ = col_map.get("BARITE", ("barite", None))
                    secs_payload = []
                    for idx, r in enumerate(w_rows):
                        top_v = _convert_ancillary_numeric(
                            r.get(top_col), top_unit, "TOP"
                        )
                        bot_v = _convert_ancillary_numeric(
                            r.get(bot_col), bot_unit, "BOTTOM"
                        )
                        if top_v is None and bot_v is None:
                            continue
                        if top_v is None:
                            top_v = bot_v
                        if bot_v is None:
                            bot_v = top_v
                        if bot_v < top_v:
                            top_v, bot_v = bot_v, top_v
                        bs_v = (
                            _convert_ancillary_numeric(
                                r.get(bs_col), bs_unit, "BIT_SIZE"
                            )
                            if bs_col
                            else None
                        )
                        s_name = (
                            str(r.get(name_col, "")).strip()
                            if name_col and r.get(name_col) is not None
                            else ""
                        )
                        if not s_name or s_name.lower() in ("nan", "none"):
                            s_name = (
                                f'{bs_v:g}" Section'
                                if bs_v and bs_v > 0
                                else f"Section-{idx + 1}"
                            )
                        mt_raw = (
                            str(r.get(mt_col, "WBM")).strip().upper()
                            if mt_col and r.get(mt_col) is not None
                            else "WBM"
                        )
                        mt_v = (
                            "OBM"
                            if mt_raw in ("OBM", "OIL", "OIL-BASED", "OIL_BASED")
                            else (
                                "SBM"
                                if mt_raw in ("SBM", "SYNTHETIC", "SOBM")
                                else "WBM"
                            )
                        )
                        secs_payload.append(
                            {
                                "name": s_name,
                                "top": top_v,
                                "bottom": bot_v,
                                "bit_size": bs_v,
                                "mud_type": mt_v,
                                "mud_weight": _convert_ancillary_numeric(
                                    r.get(mw_col), mw_unit, "MUD_WEIGHT"
                                )
                                if mw_col
                                else None,
                                "mud_salinity": _convert_ancillary_numeric(
                                    r.get(sal_col), sal_unit, "MUD_SALINITY"
                                )
                                if sal_col
                                else None,
                                "rmf": _convert_ancillary_numeric(
                                    r.get(rmf_col), rmf_unit, "RMF"
                                )
                                if rmf_col
                                else None,
                                "rmf_temp": _convert_ancillary_numeric(
                                    r.get(rmft_col), rmft_unit, "RMF_TEMP"
                                )
                                if rmft_col
                                else None,
                                "bht": _convert_ancillary_numeric(
                                    r.get(bht_col), bht_unit, "BHT"
                                )
                                if bht_col
                                else None,
                                "bht_depth": _convert_ancillary_numeric(
                                    r.get(bhtd_col), bhtd_unit, "BHT_DEPTH"
                                )
                                if bhtd_col
                                else None,
                                "rm": _convert_ancillary_numeric(
                                    r.get(rm_col), rm_unit, "RM"
                                )
                                if rm_col
                                else None,
                                "rm_temp": _convert_ancillary_numeric(
                                    r.get(rmt_col), rmt_unit, "RM_TEMP"
                                )
                                if rmt_col
                                else None,
                                "rmc": _convert_ancillary_numeric(
                                    r.get(rmc_col), rmc_unit, "RMC"
                                )
                                if rmc_col
                                else None,
                                "rmc_temp": _convert_ancillary_numeric(
                                    r.get(rmct_col), rmct_unit, "RMC_TEMP"
                                )
                                if rmct_col
                                else None,
                                "filtrate_density": _convert_ancillary_numeric(
                                    r.get(fden_col), fden_unit, "FILTRATE_DENSITY"
                                )
                                if fden_col
                                else None,
                                "kcl_pct": _convert_ancillary_numeric(
                                    r.get(kcl_col), kcl_unit, "KCL_PCT"
                                )
                                if kcl_col
                                else None,
                                "barite": r.get(barite_col) if barite_col else None,
                            }
                        )
                    if secs_payload:
                        well.add_hole_sections(secs_payload, replace=should_replace)
                        summary_by_well[wn] = len(secs_payload)

                elif dtype == "rca":
                    s_col, _ = col_map.get("SAMPLE_NAME", (None, None))
                    d_col, d_unit = col_map.get("DEPTH", ("depth", None))
                    por_col, por_unit = col_map.get("CPORE", (None, None))
                    perm_col, perm_unit = col_map.get("CPERM", (None, None))
                    permv_col, permv_unit = col_map.get("CPERMV", (None, None))
                    gd_col, gd_unit = col_map.get("CGRAIN_DENSITY", (None, None))
                    qv_col, qv_unit = col_map.get("QV", (None, None))
                    sw_col, sw_unit = col_map.get("CSAT_WATER", (None, None))
                    so_col, so_unit = col_map.get("CSAT_OIL", (None, None))
                    m_col, _ = col_map.get("M_CORE", (None, None))
                    n_col, _ = col_map.get("N_CORE", (None, None))
                    drying_col, _ = col_map.get("DRYING_METHOD", (None, None))
                    facies_col, _ = col_map.get("FACIES", (None, None))
                    desc_col, _ = col_map.get("DESCRIPTION", (None, None))
                    rem_col, _ = col_map.get("REMARK", (None, None))

                    raw_samples = []
                    for idx, r in enumerate(w_rows):
                        d_v = _convert_ancillary_numeric(r.get(d_col), d_unit, "DEPTH")
                        if d_v is None:
                            continue
                        s_name = str(r.get(s_col, "")).strip() if s_col else ""
                        if not s_name or s_name.lower() in ("nan", "none"):
                            s_name = f"S-{idx + 1}"
                        raw_facies = r.get(facies_col) if facies_col else None
                        facies_str = (
                            str(raw_facies).strip()
                            if raw_facies is not None and pd.notna(raw_facies)
                            else ""
                        )
                        if facies_str.lower() in ("nan", "none"):
                            facies_str = ""
                        raw_drying = r.get(drying_col) if drying_col else None
                        drying_str = (
                            str(raw_drying).strip()
                            if raw_drying is not None and pd.notna(raw_drying)
                            else ""
                        )
                        if drying_str.lower() in ("nan", "none"):
                            drying_str = ""
                        raw_samples.append(
                            {
                                "sample_name": s_name,
                                "depth": d_v,
                                "porosity": _convert_ancillary_numeric(
                                    r.get(por_col), por_unit, "CPORE"
                                )
                                if por_col
                                else None,
                                "permeability": _convert_ancillary_numeric(
                                    r.get(perm_col), perm_unit, "CPERM"
                                )
                                if perm_col
                                else None,
                                "permeability_vertical": _convert_ancillary_numeric(
                                    r.get(permv_col), permv_unit, "CPERMV"
                                )
                                if permv_col
                                else None,
                                "grain_density": _convert_ancillary_numeric(
                                    r.get(gd_col), gd_unit, "CGRAIN_DENSITY"
                                )
                                if gd_col
                                else None,
                                "qv": _convert_ancillary_numeric(
                                    r.get(qv_col), qv_unit, "QV"
                                )
                                if qv_col
                                else None,
                                "sw": _convert_ancillary_numeric(
                                    r.get(sw_col), sw_unit, "CSAT_WATER"
                                )
                                if sw_col
                                else None,
                                "so": _convert_ancillary_numeric(
                                    r.get(so_col), so_unit, "CSAT_OIL"
                                )
                                if so_col
                                else None,
                                "m": _convert_ancillary_numeric(
                                    r.get(m_col), None, "M_CORE"
                                )
                                if m_col
                                else None,
                                "n": _convert_ancillary_numeric(
                                    r.get(n_col), None, "N_CORE"
                                )
                                if n_col
                                else None,
                                "drying_method": drying_str or None,
                                "facies": facies_str or None,
                                "description": _clean_text(r.get(desc_col))
                                if desc_col and r.get(desc_col) is not None
                                else None,
                                "remark": str(r.get(rem_col, "")).strip()
                                if rem_col and r.get(rem_col) is not None
                                else None,
                            }
                        )

                    if raw_samples and request.auto_facies:
                        # Fill only blanks: never overwrite imported facies, and in
                        # merge/append modes never overwrite facies already stored.
                        try:
                            existing = (
                                {}
                                if request.import_mode == "replace"
                                else {
                                    str(k): (v or {}).get("facies")
                                    for k, v in well.get_core_data().items()
                                }
                            )
                        except Exception:
                            existing = {}
                        auto_results = classify_core_descriptions(
                            [s["description"] for s in raw_samples],
                            well_names=[wn] * len(raw_samples),
                            depths=[s["depth"] for s in raw_samples],
                        )
                        for s, res in zip(raw_samples, auto_results, strict=True):
                            lab = res["facies"]
                            if s["facies"] or not lab:
                                continue
                            if _clean_text(existing.get(s["sample_name"])):
                                continue
                            s["facies"] = lab

                    if raw_samples:
                        core_df = pd.DataFrame(raw_samples)
                        try:
                            log_df = well.get_curve_data(["WELL_NAME"])
                            log_depths = (
                                log_df["depth"].to_numpy(dtype=np.float64)
                                if "depth" in log_df.columns and not log_df.empty
                                else None
                            )
                        except Exception:
                            log_depths = None

                        aligned_df = align_and_shift_core_depths(
                            core_df,
                            well_log_depths=log_depths,
                            depth_col="depth",
                            shift_table=request.core_depth_shifts,
                            tolerance_m=request.core_snap_tolerance_m,
                        )
                        samples_to_save = []
                        for _, s_row in aligned_df.iterrows():
                            meas = []
                            if pd.notna(s_row.get("porosity")):
                                meas.append(
                                    {
                                        "property_name": "CPORE",
                                        "value": float(s_row["porosity"]),
                                        "unit": "v/v",
                                    }
                                )
                            if pd.notna(s_row.get("permeability")):
                                meas.append(
                                    {
                                        "property_name": "CPERM",
                                        "value": float(s_row["permeability"]),
                                        "unit": "mD",
                                    }
                                )
                            if pd.notna(s_row.get("permeability_vertical")):
                                meas.append(
                                    {
                                        "property_name": "CPERMV",
                                        "value": float(s_row["permeability_vertical"]),
                                        "unit": "mD",
                                    }
                                )
                            if pd.notna(s_row.get("grain_density")):
                                meas.append(
                                    {
                                        "property_name": "CGRAIN_DENSITY",
                                        "value": float(s_row["grain_density"]),
                                        "unit": "g/cc",
                                    }
                                )
                            if pd.notna(s_row.get("qv")):
                                meas.append(
                                    {
                                        "property_name": "QV",
                                        "value": float(s_row["qv"]),
                                        "unit": "meq/mL",
                                    }
                                )
                            if pd.notna(s_row.get("sw")):
                                meas.append(
                                    {
                                        "property_name": "CSAT_WATER",
                                        "value": float(s_row["sw"]),
                                        "unit": "v/v",
                                    }
                                )
                            if pd.notna(s_row.get("so")):
                                meas.append(
                                    {
                                        "property_name": "CSAT_OIL",
                                        "value": float(s_row["so"]),
                                        "unit": "v/v",
                                    }
                                )
                            if pd.notna(s_row.get("m")):
                                meas.append(
                                    {
                                        "property_name": "M_CORE",
                                        "value": float(s_row["m"]),
                                        "unit": "",
                                    }
                                )
                            if pd.notna(s_row.get("n")):
                                meas.append(
                                    {
                                        "property_name": "N_CORE",
                                        "value": float(s_row["n"]),
                                        "unit": "",
                                    }
                                )
                            if pd.notna(s_row.get("CORE_DEPTH_RAW")):
                                meas.append(
                                    {
                                        "property_name": "CORE_DEPTH_RAW",
                                        "value": float(s_row["CORE_DEPTH_RAW"]),
                                        "unit": "m",
                                    }
                                )
                            samples_to_save.append(
                                {
                                    "sample_name": str(s_row["sample_name"]),
                                    "depth": float(s_row["depth"]),
                                    "porosity": float(s_row["porosity"])
                                    if pd.notna(s_row.get("porosity"))
                                    else None,
                                    "permeability": float(s_row["permeability"])
                                    if pd.notna(s_row.get("permeability"))
                                    else None,
                                    "facies": str(s_row["facies"]).strip()
                                    if pd.notna(s_row.get("facies"))
                                    and str(s_row.get("facies")).strip()
                                    else None,
                                    "drying_method": str(s_row["drying_method"]).strip()
                                    if pd.notna(s_row.get("drying_method"))
                                    and str(s_row.get("drying_method")).strip()
                                    else None,
                                    "description": s_row.get("description")
                                    if pd.notna(s_row.get("description"))
                                    else None,
                                    "remark": s_row.get("remark")
                                    if pd.notna(s_row.get("remark"))
                                    else None,
                                    "measurements": meas,
                                }
                            )
                        well.replace_rca_samples(samples_to_save, append=should_append)
                        summary_by_well[wn] = len(samples_to_save)

                elif dtype == "scal":
                    s_col, _ = col_map.get("SAMPLE_NAME", (None, None))
                    d_col, d_unit = col_map.get("DEPTH", ("depth", None))
                    por_col, por_unit = col_map.get("CPORE", (None, None))
                    perm_col, perm_unit = col_map.get("CPERM", (None, None))
                    exp_col, _ = col_map.get("EXPERIMENT_TYPE", (None, None))
                    cyc_col, _ = col_map.get("CYCLE", (None, None))
                    desc_col, _ = col_map.get("DESCRIPTION", (None, None))

                    # Collect all columns mapped to PC and SW (supports both single-column long format and multi-column wide format)
                    pc_mapped = [
                        (cm.source_column, cm.source_unit)
                        for cm in request.column_mappings
                        if (cm.target_column or "").upper() == "PC"
                    ]
                    sw_mapped = [
                        (cm.source_column, cm.source_unit)
                        for cm in request.column_mappings
                        if (cm.target_column or "").upper() == "SW"
                    ]

                    # Also detect wide series columns (e.g. Pc.1..Pc.20, Sw.1..Sw.20) from row headers if not explicitly mapped
                    sample_keys = list(w_rows[0].keys()) if w_rows else []
                    wide_pc_by_idx: Dict[int, Tuple[str, Optional[str]]] = {}
                    wide_sw_by_idx: Dict[int, Tuple[str, Optional[str]]] = {}
                    unit_lookup = {
                        cm.source_column: cm.source_unit
                        for cm in request.column_mappings
                    }
                    for k in sample_keys:
                        m_pc = WIDE_PC_COL_PATTERN.match(str(k).strip())
                        if m_pc:
                            wide_pc_by_idx[int(m_pc.group(1))] = (
                                k,
                                unit_lookup.get(k) or _extract_unit_from_header(k),
                            )
                        m_sw = WIDE_SW_COL_PATTERN.match(str(k).strip())
                        if m_sw:
                            wide_sw_by_idx[int(m_sw.group(1))] = (
                                k,
                                unit_lookup.get(k) or _extract_unit_from_header(k),
                            )

                    # Build ordered list of ((pc_col, pc_unit), (sw_col, sw_unit)) pairs
                    pc_sw_pairs: List[
                        Tuple[Tuple[str, Optional[str]], Tuple[str, Optional[str]]]
                    ] = []
                    if wide_pc_by_idx and wide_sw_by_idx:
                        for series_idx in sorted(
                            set(wide_pc_by_idx.keys()) & set(wide_sw_by_idx.keys())
                        ):
                            pc_sw_pairs.append(
                                (wide_pc_by_idx[series_idx], wide_sw_by_idx[series_idx])
                            )
                    elif pc_mapped and sw_mapped:
                        for pm, sm in zip(pc_mapped, sw_mapped, strict=False):
                            pc_sw_pairs.append((pm, sm))
                    else:
                        pc_col, pc_unit = col_map.get("PC", ("pc", None))
                        sw_col, sw_unit = col_map.get("SW", ("sw", None))
                        pc_sw_pairs.append(((pc_col, pc_unit), (sw_col, sw_unit)))

                    pc_rows = []
                    for idx, r in enumerate(w_rows):
                        d_v = (
                            _convert_ancillary_numeric(r.get(d_col), d_unit, "DEPTH")
                            if d_col
                            else 0.0
                        )
                        s_name = (
                            str(r.get(s_col, "")).strip()
                            if s_col and r.get(s_col) is not None
                            else ""
                        )
                        if not s_name or s_name.lower() in ("nan", "none"):
                            s_name = f"SCAL-{idx + 1}"
                        por_v = (
                            _convert_ancillary_numeric(
                                r.get(por_col), por_unit, "CPORE"
                            )
                            if por_col
                            else None
                        )
                        perm_v = (
                            _convert_ancillary_numeric(
                                r.get(perm_col), perm_unit, "CPERM"
                            )
                            if perm_col
                            else None
                        )
                        exp_val = (
                            str(r.get(exp_col, "porous_plate")).strip()
                            if exp_col and r.get(exp_col) is not None
                            else "porous_plate"
                        ) or "porous_plate"
                        cyc_val = (
                            str(r.get(cyc_col, "drainage")).strip()
                            if cyc_col and r.get(cyc_col) is not None
                            else "drainage"
                        ) or "drainage"
                        desc_val = (
                            str(r.get(desc_col, "")).strip()
                            if desc_col and r.get(desc_col) is not None
                            else None
                        )

                        for (p_src, p_u), (s_src, s_u) in pc_sw_pairs:
                            pc_v = _convert_ancillary_numeric(r.get(p_src), p_u, "PC")
                            sw_v = _convert_ancillary_numeric(r.get(s_src), s_u, "SW")
                            if pc_v is None or sw_v is None:
                                continue
                            pc_rows.append(
                                {
                                    "sample_name": s_name,
                                    "depth": d_v if d_v is not None else 0.0,
                                    "porosity": por_v,
                                    "permeability": perm_v,
                                    "pc": pc_v,
                                    "sw": sw_v,
                                    "experiment_type": exp_val,
                                    "cycle": cyc_val,
                                    "description": desc_val,
                                }
                            )
                    if pc_rows:
                        well.replace_scal_pc_data(pc_rows, append=should_append)
                        summary_by_well[wn] = len(pc_rows)

                elif dtype == "relperm":
                    s_col, _ = col_map.get("SAMPLE_NAME", (None, None))
                    d_col, d_unit = col_map.get("DEPTH", ("depth", None))
                    por_col, por_unit = col_map.get("CPORE", (None, None))
                    perm_col, perm_unit = col_map.get("CPERM", (None, None))
                    proc_col, _ = col_map.get("PROCESS", (None, None))
                    meth_col, _ = col_map.get("METHOD", (None, None))
                    fs_col, _ = col_map.get("FLUID_SYSTEM", (None, None))

                    # Wide series (Sw/Sg/Sl.1..N, Krw/Kro/Krg/Krog.1..N) detected from row headers
                    sample_keys = list(w_rows[0].keys()) if w_rows else []
                    unit_lookup = {
                        cm.source_column: cm.source_unit
                        for cm in request.column_mappings
                    }
                    wide: Dict[str, Dict[int, Tuple[str, Optional[str]]]] = {
                        "SW": {},
                        "SG": {},
                        "SL": {},
                        "KRW": {},
                        "KRO": {},
                        "KRG": {},
                        "KROG": {},
                    }
                    for k in sample_keys:
                        ks = str(k).strip()
                        for pattern, target in (
                            (WIDE_SW_COL_PATTERN, "SW"),
                            (WIDE_SG_COL_PATTERN, "SG"),
                            (WIDE_SL_COL_PATTERN, "SL"),
                            (WIDE_KRW_COL_PATTERN, "KRW"),
                            (WIDE_KROG_COL_PATTERN, "KROG"),
                            (WIDE_KRO_COL_PATTERN, "KRO"),
                            (WIDE_KRG_COL_PATTERN, "KRG"),
                        ):
                            m_w = pattern.match(ks)
                            if m_w:
                                wide[target][int(m_w.group(1))] = (
                                    k,
                                    unit_lookup.get(k) or _extract_unit_from_header(k),
                                )
                                break

                    # Series specs: dicts of optional column pairs
                    series_specs: List[
                        Dict[str, Optional[Tuple[str, Optional[str]]]]
                    ] = []
                    wide_sats = sorted(
                        set(wide["SW"].keys())
                        | set(wide["SG"].keys())
                        | set(wide["SL"].keys())
                    )
                    if wide_sats and (
                        wide["KRW"] or wide["KRO"] or wide["KRG"] or wide["KROG"]
                    ):
                        for series_idx in wide_sats:
                            if any(
                                series_idx in wide[t]
                                for t in ("KRW", "KRO", "KRG", "KROG")
                            ):
                                series_specs.append(
                                    {
                                        "SW": wide["SW"].get(series_idx),
                                        "SG": wide["SG"].get(series_idx),
                                        "SL": wide["SL"].get(series_idx),
                                        "KRW": wide["KRW"].get(series_idx),
                                        "KRO": wide["KRO"].get(series_idx),
                                        "KRG": wide["KRG"].get(series_idx),
                                        "KROG": wide["KROG"].get(series_idx),
                                    }
                                )
                    else:
                        spec = {
                            "SW": col_map.get("SW"),
                            "SG": col_map.get("SG"),
                            "SL": col_map.get("SL"),
                            "KRW": col_map.get("KRW"),
                            "KRO": col_map.get("KRO"),
                            "KRG": col_map.get("KRG"),
                            "KROG": col_map.get("KROG"),
                        }
                        if any(spec[k] for k in ("KRW", "KRO", "KRG", "KROG")) and any(
                            spec[k] for k in ("SW", "SG", "SL")
                        ):
                            series_specs.append(spec)

                    if not series_specs:
                        raise ValueError(
                            "Rel-perm import needs a saturation column (Sw, Sg, or Sl) plus "
                            "Krw, Kro, Krg, and/or Krog columns (long or wide format)."
                        )

                    kr_rows: List[Dict[str, Any]] = []
                    for idx, r in enumerate(w_rows):
                        d_v = (
                            _convert_ancillary_numeric(r.get(d_col), d_unit, "DEPTH")
                            if d_col
                            else 0.0
                        )
                        s_name = (
                            str(r.get(s_col, "")).strip()
                            if s_col and r.get(s_col) is not None
                            else ""
                        )
                        if not s_name or s_name.lower() in ("nan", "none"):
                            s_name = f"KR-{idx + 1}"
                        por_v = (
                            _convert_ancillary_numeric(
                                r.get(por_col), por_unit, "CPORE"
                            )
                            if por_col
                            else None
                        )
                        perm_v = (
                            _convert_ancillary_numeric(
                                r.get(perm_col), perm_unit, "CPERM"
                            )
                            if perm_col
                            else None
                        )
                        proc_v = r.get(proc_col) if proc_col else None
                        meth_v = r.get(meth_col) if meth_col else None
                        fs_v = r.get(fs_col) if fs_col else None

                        def _num(pair, target_name, row=r):
                            if not pair:
                                return None
                            return _convert_ancillary_numeric(
                                row.get(pair[0]), pair[1], target_name
                            )

                        for spec in series_specs:
                            sw_v = _num(spec["SW"], "SW")
                            sg_v = _num(spec["SG"], "SW")
                            sl_v = _num(spec["SL"], "SW")
                            krw_v = _num(spec["KRW"], "KRW")
                            kro_v = _num(spec["KRO"], "KRO")
                            krg_v = _num(spec["KRG"], "KRW")
                            krog_v = _num(spec["KROG"], "KRO")
                            if (sw_v is None and sg_v is None and sl_v is None) or (
                                krw_v is None
                                and kro_v is None
                                and krg_v is None
                                and krog_v is None
                            ):
                                continue
                            kr_rows.append(
                                {
                                    "sample_name": s_name,
                                    "depth": d_v if d_v is not None else 0.0,
                                    "porosity": por_v,
                                    "permeability": perm_v,
                                    "fluid_system": fs_v,
                                    "sw": sw_v,
                                    "sg": sg_v,
                                    "sl": sl_v,
                                    "krw": krw_v,
                                    "kro": kro_v,
                                    "krg": krg_v,
                                    "krog": krog_v,
                                    "process": proc_v,
                                    "method": meth_v,
                                }
                            )
                    if kr_rows:
                        well.replace_scal_relperm_data(kr_rows, append=should_append)
                        summary_by_well[wn] = len(kr_rows)

                    # Optional per-plug test conditions (first non-blank value per plug+fluid_system wins)
                    cond_cols = {
                        "base_perm_md": ("BASE_PERM", "CPERM"),
                        "mu_w_cp": ("MU_W", None),
                        "mu_o_cp": ("MU_O", None),
                        "mu_g_cp": ("MU_G", None),
                        "swc_test": ("SWC_TEST", "SW"),
                        "temperature_c": ("TEMPERATURE", "TEMPERATURE"),
                        "net_stress_psi": ("NET_STRESS", "PRESSURE"),
                        "amott_index": ("AMOTT_INDEX", None),
                        "usbm_index": ("USBM_INDEX", None),
                    }
                    wet_col, _ = col_map.get("WETTABILITY", (None, None))
                    bptype_col, _ = col_map.get("BASE_PERM_TYPE", (None, None))
                    if (
                        wet_col
                        or bptype_col
                        or any(col_map.get(t) for t, _u in cond_cols.values())
                    ):
                        cond_by_plug: Dict[Tuple[str, float, str], Dict[str, Any]] = {}
                        for idx, r in enumerate(w_rows):
                            s_name = (
                                str(r.get(s_col, "")).strip()
                                if s_col and r.get(s_col) is not None
                                else ""
                            )
                            if not s_name or s_name.lower() in ("nan", "none"):
                                s_name = f"KR-{idx + 1}"
                            d_v = (
                                _convert_ancillary_numeric(
                                    r.get(d_col), d_unit, "DEPTH"
                                )
                                if d_col
                                else 0.0
                            )
                            fs_row = well._normalize_relperm_fluid_system(
                                r.get(fs_col) if fs_col else None,
                                default=(
                                    "gas_oil"
                                    if (
                                        col_map.get("SG")
                                        or col_map.get("SL")
                                        or col_map.get("KROG")
                                    )
                                    and not col_map.get("KRW")
                                    else "water_oil"
                                ),
                            )
                            entry = cond_by_plug.setdefault(
                                (s_name, round(float(d_v or 0.0), 4), fs_row),
                                {
                                    "sample_name": s_name,
                                    "depth": float(d_v or 0.0),
                                    "fluid_system": fs_row,
                                },
                            )
                            for field, (target, conv) in cond_cols.items():
                                src, unit = col_map.get(target, (None, None))
                                if not src or entry.get(field) is not None:
                                    continue
                                val = (
                                    _convert_ancillary_numeric(r.get(src), unit, conv)
                                    if conv
                                    else _convert_ancillary_numeric(
                                        r.get(src), None, target
                                    )
                                )
                                if val is not None:
                                    entry[field] = val
                            if bptype_col and not entry.get("base_perm_type"):
                                bpv = r.get(bptype_col)
                                if bpv is not None and str(bpv).strip():
                                    entry["base_perm_type"] = str(bpv).strip()
                            if wet_col and not entry.get("wettability"):
                                wv = r.get(wet_col)
                                if wv is not None and str(wv).strip().lower() not in (
                                    "",
                                    "nan",
                                    "none",
                                ):
                                    entry["wettability"] = (
                                        str(wv)
                                        .strip()
                                        .lower()
                                        .replace(" ", "_")
                                        .replace("-", "_")
                                    )
                        cond_rows = [c for c in cond_by_plug.values() if len(c) > 2]
                        if cond_rows:
                            well.replace_relperm_conditions(cond_rows)

                invalidate_well_cache(
                    project_id=effective_project_id, well_name=str(wn)
                )

            return {
                "status": "success",
                "data_type": dtype,
                "import_mode": import_mode,
                "wells_updated": summary_by_well,
                "total_committed": sum(summary_by_well.values()),
            }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to commit ancillary data: {e}"
        ) from e


@router.post(
    "/core_samples/suggest_facies",
    summary="Suggest facies groups for RCA samples from their lithological descriptions (stateless preview)",
    tags=["Core Samples"],
)
def suggest_core_facies(
    project_id: int,
    payload: Dict[str, Any] = Body(...),
):
    """Parse core descriptions and propose a facies group per sample without saving anything.

    Payload:
        samples: list of ``{sample_name, depth, description, facies, porosity?, permeability?, well_name?}``.
            Send the whole well so "as above" lines see their context.
        overwrite: when true, existing facies are also replaced (default false: blanks only).

    Facies groups come from ``Config.CORE_FACIES_GROUPS`` (at most ten, ordered best to worst quality).
    The response also holds per-group counts, median porosity and permeability, example descriptions,
    and warnings when the quality order disagrees with the measured permeability.
    """
    samples = payload.get("samples")
    if not isinstance(samples, list):
        raise HTTPException(status_code=400, detail="'samples' must be a list")
    if len(samples) > 100_000:
        raise HTTPException(status_code=400, detail="Too many samples (max 100000)")
    overwrite = bool(payload.get("overwrite", False))

    rows = [s if isinstance(s, dict) else {} for s in samples]
    results = classify_core_descriptions(
        [r.get("description") for r in rows],
        well_names=[r.get("well_name") for r in rows],
        depths=[r.get("depth") for r in rows],
    )

    def _num(v: Any) -> Optional[float]:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if np.isfinite(f) else None

    suggestions = []
    groups: Dict[str, Dict[str, Any]] = {}
    n_with_desc = n_blank = n_unclassified = 0
    for i, (r, res) in enumerate(zip(rows, results, strict=True)):
        lab = res["facies"]
        has_desc = _clean_text(r.get("description")) is not None
        has_facies = _clean_text(r.get("facies")) is not None
        n_with_desc += int(has_desc)
        n_blank += int(not has_facies)
        if has_desc and not lab:
            n_unclassified += 1
        apply = bool(lab) and (overwrite or not has_facies)
        if lab:
            g = groups.setdefault(
                lab,
                {
                    "facies": lab,
                    "rank": res["rank"],
                    "count": 0,
                    "n_fill": 0,
                    "phi": [],
                    "perm": [],
                    "details": {},
                },
            )
            g["count"] += 1
            g["n_fill"] += int(apply)
            phi = _num(r.get("porosity"))
            perm = _num(r.get("permeability"))
            if phi is not None and phi > 0:
                g["phi"].append(phi)
            if perm is not None and perm > 0:
                g["perm"].append(perm)
            g["details"][res["detail"]] = g["details"].get(res["detail"], 0) + 1
        suggestions.append(
            {
                "index": i,
                "sample_name": r.get("sample_name"),
                "facies": lab,
                "rank": res["rank"],
                "detail": res["detail"],
                "apply": apply,
                "inherited": bool(res["attributes"].get("inherited")),
                "attributes": res["attributes"],
            }
        )

    summary = []
    for g in groups.values():
        details = sorted(g["details"].items(), key=lambda kv: (-kv[1], str(kv[0])))
        summary.append(
            {
                "facies": g["facies"],
                "rank": g["rank"],
                "count": g["count"],
                "n_fill": g["n_fill"],
                "n_perm": len(g["perm"]),
                "median_porosity": round(float(np.median(g["phi"])), 4)
                if g["phi"]
                else None,
                "median_permeability": round(float(np.median(g["perm"])), 4)
                if g["perm"]
                else None,
                "details": [{"detail": d, "count": c} for d, c in details[:5]],
                "n_details": len(details),
            }
        )
    summary.sort(key=lambda s: (s["rank"] is None, s["rank"] or 0, -s["count"]))

    # Dense 1..N quality ranks over the ranked groups that are present, for the facies QC rank map.
    rank_map = {
        s["facies"]: i
        for i, s in enumerate([s for s in summary if s["rank"] is not None], start=1)
    }

    # Quality order should agree with measured permeability: a better-ranked group should not have
    # a lower median than the next ranked group. Only groups with at least 3 permeability values count.
    warnings: List[str] = []
    measured = [s for s in summary if s["rank"] is not None and s["n_perm"] >= 3]
    for better, worse in zip(measured, measured[1:], strict=False):
        if better["median_permeability"] < worse["median_permeability"]:
            warnings.append(
                f"'{better['facies']}' ranks above '{worse['facies']}' but has a lower median "
                f"permeability ({better['median_permeability']:.3g} vs "
                f"{worse['median_permeability']:.3g} mD). Review the descriptions or the group rules."
            )

    return {
        "suggestions": suggestions,
        "summary": summary,
        "rank_map": rank_map,
        "warnings": warnings,
        "n_samples": len(rows),
        "n_with_description": n_with_desc,
        "n_blank_facies": n_blank,
        "n_unclassified": n_unclassified,
    }
