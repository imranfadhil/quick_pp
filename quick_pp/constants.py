"""Single authoritative physical constants, default parameters, and citations registry.

All backend services, CLI entrypoints, and frontend consumers (via
``GET /api/v1/meta/constants``) anchor their physical constants, unit conversion
factors, unified geothermal defaults, default cutoffs, mineral endpoints, and
literature references to this module.

Design rules:
- Pure Python stdlib only (no numpy/pandas/DB/HTTP imports) so import is instant
  and circular-dependency free.
- Canonical internal units follow Energistics / SPWLA SI-hybrid conventions:
  depth in ``m``, porosity/saturation/volumes in ``v/v``, density in ``g/cm3``,
  resistivity in ``ohm.m``, permeability in ``mD``, temperature in ``degC``,
  pressure in ``psi``, salinity in ``ppm`` (mg/kg NaCl equivalent).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

CONSTANTS_SCHEMA_VERSION: str = "1.0.0"

# ---------------------------------------------------------------------------
# Exact Unit Conversion Factors (NIST / Energistics UoM)
# ---------------------------------------------------------------------------
M_PER_FT: float = 0.3048
FT_PER_M: float = 1.0 / M_PER_FT  # 3.280839895013123
PSI_TO_MPA: float = 0.006894757293168361
MPA_TO_PSI: float = 1.0 / PSI_TO_MPA
BAR_TO_PSI: float = 14.503773773020923
PPG_PER_GCC: float = 8.34540445201933

# Leverett J-function unit conversion constant for field units:
#   J = LEVERETT_J_CONST * Pc[psi] / (sigma[dyne/cm] * |cos(theta)|) * sqrt(k[mD] / phi[frac])
# Already embeds sqrt(9.869233e-12 cm^2 / mD) * 68947.57 (dyne/cm^2)/psi.
LEVERETT_J_CONST: float = 0.2166

# Permeability area equivalence (SI): 1 D = 9.869233e-13 m^2, hence
# 1 mD = 9.869233e-16 m^2 = 986.9233 nm^2. Used to convert capillaric-model
# permeability computed from radii in nm (e.g. Choo 2010 eq. 8/9) into mD.
NM2_PER_MD: float = 986.9233

# ---------------------------------------------------------------------------
# Electrical / Water Resistivity Constants (Bateman-Konen Gen-9 & Arps)
# ---------------------------------------------------------------------------
ARPS_OFFSET_C: float = 21.5
ARPS_OFFSET_F: float = 6.77
GEN9_RW_INTERCEPT: float = 0.0123
GEN9_RW_COEFF: float = 3647.5
GEN9_RW_EXP: float = 0.955
GEN9_REF_TEMP_F: float = 75.0
MIN_SALINITY_PPM: float = 100.0

# ---------------------------------------------------------------------------
# Unified Geothermal & Hydrostatic Model Defaults (Canonical SI-First)
# ---------------------------------------------------------------------------
# Replaces the historical split between 75 degF + 1.5 degF/100ft (QAQC/T-P)
# and 25 degC + 30 degC/km (Saturation/Rw).
DEFAULT_SURFACE_TEMP_C: float = 25.0
DEFAULT_SEABED_TEMP_C: float = 4.0
DEFAULT_GEOTHERMAL_GRADIENT_C_PER_KM: float = 30.0
# Exact Fahrenheit equivalents derived strictly from the SI constants above:
DEFAULT_SURFACE_TEMP_F: float = DEFAULT_SURFACE_TEMP_C * 9.0 / 5.0 + 32.0  # 77.0 degF
DEFAULT_GEOTHERMAL_GRADIENT_F_PER_100FT: float = (
    DEFAULT_GEOTHERMAL_GRADIENT_C_PER_KM * (9.0 / 5.0) * (100.0 * M_PER_FT / 1000.0)
)  # 1.64592 degF / 100 ft
TEMP_CLAMP_MIN_C: float = 5.0
TEMP_CLAMP_MAX_C: float = 250.0

SEAWATER_PSI_PER_FT: float = 0.4446  # ~1.025 SG
BRINE_PSI_PER_FT: float = 0.465  # typical hydrostatic brine gradient
DEFAULT_MUD_WEIGHT_PPG: float = 9.5
MUD_TYPES: Tuple[str, ...] = ("WBM", "OBM", "SBM")

# ---------------------------------------------------------------------------
# Default Petrophysical Evaluation Parameters & Cutoffs
# ---------------------------------------------------------------------------
DEFAULT_ARCHIE_A: float = 1.0
DEFAULT_ARCHIE_M: float = 2.0
DEFAULT_ARCHIE_N: float = 2.0
DEFAULT_WATER_SALINITY_PPM: float = 35000.0
TIGHT_ROCK_PHI_THRESHOLD: float = 1e-4
SW_CLIP_MIN: float = 0.0
SW_CLIP_MAX: float = 1.0

RESSUM_CUTOFFS: Dict[str, float] = {
    "VSHALE": 0.40,
    "PHIT": 0.05,
    "SWT": 0.95,
}

# ---------------------------------------------------------------------------
# Hydrocarbon Hydrogen Index (Gaymard & Poupon, 1968; Schlumberger, 1989)
# ---------------------------------------------------------------------------
HC_GAS_RHO_THRESHOLD_GCC: float = 0.25
HC_GAS_HI_SLOPE: float = 2.2
HC_OIL_HI_OFFSET: float = 0.3
HC_OIL_HI_CAP: float = 1.0
DEFAULT_RHO_WATER_GCC: float = 1.0
DEFAULT_RHO_HC_GCC: float = 0.8

# ---------------------------------------------------------------------------
# Pure Mineral Matrix Densities (g/cm3) & Default Crossplot Endpoints
# ---------------------------------------------------------------------------
MINERAL_MATRIX_DENSITIES_GCC: Dict[str, float] = {
    "QUARTZ": 2.65,
    "CALCITE": 2.71,
    "DOLOMITE": 2.87,
    "ANHYDRITE": 2.98,
    "GYPSUM": 2.35,
    "HALITE": 2.04,
    "PYRITE": 4.99,
    "SIDERITE": 3.89,
    "KAOLINITE": 2.41,
    "ILLITE": 2.52,
    "CHLORITE": 2.76,
    "SMECTITE": 2.12,
    "FELDSPAR": 2.56,
    "COAL": 1.35,
    "SHALE": 2.70,
}

SSC_ENDPOINTS: Dict[str, Any] = {
    "FLUID_POINT": (1.0, 1.0),
    "DRY_SAND_POINT": (-0.02, 2.65),
    "DRY_SILT_POINT": (None, 2.68),
    "DRY_CLAY_POINT": (None, 2.71),
    "WET_CLAY_POINT": (None, None),
    "SILT_LINE_ANGLE": 119,
}

TS_ENDPOINTS: Dict[str, Any] = {
    "FLUID_POINT": (1.0, 1.0),
    "DRY_SAND_POINT": (-0.02, 2.65),
    "DRY_SHALE_POINT": (0.44, 2.71),
    "DRY_SAND_PORO": 0.26,
    "DRY_SHALE_PORO": 0.10,
}

CARB_NEU_DEN_ENDPOINTS: Dict[str, Any] = {
    "FLUID_POINT": (1.0, 1.0),
    "DRY_CALC_POINT": (0.0, 2.71),
    "DRY_DOLO_POINT": (0.01, 2.87),
    "DRY_CLAY_POINT": (0.24, 2.78),
}

CARB_DEN_PEF_ENDPOINTS: Dict[str, Any] = {
    "FLUID_POINT": (0.36, 1.0),
    "DRY_CALC_POINT": (5.08, 2.71),
    "DRY_DOLO_POINT": (3.14, 2.87),
    "DRY_CLAY_POINT": (2.2, 2.78),
}

# ---------------------------------------------------------------------------
# Tight-Cement Sonic Matrix Constants & Sub-Arkose Preset Endpoints
# (Wyllie et al., 1956; Schlumberger, 1989; Worden et al., 2019)
# ---------------------------------------------------------------------------
TIGHT_CEMENT_DTC_US_FT: Dict[str, float] = {
    "CALCITE": 47.5,
    "DOLOMITE": 43.5,
    "ANHYDRITE": 50.0,
    "ANKERITE": 43.0,
    "SIDERITE": 43.5,
}
QUARTZ_MATRIX_RHOB_GCC: float = 2.65
QUARTZ_MATRIX_DTC_US_FT: float = 55.5
KFELD_MATRIX_RHOB_GCC: float = 2.56
KFELD_MATRIX_DTC_US_FT: float = 68.0
BRENT_SUBARKOSE_HOST_DEFAULTS: Dict[str, float] = {
    "RHOB": 2.64,
    "NPHI": -0.02,
    "DTC": 57.5,
}

# ---------------------------------------------------------------------------
# Physical Bounding Boxes for QC & Reconstruction Guards
# ---------------------------------------------------------------------------
PHYSICAL_BOUNDS: Dict[str, Dict[str, float]] = {
    "RHOB": {"min": 1.05, "max": 3.05},
    "NPHI": {"min": -0.05, "max": 0.75},
    "PHIT": {"min": 0.0, "max": 0.65},
    "PHIE": {"min": 0.0, "max": 0.65},
    "SW": {"min": 0.0, "max": 1.0},
    "VSHALE": {"min": 0.0, "max": 1.0},
    "RT": {"min": 1e-4, "max": 1e6},
    "DTC": {"min": 35.0, "max": 220.0},
    "DTS": {"min": 60.0, "max": 450.0},
}

# ---------------------------------------------------------------------------
# Authoritative Literature Citations
# ---------------------------------------------------------------------------
CITATIONS: Dict[str, str] = {
    "archie": "Archie, G.E. (1942). The Electrical Resistivity Log as an Aid in Determining Some Reservoir Characteristics. Trans. AIME, 146, 54-62.",
    "arps": "Arps, J.J. (1953). The Effect of Temperature on the Density and Electrical Resistivity of Sodium Chloride Solutions. JPT, 5(10), 17-20.",
    "bateman_konen_gen9": "Bateman, R.M. & Konen, C.E. (1977). The Log Analyst and the Programmable Pocket Calculator (Chart Gen-9). The Log Analyst, 18(5).",
    "waxman_smits": "Waxman, M.H. & Smits, L.J.M. (1968). Electrical Conductivities in Oil-Bearing Shaly Sands. SPEJ, 8(2), 107-122.",
    "juhasz_b": "Juhasz, I. (1981). Normalised Qv - The Key to Shaly Sand Evaluation Using the Waxman-Smits Equation in the Absence of Core Data. SPWLA 22nd Annual Logging Symposium.",
    "hill_shirley_klein": "Hill, H.J., Shirley, O.J. & Klein, G.E. (1979). Bound Water in Shaly Sands - Its Relation to Qv and Other Formation Properties. The Log Analyst, 20(3).",
    "simandoux": "Simandoux, P. (1963). Dielectric Measurements on Porous Media: Application to the Measurement of Water Saturations. Revue IFP, 18(S1), 193-215.",
    "indonesian": "Poupon, A. & Leveaux, J. (1971). Evaluation of Water Saturation in Shaly Formations. The Log Analyst, 12(4).",
    "gaymard_poupon_hi": "Gaymard, R. & Poupon, A. (1968). Response of Neutron and Formation Density Logs in Hydrocarbon Bearing Formations. The Log Analyst, 9(5), 3-12.",
    "overton_lipson": "Overton, H.L. & Lipson, L.B. (1958). A Correlation of the Electrical Properties of Drilling Fluids with Solids Content. Trans. AIME, 213, 333-336.",
    "thomas_stieber": "Thomas, E.C. & Stieber, S.J. (1975). The Distribution of Shale in Sandstones and Its Effect Upon Porosity. SPWLA 16th Annual Logging Symposium.",
    "passey_dlogr": "Passey, Q.R. et al. (1990). A Practical Model for Organic Richness from Porosity and Resistivity Logs. AAPG Bulletin, 74(12), 1777-1794.",
    "gassmann": "Gassmann, F. (1951). Uber die Elastizitat poroser Medien. Vierteljahrsschrift der Naturforschenden Gesellschaft in Zurich, 96, 1-23.",
    "leverett_j": "Leverett, M.C. (1941). Capillary Behavior in Porous Solids. Trans. AIME, 142, 152-169.",
    "choo_2010": "Choo, C.F. (2010). State-of-the-Art Permeability Determination from Well Logs to Predict Drainage Capillary Water Saturation in Clastic Rocks. SPWLA 51st Annual Logging Symposium, Perth, Australia, paper SPWLA-2010-68417.",
    "minimum_curvature": "Sawaryn, S.J. & Thorogood, J.L. (2005). A Compendium of Directional Calculations Based on the Minimum Curvature Method. SPE Drilling & Completion, 20(1), 24-36.",
    "wyllie_1956": "Wyllie, M.R.J., Gregory, A.R. & Gardner, L.W. (1956). Elastic Wave Velocities in Heterogeneous and Porous Media. Geophysics, 21(1), 41-70.",
    "raymer_hunt_gardner_1980": "Raymer, L.L., Hunt, E.R. & Gardner, J.S. (1980). An Improved Sonic Transit Time-to-Porosity Transform. SPWLA 21st Annual Logging Symposium, Paper P.",
    "beard_weyl_1973": "Beard, D.C. & Weyl, P.K. (1973). Influence of Texture on Porosity and Permeability of Unconsolidated Sand. AAPG Bulletin, 57(2), 349-369.",
    "houseknecht_1987": "Houseknecht, D.W. (1987). Assessing the Relative Importance of Compaction Processes and Cementation to Reduction of Porosity in Sandstones. AAPG Bulletin, 71(6), 633-642.",
    "worden_2019": "Worden, R.H., Morrall, G.T., Kelly, S., McArdle, P. & Barshep, D.V. (2019). A Renewed Look at Calcite Cement in Marine-Deltaic Sandstones: the Brent Reservoir, Heather Field, Northern North Sea, UK. Geological Society, London, Special Publications, 484, 305-335.",
}


def get_constants_payload() -> Dict[str, Any]:
    """Return a strictly JSON-serializable snapshot of the canonical constants registry."""
    return {
        "schema_version": CONSTANTS_SCHEMA_VERSION,
        "units": {
            "m_per_ft": M_PER_FT,
            "ft_per_m": FT_PER_M,
            "psi_to_mpa": PSI_TO_MPA,
            "mpa_to_psi": MPA_TO_PSI,
            "bar_to_psi": BAR_TO_PSI,
            "ppg_per_gcc": PPG_PER_GCC,
            "leverett_j_const": LEVERETT_J_CONST,
            "nm2_per_md": NM2_PER_MD,
        },
        "electrical": {
            "arps_offset_c": ARPS_OFFSET_C,
            "arps_offset_f": ARPS_OFFSET_F,
            "gen9_rw_intercept": GEN9_RW_INTERCEPT,
            "gen9_rw_coeff": GEN9_RW_COEFF,
            "gen9_rw_exp": GEN9_RW_EXP,
            "gen9_ref_temp_f": GEN9_REF_TEMP_F,
            "min_salinity_ppm": MIN_SALINITY_PPM,
        },
        "geothermal": {
            "default_surface_temp_c": DEFAULT_SURFACE_TEMP_C,
            "default_surface_temp_f": DEFAULT_SURFACE_TEMP_F,
            "default_seabed_temp_c": DEFAULT_SEABED_TEMP_C,
            "default_gradient_c_per_km": DEFAULT_GEOTHERMAL_GRADIENT_C_PER_KM,
            "default_gradient_f_per_100ft": DEFAULT_GEOTHERMAL_GRADIENT_F_PER_100FT,
            "temp_clamp_min_c": TEMP_CLAMP_MIN_C,
            "temp_clamp_max_c": TEMP_CLAMP_MAX_C,
        },
        "hydrostatic": {
            "seawater_psi_per_ft": SEAWATER_PSI_PER_FT,
            "brine_psi_per_ft": BRINE_PSI_PER_FT,
            "default_mud_weight_ppg": DEFAULT_MUD_WEIGHT_PPG,
            "mud_types": list(MUD_TYPES),
        },
        "petrophysics_defaults": {
            "archie_a": DEFAULT_ARCHIE_A,
            "archie_m": DEFAULT_ARCHIE_M,
            "archie_n": DEFAULT_ARCHIE_N,
            "water_salinity_ppm": DEFAULT_WATER_SALINITY_PPM,
            "tight_rock_phi_threshold": TIGHT_ROCK_PHI_THRESHOLD,
            "sw_clip_min": SW_CLIP_MIN,
            "sw_clip_max": SW_CLIP_MAX,
            "ressum_cutoffs": dict(RESSUM_CUTOFFS),
        },
        "hc_hydrogen_index": {
            "gas_rho_threshold_gcc": HC_GAS_RHO_THRESHOLD_GCC,
            "gas_hi_slope": HC_GAS_HI_SLOPE,
            "oil_hi_offset": HC_OIL_HI_OFFSET,
            "oil_hi_cap": HC_OIL_HI_CAP,
            "default_rho_water_gcc": DEFAULT_RHO_WATER_GCC,
            "default_rho_hc_gcc": DEFAULT_RHO_HC_GCC,
        },
        "mineral_matrix_densities_gcc": dict(MINERAL_MATRIX_DENSITIES_GCC),
        "endpoints": {
            "ssc": {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in SSC_ENDPOINTS.items()
            },
            "thomas_stieber": {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in TS_ENDPOINTS.items()
            },
            "carbonate_neu_den": {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in CARB_NEU_DEN_ENDPOINTS.items()
            },
            "carbonate_den_pef": {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in CARB_DEN_PEF_ENDPOINTS.items()
            },
            "tight_cement_dtc_us_ft": dict(TIGHT_CEMENT_DTC_US_FT),
            "brent_subarkose_host": dict(BRENT_SUBARKOSE_HOST_DEFAULTS),
        },
        "physical_bounds": {k: dict(v) for k, v in PHYSICAL_BOUNDS.items()},
        "citations": dict(CITATIONS),
    }


__all__ = [
    "CONSTANTS_SCHEMA_VERSION",
    "M_PER_FT",
    "FT_PER_M",
    "PSI_TO_MPA",
    "MPA_TO_PSI",
    "BAR_TO_PSI",
    "PPG_PER_GCC",
    "LEVERETT_J_CONST",
    "NM2_PER_MD",
    "ARPS_OFFSET_C",
    "ARPS_OFFSET_F",
    "GEN9_RW_INTERCEPT",
    "GEN9_RW_COEFF",
    "GEN9_RW_EXP",
    "GEN9_REF_TEMP_F",
    "MIN_SALINITY_PPM",
    "DEFAULT_SURFACE_TEMP_C",
    "DEFAULT_SURFACE_TEMP_F",
    "DEFAULT_SEABED_TEMP_C",
    "DEFAULT_GEOTHERMAL_GRADIENT_C_PER_KM",
    "DEFAULT_GEOTHERMAL_GRADIENT_F_PER_100FT",
    "TEMP_CLAMP_MIN_C",
    "TEMP_CLAMP_MAX_C",
    "SEAWATER_PSI_PER_FT",
    "BRINE_PSI_PER_FT",
    "DEFAULT_MUD_WEIGHT_PPG",
    "MUD_TYPES",
    "DEFAULT_ARCHIE_A",
    "DEFAULT_ARCHIE_M",
    "DEFAULT_ARCHIE_N",
    "DEFAULT_WATER_SALINITY_PPM",
    "TIGHT_ROCK_PHI_THRESHOLD",
    "SW_CLIP_MIN",
    "SW_CLIP_MAX",
    "RESSUM_CUTOFFS",
    "HC_GAS_RHO_THRESHOLD_GCC",
    "HC_GAS_HI_SLOPE",
    "HC_OIL_HI_OFFSET",
    "HC_OIL_HI_CAP",
    "DEFAULT_RHO_WATER_GCC",
    "DEFAULT_RHO_HC_GCC",
    "MINERAL_MATRIX_DENSITIES_GCC",
    "SSC_ENDPOINTS",
    "TS_ENDPOINTS",
    "CARB_NEU_DEN_ENDPOINTS",
    "CARB_DEN_PEF_ENDPOINTS",
    "TIGHT_CEMENT_DTC_US_FT",
    "QUARTZ_MATRIX_RHOB_GCC",
    "QUARTZ_MATRIX_DTC_US_FT",
    "KFELD_MATRIX_RHOB_GCC",
    "KFELD_MATRIX_DTC_US_FT",
    "BRENT_SUBARKOSE_HOST_DEFAULTS",
    "PHYSICAL_BOUNDS",
    "CITATIONS",
    "get_constants_payload",
]
