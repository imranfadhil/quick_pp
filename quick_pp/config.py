"""
Centralized configuration for the quick_pp library.

This module defines the `Config` class, which serves as a namespace for
storing static configuration data used across various modules. This includes
default petrophysical parameters, rock physics model endpoints, and mappings.

Centralizing configuration here allows for easier management and modification
of default values without altering the core logic of the functions.
"""

from quick_pp.constants import CARB_DEN_PEF_ENDPOINTS as _CARB_DEN_PEF_ENDPOINTS
from quick_pp.constants import CARB_NEU_DEN_ENDPOINTS as _CARB_NEU_DEN_ENDPOINTS
from quick_pp.constants import LEVERETT_J_CONST as _LEVERETT_J_CONST
from quick_pp.constants import RESSUM_CUTOFFS as _RESSUM_CUTOFFS
from quick_pp.constants import SSC_ENDPOINTS as _SSC_ENDPOINTS
from quick_pp.constants import TS_ENDPOINTS as _TS_ENDPOINTS


class Config:
    """A class to hold static configuration data for the quick_pp library."""

    # Leverett J-function unit-conversion constant for field units, so that J is dimensionless:
    #   J = LEVERETT_J_CONST * Pc[psi] / (sigma[dyne/cm] * |cos(theta)|) * sqrt(k[mD] / phi[frac])
    # Derived from 1 psi = 68947.57 dyne/cm^2 and sqrt(1 mD) = sqrt(9.869233e-12 cm^2) = 3.14157e-6 cm.
    # It already contains the RQI 0.0314 (sqrt(mD) -> um) factor; do NOT apply 0.0314 on top of it.
    LEVERETT_J_CONST = _LEVERETT_J_CONST

    # Default cutoffs for reservoir summary calculations
    RESSUM_CUTOFFS = dict(_RESSUM_CUTOFFS)

    # Defines properties for common well log variables, including names, units, and typical ranges.
    VARS = {
        "DEPTH": {"name": "Measured Depth", "unit": "m", "min": 0, "max": 10000},
        "TVD": {"name": "True Vertical Depth", "unit": "m", "min": 0, "max": 10000},
        "TVDSS": {
            "name": "True Vertical Depth Sub-Sea",
            "unit": "m",
            "min": -100,
            "max": 10000,
        },
        "CALI": {"name": "Caliper", "unit": "in", "min": 4, "max": 24},
        "BS": {"name": "Bit Size", "unit": "in", "min": 4, "max": 24},
        "DRHO": {"name": "Density Correction", "unit": "g/cc", "min": -0.5, "max": 0.5},
        "BADHOLE": {"name": "Badhole Flag", "unit": "unitless", "min": 0, "max": 1},
        "COAL_FLAG": {"name": "Coal Flag", "unit": "unitless", "min": 0, "max": 1},
        "COAL_FLAG_BASE": {
            "name": "Baseline Auto Coal Flag",
            "unit": "unitless",
            "min": 0,
            "max": 1,
        },
        "TIGHT_FLAG": {
            "name": "Tight / Cement Streak Flag",
            "unit": "unitless",
            "min": 0,
            "max": 1,
        },
        "TIGHT_FLAG_BASE": {
            "name": "Baseline Auto Tight / Cement Streak Flag",
            "unit": "unitless",
            "min": 0,
            "max": 1,
        },
        "CGR": {
            "name": "Computed (Uranium-Free) Gamma Ray",
            "unit": "GAPI",
            "min": 0,
            "max": 200,
        },
        "POTA": {"name": "Potassium Concentration", "unit": "%", "min": 0, "max": 20},
        "THOR": {"name": "Thorium Concentration", "unit": "ppm", "min": 0, "max": 100},
        "URAN": {"name": "Uranium Concentration", "unit": "ppm", "min": 0, "max": 100},
        "GR": {"name": "Gamma Ray", "unit": "GAPI", "min": 0, "max": 200},
        "GR_NORM": {
            "name": "Normalized Gamma Ray",
            "unit": "GAPI",
            "min": 0,
            "max": 200,
        },
        "GR_ENV_CORR": {
            "name": "Environmentally Corrected Gamma Ray",
            "unit": "GAPI",
            "min": 0,
            "max": 200,
        },
        "RT": {"name": "True Resistivity", "unit": "ohm.m", "min": 0.2, "max": 2000},
        "RM": {"name": "Medium Resistivity", "unit": "ohm.m", "min": 0.2, "max": 2000},
        "RS": {"name": "Shallow Resistivity", "unit": "ohm.m", "min": 0.2, "max": 2000},
        "RXO": {
            "name": "Flushed-Zone Resistivity",
            "unit": "ohm.m",
            "min": 0.2,
            "max": 2000,
        },
        "RXO_EST": {
            "name": "Inverted Flushed-Zone Resistivity",
            "unit": "ohm.m",
            "min": 0.2,
            "max": 2000,
        },
        "RT_ENV_CORR": {
            "name": "Environmentally Corrected Resistivity",
            "unit": "ohm.m",
            "min": 0,
            "max": 2000,
        },
        "NPHI": {"name": "Neutron Porosity", "unit": "v/v", "min": -0.05, "max": 1.0},
        "NPHI_NORM": {
            "name": "Normalized Neutron Porosity",
            "unit": "v/v",
            "min": -0.05,
            "max": 1.0,
        },
        "NPHI_ENV_CORR": {
            "name": "Environmentally Corrected Neutron Porosity",
            "unit": "v/v",
            "min": -0.05,
            "max": 1.0,
        },
        "RHOB": {"name": "Bulk Density", "unit": "g/cc", "min": 1.0, "max": 3.0},
        "RHOB_NORM": {
            "name": "Normalized Bulk Density",
            "unit": "g/cc",
            "min": 1.0,
            "max": 3.0,
        },
        "RHOB_ENV_CORR": {
            "name": "Environmentally Corrected Bulk Density",
            "unit": "g/cc",
            "min": 1.0,
            "max": 3.0,
        },
        "RHOB_DEN_CORR": {
            "name": "Density-Reconstructed Bulk Density",
            "unit": "g/cc",
            "min": 1.0,
            "max": 3.0,
        },
        "NPHI_NEU_CORR": {
            "name": "Badhole-Reconstructed Neutron Porosity",
            "unit": "v/v",
            "min": -0.05,
            "max": 0.65,
        },
        "GR_ENH": {
            "name": "Resolution-Enhanced Gamma Ray",
            "unit": "GAPI",
            "min": 0,
            "max": 300,
        },
        "NPHI_ENH": {
            "name": "Resolution-Enhanced Neutron Porosity",
            "unit": "v/v",
            "min": -0.05,
            "max": 0.65,
        },
        "RHOB_ENH": {
            "name": "Resolution-Enhanced Bulk Density",
            "unit": "g/cc",
            "min": 1.0,
            "max": 3.05,
        },
        "GR_RECON": {
            "name": "Forward-Reconstructed Gamma Ray",
            "unit": "GAPI",
            "min": 0,
            "max": 300,
        },
        "NPHI_RECON": {
            "name": "Forward-Reconstructed Neutron Porosity",
            "unit": "v/v",
            "min": -0.05,
            "max": 0.65,
        },
        "RHOB_RECON": {
            "name": "Forward-Reconstructed Bulk Density",
            "unit": "g/cc",
            "min": 1.0,
            "max": 3.05,
        },
        "DECONV_WEIGHT": {
            "name": "Deconvolution Borehole Reliability Weight",
            "unit": "unitless",
            "min": 0,
            "max": 1,
        },
        "NPHI_HC": {
            "name": "HC-Corrected Neutron Porosity",
            "unit": "v/v",
            "min": -0.05,
            "max": 1.0,
        },
        "RHOB_HC": {
            "name": "HC-Corrected Bulk Density",
            "unit": "g/cc",
            "min": 1.0,
            "max": 3.0,
        },
        "HC_FLAG": {"name": "Hydrocarbon Flag", "unit": "unitless", "min": 0, "max": 1},
        "GAS_FLAG": {"name": "Gas Flag", "unit": "unitless", "min": 0, "max": 1},
        "OIL_FLAG": {"name": "Oil Flag", "unit": "unitless", "min": 0, "max": 1},
        "UNC_FLAG": {
            "name": "Unconfirmed Hydrocarbon Flag",
            "unit": "unitless",
            "min": 0,
            "max": 1,
        },
        "VOIL": {"name": "Bulk Volume Oil", "unit": "v/v", "min": 0, "max": 0.5},
        "VGAS": {"name": "Bulk Volume Gas", "unit": "v/v", "min": 0, "max": 0.5},
        "VUNC": {
            "name": "Bulk Volume Unconfirmed Hydrocarbon",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "RHO_HC": {
            "name": "Apparent Hydrocarbon Density",
            "unit": "g/cc",
            "min": 0.0,
            "max": 1.5,
        },
        "TGAS": {"name": "Total Mud Gas", "unit": "ppm", "min": 0, "max": 1000000},
        "C1": {"name": "Methane (C1)", "unit": "ppm", "min": 0, "max": 1000000},
        "C2": {"name": "Ethane (C2)", "unit": "ppm", "min": 0, "max": 500000},
        "C3": {"name": "Propane (C3)", "unit": "ppm", "min": 0, "max": 200000},
        "IC4": {"name": "Iso-Butane (iC4)", "unit": "ppm", "min": 0, "max": 100000},
        "NC4": {"name": "Normal Butane (nC4)", "unit": "ppm", "min": 0, "max": 100000},
        "C4": {"name": "Total Butanes (C4)", "unit": "ppm", "min": 0, "max": 200000},
        "IC5": {"name": "Iso-Pentane (iC5)", "unit": "ppm", "min": 0, "max": 100000},
        "NC5": {"name": "Normal Pentane (nC5)", "unit": "ppm", "min": 0, "max": 100000},
        "C5": {"name": "Total Pentanes (C5)", "unit": "ppm", "min": 0, "max": 200000},
        "GAS_WH": {
            "name": "Haworth Gas Wetness Ratio (Wh)",
            "unit": "%",
            "min": 0,
            "max": 100,
        },
        "GAS_BH": {
            "name": "Haworth Gas Balance Ratio (Bh)",
            "unit": "ratio",
            "min": 0.01,
            "max": 1000,
        },
        "GAS_CH": {
            "name": "Haworth Gas Character Ratio (Ch)",
            "unit": "ratio",
            "min": 0,
            "max": 10,
        },
        "GAS_GQR": {
            "name": "Gas Quality Ratio (GQR)",
            "unit": "ratio",
            "min": 0,
            "max": 3,
        },
        "GQ_FLAG": {
            "name": "Gas Quality QC Flag",
            "unit": "unitless",
            "min": 0,
            "max": 1,
        },
        "HC_TYPE_FLAG": {
            "name": "Haworth Hydrocarbon Type Flag",
            "unit": "unitless",
            "min": 0,
            "max": 6,
        },
        "GAS_C1_C2": {
            "name": "Pixler C1/C2 Ratio",
            "unit": "ratio",
            "min": 0.1,
            "max": 1000,
        },
        "GAS_C1_C3": {
            "name": "Pixler C1/C3 Ratio",
            "unit": "ratio",
            "min": 0.1,
            "max": 1000,
        },
        "PEF": {"name": "Photoelectric Factor", "unit": "b/e", "min": 0, "max": 10},
        "DTC": {
            "name": "Compressional Slowness",
            "unit": "us/ft",
            "min": 20,
            "max": 260,
        },
        "DTS": {"name": "Shear Slowness", "unit": "us/ft", "min": 20, "max": 260},
        "VSAND": {"name": "Sand Volume", "unit": "v/v", "min": 0, "max": 1},
        "VSILT": {"name": "Silt Volume", "unit": "v/v", "min": 0, "max": 1},
        "VCLAY": {"name": "Clay Volume", "unit": "v/v", "min": 0, "max": 1},
        "VSHALE": {"name": "Shale Volume", "unit": "v/v", "min": 0, "max": 1},
        "VSH_GR": {"name": "Gamma Ray Shale Volume", "unit": "v/v", "min": 0, "max": 1},
        "VDL": {
            "name": "Density-Neutron Separation (VDL)",
            "unit": "v/v",
            "min": -0.5,
            "max": 0.5,
        },
        "VCALC": {"name": "Calcite Volume", "unit": "v/v", "min": 0, "max": 1},
        "VDOLO": {"name": "Dolomite Volume", "unit": "v/v", "min": 0, "max": 1},
        "VKAOL": {"name": "Kaolinite Volume", "unit": "v/v", "min": 0, "max": 1},
        "VFELD": {"name": "Feldspar Volume", "unit": "v/v", "min": 0, "max": 1},
        "VANHY": {"name": "Anhydrite Volume", "unit": "v/v", "min": 0, "max": 1},
        "VGYPS": {"name": "Gypsum Volume", "unit": "v/v", "min": 0, "max": 1},
        "VHALI": {"name": "Halite Volume", "unit": "v/v", "min": 0, "max": 1},
        "VPYRI": {"name": "Pyrite Volume", "unit": "v/v", "min": 0, "max": 1},
        "VCOAL": {"name": "Coal Volume", "unit": "v/v", "min": 0, "max": 1},
        "VILLI": {"name": "Illite Volume", "unit": "v/v", "min": 0, "max": 1},
        "VSMEC": {"name": "Smectite Volume", "unit": "v/v", "min": 0, "max": 1},
        "VCHLO": {"name": "Chlorite Volume", "unit": "v/v", "min": 0, "max": 1},
        "VGLAUC": {"name": "Glauconite Volume", "unit": "v/v", "min": 0, "max": 1},
        "VMUSC": {"name": "Muscovite Volume", "unit": "v/v", "min": 0, "max": 1},
        "VBIOT": {"name": "Biotite Volume", "unit": "v/v", "min": 0, "max": 1},
        "VKFELD": {"name": "K-Feldspar Volume", "unit": "v/v", "min": 0, "max": 1},
        "VALBI": {"name": "Albite Volume", "unit": "v/v", "min": 0, "max": 1},
        "VSIDE": {"name": "Siderite Volume", "unit": "v/v", "min": 0, "max": 1},
        "VANKE": {"name": "Ankerite Volume", "unit": "v/v", "min": 0, "max": 1},
        "VKERO": {"name": "Kerogen Volume", "unit": "v/v", "min": 0, "max": 1},
        "SOURCE_ROCK_FLAG": {
            "name": "Organic-Rich Source Rock Flag",
            "unit": "unitless",
            "min": 0,
            "max": 1,
        },
        "NON_RES_FLAG": {
            "name": "Non-Reservoir Handover Flag",
            "unit": "unitless",
            "min": 0,
            "max": 1,
        },
        "PHIT_MOD": {
            "name": "Geomodel-Conditioned Total Porosity",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "PHIE_MOD": {
            "name": "Geomodel-Conditioned Effective Porosity",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "SWT_MOD": {
            "name": "Geomodel-Conditioned Total Water Saturation",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "SWE_MOD": {
            "name": "Geomodel-Conditioned Effective Water Saturation",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "PERM_MOD": {
            "name": "Geomodel-Conditioned Permeability",
            "unit": "mD",
            "min": 0.001,
            "max": 10000,
        },
        "RHOM": {"name": "Matrix Density", "unit": "g/cc", "min": 2.0, "max": 3.1},
        "PHIT": {"name": "Total Porosity", "unit": "v/v", "min": 0, "max": 0.5},
        "PHIE": {"name": "Effective Porosity", "unit": "v/v", "min": 0, "max": 0.5},
        "PHIS": {"name": "Sonic Porosity", "unit": "v/v", "min": 0, "max": 0.5},
        "PHI_VUG": {
            "name": "Secondary / Separate-Vug Porosity",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "PHIT_COMP": {
            "name": "Upscaled Composite Total Porosity",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "PHIE_COMP": {
            "name": "Upscaled Composite Effective Porosity",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "PHIT_P10": {
            "name": "Total Porosity P10 Realization",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "PHIT_P50": {
            "name": "Total Porosity P50 Realization",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "PHIT_P90": {
            "name": "Total Porosity P90 Realization",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "SWT": {
            "name": "Total Water Saturation",
            "vname": "Total Water Saturation",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "SWE": {
            "name": "Effective Water Saturation",
            "vname": "Effective Water Saturation",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "SWIRR": {
            "name": "Irreducible Water Saturation",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "SW_ARCHIE": {
            "name": "Archie Water Saturation",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "SW_WS": {
            "name": "Waxman-Smits Water Saturation",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "SHF": {
            "name": "Saturation Height Function Sw",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "SW_SHF": {
            "name": "Saturation Height Function Sw",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "SWT_P10": {
            "name": "Total Water Saturation P10 Realization",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "SWT_P50": {
            "name": "Total Water Saturation P50 Realization",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "SWT_P90": {
            "name": "Total Water Saturation P90 Realization",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "HAFWL": {
            "name": "Height Above Free Water Level",
            "unit": "m",
            "min": 0,
            "max": 1000,
        },
        "PC_RES": {
            "name": "Reservoir Capillary Pressure",
            "unit": "psi",
            "min": 0,
            "max": 1000,
        },
        "BVW": {"name": "Bulk Volume Water", "unit": "v/v", "min": 0, "max": 0.5},
        "BVHC": {
            "name": "Bulk Volume Hydrocarbon",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "BVHC_P10": {
            "name": "Bulk Volume Hydrocarbon P10 Realization",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "BVHC_P50": {
            "name": "Bulk Volume Hydrocarbon P50 Realization",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "BVHC_P90": {
            "name": "Bulk Volume Hydrocarbon P90 Realization",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "PERM": {"name": "Permeability", "unit": "mD", "min": 0.01, "max": 100000},
        "PERM_TRANS": {
            "name": "Rock-Typed Transform Permeability",
            "unit": "mD",
            "min": 0.01,
            "max": 100000,
        },
        "PERM_COMP": {
            "name": "Upscaled Composite Permeability",
            "unit": "mD",
            "min": 0.01,
            "max": 100000,
        },
        "PERM_P10": {
            "name": "Permeability P10 Realization",
            "unit": "mD",
            "min": 0.01,
            "max": 100000,
        },
        "PERM_P50": {
            "name": "Permeability P50 Realization",
            "unit": "mD",
            "min": 0.01,
            "max": 100000,
        },
        "PERM_P90": {
            "name": "Permeability P90 Realization",
            "unit": "mD",
            "min": 0.01,
            "max": 100000,
        },
        "CPORE": {"name": "Core Plug Porosity", "unit": "v/v", "min": 0, "max": 0.5},
        "CPERM": {
            "name": "Core Plug Permeability",
            "unit": "mD",
            "min": 0.01,
            "max": 100000,
        },
        "CPORE_AMB": {
            "name": "Ambient Uncorrected Core Porosity",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "CPERM_AIR": {
            "name": "Air Uncorrected Core Permeability",
            "unit": "mD",
            "min": 0.01,
            "max": 100000,
        },
        "FZI": {"name": "Flow Zone Indicator", "unit": "um", "min": 0.01, "max": 100},
        "RQI": {
            "name": "Reservoir Quality Index",
            "unit": "um",
            "min": 0.01,
            "max": 100,
        },
        "R35": {
            "name": "Winland R35 Pore Throat Radius",
            "unit": "um",
            "min": 0.01,
            "max": 100,
        },
        "RFN": {
            "name": "Lucia Rock Fabric Number",
            "unit": "unitless",
            "min": 0.5,
            "max": 4.0,
        },
        "GHE": {
            "name": "Global Hydraulic Element",
            "unit": "unitless",
            "min": 1,
            "max": 10,
        },
        "ROCK_FLAG": {
            "name": "Rock Type / Facies Flag",
            "unit": "unitless",
            "min": 0,
            "max": 10,
        },
        "ROCK_FLAG_CORE": {
            "name": "Core-Derived Discrete Rock Type Flag",
            "unit": "unitless",
            "min": 0,
            "max": 10,
        },
        "ROCK_FLAG_PRED": {
            "name": "ML-Predicted Continuous Rock Type Flag",
            "unit": "unitless",
            "min": 0,
            "max": 10,
        },
        "RES_FLAG": {
            "name": "Net Reservoir Flag",
            "unit": "unitless",
            "min": 0,
            "max": 1,
        },
        "PAY_FLAG": {"name": "Net Pay Flag", "unit": "unitless", "min": 0, "max": 1},
        "VSH_LAM": {
            "name": "Thomas-Stieber Laminated Shale",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "VSH_DIS": {
            "name": "Thomas-Stieber Dispersed Clay",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "VSH_DISP": {
            "name": "Thomas-Stieber Dispersed Clay",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "VSH_STR": {
            "name": "Thomas-Stieber Structural Shale",
            "unit": "v/v",
            "min": 0,
            "max": 1,
        },
        "PHIT_SAND": {
            "name": "Thomas-Stieber Sand Lamina Porosity",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "PHISAND_TS": {
            "name": "Thomas-Stieber Sand Lamina Porosity",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "PHIT_TS": {
            "name": "Thomas-Stieber Total Porosity",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "PHIE_TS": {
            "name": "Thomas-Stieber Effective Porosity",
            "unit": "v/v",
            "min": 0,
            "max": 0.5,
        },
        "RSAND_TS": {
            "name": "Hagiwara Sand Lamina Resistivity",
            "unit": "ohm.m",
            "min": 0.1,
            "max": 2000,
        },
        "ZONE_ID": {
            "name": "Numeric Formation Zone Index",
            "unit": "unitless",
            "min": 0,
            "max": 100,
        },
    }

    # Default endpoints for the Sand-Silt-Clay lithology model.
    SSC_ENDPOINTS = dict(_SSC_ENDPOINTS)

    # Default endpoints for the Thin-Beds lithology model.
    TS_ENDPOINTS = dict(_TS_ENDPOINTS)

    # Default endpoints for the Carbonate Neutron-Density crossplot model.
    CARB_NEU_DEN_ENDPOINTS = dict(_CARB_NEU_DEN_ENDPOINTS)

    # Default endpoints for the Carbonate Density-PEF crossplot model.
    CARB_DEN_PEF_ENDPOINTS = dict(_CARB_DEN_PEF_ENDPOINTS)

    # Typical log responses for various pure minerals.
    MINERALS_LOG_VALUE = {
        "QUARTZ": {
            "GR": 0.0,
            "NPHI": -0.02,
            "RHOB": 2.64,
            "DTC": 52.9,
            "PEF": 1.8,
            "POTA": 0.0,
            "THOR": 0.0,
            "URAN": 0.0,
        },
        "CALCITE": {
            "GR": 0.0,
            "NPHI": 0.0,
            "RHOB": 2.71,
            "DTC": 49.7,
            "PEF": 5.1,
            "POTA": 0.0,
            "THOR": 0.0,
            "URAN": 0.0,
        },
        "DOLOMITE": {
            "GR": 0.0,
            "NPHI": 0.01,
            "RHOB": 2.85,
            "DTC": 43.5,
            "PEF": 3.1,
            "POTA": 0.0,
            "THOR": 0.0,
            "URAN": 0.0,
        },
        "SHALE": {
            "GR": 150.0,
            "NPHI": 0.30,
            "RHOB": 2.7,
            "DTC": 120.0,
            "PEF": 3.5,
            "POTA": 3.5,
            "THOR": 12.0,
            "URAN": 4.0,
        },
        "KAOLINITE": {
            "GR": 35.0,
            "NPHI": 0.37,
            "RHOB": 2.41,
            "DTC": 143.0,
            "PEF": 1.8,
            "POTA": 0.2,
            "THOR": 25.0,
            "URAN": 2.0,
        },
        "FELDSPAR": {
            "GR": 150.0,
            "NPHI": 0.02,
            "RHOB": 2.56,
            "DTC": 70.0,
            "PEF": 3.1,
            "POTA": 10.0,
            "THOR": 1.0,
            "URAN": 1.0,
        },
        "ANHYDRITE": {
            "GR": 0.0,
            "NPHI": -0.02,
            "RHOB": 2.98,
            "DTC": 50.0,
            "PEF": 5.1,
            "POTA": 0.0,
            "THOR": 0.0,
            "URAN": 0.0,
        },
        "GYPSUM": {
            "GR": 0.0,
            "NPHI": 0.6,
            "RHOB": 2.35,
            "DTC": 52.0,
            "PEF": 4.0,
            "POTA": 0.0,
            "THOR": 0.0,
            "URAN": 0.0,
        },
        "HALITE": {
            "GR": 0.0,
            "NPHI": -0.03,
            "RHOB": 2.04,
            "DTC": 67.0,
            "PEF": 4.7,
            "POTA": 0.0,
            "THOR": 0.0,
            "URAN": 0.0,
        },
        "PYRITE": {
            "GR": 0.0,
            "NPHI": -0.02,
            "RHOB": 5.0,
            "DTC": 65.0,
            "PEF": 17.0,
            "POTA": 0.0,
            "THOR": 0.0,
            "URAN": 0.0,
        },
        "COAL": {
            "GR": 30.0,
            "NPHI": 0.50,
            "RHOB": 1.3,
            "DTC": 150.0,
            "PEF": 0.2,
            "POTA": 0.1,
            "THOR": 1.0,
            "URAN": 5.0,
        },
        "ILLITE": {
            "GR": 200.0,
            "NPHI": 0.25,
            "RHOB": 2.75,
            "DTC": 110.0,
            "PEF": 3.45,
            "POTA": 4.5,
            "THOR": 20.0,
            "URAN": 3.0,
        },
        "SMECTITE": {
            "GR": 80.0,
            "NPHI": 0.45,
            "RHOB": 2.15,
            "DTC": 140.0,
            "PEF": 2.0,
            "POTA": 0.5,
            "THOR": 15.0,
            "URAN": 2.0,
        },
        "CHLORITE": {
            "GR": 15.0,
            "NPHI": 0.32,
            "RHOB": 2.85,
            "DTC": 105.0,
            "PEF": 6.3,
            "POTA": 0.0,
            "THOR": 3.0,
            "URAN": 1.0,
        },
        "GLAUCONITE": {
            "GR": 220.0,
            "NPHI": 0.28,
            "RHOB": 2.85,
            "DTC": 95.0,
            "PEF": 5.8,
            "POTA": 5.0,
            "THOR": 6.5,
            "URAN": 4.0,
        },
        "MUSCOVITE": {
            "GR": 180.0,
            "NPHI": 0.02,
            "RHOB": 2.83,
            "DTC": 68.0,
            "PEF": 3.6,
            "POTA": 9.8,
            "THOR": 1.0,
            "URAN": 1.0,
        },
        "BIOTITE": {
            "GR": 180.0,
            "NPHI": 0.04,
            "RHOB": 3.09,
            "DTC": 70.0,
            "PEF": 8.0,
            "POTA": 8.5,
            "THOR": 5.0,
            "URAN": 1.0,
        },
        "KFELD": {
            "GR": 220.0,
            "NPHI": -0.02,
            "RHOB": 2.56,
            "DTC": 68.0,
            "PEF": 2.86,
            "POTA": 12.0,
            "THOR": 1.0,
            "URAN": 1.0,
        },
        "ALBITE": {
            "GR": 5.0,
            "NPHI": -0.01,
            "RHOB": 2.62,
            "DTC": 59.0,
            "PEF": 1.7,
            "POTA": 0.1,
            "THOR": 0.5,
            "URAN": 0.5,
        },
        "SIDERITE": {
            "GR": 0.0,
            "NPHI": 0.04,
            "RHOB": 3.96,
            "DTC": 43.5,
            "PEF": 14.7,
            "POTA": 0.0,
            "THOR": 0.0,
            "URAN": 0.0,
        },
        "ANKERITE": {
            "GR": 0.0,
            "NPHI": 0.02,
            "RHOB": 3.05,
            "DTC": 43.0,
            "PEF": 8.5,
            "POTA": 0.0,
            "THOR": 0.0,
            "URAN": 0.0,
        },
        "KEROGEN": {
            "GR": 0.0,
            "NPHI": 0.65,
            "RHOB": 1.20,
            "DTC": 180.0,
            "PEF": 0.2,
            "POTA": 0.0,
            "THOR": 0.0,
            "URAN": 15.0,
        },
    }

    # Maps mineral names to their corresponding volume curve mnemonics (e.g., QUARTZ -> VSAND).
    MINERALS_NAME_MAPPING = {
        "QUARTZ": "VSAND",
        "CALCITE": "VCALC",
        "DOLOMITE": "VDOLO",
        "SHALE": "VCLAY",
        "KAOLINITE": "VKAOL",
        "FELDSPAR": "VFELD",
        "ANHYDRITE": "VANHY",
        "GYPSUM": "VGYPS",
        "HALITE": "VHALI",
        "PYRITE": "VPYRI",
        "COAL": "VCOAL",
        "ILLITE": "VILLI",
        "SMECTITE": "VSMEC",
        "CHLORITE": "VCHLO",
        "GLAUCONITE": "VGLAUC",
        "MUSCOVITE": "VMUSC",
        "BIOTITE": "VBIOT",
        "KFELD": "VKFELD",
        "ALBITE": "VALBI",
        "SIDERITE": "VSIDE",
        "ANKERITE": "VANKE",
        "KEROGEN": "VKERO",
    }

    # Elastic and density properties for minerals and fluids used in geomechanics and rock physics.
    GEOMECHANICS_VALUE = {
        # Quartz
        "RHOB_QUARTZ": 2.65,
        "K_QUARTZ": 36.6,
        "G_QUARTZ": 45.0,
        # Shale
        "RHOB_SHALE": 2.7,
        "K_SHALE": 21.0,
        "G_SHALE": 7.0,
        # Calcite
        "RHOB_CALCITE": 2.71,
        "K_CALCITE": 75.0,
        "G_CALCITE": 30.0,
        # Dolomite
        "RHOB_DOLOMITE": 2.85,
        "K_DOLOMITE": 100.0,
        "G_DOLOMITE": 40.0,
        # Cement
        "RHOB_CEMENT": 2.65,
        "K_CEMENT": 37.0,
        "G_CEMENT": 45.0,
        # Brine
        "RHOB_BRINE": 1.0,
        "K_BRINE": 2.5,
        # Oil
        "RHOB_OIL": 0.8,
        "K_OIL": 1.5,
        # Gas
        "RHOB_GAS": 0.2,
        "K_GAS": 0.06,
    }

    # Vocabulary for the rule-based core description parser (quick_pp.core_description).
    # Each category maps a canonical term to the abbreviations and spellings used in lithological
    # descriptions. Matching is case-insensitive and whole-word; spaces and hyphens inside an alias
    # are optional ("sub ang" also matches "sub-ang"). GRAIN_SIZE is ordered fine -> coarse because
    # the order ranks size ranges ("m/f" -> "fine-medium"). DEGREE is shared by sorting, cementation
    # and induration ("mod std", "w cmtd", "w ind").
    CORE_DESCRIPTION_VOCAB = {
        "LITHOLOGY": {
            "sandstone": ["ss", "sst", "sandstone"],
            "siltstone": ["slt", "sltst", "siltstone"],
            "shale": ["sh", "shale"],
            "mudstone": ["mdst", "mudstone"],
            "claystone": ["clst", "claystone"],
            "limestone": ["ls", "lst", "limestone"],
            "dolomite": ["dol", "dolo", "dolomite", "dolostone"],
            "wackestone": ["wackestone"],
            "packstone": ["packstone"],
            "grainstone": ["grainstone"],
            "boundstone": ["boundstone"],
            "conglomerate": ["cgl", "cong", "conglomerate"],
            "anhydrite": ["anhy", "anhydrite"],
            "coal": ["coal"],
            "chert": ["chert"],
        },
        "GRAIN_SIZE": {
            "very fine": ["vf", "v f", "very fine"],
            "fine": ["f", "fine"],
            "medium": ["m", "med", "medium"],
            "coarse": ["c", "crs", "coarse"],
            "very coarse": ["vc", "v c", "very coarse"],
        },
        "DEGREE": {
            "very well": ["v w", "v well", "very well", "vw"],
            "well": ["w", "well"],
            "moderately well": ["mod well", "mod w", "moderately well"],
            "moderate": ["mod", "moderate", "moderately"],
            "poor": ["p", "poor", "poorly", "weak", "weakly", "wk"],
        },
        "ROUNDNESS": {
            "well rounded": ["w rnd", "well rounded"],
            "subrounded": ["sub rnd", "sub rounded", "subrounded"],
            "subangular": ["sub ang", "sub angular", "subangular"],
            "angular": ["ang", "angular"],
            "rounded": ["rnd", "rounded"],
        },
        "INDURATION_STATE": {
            "friable": ["friable"],
            "unconsolidated": ["unconsolidated", "uncons", "loose"],
        },
        "CEMENT_TYPE": {
            "calcite": ["calc", "calcite", "calcareous", "calcar"],
            "silica": ["silica", "siliceous", "silic", "qtz", "quartz"],
            "dolomite": ["dol", "dolomite", "dolomitic"],
            "iron oxide": ["fe", "ferr", "ferruginous", "fe oxide"],
            "siderite": ["sid", "siderite"],
            "pyrite": ["py", "pyrite", "pyritic"],
            "anhydrite": ["anhy", "anhydrite"],
        },
        "MATRIX": {
            "clay matrix": [
                "cly mx",
                "clay mx",
                "cly matrix",
                "clay matrix",
                "arg mx",
                "argillaceous matrix",
                "intstit cly",
                "intstit wh cly",
                "interstitial clay",
                "intergranular clay",
                "detrital clay",
            ],
            "silty matrix": ["silt mx", "silt matrix", "silty matrix"],
            "calcareous matrix": ["calc mx", "calc matrix", "calcareous matrix"],
        },
        "STRUCTURE": {
            "cross-laminated": [
                "x lam",
                "cross lam",
                "cross laminated",
                "cross laminae",
            ],
            "cross-bedded": ["x bed", "xbed", "x bedded", "cross bed", "cross bedded"],
            "laminated": ["lam", "laminae", "lamination", "laminations", "laminated"],
            "banded": ["band", "bands", "banded", "banding"],
            "bioturbated": ["bioturb", "bioturbated", "bioturbation"],
            "massive": ["massive", "structureless"],
            "rippled": ["ripple", "ripples", "rippled"],
            "lenticular": ["lens", "lenses", "lenticular"],
        },
        "ACCESSORY": {
            "mica": ["mica", "micaceous", "musc", "muscovite", "biotite"],
            "pyrite": ["py", "pyr", "pyrite", "pyritic"],
            "iron oxide": ["fe oxide", "fe ox", "iron oxide"],
            "glauconite": ["glauc", "glauconite", "glauconitic"],
            "carbonaceous material": [
                "carb",
                "carbonaceous",
                "coaly",
                "plant debris",
                "coal frags",
            ],
            "barite": ["baryt", "barytes", "barite", "baritic"],
            "siderite": ["sid", "siderite"],
            "calcareous": ["calc", "calcar", "calcareous", "calcite"],
            "shale clasts": ["sh clasts", "shale clasts", "mud clasts", "clay clasts"],
            "stylolites": ["stylolite", "stylolites"],
        },
        "COLOUR": {
            "buff": ["bf", "buff"],
            "yellow": ["y", "yellow"],
            "brown": ["brn", "brown"],
            "grey": ["gr", "gy", "grey", "gray"],
            "white": ["wh", "white"],
            "cream": ["crm", "cream"],
            "tan": ["tan"],
            "red": ["red"],
            "pink": ["pk", "pink"],
            "black": ["blk", "black"],
            "green": ["grn", "green"],
            "orange": ["orange"],
        },
        # A feature preceded by one of these in the same clause is minor and never defines the facies.
        "MINOR_QUALIFIERS": [
            "occ",
            "occasional",
            "occasionally",
            "rare",
            "trace",
            "tr",
            "little",
            "some",
            "few",
            "minor",
            "scattered",
            "sparse",
            "sl",
            "slightly",
        ],
    }

    # Phrases (case-insensitive, matched at a word start, so "fractur" also covers "fractures")
    # that flag a description instead of defining its lithology. The value is the flag name.
    CORE_SPECIAL_CASE_DESCRIPTIONS = {
        "no plug possible": "NO_PLUG_POSSIBLE",
        "fractur": "FRACTURED",
        "vug": "VUGGY",
        "preserved sample": "PRESERVED_SAMPLE",
        "rubble": "RUBBLE",
    }

    # Attribute thresholds used to turn parsed descriptions into facies-group features
    # (quick_pp.core_description.facies_features).
    CORE_FACIES_FEATURES = {
        # Lithology -> family. The facies group rules below match on the family.
        "LITHOLOGY_FAMILY": {
            "sandstone": "sandstone",
            "siltstone": "fine_clastic",
            "shale": "fine_clastic",
            "mudstone": "fine_clastic",
            "claystone": "fine_clastic",
            "limestone": "carbonate",
            "dolomite": "carbonate",
            "wackestone": "carbonate",
            "packstone": "carbonate",
            "grainstone": "carbonate",
            "boundstone": "carbonate",
            "conglomerate": "conglomerate",
            "coal": "other",
            "anhydrite": "other",
            "chert": "other",
        },
        # Grain-size class from the midpoint of the (range of) size(s), as an index into the
        # GRAIN_SIZE vocabulary order (very fine = 0, fine = 1, medium = 2, coarse = 3, very coarse = 4).
        # "fine-medium" has midpoint 1.5 so it is classed "medium"; below 1.5 is "fine".
        "GRAIN_CLASS_MIN": {"coarse": 2.5, "medium": 1.5},
        # Sorting that downgrades a clean sandstone by one grain class (poor sorting lowers permeability).
        "POOR_SORTING": ["poor"],
        # Laminae/bands/lenses carrying mica, carbonaceous material or clasts form permeability baffles.
        "HETEROLITHIC_STRUCTURES": ["laminated", "banded", "lenticular"],
        "HETEROLITHIC_ACCESSORIES": ["mica", "carbonaceous material", "shale clasts"],
        # Matrix types that fill pore space with fines / with carbonate.
        "ARGILLACEOUS_MATRIX": ["clay matrix", "silty matrix"],
        "CEMENTING_MATRIX": ["calcareous matrix"],
    }

    # Facies groups, ordered best -> worst reservoir quality (position = quality rank for groups with
    # ranked=True). A plug takes the WORST matching group, so the limiting factor controls quality:
    # a coarse sandstone with calcite cement is "Cemented sandstone", not "Clean coarse sandstone".
    # "when" keys match the features from CORE_FACIES_FEATURES: a list means any-of, a bool means equal.
    # Groups with ranked=False (carbonate, conglomerate, other) cannot be placed on the sandstone
    # quality ladder from a description alone, so they stay out of the quality ranking.
    CORE_FACIES_GROUPS = [
        {
            "name": "Clean coarse sandstone",
            "ranked": True,
            "when": {"family": ["sandstone"], "grain_class_eff": ["coarse"]},
        },
        {
            "name": "Clean medium sandstone",
            "ranked": True,
            "when": {
                "family": ["sandstone"],
                "grain_class_eff": ["medium", "unspecified"],
            },
        },
        {
            "name": "Clean fine sandstone",
            "ranked": True,
            "when": {"family": ["sandstone"], "grain_class_eff": ["fine"]},
        },
        {
            "name": "Laminated micaceous sandstone",
            "ranked": True,
            "when": {"family": ["sandstone"], "heterolithic": True},
        },
        {
            "name": "Argillaceous sandstone",
            "ranked": True,
            "when": {"family": ["sandstone"], "argillaceous": True},
        },
        {
            "name": "Cemented sandstone",
            "ranked": True,
            "when": {"family": ["sandstone"], "cemented": True},
        },
        {
            "name": "Siltstone and mudrock",
            "ranked": True,
            "when": {"family": ["fine_clastic"]},
        },
        {"name": "Carbonate", "ranked": False, "when": {"family": ["carbonate"]}},
        {
            "name": "Conglomerate",
            "ranked": False,
            "when": {"family": ["conglomerate"]},
        },
        {
            "name": "Other (coal, evaporite, chert)",
            "ranked": False,
            "when": {"family": ["other"]},
        },
    ]

    # Standard curve mnemonic aliasing dictionary mapping target quick_pp mnemonics
    # to common vendor / service company mnemonics (SLB, Halliburton, Baker Hughes, Weatherford).
    MNEMONIC_ALIASES = {
        "DEPTH": ["DEPT", "DEPTH", "MD", "TDEP", "DEPT:1", "DEPT_M", "DEPT_FT"],
        "GR": ["GR", "GAMMA", "CGR", "SGR", "GR_EDTC", "GR_ARC", "HCGR", "GRC", "GRD"],
        "RT": [
            "RT",
            "RD",
            "RDEP",
            "RDEEP",
            "RILD",
            "LLD",
            "AT90",
            "AF90",
            "HRLT",
            "RESD",
            "ILD",
            "RTRUE",
            "AHT90",
            "RES_DEEP",
        ],
        "RMED": [
            "RMED",
            "RILM",
            "LLM",
            "AT60",
            "AT30",
            "AHT60",
            "AHT30",
            "ILM",
            "RM",
            "RLA3",
            "RLA4",
            "RESM",
        ],
        "RSHA": [
            "RSHA",
            "RSHAL",
            "RS",
            "RLL3",
            "AT10",
            "AHT10",
            "AT20",
            "AHT20",
            "SFL",
            "LLS",
            "RLA1",
            "RESS",
        ],
        "RXO": [
            "RXO",
            "RXOZ",
            "MSFL",
            "RMLL",
            "MLL",
            "MCFL",
            "MICRO",
            "RFOC",
        ],
        "NPHI": [
            "NPHI",
            "TNPH",
            "NPOR",
            "CNCF",
            "CNL",
            "PHIN",
            "NPHI_LS",
            "NPUC",
        ],
        "RHOB": ["RHOB", "RHOZ", "DEN", "ZDEN", "BDEL", "RHO"],
        "DRHO": ["DRHO", "HDRA", "DCOR", "ZCOR"],
        "DTC": ["DTC", "DT", "DTCO", "AC", "DT4P", "DTCOMP"],
        "DTS": ["DTS", "DTSM", "DT4S", "DTSH"],
        "PEF": ["PEF", "PEFZ", "PE", "PEDN"],
        "CALI": ["CALI", "HCAL", "CAL", "CALX", "CALS"],
        "BS": ["BS", "BIT", "BITSIZE"],
        "SP": ["SP", "SSP"],
        "TGAS": ["TGAS", "TG", "TOTGAS", "TOTAL_GAS", "GAS_TOT", "TG_PPM"],
        "C1": ["C1", "METH", "METHANE", "CH4", "GAS_C1", "C1_PPM"],
        "C2": ["C2", "ETH", "ETHANE", "C2H6", "GAS_C2", "C2_PPM"],
        "C3": ["C3", "PROP", "PROPANE", "C3H8", "GAS_C3", "C3_PPM"],
        "IC4": ["IC4", "IBUT", "IBUTANE", "ISO_BUTANE", "IC4H10", "I_C4", "GAS_IC4"],
        "NC4": ["NC4", "NBUT", "NBUTANE", "N_BUTANE", "NC4H10", "N_C4", "GAS_NC4"],
        "C4": ["C4", "BUT", "BUTANE", "C4H10", "GAS_C4", "TOT_C4"],
        "IC5": ["IC5", "IPEN", "IPENTANE", "ISO_PENTANE", "IC5H12", "I_C5", "GAS_IC5"],
        "NC5": ["NC5", "NPEN", "NPENTANE", "N_PENTANE", "NC5H12", "N_C5", "GAS_NC5"],
        "C5": ["C5", "PENT", "PENTANE", "C5H12", "GAS_C5", "TOT_C5"],
        "CPORE": ["CPORE", "CPOR", "CORE_POR", "CORE_POROSITY", "POR_CORE"],
        "CPERM": [
            "CPERM",
            "CKHG",
            "CORE_PERM",
            "CORE_PERMEABILITY",
            "KLOGH",
            "PERM_CORE",
        ],
    }

    @staticmethod
    def resolve_mnemonic_alias(mnemonic: str) -> str:
        """Resolve a vendor curve mnemonic to its standard quick_pp mnemonic if known."""
        if not mnemonic:
            return ""
        clean = str(mnemonic).strip().upper()
        # Strip LAS duplicate suffix like :1 or _1 when checking aliases if exact doesn't match
        for target, aliases in Config.MNEMONIC_ALIASES.items():
            if clean == target or clean in aliases:
                return target
        base_clean = clean.split(":")[0].strip()
        for target, aliases in Config.MNEMONIC_ALIASES.items():
            if base_clean == target or base_clean in aliases:
                return target
        return clean

    # Canonical curve aliases dictionary for workflow-wide standardization
    CANONICAL_CURVE_ALIASES = {
        "DEPTH": ("DEPT", "DEPTH", "MD", "TDEP", "DEPT:1", "DEPT_M", "DEPT_FT"),
        "TVD": ("TVD", "DEPT_TVD", "DEPTH_TVD", "TVD_SCS", "TVDSCS"),
        "TVDSS": ("TVDSS", "DEPT_TVDSS", "DEPTH_TVDSS", "TVD_SS", "Z"),
        "GR": ("GR", "GAMMA", "CGR", "SGR", "GR_EDTC", "GR_ARC", "HCGR", "GRC", "GRD"),
        "CGR": ("CGR", "HCGR", "CGR_EDTC", "CGR_ARC", "GR_CGR", "ECGR", "KTH"),
        "POTA": ("POTA", "HFK", "K", "POT", "POTASSIUM", "POTA_EDTC", "FK", "K_WT"),
        "THOR": ("THOR", "HTHO", "TH", "THORIUM", "THOR_EDTC", "FTH"),
        "URAN": ("URAN", "HURA", "U", "URANIUM", "URAN_EDTC", "FU"),
        "RT": (
            "RT",
            "RD",
            "RDEP",
            "RDEEP",
            "LLD",
            "RILD",
            "RESD",
            "ILD",
            "AT90",
            "AF90",
            "HRLT",
            "HRLD",
            "RTRUE",
            "AHT90",
            "RES_DEEP",
            "RLA5",
        ),
        "RM": (
            "RM",
            "RMED",
            "RILM",
            "ILM",
            "LLM",
            "LL8",
            "M2R6",
            "AT60",
            "AT30",
            "AHT60",
            "AHT30",
            "RLA3",
            "RLA4",
            "RESM",
        ),
        "RS": (
            "RS",
            "RSHA",
            "RSHAL",
            "LLS",
            "SFL",
            "RLL3",
            "RLA1",
            "AT10",
            "AHT10",
            "AHT20",
            "AT20",
            "RESS",
        ),
        "RXO": (
            "RXO",
            "RXOZ",
            "MSFL",
            "RMLL",
            "MLL",
            "MCFL",
            "MICRO",
            "RFOC",
        ),
        "NPHI": (
            "NPHI",
            "TNPH",
            "NPOR",
            "CNCF",
            "CNL",
            "PHIN",
            "NPHI_LS",
            "NPUC",
        ),
        "RHOB": ("RHOB", "RHOZ", "DEN", "ZDEN", "BDEL", "RHO"),
        "DRHO": ("DRHO", "HDRA", "DCOR", "ZCOR", "RHOC"),
        "DTC": ("DTC", "DT", "DTCO", "AC", "DT4P", "DTCOMP"),
        "DTS": ("DTS", "DTSM", "DT4S", "DTSH"),
        "PEF": ("PEF", "PEFZ", "PE", "PEDN", "PEFA"),
        "CALI": ("CALI", "HCAL", "CAL", "CALX", "CALS"),
        "BS": ("BS", "BIT", "BITSIZE"),
        "SP": ("SP", "SSP"),
        "TGAS": ("TGAS", "TG", "TOTGAS", "TOTAL_GAS", "GAS_TOT"),
        "C1": ("C1", "METH", "METHANE", "CH4", "GAS_C1"),
        "C2": ("C2", "ETH", "ETHANE", "C2H6", "GAS_C2"),
        "C3": ("C3", "PROP", "PROPANE", "C3H8", "GAS_C3"),
        "IC4": ("IC4", "IBUT", "IBUTANE", "I_C4", "GAS_IC4"),
        "NC4": ("NC4", "NBUT", "NBUTANE", "N_C4", "GAS_NC4"),
        "C4": ("C4", "BUT", "BUTANE", "GAS_C4"),
        "IC5": ("IC5", "IPEN", "IPENTANE", "I_C5", "GAS_IC5"),
        "NC5": ("NC5", "NPEN", "NPENTANE", "N_C5", "GAS_NC5"),
        "C5": ("C5", "PENT", "PENTANE", "GAS_C5"),
        "CPORE": ("CPORE", "CPOR", "CORE_POR", "CORE_POROSITY", "POR_CORE"),
        "CPERM": (
            "CPERM",
            "CKHG",
            "CORE_PERM",
            "CORE_PERMEABILITY",
            "KLOGH",
            "PERM_CORE",
        ),
        "VCLAY": ("VCLAY", "VSH", "VSHALE", "VCL", "VSH_GR", "VSHA", "VWCL"),
        "VSHALE": ("VSHALE", "VCLAY", "VSH", "VCL", "VSH_GR", "VSHA", "VWCL"),
        "PHIT": ("PHIT", "PHIE", "POROSITY", "POR"),
        "PHIE": ("PHIE", "PHIT", "POROSITY", "POR"),
        "PERM": ("PERM", "PERM_TRANS", "KLOGH", "PERMEABILITY", "K", "K_LOG"),
        "SWT": ("SWT", "SWE", "SW", "SW_ARCHIE", "SW_SIMANDOUX", "SW_WS", "SHF"),
        "SWE": ("SWE", "SWT", "SW"),
        "ROCK_FLAG": ("ROCK_FLAG", "ROCK_FLAG_ML", "ROCK_FLAG_CUTOFF"),
        "PERM_TRANS": ("PERM_TRANS",),
        "SHF": ("SHF", "SW_SHF"),
        "GAS_FLAG": ("GAS_FLAG", "IS_GAS", "VGAS_FLAG"),
        "OIL_FLAG": ("OIL_FLAG", "IS_OIL", "VOIL_FLAG"),
        "UNC_FLAG": ("UNC_FLAG", "IS_UNC", "UNCONFIRMED_FLAG"),
        "VOIL": ("VOIL", "VOL_OIL", "BV_OIL"),
        "VGAS": ("VGAS", "VOL_GAS", "BV_GAS"),
        "VUNC": ("VUNC", "VOL_UNC", "BV_UNC"),
        "RHO_HC": ("RHO_HC", "RHOHC", "RHO_HYD"),
    }

    @staticmethod
    def canonicalize_dataframe(df):
        """Ensure canonical curve mnemonics exist on DataFrame by aliasing physical curves if absent."""
        if df is None or not hasattr(df, "columns") or df.empty:
            return df
        import pandas as pd

        col_map = {str(c).upper(): c for c in df.columns}
        for canon, aliases in Config.CANONICAL_CURVE_ALIASES.items():
            canon_upper = canon.upper()
            if canon_upper in col_map:
                existing_s = pd.to_numeric(df[col_map[canon_upper]], errors="coerce")
                if existing_s.notna().any():
                    if col_map[canon_upper] != canon:
                        df[canon] = existing_s
                        col_map[canon_upper] = canon
                    continue

            for alias in aliases:
                alias_upper = alias.upper()
                if alias_upper in col_map:
                    candidate_s = pd.to_numeric(
                        df[col_map[alias_upper]], errors="coerce"
                    )
                    if candidate_s.notna().any():
                        df[canon] = candidate_s
                        col_map[canon_upper] = canon
                        break
        return df

    @staticmethod
    def vars_units(data):
        """Return a dictionary of units for variables present in the DataFrame.

        Args:
            data (pd.DataFrame): The DataFrame whose columns will be checked.

        Returns:
            dict: A dictionary mapping variable names (mnemonics) to their units.
        """
        return {
            k: v["unit"]
            for k, v in Config.VARS.items()
            if k in data.columns and "unit" in v.keys()
        }

    @staticmethod
    def vars_descriptions(data):
        """Return a dictionary of descriptions for variables present in the DataFrame."""
        return {
            k: v.get("name") or v.get("vname") or k
            for k, v in Config.VARS.items()
            if k in data.columns
        }
