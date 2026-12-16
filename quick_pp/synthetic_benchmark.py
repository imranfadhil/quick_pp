"""Deterministic 7-Zone Synthetic Golden Benchmark Well Generator.

Constructs a physically exact synthetic petrophysical well spanning seven
canonical subsurface edge cases so end-to-end pipeline verification can assert
exact ground-truth recovery and mass/volume conservation from raw LAS 2.0
ingest through Eclipse SWOF deck export:

  1. ``CLEAN_WET_SAND``       (2000–2020 m): 100% brine-bearing clean sand (Sw=1.0, phi=0.25)
  2. ``LIGHT_OIL_SAND``       (2020–2040 m): Clean light-oil reservoir (Sw=0.20, phi=0.24)
  3. ``GAS_CROSSOVER_SAND``   (2040–2055 m): Light gas sand with classic NPHI/RHOB crossover
  4. ``LAMINATED_THIN_BED``   (2055–2075 m): Thomas-Stieber laminated shaly sand (Vlam=0.40)
  5. ``TIGHT_ANHYDRITE``      (2075–2085 m): 0% porosity tight anhydrite streak (zero phantom pay)
  6. ``BARITE_WASHOUT``       (2085–2100 m): Caliper washout + barite mud PEF spike & RHOB drop
  7. ``UNLOGGED_SPLICE_GAP``  (2100–2135 m): ``-999.25`` LAS sentinels, 15 m unlogged run gap,
                                             and a duplicate casing-shoe splice depth
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GoldenWellBundle:
    """Container holding the synthetic well DataFrame, raw LAS 2.0 text, and ground truth."""

    df: pd.DataFrame
    las_text: str
    ground_truth: Dict[str, Dict[str, Any]]
    depth_step_m: float
    rw_ohm_m: float
    mud_weight_ppg: float


def generate_seven_zone_golden_well(
    depth_step_m: float = 0.25,
    rw_ohm_m: float = 0.05,
    rsh_ohm_m: float = 2.0,
    mud_weight_ppg: float = 14.5,
) -> GoldenWellBundle:
    """Generate the deterministic 7-zone synthetic golden benchmark well."""
    dz = float(depth_step_m)
    z_main = np.round(np.arange(2000.0, 2105.0, dz), 4)
    # 15 m unlogged run gap from 2105.0 to 2120.0 m, plus a duplicate splice row at 2120.0 m
    z_tail = np.round(np.arange(2120.0, 2135.0 + 1e-9, dz), 4)
    depths = np.concatenate([z_main, np.array([2120.0]), z_tail])
    n = len(depths)

    zones = np.empty(n, dtype=object)
    gr = np.zeros(n, dtype=float)
    rhob = np.zeros(n, dtype=float)
    nphi = np.zeros(n, dtype=float)
    rt = np.zeros(n, dtype=float)
    pef = np.zeros(n, dtype=float)
    dtc = np.zeros(n, dtype=float)
    cali = np.full(n, 8.5, dtype=float)
    bs = np.full(n, 8.5, dtype=float)
    drho = np.full(n, 0.01, dtype=float)

    true_phi = np.zeros(n, dtype=float)
    true_sw = np.ones(n, dtype=float)
    true_vsh = np.zeros(n, dtype=float)

    # Zone definitions
    for i, d in enumerate(depths):
        if d < 2020.0:
            # Zone 1: 100% water-bearing clean quartz sand (phi=0.25, Sw=1.0, Vsh=0)
            zones[i] = "CLEAN_WET_SAND"
            phi_i, sw_i, vsh_i = 0.25, 1.0, 0.0
            gr[i] = 20.0
            rhob[i] = 2.65 * (1.0 - phi_i) + 1.00 * phi_i  # 2.2375 g/cm3
            nphi[i] = phi_i
            rt[i] = rw_ohm_m / (phi_i**2 * sw_i**2)  # 0.80 ohm.m
            pef[i] = 1.81
            dtc[i] = 55.5 * (1.0 - phi_i) + 189.0 * phi_i
        elif d < 2040.0:
            # Zone 2: Clean light-oil reservoir (phi=0.24, Sw=0.20, Vsh=0.0)
            zones[i] = "LIGHT_OIL_SAND"
            phi_i, sw_i, vsh_i = 0.24, 0.20, 0.0
            gr[i] = 22.0
            rhob[i] = 2.65 * (1.0 - phi_i) + 0.85 * phi_i  # light oil filtrate
            nphi[i] = 0.23
            rt[i] = rw_ohm_m / (phi_i**2 * sw_i**2)  # 21.7014 ohm.m
            pef[i] = 1.85
            dtc[i] = 55.5 * (1.0 - phi_i) + 189.0 * phi_i
        elif d < 2055.0:
            # Zone 3: Gas crossover sand (phi=0.26, Sw=0.15; gas suppresses NPHI and RHOB)
            zones[i] = "GAS_CROSSOVER_SAND"
            phi_i, sw_i, vsh_i = 0.26, 0.15, 0.0
            gr[i] = 20.0
            rhob[i] = (
                2.65 * (1.0 - phi_i) + 0.25 * phi_i
            )  # strong density depression (2.026 g/cc)
            nphi[i] = (
                0.11  # strong neutron gas suppression (classic crossover: NPHI << PHID)
            )
            rt[i] = rw_ohm_m / (phi_i**2 * sw_i**2)  # 32.8731 ohm.m
            pef[i] = 1.80
            dtc[i] = 55.5 * (1.0 - phi_i) + 210.0 * phi_i
        elif d < 2075.0:
            # Zone 4: Thomas-Stieber laminated shaly sand (Vlam=0.40, phi_sd=0.30, phi_sh=0.08)
            # Bulk phi = 0.60*0.30 + 0.40*0.08 = 0.212; intrinsic sand Sw=0.25 -> Rt_sand = 8.889 ohm.m
            # Parallel conductivity: 1/Rt = 0.40/2.0 + 0.60/8.8889 => Rt = 3.7383 ohm.m
            zones[i] = "LAMINATED_THIN_BED"
            vlam = 0.40
            phi_sd, phi_sh = 0.30, 0.08
            phi_i = (1.0 - vlam) * phi_sd + vlam * phi_sh  # 0.212
            sw_sd = 0.25
            rt_sd = rw_ohm_m / (phi_sd**2 * sw_sd**2)
            rt_bulk = 1.0 / (vlam / rsh_ohm_m + (1.0 - vlam) / rt_sd)
            sw_i = (vlam * phi_sh + (1.0 - vlam) * phi_sd * sw_sd) / phi_i
            vsh_i = vlam
            gr[i] = 20.0 + vlam * 100.0  # 60 gAPI
            rhob[i] = 2.65 * (1.0 - phi_i) + 1.00 * phi_i
            nphi[i] = phi_i + 0.10 * vlam
            rt[i] = rt_bulk
            pef[i] = 2.45
            dtc[i] = 55.5 * (1.0 - phi_i) + 189.0 * phi_i + 8.0 * vlam
        elif d < 2085.0:
            # Zone 5: 0% porosity tight anhydrite/calcite streak -> strictly non-pay!
            zones[i] = "TIGHT_ANHYDRITE"
            phi_i, sw_i, vsh_i = 0.0, 1.0, 0.0
            gr[i] = 12.0
            rhob[i] = 2.98  # Anhydrite matrix density
            nphi[i] = 0.00
            rt[i] = 500.0
            pef[i] = 5.05
            dtc[i] = 50.0
        elif d < 2100.0:
            # Zone 6: Barite-weighted mud washout interval (CALI=13 in, PEF=18, washed RHOB=1.75)
            zones[i] = "BARITE_WASHOUT"
            phi_i, sw_i, vsh_i = 0.18, 0.80, 0.35
            gr[i] = 55.0
            rhob[i] = (
                1.75  # Severe pad standoff washout depression (true matrix+fluid ~2.35)
            )
            nphi[i] = 0.28
            rt[i] = 2.5
            pef[i] = 18.0  # Barite mud photoelectric spike (> 10 b/e-)
            dtc[i] = 80.0  # Intact sonic predictor for RHOB reconstruction
            cali[i] = 13.0  # +4.5 in washout
            drho[i] = 0.22
        else:
            # Zone 7: Clean oil sand below 15 m unlogged gap (plus sentinel nulls on first 4 rows)
            zones[i] = "UNLOGGED_SPLICE_GAP"
            phi_i, sw_i, vsh_i = 0.22, 0.25, 0.05
            gr[i] = 25.0
            rhob[i] = 2.65 * (1.0 - phi_i) + 0.90 * phi_i
            nphi[i] = 0.22
            rt[i] = rw_ohm_m / (phi_i**2 * sw_i**2)
            pef[i] = 1.90
            dtc[i] = 55.5 * (1.0 - phi_i) + 189.0 * phi_i

        true_phi[i] = phi_i
        true_sw[i] = sw_i
        true_vsh[i] = vsh_i

    # Inject -999.25 LAS sentinel nulls on 4 samples inside Zone 7 (2101.0–2101.75 m)
    sentinel_mask = (depths >= 2101.0) & (depths < 2102.0)
    rhob[sentinel_mask] = -999.25
    nphi[sentinel_mask] = -999.25
    rt[sentinel_mask] = -999.25

    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "ZONES": zones,
            "GR": gr,
            "RHOB": rhob,
            "NPHI": nphi,
            "RT": rt,
            "PEF": pef,
            "DTC": dtc,
            "CALI": cali,
            "BS": bs,
            "DRHO": drho,
            "TRUE_PHIT": true_phi,
            "TRUE_SWT": true_sw,
            "TRUE_VSH": true_vsh,
        }
    )

    las_text = _render_las2_text(df, null_val=-999.25, depth_step_m=dz)

    ground_truth = {
        "CLEAN_WET_SAND": {
            "top": 2000.0,
            "bottom": 2020.0,
            "phi": 0.25,
            "sw": 1.0,
            "vsh": 0.0,
            "is_pay": False,
        },
        "LIGHT_OIL_SAND": {
            "top": 2020.0,
            "bottom": 2040.0,
            "phi": 0.24,
            "sw": 0.20,
            "vsh": 0.0,
            "is_pay": True,
        },
        "GAS_CROSSOVER_SAND": {
            "top": 2040.0,
            "bottom": 2055.0,
            "phi": 0.26,
            "sw": 0.15,
            "vsh": 0.0,
            "is_pay": True,
        },
        "LAMINATED_THIN_BED": {
            "top": 2055.0,
            "bottom": 2075.0,
            "vlam": 0.40,
            "phi_sd": 0.30,
            "phi_sh": 0.08,
            "phi_bulk": 0.212,
        },
        "TIGHT_ANHYDRITE": {
            "top": 2075.0,
            "bottom": 2085.0,
            "phi": 0.0,
            "is_pay": False,
        },
        "BARITE_WASHOUT": {
            "top": 2085.0,
            "bottom": 2100.0,
            "badhole": True,
            "pef_invalid": True,
        },
        "UNLOGGED_SPLICE_GAP": {
            "top": 2100.0,
            "bottom": 2135.0,
            "unlogged_gap_m": 15.0,
            "duplicate_depth_m": 2120.0,
            "sentinel_null_rows": int(sentinel_mask.sum()),
            "logged_thickness_m": 20.0,  # 5 m (2100-2105) + 15 m (2120-2135), NOT 35 m!
        },
    }

    return GoldenWellBundle(
        df=df,
        las_text=las_text,
        ground_truth=ground_truth,
        depth_step_m=dz,
        rw_ohm_m=rw_ohm_m,
        mud_weight_ppg=mud_weight_ppg,
    )


def _render_las2_text(
    df: pd.DataFrame, *, null_val: float = -999.25, depth_step_m: float = 0.25
) -> str:
    cols = ["DEPTH", "GR", "RHOB", "NPHI", "RT", "PEF", "DTC", "CALI", "BS", "DRHO"]
    units = {
        "DEPTH": "M",
        "GR": "GAPI",
        "RHOB": "G/C3",
        "NPHI": "V/V",
        "RT": "OHMM",
        "PEF": "B/E",
        "DTC": "US/F",
        "CALI": "IN",
        "BS": "IN",
        "DRHO": "G/C3",
    }
    lines = [
        "~Version ---------------------------------------------------",
        " VERS.                 2.0 : CWLS LOG ASCII STANDARD - VERSION 2.0",
        " WRAP.                  NO : ONE LINE PER DEPTH STEP",
        "~Well ------------------------------------------------------",
        f" STRT.M         {df['DEPTH'].min():10.4f} : START DEPTH",
        f" STOP.M         {df['DEPTH'].max():10.4f} : STOP DEPTH",
        f" STEP.M         {depth_step_m:10.4f} : STEP",
        f" NULL.          {null_val:10.2f} : NULL VALUE",
        " WELL.    GOLDEN-7ZONE-001 : WELL NAME",
        "~Curve -----------------------------------------------------",
    ]
    for c in cols:
        lines.append(f" {c:<8s}.{units[c]:<6s}              : {c}")
    lines.append("~Ascii -----------------------------------------------------")
    for _, row in df[cols].iterrows():
        vals = " ".join(f"{float(row[c]):10.4f}" for c in cols)
        lines.append(vals)
    return "\n".join(lines) + "\n"
