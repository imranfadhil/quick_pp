"""Consistent unit-system and depth-sign conversions for Static & Dynamic deliverables.

Supports:
- ``FIELD`` (default): depth in ``ft``, pressure in ``psi``, gradient in ``psi/ft``,
  density in ``g/cc`` (and ``lb/ft3`` for simulator comments), permeability in ``mD``,
  flow capacity ``kh`` in ``mD.ft``, compressibility in ``1/psi``.
- ``METRIC``: depth in ``m``, pressure in ``bar``, gradient in ``bar/m``,
  density in ``kg/m3`` (and ``g/cc``), permeability in ``mD``,
  flow capacity ``kh`` in ``mD.m``, compressibility in ``1/bar``.
- ``TVDSS`` sign convention: ``positive_down`` (default, ``TVDSS = TVD - datum_elev``)
  or ``negative_down`` (Petrel structural elevation convention).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

FT_TO_M: float = 0.3048
M_TO_FT: float = 1.0 / FT_TO_M  # 3.280839895013123
PSI_TO_BAR: float = 0.06894757293168361
BAR_TO_PSI: float = 1.0 / PSI_TO_BAR  # 14.503773773020923
PSI_TO_KPA: float = 6.894757293168361
GCC_TO_PSI_PER_FT: float = 0.433527504
GCC_TO_BAR_PER_M: float = 0.0980665
GCC_TO_KGM3: float = 1000.0
GCC_TO_LBFT3: float = 62.427960576
LEVERETT_J_CONST_FIELD: float = 0.2166  # Pc[psi], k[mD], ift[dynes/cm]
LEVERETT_J_CONST_METRIC: float = LEVERETT_J_CONST_FIELD * BAR_TO_PSI  # ~3.141517

Numeric = Union[float, int, np.ndarray]


@dataclass(frozen=True)
class UnitSpec:
    """Normalized physical unit specification for static and dynamic exports."""

    unit_system: str = "FIELD"
    tvdss_sign: str = "positive_down"
    depth_unit: str = "ft"
    pressure_unit: str = "psi"
    gradient_unit: str = "psi/ft"
    density_unit: str = "g/cc"
    sim_density_unit: str = "lb/ft3"
    perm_unit: str = "mD"
    kh_unit: str = "mD.ft"
    compressibility_unit: str = "1/psi"
    ift_unit: str = "dynes/cm"
    jfunc_const: float = LEVERETT_J_CONST_FIELD

    def depth_scale_from(self, source_uom: Optional[str]) -> float:
        """Linear scale factor converting depths/thicknesses from ``source_uom`` to this unit system."""
        src = str(source_uom or "m").strip().lower()
        src_is_ft = src in ("ft", "feet", "foot", "f")
        if self.depth_unit == "ft":
            return 1.0 if src_is_ft else M_TO_FT
        return FT_TO_M if src_is_ft else 1.0

    def convert_depth(
        self, value: Optional[Numeric], source_uom: Optional[str] = "m"
    ) -> Optional[Numeric]:
        """Convert depth or thickness from ``source_uom`` into this unit system."""
        if value is None:
            return None
        scale = self.depth_scale_from(source_uom)
        if isinstance(value, np.ndarray):
            return value * scale
        val_f = float(value)
        return val_f * scale if np.isfinite(val_f) else val_f

    def format_tvdss(
        self, tvdss_positive_down: Optional[Numeric], source_uom: Optional[str] = "m"
    ) -> Optional[Numeric]:
        """Convert positive-down TVDSS into target unit system and apply ``tvdss_sign``."""
        converted = self.convert_depth(tvdss_positive_down, source_uom=source_uom)
        if converted is None:
            return None
        sign = -1.0 if self.tvdss_sign == "negative_down" else 1.0
        if isinstance(converted, np.ndarray):
            return converted * sign
        return float(converted) * sign

    def pressure_from_psi(self, pressure_psi: Optional[Numeric]) -> Optional[Numeric]:
        """Convert pressure from psi into target pressure unit (psi or bar)."""
        if pressure_psi is None:
            return None
        factor = PSI_TO_BAR if self.pressure_unit == "bar" else 1.0
        if isinstance(pressure_psi, np.ndarray):
            return pressure_psi * factor
        val_f = float(pressure_psi)
        return val_f * factor if np.isfinite(val_f) else val_f

    def pressure_to_psi(
        self, pressure_val: Optional[Numeric], source_unit: str = "psi"
    ) -> Optional[Numeric]:
        """Normalize pressure from psi, bar, or kPa to psi."""
        if pressure_val is None:
            return None
        u = str(source_unit or "psi").strip().lower()
        if u == "bar":
            factor = BAR_TO_PSI
        elif u == "kpa":
            factor = 1.0 / PSI_TO_KPA
        else:
            factor = 1.0
        if isinstance(pressure_val, np.ndarray):
            return pressure_val * factor
        val_f = float(pressure_val)
        return val_f * factor if np.isfinite(val_f) else val_f

    def gradient_from_psi_per_ft(self, grad_psi_ft: Optional[float]) -> Optional[float]:
        """Convert pressure gradient from psi/ft into target gradient unit (psi/ft or bar/m)."""
        if grad_psi_ft is None:
            return None
        val_f = float(grad_psi_ft)
        if not np.isfinite(val_f):
            return None
        if self.gradient_unit == "bar/m":
            return val_f * (PSI_TO_BAR / FT_TO_M)
        return val_f

    def gradient_from_psi_per_m(self, grad_psi_m: Optional[float]) -> Optional[float]:
        """Convert pressure gradient from psi/m into target gradient unit (psi/ft or bar/m)."""
        if grad_psi_m is None:
            return None
        val_f = float(grad_psi_m)
        if not np.isfinite(val_f):
            return None
        if self.gradient_unit == "bar/m":
            return val_f * PSI_TO_BAR
        return val_f * FT_TO_M

    def gradient_from_density_gcc(
        self, density_gcc: Optional[float]
    ) -> Optional[float]:
        """Compute hydrostatic pressure gradient in target units from fluid density in g/cc."""
        if density_gcc is None:
            return None
        rho = float(density_gcc)
        if not np.isfinite(rho):
            return None
        if self.gradient_unit == "bar/m":
            return rho * GCC_TO_BAR_PER_M
        return rho * GCC_TO_PSI_PER_FT

    def density_from_gcc(self, density_gcc: Optional[float]) -> Optional[float]:
        """Convert density from g/cc into target tabular density unit (g/cc for FIELD, kg/m3 for METRIC)."""
        if density_gcc is None:
            return None
        rho = float(density_gcc)
        if not np.isfinite(rho):
            return None
        if self.unit_system == "METRIC":
            return rho * GCC_TO_KGM3
        return rho

    def compressibility_from_inv_psi(
        self, cr_inv_psi: Optional[float]
    ) -> Optional[float]:
        """Convert pore-volume compressibility from 1/psi to 1/psi (FIELD) or 1/bar (METRIC)."""
        if cr_inv_psi is None:
            return None
        val = float(cr_inv_psi)
        if not np.isfinite(val):
            return None
        if self.compressibility_unit == "1/bar":
            return val * BAR_TO_PSI
        return val

    def eclipse_header_comment(self) -> str:
        """Return standardized Eclipse/Intersect unit header comment."""
        return (
            f"-- UNIT SYSTEM: {self.unit_system} "
            f"(Depth: {self.depth_unit}, Pressure/Pc: {self.pressure_unit}, "
            f"Gradient: {self.gradient_unit}, Perm: {self.perm_unit}, "
            f"Compressibility: {self.compressibility_unit}, "
            f"TVDSS Sign: {self.tvdss_sign})"
        )


def get_unit_spec(
    unit_system: str = "FIELD",
    tvdss_sign: str = "positive_down",
) -> UnitSpec:
    """Build a normalized :class:`UnitSpec` for ``FIELD`` (default) or ``METRIC``."""
    sys_norm = str(unit_system or "FIELD").strip().upper()
    sign_norm = str(tvdss_sign or "positive_down").strip().lower()
    if sign_norm not in ("positive_down", "negative_down"):
        sign_norm = "positive_down"

    if sys_norm == "METRIC":
        return UnitSpec(
            unit_system="METRIC",
            tvdss_sign=sign_norm,
            depth_unit="m",
            pressure_unit="bar",
            gradient_unit="bar/m",
            density_unit="kg/m3",
            sim_density_unit="kg/m3",
            perm_unit="mD",
            kh_unit="mD.m",
            compressibility_unit="1/bar",
            ift_unit="mN/m",
            jfunc_const=LEVERETT_J_CONST_METRIC,
        )
    return UnitSpec(
        unit_system="FIELD",
        tvdss_sign=sign_norm,
        depth_unit="ft",
        pressure_unit="psi",
        gradient_unit="psi/ft",
        density_unit="g/cc",
        sim_density_unit="lb/ft3",
        perm_unit="mD",
        kh_unit="mD.ft",
        compressibility_unit="1/psi",
        ift_unit="dynes/cm",
        jfunc_const=LEVERETT_J_CONST_FIELD,
    )
