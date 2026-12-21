"""Energistics UoM Registry and deterministic boundary unit converter.

All LAS 2.0/3.0, DLIS, and CSV core/pressure ingest pipelines normalize inputs
at the boundary into canonical internal units:

    - length:            ``m``
    - porosity/fraction: ``v/v``
    - density:           ``g/cm3``
    - resistivity:       ``ohm.m``
    - permeability:      ``mD``
    - slowness:          ``us/ft``
    - temperature:       ``degC``
    - pressure:          ``psi``
    - salinity:          ``ppm_wt``
    - gas_concentration: ``ppm``

Unrecognized unit strings raise :class:`UnrecognizedUnitError` carrying
structured remediation metadata (``curve_name``, ``raw_unit``,
``expected_dimension``, ``canonical_unit``, ``suggested_units``) so API and UI
layers can prompt the analyst for an explicit unit mapping rather than silently
falling back to metres or magnitude heuristics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from quick_pp.constants import (
    BAR_TO_PSI,
    FT_PER_M,
    M_PER_FT,
    MPA_TO_PSI,
    PPG_PER_GCC,
    PSI_TO_MPA,
)

# ---------------------------------------------------------------------------
# Canonical Internal Units per Physical Dimension
# ---------------------------------------------------------------------------
CANONICAL_UNITS: Dict[str, str] = {
    "length": "m",
    "porosity": "v/v",
    "density": "g/cm3",
    "resistivity": "ohm.m",
    "permeability": "mD",
    "slowness": "us/ft",
    "temperature": "degC",
    "pressure": "psi",
    "salinity": "ppm_wt",
    "gas_concentration": "ppm",
    "caliper": "in",
    "gamma": "gAPI",
    "pef": "b/e",
    # Grain / pore-throat radius or diameter (e.g. Choo 2010 dominant grain radius r_g)
    "grain_size": "um",
}


class UnrecognizedUnitError(ValueError):
    """Raised when an input curve/column carries an unrecognized unit string."""

    def __init__(
        self,
        raw_unit: str,
        *,
        curve_name: str = "",
        expected_dimension: str = "",
        canonical_unit: str = "",
        suggested_units: Optional[List[str]] = None,
    ) -> None:
        self.raw_unit = str(raw_unit)
        self.curve_name = str(curve_name)
        self.expected_dimension = str(expected_dimension)
        self.canonical_unit = str(
            canonical_unit or CANONICAL_UNITS.get(expected_dimension, "")
        )
        self.suggested_units = list(suggested_units or [])
        label = f" for curve '{self.curve_name}'" if self.curve_name else ""
        dim = (
            f" (dimension '{self.expected_dimension}', canonical '{self.canonical_unit}')"
            if self.expected_dimension
            else ""
        )
        super().__init__(
            f"Unrecognized unit '{self.raw_unit}'{label}{dim}. "
            f"Map this unit explicitly before ingesting."
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_code": "UNRECOGNIZED_UNIT",
            "curve_name": self.curve_name,
            "raw_unit": self.raw_unit,
            "expected_dimension": self.expected_dimension,
            "canonical_unit": self.canonical_unit,
            "suggested_units": self.suggested_units,
            "message": str(self),
        }


@dataclass(frozen=True)
class UnitSpec:
    """Single unit definition mapping a normalized alias to canonical units."""

    canonical_symbol: str
    dimension: str
    to_canonical: Callable[[np.ndarray], np.ndarray]
    from_canonical: Callable[[np.ndarray], np.ndarray]
    linear_scale: Optional[float] = None
    aliases: Tuple[str, ...] = ()


def _scale(
    factor: float,
) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    def _to(x: np.ndarray) -> np.ndarray:
        return x * factor

    def _from(x: np.ndarray) -> np.ndarray:
        return x / factor

    return _to, _from


def _inverse_scale(
    numerator: float,
) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """Reciprocal conversion (e.g. conductivity mS/m -> resistivity ohm.m)."""

    def _inv(x: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.isfinite(x) & (x != 0.0), numerator / x, np.nan)

    return _inv, _inv


def _f_to_c(x: np.ndarray) -> np.ndarray:
    return (x - 32.0) * (5.0 / 9.0)


def _c_to_f(x: np.ndarray) -> np.ndarray:
    return x * (9.0 / 5.0) + 32.0


def _k_to_c(x: np.ndarray) -> np.ndarray:
    return x - 273.15


def _c_to_k(x: np.ndarray) -> np.ndarray:
    return x + 273.15


def _clean_symbol_key(raw: str) -> str:
    """Normalize a raw unit string for case/punctuation-insensitive lookup."""
    s = str(raw or "").strip()
    # Strip trailing period often appended in LAS 2.0 files (e.g. "M.", "FT.", "US/M.")
    s = re.sub(r"\.+$", "", s).strip()
    # Collapse internal whitespace and standardize unicode degree / micro / superscripts
    s = (
        s.replace("°", "deg")
        .replace("µ", "u")
        .replace("μ", "u")
        .replace("³", "3")
        .replace("²", "2")
        .replace("·", ".")
        .replace("−", "-")
    )
    s = re.sub(r"\s+", " ", s)
    return s.lower()


# ---------------------------------------------------------------------------
# Authoritative Energistics / CWLS LAS Unit Specifications
# ---------------------------------------------------------------------------
_UNIT_SPECS: Tuple[UnitSpec, ...] = (
    # --- Length (canonical: m) ---
    UnitSpec(
        "m",
        "length",
        *_scale(1.0),
        1.0,
        ("m", "meter", "meters", "metre", "metres", "mtr", "mtrs"),
    ),
    UnitSpec(
        "ft",
        "length",
        *_scale(M_PER_FT),
        M_PER_FT,
        ("ft", "f", "feet", "foot", "ft_us", "ftus"),
    ),
    UnitSpec("in", "length", *_scale(0.0254), 0.0254, ("in", "inch", "inches")),
    UnitSpec(
        "0.1 in",
        "length",
        *_scale(0.00254),
        0.00254,
        ("0.1 in", "0.1in", ".1in", ".1 in", "0.1_in"),
    ),
    UnitSpec(
        "cm",
        "length",
        *_scale(0.01),
        0.01,
        ("cm", "centimeter", "centimeters", "centimetre"),
    ),
    UnitSpec(
        "mm",
        "length",
        *_scale(0.001),
        0.001,
        ("mm", "millimeter", "millimeters", "millimetre"),
    ),
    UnitSpec("km", "length", *_scale(1000.0), 1000.0, ("km", "kilometer", "kilometre")),
    # --- Caliper / borehole diameter (canonical: in) ---
    UnitSpec("in", "caliper", *_scale(1.0), 1.0, ("in", "inch", "inches")),
    UnitSpec(
        "mm",
        "caliper",
        *_scale(1.0 / 25.4),
        1.0 / 25.4,
        ("mm", "millimeter", "millimetre"),
    ),
    UnitSpec(
        "cm",
        "caliper",
        *_scale(1.0 / 2.54),
        1.0 / 2.54,
        ("cm", "centimeter", "centimetre"),
    ),
    UnitSpec(
        "m", "caliper", *_scale(1.0 / 0.0254), 1.0 / 0.0254, ("m", "meter", "metre")
    ),
    # --- Porosity / volume fraction (canonical: v/v) ---
    UnitSpec(
        "v/v",
        "porosity",
        *_scale(1.0),
        1.0,
        (
            "v/v",
            "vv",
            "frac",
            "fraction",
            "dec",
            "decimal",
            "m3/m3",
            "ft3/ft3",
            "cf/cf",
            "l/l",
            "unitless",
            "1",
            "euc",
            "v/v_decimal",
        ),
    ),
    UnitSpec(
        "%",
        "porosity",
        *_scale(0.01),
        0.01,
        (
            "%",
            "pct",
            "percent",
            "pu",
            "p.u",
            "p.u.",
            "porosity unit",
            "porosity units",
            "%v/v",
            "v/v%",
        ),
    ),
    # --- Density (canonical: g/cm3) ---
    UnitSpec(
        "g/cm3",
        "density",
        *_scale(1.0),
        1.0,
        (
            "g/cm3",
            "g/cc",
            "g/c3",
            "gm/cc",
            "gm/cm3",
            "gm/c3",
            "g/cm^3",
            "gcc",
            "sg",
            "sp gr",
            "g/ml",
        ),
    ),
    UnitSpec(
        "kg/m3",
        "density",
        *_scale(0.001),
        0.001,
        ("kg/m3", "kgm3", "kg/m^3", "kg/cbm", "kg/m 3"),
    ),
    UnitSpec(
        "lb/gal",
        "density",
        *_scale(1.0 / PPG_PER_GCC),
        1.0 / PPG_PER_GCC,
        ("lb/gal", "ppg", "lbm/gal", "lb/galus"),
    ),
    UnitSpec(
        "lb/ft3",
        "density",
        *_scale(0.01601846337396014),
        0.01601846337396014,
        ("lb/ft3", "pcf", "lbm/ft3", "lb/cf"),
    ),
    # --- Resistivity (canonical: ohm.m) ---
    UnitSpec(
        "ohm.m",
        "resistivity",
        *_scale(1.0),
        1.0,
        (
            "ohm.m",
            "ohmm",
            "ohm-m",
            "ohm/m",
            "ohm m",
            "ohm.m2/m",
            "ohmm2/m",
            "ohm*m",
            "ohms",
            "ohm",
        ),
    ),
    UnitSpec(
        "mohm.m",
        "resistivity",
        *_scale(0.001),
        0.001,
        ("mohm.m", "mohmm", "milliohm.m"),
    ),
    UnitSpec(
        "mS/m",
        "resistivity",
        *_inverse_scale(1000.0),
        None,
        ("ms/m", "mmho/m", "mmho", "mmhos/m"),
    ),
    UnitSpec("S/m", "resistivity", *_inverse_scale(1.0), None, ("s/m", "mho/m", "mho")),
    # --- Permeability (canonical: mD) ---
    UnitSpec(
        "mD",
        "permeability",
        *_scale(1.0),
        1.0,
        ("md", "mdarcy", "millidarcy", "millidarcies"),
    ),
    UnitSpec("D", "permeability", *_scale(1000.0), 1000.0, ("d", "darcy", "darcies")),
    UnitSpec(
        "uD",
        "permeability",
        *_scale(0.001),
        0.001,
        ("ud", "microdarcy", "microdarcies"),
    ),
    UnitSpec(
        "nD", "permeability", *_scale(1e-6), 1e-6, ("nd", "nanodarcy", "nanodarcies")
    ),
    UnitSpec(
        "um2", "permeability", *_scale(1013.25), 1013.25, ("um2", "um^2", "micron2")
    ),
    UnitSpec("m2", "permeability", *_scale(1.01325e15), 1.01325e15, ("m2", "m^2")),
    # --- Sonic slowness (canonical: us/ft) ---
    UnitSpec(
        "us/ft",
        "slowness",
        *_scale(1.0),
        1.0,
        ("us/ft", "usec/ft", "us/f", "usec/f", "us/feet", "microsec/ft"),
    ),
    UnitSpec(
        "us/m",
        "slowness",
        *_scale(M_PER_FT),
        M_PER_FT,
        ("us/m", "usec/m", "us/meter", "us/metre", "microsec/m"),
    ),
    UnitSpec(
        "s/m", "slowness", *_scale(1e6 * M_PER_FT), 1e6 * M_PER_FT, ("s/m", "sec/m")
    ),
    UnitSpec(
        "ms/m", "slowness", *_scale(1e3 * M_PER_FT), 1e3 * M_PER_FT, ("ms/m", "msec/m")
    ),
    # --- Grain size (canonical: um) ---
    UnitSpec(
        "um",
        "grain_size",
        *_scale(1.0),
        1.0,
        ("um", "micron", "microns", "micrometer", "micrometre", "micrometers"),
    ),
    UnitSpec(
        "nm",
        "grain_size",
        *_scale(1e-3),
        1e-3,
        ("nm", "nanometer", "nanometre", "nanometers"),
    ),
    UnitSpec(
        "mm",
        "grain_size",
        *_scale(1e3),
        1e3,
        ("mm", "millimeter", "millimetre", "millimeters"),
    ),
    # --- Temperature (canonical: degC) ---
    UnitSpec(
        "degC",
        "temperature",
        *_scale(1.0),
        1.0,
        ("degc", "c", "deg c", "celsius", "deg_c"),
    ),
    UnitSpec(
        "degF",
        "temperature",
        _f_to_c,
        _c_to_f,
        None,
        ("degf", "f", "deg f", "fahrenheit", "deg_f"),
    ),
    UnitSpec("K", "temperature", _k_to_c, _c_to_k, None, ("k", "degk", "kelvin")),
    # --- Pressure (canonical: psi) ---
    UnitSpec("psi", "pressure", *_scale(1.0), 1.0, ("psi", "psia", "psig", "lbf/in2")),
    UnitSpec(
        "bar",
        "pressure",
        *_scale(BAR_TO_PSI),
        BAR_TO_PSI,
        ("bar", "bara", "barg", "bars"),
    ),
    UnitSpec("MPa", "pressure", *_scale(MPA_TO_PSI), MPA_TO_PSI, ("mpa", "megapascal")),
    UnitSpec(
        "kPa",
        "pressure",
        *_scale(MPA_TO_PSI * 1e-3),
        MPA_TO_PSI * 1e-3,
        ("kpa", "kilopascal"),
    ),
    UnitSpec(
        "Pa",
        "pressure",
        *_scale(MPA_TO_PSI * 1e-6),
        MPA_TO_PSI * 1e-6,
        ("pa", "pascal"),
    ),
    UnitSpec(
        "atm", "pressure", *_scale(14.6959487755), 14.6959487755, ("atm", "atmosphere")
    ),
    UnitSpec(
        "kg/cm2",
        "pressure",
        *_scale(14.2233433071),
        14.2233433071,
        ("kg/cm2", "kgf/cm2", "at"),
    ),
    # --- Salinity (canonical: ppm_wt) ---
    UnitSpec(
        "ppm_wt",
        "salinity",
        *_scale(1.0),
        1.0,
        ("ppm", "ppm_wt", "ppm wt", "mg/kg", "mg/l", "ppm nacl"),
    ),
    UnitSpec(
        "kppm",
        "salinity",
        *_scale(1000.0),
        1000.0,
        ("kppm", "k ppm", "g/l", "g/kg", "ppt"),
    ),
    UnitSpec(
        "wt%",
        "salinity",
        *_scale(10000.0),
        10000.0,
        ("wt%", "%", "pct", "percent", "%wt"),
    ),
    # --- Mud gas concentration (canonical: ppm) ---
    UnitSpec("ppm", "gas_concentration", *_scale(1.0), 1.0, ("ppm", "ppmv", "u/u")),
    UnitSpec(
        "%",
        "gas_concentration",
        *_scale(10000.0),
        10000.0,
        ("%", "pct", "percent", "vol%", "mol%", "%vol", "%mol"),
    ),
    UnitSpec(
        "v/v",
        "gas_concentration",
        *_scale(1000000.0),
        1000000.0,
        ("v/v", "frac", "mol/mol", "vol/vol"),
    ),
    # --- Gamma Ray (canonical: gAPI) ---
    UnitSpec("gAPI", "gamma", *_scale(1.0), 1.0, ("gapi", "api", "apiu", "gapiu")),
    # --- Photoelectric Factor (canonical: b/e) ---
    UnitSpec(
        "b/e",
        "pef",
        *_scale(1.0),
        1.0,
        ("b/e", "b/elec", "barns/e", "barns/electron", "pe", "pef"),
    ),
)

# Build fast lookup table: (dimension, cleaned_alias) -> UnitSpec
_DIM_ALIAS_LOOKUP: Dict[Tuple[str, str], UnitSpec] = {}
_DIM_SUGGESTIONS: Dict[str, List[str]] = {}
for _spec in _UNIT_SPECS:
    _DIM_SUGGESTIONS.setdefault(_spec.dimension, [])
    if _spec.canonical_symbol not in _DIM_SUGGESTIONS[_spec.dimension]:
        _DIM_SUGGESTIONS[_spec.dimension].append(_spec.canonical_symbol)
    for _alias in _spec.aliases:
        _DIM_ALIAS_LOOKUP[(_spec.dimension, _clean_symbol_key(_alias))] = _spec

# Canonical curve mnemonic -> physical dimension mapping
_MNEMONIC_DIMENSION_MAP: Dict[str, str] = {
    # Depth / length
    "DEPTH": "length",
    "DEPT": "length",
    "MD": "length",
    "TVD": "length",
    "TVDSS": "length",
    # Porosity / saturation / volume fractions
    "NPHI": "porosity",
    "PHIT": "porosity",
    "PHIE": "porosity",
    "PHID": "porosity",
    "PHIS": "porosity",
    "CPOR": "porosity",
    "CPORE": "porosity",
    "CORE_POR": "porosity",
    "SW": "porosity",
    "SWT": "porosity",
    "SWE": "porosity",
    "SXO": "porosity",
    "SXOT": "porosity",
    "VSHALE": "porosity",
    "VCLAY": "porosity",
    # Density
    "RHOB": "density",
    "RHOZ": "density",
    "DRHO": "density",
    "RHOM": "density",
    "RHO_G": "density",
    "GDEN": "density",
    # Resistivity
    "RT": "resistivity",
    "RM": "resistivity",
    "RS": "resistivity",
    "RXO": "resistivity",
    "ILD": "resistivity",
    "LLD": "resistivity",
    "MSFL": "resistivity",
    "RW": "resistivity",
    "RMF": "resistivity",
    # Permeability
    "PERM": "permeability",
    "CPERM": "permeability",
    "K": "permeability",
    "KLOG": "permeability",
    "KH": "permeability",
    "KV": "permeability",
    # Sonic slowness
    "DT": "slowness",
    "DTC": "slowness",
    "DTS": "slowness",
    # Temperature
    "TEMP": "temperature",
    "TEMP_C": "temperature",
    "BHT": "temperature",
    # Pressure
    "PRES": "pressure",
    "PRESSURE": "pressure",
    "PC": "pressure",
    # Salinity
    "SALINITY": "salinity",
    # Mud gas
    "TGAS": "gas_concentration",
    "C1": "gas_concentration",
    "C2": "gas_concentration",
    "C3": "gas_concentration",
    "IC4": "gas_concentration",
    "NC4": "gas_concentration",
    "C4": "gas_concentration",
    "IC5": "gas_concentration",
    "NC5": "gas_concentration",
    "C5": "gas_concentration",
    # Caliper / Bit size
    "CALI": "caliper",
    "BS": "caliper",
    # Gamma & PEF
    "GR": "gamma",
    "CGR": "gamma",
    "SGR": "gamma",
    "PEF": "pef",
}


def resolve_dimension_for_mnemonic(mnemonic: str) -> Optional[str]:
    """Return the canonical physical dimension for a standard curve mnemonic, if known."""
    base = re.sub(r"_\d+$", "", str(mnemonic or "").strip().upper())
    return _MNEMONIC_DIMENSION_MAP.get(base)


def normalize_unit_symbol(
    raw_unit: str,
    dimension: str,
    *,
    curve_name: str = "",
) -> UnitSpec:
    """Resolve ``raw_unit`` within ``dimension`` or raise :class:`UnrecognizedUnitError`."""
    key = _clean_symbol_key(raw_unit)
    spec = _DIM_ALIAS_LOOKUP.get((dimension, key))
    if spec is None:
        raise UnrecognizedUnitError(
            raw_unit=raw_unit,
            curve_name=curve_name,
            expected_dimension=dimension,
            canonical_unit=CANONICAL_UNITS.get(dimension, ""),
            suggested_units=_DIM_SUGGESTIONS.get(dimension, []),
        )
    return spec


def convert_unit(
    values: Any,
    from_unit: str,
    to_unit: str,
    dimension: str,
    *,
    curve_name: str = "",
) -> np.ndarray:
    """Convert ``values`` deterministically from ``from_unit`` to ``to_unit`` within ``dimension``."""
    src = normalize_unit_symbol(from_unit, dimension, curve_name=curve_name)
    dst = normalize_unit_symbol(to_unit, dimension, curve_name=curve_name)
    arr = np.asarray(values, dtype=np.float64)
    if src.canonical_symbol == dst.canonical_symbol:
        return arr.copy()
    canon = src.to_canonical(arr)
    return dst.from_canonical(canon)


def convert_values_to_canonical(
    values: Any,
    raw_unit: str,
    dimension: str,
    *,
    curve_name: str = "",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Convert ``values`` from ``raw_unit`` to the canonical internal unit of ``dimension``.

    Raises :class:`UnrecognizedUnitError` if ``raw_unit`` is empty or unrecognized.
    """
    spec = normalize_unit_symbol(raw_unit, dimension, curve_name=curve_name)
    arr = np.asarray(values, dtype=np.float64)
    canonical_unit = CANONICAL_UNITS[dimension]
    converted = spec.to_canonical(arr)
    changed = spec.canonical_symbol != canonical_unit
    meta = {
        "curve": curve_name,
        "dimension": dimension,
        "from_unit": spec.canonical_symbol,
        "raw_unit": str(raw_unit).strip(),
        "to_unit": canonical_unit,
        "converted": changed,
        "factor": spec.linear_scale,
        "badge": (
            f"{curve_name}: {spec.canonical_symbol} -> {canonical_unit}"
            if changed and curve_name
            else f"{spec.canonical_symbol} -> {canonical_unit}"
        ),
    }
    return converted, meta


def validate_unit_map(
    curve_units: Dict[str, str],
    *,
    require_declared_units: bool = False,
) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    """Validate a ``{curve_name: raw_unit}`` mapping against the Energistics UoM registry.

    Returns ``(normalized_units, issues)`` where each issue has the exact dict
    shape of :meth:`UnrecognizedUnitError.to_dict` so callers can either raise
    or return an interactive UI unit-mapping prompt.
    """
    normalized: Dict[str, str] = {}
    issues: List[Dict[str, Any]] = []
    for curve, raw_u in (curve_units or {}).items():
        dim = resolve_dimension_for_mnemonic(curve)
        u_clean = str(raw_u or "").strip()
        if dim is None:
            normalized[curve] = u_clean
            continue
        if not u_clean:
            if require_declared_units:
                err = UnrecognizedUnitError(
                    raw_unit="",
                    curve_name=curve,
                    expected_dimension=dim,
                    canonical_unit=CANONICAL_UNITS[dim],
                    suggested_units=_DIM_SUGGESTIONS.get(dim, []),
                )
                issues.append(err.to_dict())
            else:
                normalized[curve] = CANONICAL_UNITS[dim]
            continue
        try:
            spec = normalize_unit_symbol(u_clean, dim, curve_name=curve)
            normalized[curve] = spec.canonical_symbol
        except UnrecognizedUnitError as exc:
            issues.append(exc.to_dict())
    return normalized, issues


def get_uom_registry_payload() -> Dict[str, Any]:
    """Return a JSON-serializable view of the Energistics UoM registry for UI unit prompts."""
    dimensions: Dict[str, Dict[str, Any]] = {}
    for spec in _UNIT_SPECS:
        entry = dimensions.setdefault(
            spec.dimension,
            {
                "canonical_unit": CANONICAL_UNITS.get(
                    spec.dimension, spec.canonical_symbol
                ),
                "supported_units": [],
            },
        )
        entry["supported_units"].append(
            {
                "symbol": spec.canonical_symbol,
                "aliases": list(spec.aliases),
                "linear_scale_to_canonical": spec.linear_scale,
            }
        )
    return {
        "standard": "Energistics UoM / CWLS LAS 2.0 & 3.0",
        "canonical_units": dict(CANONICAL_UNITS),
        "dimensions": dimensions,
        "mnemonic_dimensions": dict(_MNEMONIC_DIMENSION_MAP),
    }


__all__ = [
    "CANONICAL_UNITS",
    "UnitSpec",
    "UnrecognizedUnitError",
    "resolve_dimension_for_mnemonic",
    "normalize_unit_symbol",
    "convert_unit",
    "convert_values_to_canonical",
    "validate_unit_map",
    "get_uom_registry_payload",
    "FT_PER_M",
    "M_PER_FT",
    "PSI_TO_MPA",
]
