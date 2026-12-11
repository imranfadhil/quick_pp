"""Single-Source-of-Truth (SSOT) Porosity–Saturation Basis Contract for ``quick_pp``.

Petrophysical evaluations, rock typing, permeability transforms, saturation-height
functions, reservoir summaries, volumetrics, reports, and static/dynamic model
handover packages must honor a consistent, HCPV-conserved porosity–saturation basis:

* **Total basis (default):** ``PHIT`` paired with ``SWT`` (``poro_sat_basis="total"``).
* **Effective basis:** ``PHIE`` paired with ``SWE`` (``poro_sat_basis="effective"``).

Hydrocarbon pore volume is conserved identically across both contracts:
``PHIT * (1 - SWT) == PHIE * (1 - SWE)``.
Cross-basis mixing (``PHIE`` with ``SWT``, or ``PHIT`` with ``SWE``) is physically
invalid and explicitly rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Tuple

BasisKey = Literal["effective", "total"]
BasisLabel = Literal["EFFECTIVE", "TOTAL"]
PoroCurve = Literal["PHIE", "PHIT"]
SwCurve = Literal["SWE", "SWT"]
PseudoJPair = Literal["phie_swe", "phit_swt"]

# Global default contract across new projects and library helpers
DEFAULT_PORO_SAT_BASIS: BasisKey = "total"

_EFFECTIVE_ALIASES = frozenset(
    {
        "effective",
        "eff",
        "phie",
        "swe",
        "phie_swe",
        "phie-swe",
        "phie/swe",
    }
)
_TOTAL_ALIASES = frozenset(
    {
        "total",
        "tot",
        "phit",
        "swt",
        "phit_swt",
        "phit-swt",
        "phit/swt",
    }
)
_FORBIDDEN_MIXED_ALIASES = frozenset(
    {
        "phie_swt",
        "phie-swt",
        "phie/swt",
        "phit_swe",
        "phit-swe",
        "phit/swe",
    }
)


@dataclass(frozen=True)
class BasisContract:
    """Immutable specification of a valid HCPV-conserved porosity–saturation contract."""

    basis: BasisKey
    label: BasisLabel
    phi_col: PoroCurve
    sw_col: SwCurve
    other_phi_col: PoroCurve
    other_sw_col: SwCurve
    pseudo_j_pair: PseudoJPair
    display_label: str
    short_label: str
    banner: str
    core_drying_guidance: str
    scal_reconciliation_note: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "poro_sat_basis": self.basis,
            "label": self.label,
            "phi_col": self.phi_col,
            "sw_col": self.sw_col,
            "other_phi_col": self.other_phi_col,
            "other_sw_col": self.other_sw_col,
            "pseudo_j_pair": self.pseudo_j_pair,
            "display_label": self.display_label,
            "short_label": self.short_label,
            "banner": self.banner,
        }


TOTAL_BASIS = BasisContract(
    basis="total",
    label="TOTAL",
    phi_col="PHIT",
    sw_col="SWT",
    other_phi_col="PHIE",
    other_sw_col="SWE",
    pseudo_j_pair="phit_swt",
    display_label="Total (PHIT / SWT)",
    short_label="PHIT / SWT",
    banner=(
        "Standardized Basis: Total Porosity (PHIT / SWT) from CPI logs -> "
        "Static SHF/Ressum -> Dynamic SWOF/JFUNC."
    ),
    core_drying_guidance=(
        "Total basis (PHIT / SWT) matches oven-dried / Dean-Stark helium core porosity "
        "(includes clay-bound water pore volume)."
    ),
    scal_reconciliation_note=(
        "On Total basis (PHIT / SWT), verify lab SCAL Pc/Kr water saturations include "
        "clay-bound water (apply dean_stark_cbw_correction if lab data are on effective basis)."
    ),
)

EFFECTIVE_BASIS = BasisContract(
    basis="effective",
    label="EFFECTIVE",
    phi_col="PHIE",
    sw_col="SWE",
    other_phi_col="PHIT",
    other_sw_col="SWT",
    pseudo_j_pair="phie_swe",
    display_label="Effective (PHIE / SWE)",
    short_label="PHIE / SWE",
    banner=(
        "Standardized Basis: Effective Porosity (PHIE / SWE) from CPI logs -> "
        "Static SHF/Ressum -> Dynamic SWOF/JFUNC."
    ),
    core_drying_guidance=(
        "Effective basis (PHIE / SWE) matches humidity-dried core porosity "
        "(excludes clay-bound water; apply humidity_to_total_porosity if comparing to oven-dried plugs)."
    ),
    scal_reconciliation_note=(
        "On Effective basis (PHIE / SWE), lab Pc/Kr measurements exclude clay-bound water "
        "and align directly with PHIE/SWE."
    ),
)


def parse_explicit_basis(value: Optional[str]) -> Optional[BasisKey]:
    """Parse an explicitly requested basis string into ``'total'`` or ``'effective'``.

    Args:
        value (str or None): Basis alias (e.g. ``'total'``, ``'phit'``, ``'effective'``, ``'phie'``,
            or ``'auto'``).

    Returns:
        BasisKey or None: ``'total'``, ``'effective'``, or ``None`` for ``None``/empty/``'auto'``.

    Raises:
        ValueError: For invalid values or forbidden mixed pairs (e.g. ``'phie_swt'``).
    """
    if value is None:
        return None
    norm = str(value).strip().lower()
    if not norm or norm == "auto":
        return None
    if norm in _FORBIDDEN_MIXED_ALIASES:
        raise ValueError(
            f"Invalid cross-basis pairing '{value}'. Use 'total' (PHIT/SWT) or 'effective' (PHIE/SWE); "
            "never mix PHIE with SWT or PHIT with SWE."
        )
    if norm in _TOTAL_ALIASES:
        return "total"
    if norm in _EFFECTIVE_ALIASES:
        return "effective"
    raise ValueError(
        f"Unrecognized porosity-saturation basis '{value}'. "
        "Expected 'total' (PHIT/SWT) or 'effective' (PHIE/SWE)."
    )


def normalize_basis(
    value: Optional[str],
    default: BasisKey = DEFAULT_PORO_SAT_BASIS,
    *,
    strict: bool = False,
) -> BasisKey:
    """Normalize a basis value to ``'total'`` or ``'effective'``.

    When ``strict=False`` (default), unknown non-mixed strings fall back to ``default``;
    forbidden mixed pairs (e.g. ``'phie_swt'``) always raise ``ValueError``.
    When ``strict=True``, any unrecognized value raises ``ValueError``.

    Args:
        value (str or None): Candidate basis label.
        default (BasisKey, optional): Fallback basis when ``value`` is unset or ``'auto'``.
            Defaults to ``DEFAULT_PORO_SAT_BASIS`` (``'total'``).
        strict (bool, optional): Raise ``ValueError`` on unrecognized values. Defaults to False.

    Returns:
        BasisKey: Normalized ``'total'`` or ``'effective'``.
    """
    if value is None:
        return default
    norm = str(value).strip().lower()
    if not norm or norm == "auto":
        return default
    if norm in _FORBIDDEN_MIXED_ALIASES:
        raise ValueError(
            f"Invalid cross-basis pairing '{value}'. Use 'total' (PHIT/SWT) or 'effective' (PHIE/SWE)."
        )
    if norm in _TOTAL_ALIASES:
        return "total"
    if norm in _EFFECTIVE_ALIASES:
        return "effective"
    if strict:
        raise ValueError(
            f"Unrecognized porosity-saturation basis '{value}'. "
            "Expected 'total' (PHIT/SWT) or 'effective' (PHIE/SWE)."
        )
    return default


def get_basis_contract(
    value: Optional[str] = None,
    default: BasisKey = DEFAULT_PORO_SAT_BASIS,
) -> BasisContract:
    """Return the immutable ``BasisContract`` for ``value`` (defaulting to ``TOTAL_BASIS``).

    Args:
        value (str or None, optional): Basis alias or None.
        default (BasisKey, optional): Fallback basis. Defaults to ``DEFAULT_PORO_SAT_BASIS``.

    Returns:
        BasisContract: ``TOTAL_BASIS`` or ``EFFECTIVE_BASIS``.
    """
    key = normalize_basis(value, default=default)
    return TOTAL_BASIS if key == "total" else EFFECTIVE_BASIS


def basis_curve_names(
    value: Optional[str] = None,
    default: BasisKey = DEFAULT_PORO_SAT_BASIS,
) -> Tuple[PoroCurve, SwCurve]:
    """Return ``(porosity_mnemonic, sw_mnemonic)`` for the given basis.

    Args:
        value (str or None, optional): Basis alias or None.
        default (BasisKey, optional): Fallback basis. Defaults to ``DEFAULT_PORO_SAT_BASIS``.

    Returns:
        tuple[PoroCurve, SwCurve]: ``('PHIT', 'SWT')`` or ``('PHIE', 'SWE')``.
    """
    contract = get_basis_contract(value, default=default)
    return contract.phi_col, contract.sw_col


def native_saturation_basis(method: Optional[str]) -> BasisKey:
    """Return the native porosity/saturation basis of a resistivity saturation equation.

    * Simandoux & Indonesian natively evaluate on Effective porosity (``PHIE`` -> ``SWE``).
    * Archie, Waxman-Smits, Dual-Water & Juhasz natively evaluate on Total porosity (``PHIT`` -> ``SWT``).

    Args:
        method (str or None): Saturation method name.

    Returns:
        BasisKey: ``'effective'`` or ``'total'``.
    """
    m = str(method or "").strip().lower()
    return "effective" if m in ("simandoux", "indonesian") else "total"


def extract_project_basis(
    project_config: Optional[Dict[str, Any]],
    default: BasisKey = DEFAULT_PORO_SAT_BASIS,
) -> BasisKey:
    """Extract the canonical project-level ``poro_sat_basis`` from ``projects.config_data``.

    Precedence:
    1. Top-level ``project_config['poro_sat_basis']`` (canonical SSOT key).
    2. Legacy ``project_config['deliverables']['poro_sat_basis']`` (backward compatibility).
    3. ``default`` (``'total'``).

    Args:
        project_config (dict or None): Project ``config_data`` dictionary.
        default (BasisKey, optional): Fallback basis. Defaults to ``DEFAULT_PORO_SAT_BASIS``.

    Returns:
        BasisKey: Resolved ``'total'`` or ``'effective'``.
    """
    if isinstance(project_config, dict):
        top = parse_explicit_basis(project_config.get("poro_sat_basis"))
        if top is not None:
            return top
        deliv = project_config.get("deliverables")
        if isinstance(deliv, dict):
            legacy = parse_explicit_basis(deliv.get("poro_sat_basis"))
            if legacy is not None:
                return legacy
    return default


def resolve_basis_cutoffs(
    cut_offs: Dict[str, float],
    sat_basis: Optional[str] = None,
) -> Tuple[Dict[str, float], PoroCurve, SwCurve]:
    """Validate cut-off keys against ``sat_basis`` and return generic ``ressum`` cut-offs.

    Cut-offs must be keyed by the active basis curves (``PHIT``/``SWT`` for ``total``,
    or ``PHIE``/``SWE`` for ``effective``). Opposite-basis keys are rejected rather than
    silently reinterpreted because a ``PHIT`` cut-off is not interchangeable with a
    ``PHIE`` cut-off (and likewise ``SWT`` vs ``SWE``).

    Args:
        cut_offs (dict[str, float]): Cut-off thresholds keyed on the active basis.
        sat_basis (str or None, optional): Project or request basis. Defaults to ``'total'``.

    Returns:
        tuple[dict[str, float], PoroCurve, SwCurve]: ``(cutoffs_dict_for_ressum, phi_col, sw_col)``
        where ``cutoffs_dict_for_ressum`` uses the generic keys ``VSHALE``, ``PHIT``, ``SWT``
        (and optional ``PERM``) expected by :mod:`quick_pp.ressum`.
    """
    contract = get_basis_contract(sat_basis)
    upper = {str(k).upper(): float(v) for k, v in (cut_offs or {}).items()}
    opposite_keys = {contract.other_phi_col, contract.other_sw_col}
    bad = sorted(k for k in upper if k in opposite_keys)
    if bad:
        raise ValueError(
            f"cut_offs keys {bad} do not match sat_basis='{contract.basis}'. "
            f"cut_offs must be defined on the '{contract.basis}' basis with keys "
            f"VSHALE, {contract.phi_col}, {contract.sw_col}"
        )
    if contract.phi_col not in upper or contract.sw_col not in upper:
        raise ValueError(
            f"cut_offs must include '{contract.phi_col}' and '{contract.sw_col}' "
            f"for sat_basis='{contract.basis}'."
        )
    out: Dict[str, float] = {
        "VSHALE": upper.get("VSHALE", 0.4),
        "PHIT": upper[contract.phi_col],
        "SWT": upper[contract.sw_col],
    }
    if "PERM" in upper:
        out["PERM"] = upper["PERM"]
    return out, contract.phi_col, contract.sw_col
