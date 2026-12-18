"""Typed RFC 7807 Petrophysics Domain Error Hierarchy.

Replaces broad ``except Exception:`` swallows across API services with structured,
machine-readable domain errors serialized as ``application/problem+json``
(RFC 7807 / RFC 9457).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

PROBLEM_BASE_URI = "https://quick-pp.readthedocs.io/errors"


class PetrophysicsDomainError(Exception):
    """Base structured domain exception for petrophysical validation and execution errors."""

    error_code: str = "PETROPHYSICS_DOMAIN_ERROR"
    title: str = "Petrophysical Domain Error"
    status_code: int = 422

    def __init__(
        self,
        detail: str,
        *,
        error_code: Optional[str] = None,
        title: Optional[str] = None,
        status_code: Optional[int] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(detail)
        self.detail = str(detail)
        if error_code is not None:
            self.error_code = str(error_code)
        if title is not None:
            self.title = str(title)
        if status_code is not None:
            self.status_code = int(status_code)
        self.context: Dict[str, Any] = dict(context or {})

    def to_problem_json(self, instance: Optional[str] = None) -> Dict[str, Any]:
        """Serialize as an RFC 7807 Problem Details dictionary."""
        payload: Dict[str, Any] = {
            "type": f"{PROBLEM_BASE_URI}/{self.error_code.lower()}",
            "title": self.title,
            "status": self.status_code,
            "detail": self.detail,
            "error_code": self.error_code,
        }
        if instance:
            payload["instance"] = instance
        if self.context:
            payload["context"] = self.context
        return payload


class UnitConversionError(PetrophysicsDomainError):
    """Raised when a curve or parameter unit is unrecognized or dimensionally incompatible."""

    error_code = "UNRECOGNIZED_OR_INCOMPATIBLE_UNIT"
    title = "Unit Normalization Error"
    status_code = 422


class MissingDatumError(PetrophysicsDomainError):
    """Raised when TVDSS/datum-dependent physics lacks an explicit KB/DFE elevation datum."""

    error_code = "MISSING_TVDSS_DATUM"
    title = "Missing Well Elevation Datum (KB/DFE)"
    status_code = 422


class DepthAlignmentError(PetrophysicsDomainError):
    """Raised when core tie-points or depth warps invert or exceed stretch/squeeze limits."""

    error_code = "DEPTH_ALIGNMENT_VIOLATION"
    title = "Core or Curve Depth Alignment Error"
    status_code = 422


class CoreBasisMismatchError(PetrophysicsDomainError):
    """Raised when incompatible core stress or permeability bases (e.g., ambient vs. NOBP) are mixed."""

    error_code = "CORE_BASIS_MISMATCH"
    title = "Incompatible Core Stress or Permeability Basis"
    status_code = 422


class PhysicalBoundsError(PetrophysicsDomainError):
    """Raised when petrophysical parameters or input curves violate physical domain bounds."""

    error_code = "PHYSICAL_BOUNDS_VIOLATION"
    title = "Physical Parameter Bounds Exceeded"
    status_code = 422


class InsufficientDataError(PetrophysicsDomainError):
    """Raised when fewer valid log or core samples exist than required by a calculation."""

    error_code = "INSUFFICIENT_VALID_SAMPLES"
    title = "Insufficient Valid Log or Core Samples"
    status_code = 422


class ConvergenceError(PetrophysicsDomainError):
    """Raised when an iterative petrophysical or inversion solver fails to converge."""

    error_code = "SOLVER_CONVERGENCE_FAILURE"
    title = "Numerical Solver Failed to Converge"
    status_code = 500


class DeckValidationError(PetrophysicsDomainError):
    """Raised when rendered Eclipse/CMG ASCII simulator decks fail GATE-11 validation."""

    error_code = "SIMULATOR_DECK_VALIDATION_FAILED"
    title = "Simulator Deck Compiler Gate Failed"
    status_code = 422


class TenantAccessDeniedError(PetrophysicsDomainError):
    """Raised when a user lacks required project or well RBAC authorization."""

    error_code = "TENANT_ACCESS_DENIED"
    title = "Project or Well Access Denied"
    status_code = 403


__all__ = [
    "PROBLEM_BASE_URI",
    "PetrophysicsDomainError",
    "UnitConversionError",
    "MissingDatumError",
    "DepthAlignmentError",
    "CoreBasisMismatchError",
    "PhysicalBoundsError",
    "InsufficientDataError",
    "ConvergenceError",
    "DeckValidationError",
    "TenantAccessDeniedError",
]
