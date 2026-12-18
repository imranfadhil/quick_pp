"""Modular v1 Simulator Deck Compiler Gate & SCAL Validation Router."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter
from pydantic import BaseModel, Field

from quick_pp.core.errors import DeckValidationError
from quick_pp.deliverables.validators import validate_simulator_deck_ascii

router = APIRouter(prefix="/scal", tags=["SCAL & Simulator Deck v1"])


class DeckValidationRequest(BaseModel):
    """Request payload for GATE-11 post-formatting Eclipse/CMG ASCII deck validation."""

    deck_text: str = Field(
        ..., min_length=1, description="Rendered Eclipse/CMG ASCII deck text"
    )
    strict: bool = Field(
        False,
        description="If true, raises HTTP 422 RFC 7807 DeckValidationError when GATE-11 fails",
    )


@router.post(
    "/validate-deck-ascii",
    summary="Run GATE-11 Post-Formatting ASCII Simulator Deck Compiler Validation",
    operation_id="validate_simulator_deck_ascii_v1",
)
def validate_deck_ascii_v1(req: DeckValidationRequest) -> Dict[str, Any]:
    """Validate rendered Eclipse/CMG ``SWOF``/``SGOF``/``JFUNC`` ASCII deck syntax and bounds."""
    gate = validate_simulator_deck_ascii(req.deck_text)
    if req.strict and gate.status == "FAIL":
        raise DeckValidationError(
            gate.message,
            context={"code": gate.code, "metrics": gate.metrics},
        )
    return {
        "code": gate.code,
        "category": gate.category,
        "status": gate.status,
        "message": gate.message,
        "mitigation": gate.mitigation,
        "metrics": gate.metrics,
    }
