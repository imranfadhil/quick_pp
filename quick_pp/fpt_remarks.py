"""Remark-driven quality classification for formation pressure tests (MDT/RFT/RCI).

Service-company remarks such as "Dry Test", "Seal Failure" or "Supercharged" carry the
test outcome but were previously ignored by FPT QC. :func:`classify_fpt_remark` maps a
free-text remark (plus the measured pressure) to a test quality, with a human-readable
reason so the result can be reviewed.

Interpretation conventions:
    * ``TIGHT``: no formation pressure could be acquired (dry test, no flow, plugged probe).
      A non-positive / non-finite pressure is treated the same way.
    * ``LOST_SEAL``: seal failure / leak, pressure not representative of the formation.
    * ``SUPERCHARGED``: pressure elevated by mud-filtrate invasion.
    * ``EXCLUDED``: the remark states the test is invalid or unreliable.
    * Low permeability / mobility or "not stabilised" means a pressure *was* acquired but
      the build-up may not have stabilised. Quality stays ``VALID`` and the point is only
      flagged for review.

Provenance (``qc_source``): ``"remark"`` or ``"rule"`` are auto-applied and awaiting review,
``"manual"`` is a user decision that automatic QC must never overwrite.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional, Pattern, Tuple

QC_SOURCE_REMARK = "remark"
QC_SOURCE_RULE = "rule"
QC_SOURCE_MANUAL = "manual"
AUTO_QC_SOURCES = (QC_SOURCE_REMARK, QC_SOURCE_RULE)

# Higher number wins when several rules match one remark.
_SEVERITY = {
    "VALID": 0,
    "SUPERCHARGED": 1,
    "TIGHT": 2,
    "LOST_SEAL": 3,
    "EXCLUDED": 4,
}


@dataclass(frozen=True)
class RemarkRule:
    """One keyword rule. ``negatable`` rules are ignored when preceded by a negation."""

    quality: str
    label: str
    pattern: Pattern[str]
    negatable: bool = True


def _rule(quality: str, label: str, pattern: str, negatable: bool = True) -> RemarkRule:
    return RemarkRule(quality, label, re.compile(pattern), negatable)


# Remarks are normalised (lower-case, punctuation -> space) before matching.
DEFAULT_RULES: Tuple[RemarkRule, ...] = (
    # --- invalid / unreliable ---------------------------------------------------
    _rule(
        "EXCLUDED", "invalid test", r"\b(invalid|unreliable|erroneous|misrun|mis run)\b"
    ),
    _rule("EXCLUDED", "aborted test", r"\babort(ed|ing)?\b"),
    _rule("EXCLUDED", "bad test", r"\bbad\b|\bpoor (test|quality|data|pressure)\b"),
    # --- seal failure -----------------------------------------------------------
    _rule(
        "LOST_SEAL",
        "seal failure",
        r"\bseal (fail\w*|loss|lost|broke\w*|leak\w*)\b|\b(lost|loss of|failed) seal\b"
        r"|\bleak(ed|ing|age|s)?\b",
    ),
    _rule(
        "LOST_SEAL",
        "no seal",
        r"\bno seal\b(?!\s*(fail|loss|lost|leak))",
        negatable=False,
    ),
    # --- no pressure acquired -----------------------------------------------------
    _rule("TIGHT", "dry test", r"\bdry\b"),
    _rule("TIGHT", "tight", r"\btight\b"),
    _rule(
        "TIGHT", "no flow", r"\bno (flow|fluid|pressure|build ?up)\b", negatable=False
    ),
    _rule("TIGHT", "plugged probe", r"\b(plugged|plugging|blocked)\b"),
    # --- supercharging ------------------------------------------------------------
    _rule("SUPERCHARGED", "supercharged", r"\bsuper ?charg\w*|\bsuper ?chag\w*"),
    # --- review only: pressure acquired but may be unstable --------------------------
    _rule(
        "VALID",
        "low permeability / mobility (build-up may not be stabilised)",
        r"\blow (perm\w*|mobility|mob)\b|\bpoor (perm\w*|mobility)\b|\bslow build ?up\b"
        r"|\b(not|un|non) ?stabili[sz]ed\b|\bunstable\b|\bgauge (drift|problem|error)\w*\b",
    ),
)

_NEGATOR_WORDS = frozenset({"no", "not", "non", "without", "never", "nil", "nor"})
_NORMALISE = re.compile(r"[^a-z0-9]+")


def _normalise(text: str) -> str:
    return _NORMALISE.sub(" ", text.lower().replace("'", " ")).strip()


def _is_negated(norm: str, start: int) -> bool:
    """True when the word directly before the keyword negates it ("not supercharged",
    "no seal failure", "isn't tight"). Only the adjacent word counts, so a list such as
    "no flow, dry" still matches "dry"."""
    tokens = norm[:start].split()
    if not tokens:
        return False
    if tokens[-1] in _NEGATOR_WORDS:
        return True
    return (
        len(tokens) >= 2
        and tokens[-1] == "t"
        and tokens[-2] in ("isn", "wasn", "doesn", "didn")
    )


@dataclass
class RemarkQC:
    """Outcome of the automatic QC for one pressure test."""

    quality: str = "VALID"
    source: Optional[str] = None
    reason: str = ""
    matches: List[str] = field(default_factory=list)

    @property
    def flagged(self) -> bool:
        """True when automatic QC found something worth the user's attention."""
        return self.source in AUTO_QC_SOURCES


def _finite(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def classify_fpt_remark(
    remark: Any,
    pressure: Any = None,
    rules: Tuple[RemarkRule, ...] = DEFAULT_RULES,
) -> RemarkQC:
    """Classify a pressure test from its remark and measured pressure.

    A pressure that is missing or not positive is always ``TIGHT`` (no pressure acquired),
    independent of the remark. Otherwise the most severe matching remark rule wins.
    Returns a ``RemarkQC`` with ``source=None`` when nothing matched.

    Args:
        remark (Any): Free-text service-company remark string (or None/NaN).
        pressure (Any, optional): Measured formation pressure. Non-positive or non-finite
            values force ``TIGHT`` with ``source='rule'``.
        rules (tuple[RemarkRule, ...], optional): Keyword rule tuple. Defaults to ``DEFAULT_RULES``.

    Returns:
        RemarkQC: Classification containing ``quality``, ``source``, ``reason``, and ``matches``.
    """
    p = _finite(pressure)
    text = "" if remark is None else str(remark)
    if text.strip().lower() in ("nan", "none"):
        text = ""
    norm = _normalise(text)

    hits: List[RemarkRule] = []
    if norm:
        for r in rules:
            for m in r.pattern.finditer(norm):
                if r.negatable and _is_negated(norm, m.start()):
                    continue
                hits.append(r)
                break

    if pressure is not None and (p is None or p <= 0):
        reason = "Pressure <= 0 (no pressure acquired)" + (
            f"; remark: {text.strip()}" if text.strip() else ""
        )
        return RemarkQC("TIGHT", QC_SOURCE_RULE, reason, [h.label for h in hits])

    if not hits:
        return RemarkQC()

    best = max(hits, key=lambda h: _SEVERITY.get(h.quality, 0))
    labels = [h.label for h in hits]
    reason = f"Remark '{text.strip()}': {', '.join(dict.fromkeys(labels))}"
    return RemarkQC(best.quality, QC_SOURCE_REMARK, reason[:255], labels)


def resolve_auto_qc(
    remark: Any,
    pressure: Any,
    quality: str,
    qc_source: Optional[str],
    qc_reason: Optional[str] = None,
    prev_remark: Any = None,
    prev_pressure: Any = None,
) -> Tuple[str, Optional[str], Optional[str]]:
    """Decide the stored (quality, qc_source, qc_reason) for an incoming test row.

    * ``manual`` rows are never touched.
    * Auto-flagged rows whose quality still equals what the auto QC produced (from the
      previously stored remark when given, else the current one) are re-classified, so editing
      the remark updates the flag. A different quality means the user edited it -> ``manual``.
    * Unflagged rows with quality ``VALID`` are classified from the remark / pressure.
    * Unflagged rows with an explicit non-VALID quality are kept as imported.

    Args:
        remark (Any): Incoming remark text.
        pressure (Any): Incoming measured formation pressure.
        quality (str): Incoming or existing quality flag (e.g. ``'VALID'``, ``'TIGHT'``).
        qc_source (str or None): Existing provenance (``'remark'``, ``'rule'``, ``'manual'``, or None).
        qc_reason (str or None, optional): Existing human-readable QC reason.
        prev_remark (Any, optional): Previously stored remark text when updating an existing row.
        prev_pressure (Any, optional): Previously stored pressure when updating an existing row.

    Returns:
        tuple[str, str | None, str | None]: Resolved ``(quality, qc_source, qc_reason)``.
    """
    src = (qc_source or "").strip().lower() or None
    if src == QC_SOURCE_MANUAL:
        return quality, QC_SOURCE_MANUAL, qc_reason or None

    result = classify_fpt_remark(remark, pressure)
    if src in AUTO_QC_SOURCES:
        if prev_remark is not None or prev_pressure is not None:
            auto_quality = classify_fpt_remark(
                prev_remark, pressure if prev_pressure is None else prev_pressure
            ).quality
        else:
            auto_quality = result.quality
        if quality == auto_quality:
            if result.flagged:
                return result.quality, result.source, result.reason
            return "VALID", None, None  # remark no longer implies a flag
        return quality, QC_SOURCE_MANUAL, qc_reason or None

    if quality == "VALID" and result.flagged:
        return result.quality, result.source, result.reason
    return quality, None, None
