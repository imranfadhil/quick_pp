"""RFC 8259 compliant numeric sanitization utilities for FastAPI JSON responses.

Enforces strict tri-state semantics at API boundaries:
- Finite numeric values (including NumPy scalars) -> Python ``float``.
- Complex values with finite real part -> Python ``float(val.real)`` (only when finite).
- ``None``, ``NaN``, ``+Inf``, ``-Inf``, booleans, or unparseable values -> ``None``
  (serialized strictly as JSON ``null``; NEVER coerced silently to ``0.0``).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def safe_float_or_none(val: Any) -> Optional[float]:
    """Convert a scalar value to a finite Python float, or ``None`` (JSON ``null``).

    Unlike legacy ``_safe_float`` helpers, non-finite values (``NaN``, ``+Inf``,
    ``-Inf``) and unparseable values return ``None`` rather than silently coercing
    missing intervals to ``0.0``.
    """
    if val is None or isinstance(val, bool):
        return None
    try:
        if isinstance(val, (complex, np.complexfloating)):
            real_part = float(val.real)
            return real_part if math.isfinite(real_part) else None
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError, OverflowError):
        return None


def sanitize_json_value(obj: Any) -> Any:
    """Recursively sanitize numpy scalars/arrays and non-finite floats to JSON-safe values."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating, complex, np.complexfloating)):
        return safe_float_or_none(obj)
    if isinstance(obj, np.ndarray):
        return [sanitize_json_value(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {k: sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    return obj


def dataframe_to_json_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert a DataFrame to JSON-safe records with all ``NaN``/``±Inf`` mapped to ``None``."""
    return [
        {k: sanitize_json_value(v) for k, v in row.items()}
        for row in df.to_dict(orient="records")
    ]


__all__ = [
    "safe_float_or_none",
    "sanitize_json_value",
    "dataframe_to_json_records",
]
