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


def _sanitize_ndarray(arr: np.ndarray) -> Any:
    """Vectorized NumPy array sanitizer preserving strict RFC 8259 null semantics."""
    dtype = arr.dtype
    if np.issubdtype(dtype, np.bool_) or np.issubdtype(dtype, np.integer):
        return arr.tolist()
    if np.issubdtype(dtype, np.floating):
        finite_mask = np.isfinite(arr)
        if bool(finite_mask.all()):
            return arr.tolist()
        out = arr.astype(object)
        out[~finite_mask] = None
        return out.tolist()
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.real(arr)
        finite_mask = np.isfinite(real_part)
        if bool(finite_mask.all()):
            return real_part.tolist()
        out = real_part.astype(object)
        out[~finite_mask] = None
        return out.tolist()
    if dtype.kind in ("U", "S"):
        return arr.tolist()
    return [sanitize_json_value(v) for v in arr.tolist()]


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
        return _sanitize_ndarray(obj)
    if isinstance(obj, dict):
        return {k: sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    return obj


def dataframe_to_json_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert a DataFrame to JSON-safe records with all ``NaN``/``±Inf`` mapped to ``None``."""
    if df.empty:
        return []
    cols = list(df.columns)
    sanitized_cols: List[List[Any]] = []
    for col in cols:
        series = df[col]
        arr = series.to_numpy(copy=False)
        sanitized_cols.append(_sanitize_ndarray(arr))
    n_rows = len(df)
    return [
        {cols[c_idx]: sanitized_cols[c_idx][r_idx] for c_idx in range(len(cols))}
        for r_idx in range(n_rows)
    ]


__all__ = [
    "safe_float_or_none",
    "sanitize_json_value",
    "dataframe_to_json_records",
]
