"""Compare DST / well-test kh against log-derived permeability.

Units (fixed): depth and thickness in m, permeability in mD, kh in mD.m,
oil rate in stb/d, pressure in psi, viscosity in cP, FVF in rb/stb.
"""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

M_PER_FT = 0.3048


def _num(value: Any) -> Optional[float]:
    """Return a finite float or None."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def estimate_kh_oil_pss(
    q_oil: float,
    pwf: float,
    p_avg: float,
    viscosity: float,
    fvf: float,
    rw: float,
    re: float,
    skin: float = 0.0,
) -> Optional[float]:
    """Screening kh (mD.m) from stabilised single-phase oil rate, pseudo-steady-state radial flow.

    kh[mD.ft] = q*mu*B*(ln(re/rw) - 0.75 + s) / (0.00708 * (p_avg - pwf))
    """
    dp = p_avg - pwf
    if q_oil <= 0 or dp <= 0 or viscosity <= 0 or fvf <= 0 or rw <= 0 or re <= rw:
        return None
    ln_term = np.log(re / rw) - 0.75 + skin
    if ln_term <= 0:
        return None
    kh_md_ft = q_oil * viscosity * fvf * ln_term / (0.00708 * dp)
    return float(kh_md_ft * M_PER_FT)


def resolve_dst_kh(perf: Dict[str, Any]) -> Dict[str, Any]:
    """Pick the kh (mD.m) for one test row, in order of reliability.

    1. kh_reported (interpreted by pressure-transient analysis)
    2. k_reported * h_reported
    3. screening estimate from rate/pressure (oil only)
    """
    kh_rep = _num(perf.get("kh_reported"))
    if kh_rep is not None and kh_rep > 0:
        return {"kh_dst": kh_rep, "kh_source": "REPORTED"}
    k_rep, h_rep = _num(perf.get("k_reported")), _num(perf.get("h_reported"))
    if k_rep is not None and h_rep is not None and k_rep > 0 and h_rep > 0:
        return {"kh_dst": k_rep * h_rep, "kh_source": "K_X_H"}

    fluid = str(perf.get("fluid_type") or "OIL").strip().upper()
    if fluid in ("", "OIL", "UNASSIGNED"):
        vals = {
            k: _num(perf.get(k))
            for k in ("q_oil", "pwf", "p_avg", "viscosity", "fvf", "rw", "re")
        }
        if all(v is not None for v in vals.values()):
            skin = _num(perf.get("skin")) or 0.0
            kh = estimate_kh_oil_pss(skin=skin, **vals)  # type: ignore[arg-type]
            if kh is not None:
                return {"kh_dst": kh, "kh_source": "ESTIMATED"}
    return {"kh_dst": None, "kh_source": None}


def interval_kh_log(
    depth: np.ndarray,
    perm: np.ndarray,
    top: float,
    bottom: float,
    net_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Sum k*dz (mD.m) over [top, bottom]; thickness uses the median depth step per sample.

    Arithmetic sum is the correct average for flow parallel to bedding.
    """
    depth = np.asarray(depth, dtype=float)
    perm = np.asarray(perm, dtype=float)
    in_zone = np.isfinite(depth) & (depth >= top) & (depth <= bottom)
    steps = np.diff(depth[np.isfinite(depth)])
    steps = steps[steps > 0]
    step = float(np.median(steps)) if steps.size else 0.0
    valid = in_zone & np.isfinite(perm) & (perm >= 0)
    gross_samples = int(valid.sum())
    result: Dict[str, Any] = {
        "step": step,
        "gross_samples": gross_samples,
        "gross_thickness": gross_samples * step,
        "kh_log_gross": float(perm[valid].sum() * step) if gross_samples else None,
        "net_samples": 0,
        "net_thickness": 0.0,
        "kh_log_net": None,
    }
    if net_mask is not None:
        net_valid = valid & np.asarray(net_mask, dtype=bool)
        n = int(net_valid.sum())
        result["net_samples"] = n
        result["net_thickness"] = n * step
        result["kh_log_net"] = float(perm[net_valid].sum() * step) if n else None
    return result


def compare_test(
    perf: Dict[str, Any],
    depth: np.ndarray,
    perm: np.ndarray,
    net_mask: Optional[np.ndarray],
    use_net: bool = True,
    min_samples: int = 3,
) -> Dict[str, Any]:
    """Compare one DST/perf row to the log kh over its interval."""
    top, bottom = float(perf["top"]), float(perf["bottom"])
    if bottom < top:
        top, bottom = bottom, top
    dst = resolve_dst_kh(perf)
    log = interval_kh_log(depth, perm, top, bottom, net_mask)

    warnings = []
    quality = str(perf.get("test_quality") or "VALID").strip().upper()
    if quality in ("EXCLUDED", "INVALID", "FAILED"):
        warnings.append(f"Test quality is {quality}; excluded from calibration")
    if log["gross_samples"] < min_samples:
        warnings.append("Too few PERM samples in the test interval")
    if dst["kh_dst"] is None:
        warnings.append(
            "No kh available: provide kh, k and h, or oil rate with pwf, p_avg, viscosity, fvf, rw and re"
        )
    if dst["kh_source"] == "ESTIMATED":
        warnings.append(
            "kh is a screening estimate (skin and re assumed); low confidence"
        )
    fluid = str(perf.get("fluid_type") or "").strip().upper()
    if fluid in ("GAS", "WATER") and dst["kh_source"] == "ESTIMATED":
        warnings.append("Screening estimate is oil only")

    kh_log = (
        log["kh_log_net"] if use_net and net_mask is not None else log["kh_log_gross"]
    )
    basis = "NET" if use_net and net_mask is not None else "GROSS"
    if use_net and net_mask is not None and log["kh_log_net"] is None:
        warnings.append("No net samples in the interval; fell back to gross")
        kh_log, basis = log["kh_log_gross"], "GROSS"

    ratio = resid = mult = None
    if dst["kh_dst"] and kh_log and kh_log > 0:
        ratio = dst["kh_dst"] / kh_log
        resid = float(np.log10(ratio))
        mult = ratio
        if abs(resid) > 0.5:
            warnings.append(
                "kh differs from the log estimate by more than half a log cycle"
            )

    gross_t = bottom - top
    net_t = log["net_thickness"] if net_mask is not None else None
    return {
        "name": perf.get("name"),
        "top": top,
        "bottom": bottom,
        "test_type": perf.get("test_type"),
        "test_date": perf.get("test_date"),
        "test_quality": quality,
        "fluid_type": perf.get("fluid_type"),
        "kh_dst": dst["kh_dst"],
        "kh_source": dst["kh_source"],
        "kh_log": kh_log,
        "kh_log_gross": log["kh_log_gross"],
        "kh_log_net": log["kh_log_net"],
        "basis": basis,
        "gross_thickness": gross_t,
        "net_thickness": net_t,
        "ntg": (net_t / gross_t) if (net_t is not None and gross_t > 0) else None,
        "ratio": ratio,
        "log10_residual": resid,
        "multiplier": mult,
        "usable": bool(
            mult is not None
            and quality not in ("EXCLUDED", "INVALID", "FAILED")
            and log["gross_samples"] >= min_samples
        ),
        "warnings": warnings,
    }


def build_net_mask(
    df: pd.DataFrame,
    phie_min: Optional[float],
    vsh_max: Optional[float],
    sw_max: Optional[float],
) -> Optional[np.ndarray]:
    """Net flag from available PHIE/PHIT, VSHALE/VCLAY and SWT curves; None if no cutoff is applicable."""
    mask = np.ones(len(df), dtype=bool)
    used = False

    def col(*names: str) -> Optional[np.ndarray]:
        for n in names:
            if n in df.columns:
                s = pd.to_numeric(df[n], errors="coerce").to_numpy(dtype=float)
                if np.isfinite(s).any():
                    return s
        return None

    if phie_min is not None:
        phi = col("PHIE", "PHIT")
        if phi is not None:
            mask &= np.isfinite(phi) & (phi >= phie_min)
            used = True
    if vsh_max is not None:
        vsh = col("VSHALE", "VCLAY")
        if vsh is not None:
            mask &= np.isfinite(vsh) & (vsh <= vsh_max)
            used = True
    if sw_max is not None:
        sw = col("SWT", "SW")
        if sw is not None:
            mask &= np.isfinite(sw) & (sw <= sw_max)
            used = True
    return mask if used else None
