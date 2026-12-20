"""Single- and dual-mineral carbonate lithology models (Neutron-Density and Density-PEF/U)."""

from typing import Optional

import numpy as np
import pandas as pd

from quick_pp import logger
from quick_pp.config import Config
from quick_pp.utils import line_intersection


def _project_fraction(
    A: tuple[float, float],
    C: tuple[float, float],
    D: tuple[float, float],
    x_arr: np.ndarray,
    y_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (x_arr, y_arr) from fluid vertex D onto rock line A -> C.

    Uses signed parametric projection along A -> C so points outside the
    A-C-D wedge clamp cleanly to [0, 1] instead of folding back positively.

    For the line intersection $P$ of the input ray from $D$ with segment $AC$,
    the component fraction is

    $$
    t=\\frac{(P-A)\\cdot(C-A)}{\\lVert C-A\\rVert^2},\\qquad
    V_C=\\operatorname{clip}(t,0,1),\\qquad V_A=1-V_C
    $$

    Returns:
        (frac_a, frac_c): Fractions of component A (t=0) and component C (t=1),
        with NaNs preserved wherever inputs or intersections are non-finite.
    """
    var_pt = line_intersection((A, C), (D, (x_arr, y_arr)))
    dx = float(C[0]) - float(A[0])
    dy = float(C[1]) - float(A[1])
    denom = dx * dx + dy * dy
    if denom < 1e-12:
        raise ValueError("Lithology endpoints A and C must not be identical")

    t = ((var_pt[0] - float(A[0])) * dx + (var_pt[1] - float(A[1])) * dy) / denom
    frac_c = np.clip(t, 0.0, 1.0)
    frac_a = 1.0 - frac_c

    invalid = (
        ~np.isfinite(var_pt[0])
        | ~np.isfinite(var_pt[1])
        | ~np.isfinite(x_arr)
        | ~np.isfinite(y_arr)
    )
    if np.any(invalid):
        if np.ndim(frac_a) == 0:
            return np.nan, np.nan
        frac_a = np.where(invalid, np.nan, frac_a)
        frac_c = np.where(invalid, np.nan, frac_c)

    return frac_a, frac_c


class Carbonate:
    """A model for estimating carbonate lithology from well logs.

    This class implements methods for determining the volumetric fractions of
    calcite, dolomite, and clay using either neutron-density or density-PEF
    (linearized via volumetric photoelectric cross-section $U=PEF\\,\\rho_b$ by
    default) crossplots. It supports both single-mineral (limestone or
    dolostone) and dual-mineral (limestone-dolomite) carbonate models.
    """

    def __init__(
        self,
        dry_calc_point: Optional[tuple[float, float]] = None,
        dry_dolo_point: Optional[tuple[float, float]] = None,
        dry_clay_point: Optional[tuple[float, float]] = None,
        fluid_point: Optional[tuple[float, float]] = None,
        pef_calc: Optional[float] = None,
        pef_dolo: Optional[float] = None,
        pef_clay: Optional[float] = None,
        pef_fluid: Optional[float] = None,
        **kwargs,
    ):
        """Initializes the Carbonate model with specified or default endpoints.

        Args:
            dry_calc_point (tuple, optional): (NPHI, RHOB) for dry calcite. Defaults to config values.
            dry_dolo_point (tuple, optional): (NPHI, RHOB) for dry dolomite. Defaults to config values.
            dry_clay_point (tuple, optional): (NPHI, RHOB) for dry clay. Defaults to config values.
            fluid_point (tuple, optional): (NPHI, RHOB) for the formation fluid. Defaults to config values.
            pef_calc (float, optional): PEF [b/e] for pure calcite. Defaults to config values (5.08).
            pef_dolo (float, optional): PEF [b/e] for pure dolomite. Defaults to config values (3.14).
            pef_clay (float, optional): PEF [b/e] for dry clay. Defaults to config values (2.2).
            pef_fluid (float, optional): PEF [b/e] for formation fluid. Defaults to config values (0.36).
            **kwargs: Additional keyword arguments accepted for interface compatibility.
        """
        self.dry_calc_point = (
            dry_calc_point or Config.CARB_NEU_DEN_ENDPOINTS["DRY_CALC_POINT"]
        )
        self.dry_dolo_point = (
            dry_dolo_point or Config.CARB_NEU_DEN_ENDPOINTS["DRY_DOLO_POINT"]
        )
        self.dry_clay_point = (
            dry_clay_point or Config.CARB_NEU_DEN_ENDPOINTS["DRY_CLAY_POINT"]
        )
        self.fluid_point = fluid_point or Config.CARB_NEU_DEN_ENDPOINTS["FLUID_POINT"]

        self.pef_calc = (
            float(pef_calc)
            if pef_calc is not None
            else float(Config.CARB_DEN_PEF_ENDPOINTS["DRY_CALC_POINT"][0])
        )
        self.pef_dolo = (
            float(pef_dolo)
            if pef_dolo is not None
            else float(Config.CARB_DEN_PEF_ENDPOINTS["DRY_DOLO_POINT"][0])
        )
        self.pef_clay = (
            float(pef_clay)
            if pef_clay is not None
            else float(Config.CARB_DEN_PEF_ENDPOINTS["DRY_CLAY_POINT"][0])
        )
        self.pef_fluid = (
            float(pef_fluid)
            if pef_fluid is not None
            else float(Config.CARB_DEN_PEF_ENDPOINTS["FLUID_POINT"][0])
        )

        logger.debug(
            f"Carbonate model initialized with endpoints: calc={self.dry_calc_point}, "
            f"dolo={self.dry_dolo_point}, clay={self.dry_clay_point}, "
            f"fluid={self.fluid_point}, pef=(calc={self.pef_calc}, dolo={self.pef_dolo}, "
            f"clay={self.pef_clay}, fluid={self.pef_fluid})"
        )

    def estimate_lithology(
        self,
        nphi,
        rhob,
        pef=None,
        vsh_gr=None,
        model: str = "single",
        method: str = "neu_den",
        carbonate_type: str = "limestone",
        vclay_source: str = "gamma",
        apply_clay_correction: bool = True,
        linearize_pef: bool = True,
    ):
        """Estimate carbonate and clay lithology volumetrics.

        Args:
            nphi (np.ndarray or float): Neutron Porosity log [v/v].
            rhob (np.ndarray or float): Bulk Density log [g/cc].
            pef (np.ndarray or float, optional): Photoelectric Factor log [barns/electron]. Required for 'den_pef' method. Defaults to None.
            vsh_gr (np.ndarray or float, optional): Volume of shale from gamma ray / CGR log [v/v]. Defaults to None.
            model (str, optional): The lithology model, either 'single' (one carbonate type + clay) or
                                   'double' (calcite + dolomite + clay). Defaults to 'single'.
            method (str, optional): The crossplot method for the 'double' model, either 'neu_den' or
                                    'den_pef'. Defaults to 'neu_den'.
            carbonate_type (str, optional): The dominant carbonate type for the 'single' model, either
                                            'limestone' or 'dolostone'. Defaults to 'limestone'.
            vclay_source (str, optional): Clay volume source for 'single' model: 'gamma' (uses vsh_gr)
                                          or 'neu_den' (projects on NPHI-RHOB crossplot). Defaults to 'gamma'.
            apply_clay_correction (bool, optional): Whether to clay-correct NPHI/RHOB/PEF before splitting
                                                    calcite vs dolomite in 'double' mode when vsh_gr is given.
                                                    Defaults to True.
            linearize_pef (bool, optional): Use volumetric photoelectric cross-section U = PEF * RHOB
                                            for linear volume mixing in 'den_pef' mode. Defaults to True.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: A tuple containing the volumes of clay, calcite, and dolomite.
        """
        logger.info(
            f"Estimating lithology using {model} model with {method} method for {carbonate_type}"
        )

        if model not in ["single", "double"]:
            logger.error(
                f"Invalid model '{model}'. Available models: 'single', 'double'"
            )
            raise AssertionError(f"'{model}' model is not available.")

        if method not in ["neu_den", "den_pef"]:
            logger.error(
                f"Invalid method '{method}'. Available methods: 'neu_den', 'den_pef'"
            )
            raise AssertionError(f"'{method}' method is not available.")

        if carbonate_type not in ["limestone", "dolostone"]:
            logger.error(
                f"Invalid carbonate_type '{carbonate_type}'. Available: 'limestone', 'dolostone'"
            )
            raise AssertionError(f"'{carbonate_type}' carbonate_type is not available.")

        if vclay_source not in ["gamma", "neu_den"]:
            raise AssertionError(
                f"'{vclay_source}' vclay_source is not available. Choose 'gamma' or 'neu_den'."
            )

        nphi_arr = np.asarray(nphi, dtype=float)
        rhob_arr = np.asarray(rhob, dtype=float)
        if nphi_arr.shape != rhob_arr.shape:
            raise ValueError("nphi and rhob must have the same shape")

        if vsh_gr is not None:
            vcld = np.clip(np.asarray(vsh_gr, dtype=float), 0.0, 1.0)
            has_clay_input = True
        else:
            vcld = np.zeros_like(nphi_arr, dtype=float)
            has_clay_input = False

        logger.debug(
            f"Input data length: {len(np.atleast_1d(nphi_arr))}, clay volume provided: {has_clay_input}"
        )

        if model == "single":
            if vclay_source == "neu_den":
                vcld_nd, vcarb = self.lithology_fraction_neu_den(
                    nphi_arr, rhob_arr, model="single", carbonate_type=carbonate_type
                )
                vcld = vcld_nd
            else:
                vcarb = 1.0 - vcld
                invalid = ~np.isfinite(vcld)
                if np.any(invalid):
                    vcarb = np.where(invalid, np.nan, vcarb)

            zeros = np.where(np.isfinite(vcarb), 0.0, np.nan)
            vdolo = vcarb if carbonate_type == "dolostone" else zeros
            vcalc = vcarb if carbonate_type == "limestone" else zeros
            logger.debug(
                f"Single model results - {pd.DataFrame({'vcld': np.atleast_1d(vcld), 'vcalc': np.atleast_1d(vcalc), 'vdolo': np.atleast_1d(vdolo)}).describe()}"
            )
            return vcld, vcalc, vdolo

        # Double model: calcite + dolomite + clay
        pef_arr = np.asarray(pef, dtype=float) if pef is not None else None
        if method == "den_pef" and pef_arr is None:
            logger.error(
                "PEF log is required for 'den_pef' method but was not provided"
            )
            raise AssertionError("PEF log is required for 'den_pef' method.")

        # Clay-correct input logs before calcite-dolomite crossplot projection
        nphi_in = nphi_arr
        rhob_in = rhob_arr
        pef_in = pef_arr
        u_in = None
        pure_clay = np.isfinite(vcld) & (vcld >= 0.98)

        if apply_clay_correction and has_clay_input:
            if method == "den_pef" and linearize_pef:
                nphi_in, rhob_in, u_in = self.clay_correction_u(
                    vcld, nphi_arr, rhob_arr, pef_arr
                )
            else:
                nphi_in, rhob_in, pef_in = self.clay_correction(
                    vcld, nphi_arr, rhob_arr, pef_arr
                )

        if method == "neu_den":
            logger.debug("Using neutron-density crossplot method")
            vcalc_raw, vdolo_raw = self.lithology_fraction_neu_den(
                nphi_in, rhob_in, model="double"
            )
        else:
            logger.debug(
                f"Using density-PEF crossplot method (linearize_pef={linearize_pef})"
            )
            vcalc_raw, vdolo_raw = self.lithology_fraction_pef(
                pef_in,
                rhob_in,
                linearize_pef=linearize_pef,
                u_override=u_in,
            )

        # In pure shale (vcld >= 0.98), avoid NaN bleed from 1/(1 - vcld) clay correction
        if np.any(pure_clay):
            vcalc_raw = np.where(pure_clay, 0.0, vcalc_raw)
            vdolo_raw = np.where(pure_clay, 0.0, vdolo_raw)

        vcalc = vcalc_raw * (1.0 - vcld)
        vdolo = vdolo_raw * (1.0 - vcld)
        logger.debug(
            f"Double model results - {pd.DataFrame({'vcld': np.atleast_1d(vcld), 'vcalc': np.atleast_1d(vcalc), 'vdolo': np.atleast_1d(vdolo)}).describe()}"
        )
        return vcld, vcalc, vdolo

    def lithology_fraction_neu_den(
        self, nphi, rhob, model: str = "single", carbonate_type: str = "limestone"
    ):
        """Estimate carbonate/clay or calcite/dolomite fractions from neutron-density crossplot.

        Endpoint fractions are obtained by projecting each log point from the
        fluid endpoint onto the relevant mineral endpoint line; see
        ``_project_fraction``. The single-mineral mode projects clay against
        the selected carbonate endpoint, while the double mode projects
        calcite against dolomite.

        Args:
            nphi (np.ndarray or float): Neutron Porosity log [v/v].
            rhob (np.ndarray or float): Bulk Density log [g/cc].
            model (str, optional): The lithology model, either 'single' or 'double'. Defaults to 'single'.
            carbonate_type (str, optional): The dominant carbonate type for the 'single' model.
                                            Defaults to 'limestone'.

        Returns:
            tuple[np.ndarray, np.ndarray]: A tuple containing the volumes of the two lithology components.
                                           For 'single' model: (vclay, vcarbonate).
                                           For 'double' model: (vcalcite, vdolomite).
        """
        logger.debug(
            f"Calculating lithology fractions using neutron-density crossplot "
            f"(model: {model}, type: {carbonate_type})"
        )

        nphi_arr = np.asarray(nphi, dtype=float)
        rhob_arr = np.asarray(rhob, dtype=float)
        if nphi_arr.shape != rhob_arr.shape:
            raise ValueError("nphi and rhob must have the same shape")

        if model == "single":
            A = self.dry_clay_point
            C = (
                self.dry_calc_point
                if carbonate_type == "limestone"
                else self.dry_dolo_point
            )
        else:
            A = self.dry_calc_point
            C = self.dry_dolo_point
        D = self.fluid_point

        vlitho1, vlitho2 = _project_fraction(A, C, D, nphi_arr, rhob_arr)
        logger.debug(
            f"Neutron-density calculation completed for {len(np.atleast_1d(vlitho1))} points"
        )
        return vlitho1, vlitho2

    def lithology_fraction_pef(
        self,
        pef,
        rhob,
        linearize_pef: bool = True,
        u_override: Optional[np.ndarray] = None,
    ):
        """Estimate calcite and dolomite fractions from density-PEF (or density-U) crossplot.

        When ``linearize_pef=True`` (default), converts non-linear PEF (b/e) into
        volumetric photoelectric absorption index $U=PEF\\,\\rho_b$ (b/cm$^3$), which
        mixes linearly by mineral and fluid volume fraction.

        Args:
            pef (np.ndarray or float): Photoelectric Factor log [barns/electron].
            rhob (np.ndarray or float): Bulk Density log [g/cc].
            linearize_pef (bool, optional): Project in $(U,\\rho_b)$ space where
                $U=PEF\\,\\rho_b$.
                                            Defaults to True.
            u_override (np.ndarray, optional): Pre-computed (e.g., clay-corrected) volumetric
                                               photoelectric cross-section U [b/cm^3].

        Returns:
            tuple[np.ndarray, np.ndarray]: A tuple containing the volumes of calcite and dolomite:
                                           (vcalc, vdolo).
        """
        logger.debug(
            f"Calculating lithology fractions using density-PEF crossplot (linearize_pef={linearize_pef})"
        )

        rhob_arr = np.asarray(rhob, dtype=float)
        if u_override is not None:
            x_arr = np.asarray(u_override, dtype=float)
        else:
            pef_arr = np.asarray(pef, dtype=float)
            if pef_arr.shape != rhob_arr.shape:
                raise ValueError("pef and rhob must have the same shape")
            x_arr = pef_arr * rhob_arr if linearize_pef else pef_arr

        if x_arr.shape != rhob_arr.shape:
            raise ValueError("pef/U and rhob must have the same shape")

        rho_calc = float(self.dry_calc_point[1])
        rho_dolo = float(self.dry_dolo_point[1])
        rho_fl = float(self.fluid_point[1])

        if linearize_pef:
            A = (self.pef_calc * rho_calc, rho_calc)
            C = (self.pef_dolo * rho_dolo, rho_dolo)
            D = (self.pef_fluid * rho_fl, rho_fl)
        else:
            A = (self.pef_calc, rho_calc)
            C = (self.pef_dolo, rho_dolo)
            D = (self.pef_fluid, rho_fl)

        vcalc, vdolo = _project_fraction(A, C, D, x_arr, rhob_arr)
        logger.debug(
            f"Density-PEF calculation completed for {len(np.atleast_1d(vcalc))} points"
        )
        return vcalc, vdolo

    def clay_correction(self, vcld, nphi, rhob, pef=None):
        """Apply clay correction to NPHI, RHOB, and optionally PEF logs.

        Safely masks points where ``vcld >= 0.98`` to prevent division by zero.

        Each non-clay log response is normalized by the non-clay fraction:

        $$
        L_{corr}=\\frac{L_{bulk}-V_{clay}L_{clay}}{1-V_{clay}}
        $$

        Args:
            vcld (np.ndarray or float): Volume of clay [v/v].
            nphi (np.ndarray or float): Neutron Porosity log [v/v].
            rhob (np.ndarray or float): Bulk Density log [g/cc].
            pef (np.ndarray or float, optional): Photoelectric Factor log [barns/electron].

        Returns:
            tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]: Clay-corrected NPHI, RHOB, and PEF logs.
        """
        logger.debug("Applying clay correction to input logs")

        vcld_arr = np.clip(np.asarray(vcld, dtype=float), 0.0, 1.0)
        nphi_arr = np.asarray(nphi, dtype=float)
        rhob_arr = np.asarray(rhob, dtype=float)
        denom = 1.0 - vcld_arr
        safe = np.isfinite(denom) & (denom > 0.02)

        with np.errstate(divide="ignore", invalid="ignore"):
            nphicc = np.where(
                safe, (nphi_arr - vcld_arr * self.dry_clay_point[0]) / denom, np.nan
            )
            rhobcc = np.where(
                safe, (rhob_arr - vcld_arr * self.dry_clay_point[1]) / denom, np.nan
            )
            if pef is not None:
                pef_arr = np.asarray(pef, dtype=float)
                pefcc = np.where(
                    safe, (pef_arr - vcld_arr * self.pef_clay) / denom, np.nan
                )
            else:
                pefcc = None

        logger.debug(
            f"Clay correction completed. Input length: {len(np.atleast_1d(nphi_arr))}"
        )
        return nphicc, rhobcc, pefcc

    def clay_correction_u(self, vcld, nphi, rhob, pef):
        """Apply linear volumetric clay correction to NPHI, RHOB, and $U=PEF\\,\\rho_b$.

        $$
        U_{corr}=\\frac{U_{bulk}-V_{clay}U_{clay}}{1-V_{clay}}
        $$

        Args:
            vcld (np.ndarray or float): Volume of clay [v/v].
            nphi (np.ndarray or float): Neutron Porosity log [v/v].
            rhob (np.ndarray or float): Bulk Density log [g/cc].
            pef (np.ndarray or float): Photoelectric Factor log [barns/electron].

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Clay-corrected NPHI, RHOB, and U [b/cm^3].
        """
        vcld_arr = np.clip(np.asarray(vcld, dtype=float), 0.0, 1.0)
        nphi_arr = np.asarray(nphi, dtype=float)
        rhob_arr = np.asarray(rhob, dtype=float)
        pef_arr = np.asarray(pef, dtype=float)
        u_arr = pef_arr * rhob_arr
        u_clay = self.pef_clay * float(self.dry_clay_point[1])

        denom = 1.0 - vcld_arr
        safe = np.isfinite(denom) & (denom > 0.02)

        with np.errstate(divide="ignore", invalid="ignore"):
            nphicc = np.where(
                safe, (nphi_arr - vcld_arr * self.dry_clay_point[0]) / denom, np.nan
            )
            rhobcc = np.where(
                safe, (rhob_arr - vcld_arr * self.dry_clay_point[1]) / denom, np.nan
            )
            ucc = np.where(safe, (u_arr - vcld_arr * u_clay) / denom, np.nan)

        return nphicc, rhobcc, ucc


def sep_vug_poro(phit, phis, dtc=None, model="base", alpha=2.0, p=0.1):
    """Separate vug porosity from total porosity and sonic porosity.

    The available forms implemented here are:

    $$
    \\begin{aligned}
    \\text{base}:\\quad
      &\\phi_{vug}=10^{4.09-0.145(\\Delta t_c-141.5\\phi_t)},\\\\
    \\text{power}:\\quad
      &\\phi_{vug}=\\left(\\frac{\\phi_t}{\\phi_s}\\right)^\\alpha
       (\\phi_t-\\phi_s),\\\\
    \\text{quadratic}:\\quad
      &\\phi_{vug}=(\\phi_t-\\phi_s)+p(\\phi_t-\\phi_s)^2.
    \\end{aligned}
    $$

    Each output is clipped to $[0,\\phi_t]$. In the base model,
    $\\Delta t_c$ is compressional slowness in $\\mu s/ft$; $\\phi_t$ and
    $\\phi_s$ are fractions. These are the named project parameterizations;
    do not treat their empirical coefficients as universal.

    References:
        Lucia, F.J., and Conti, R.D. (1987). Rock Fabric, Permeability, and
        Log Relationships in an Upward-Shoaling, Vuggy Carbonate Sequence.
        Geological Circular 87-5, Bureau of Economic Geology, The University
        of Texas at Austin. https://doi.org/10.23867/gc8705d

    Note:
        The exact primary source for the ``power`` and ``quadratic``
        parameterizations and their coefficients has not been verified.

    Args:
        phit (np.ndarray or float): Total porosity [v/v].
        phis (np.ndarray or float): Sonic porosity [v/v].
        dtc (np.ndarray or float, optional): Compressional slowness log [us/ft]. Used by the 'base' model. Defaults to None.
        model (str, optional): The model to use, either 'base', 'power', or 'quadratic'. Defaults to 'base'.
        alpha (float, optional): The scaling factor for the 'power' model. Defaults to 2.0.
        p (float, optional): The empirical coefficient for the 'quadratic' model. Defaults to 0.1.

    Returns:
        np.ndarray or float: The estimated separate vug porosity [v/v], clipped to [0, phit].
    """
    logger.info(f"Calculating separate vug porosity using {model} model")

    if model not in ["base", "power", "quadratic"]:
        logger.error(
            f"Invalid model '{model}'. Available models: 'base', 'power', 'quadratic'"
        )
        raise AssertionError(
            'Please choose from "base", "power", or "quadratic" model.'
        )

    is_scalar = np.ndim(phit) == 0 and np.ndim(phis) == 0
    phit_arr = np.asarray(phit, dtype=float)
    phis_arr = np.asarray(phis, dtype=float)

    if model == "base":
        if dtc is None:
            raise ValueError("dtc log is required for the 'base' (Lucia-Conti) model.")
        dtc_arr = np.asarray(dtc, dtype=float)
        logger.debug("Using base model (Lucia-Conti, 1987) with sonic data")
        with np.errstate(over="ignore", invalid="ignore"):
            raw = 10.0 ** (4.09 - 0.145 * (dtc_arr - 141.5 * phit_arr))
        valid = np.isfinite(phit_arr) & np.isfinite(dtc_arr) & np.isfinite(raw)
        out = np.where(valid, np.clip(raw, 0.0, np.clip(phit_arr, 0.0, 1.0)), np.nan)
    elif model == "power":
        logger.debug(f"Using power model (Wang-Lucia, 1993) with alpha={alpha}")
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            ratio = np.where(phis_arr > 1e-4, phit_arr / phis_arr, np.nan)
            raw = (ratio**alpha) * (phit_arr - phis_arr)
        valid = np.isfinite(phit_arr) & np.isfinite(phis_arr) & np.isfinite(raw)
        out = np.where(valid, np.clip(raw, 0.0, np.clip(phit_arr, 0.0, 1.0)), np.nan)
    else:
        logger.debug(f"Using quadratic model (Wang-Lucia, 1993) with p={p}")
        diff = phit_arr - phis_arr
        raw = diff + p * diff**2
        valid = np.isfinite(phit_arr) & np.isfinite(phis_arr) & np.isfinite(raw)
        out = np.where(valid, np.clip(raw, 0.0, np.clip(phit_arr, 0.0, 1.0)), np.nan)

    return float(out) if is_scalar else out
