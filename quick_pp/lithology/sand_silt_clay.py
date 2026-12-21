"""Modified Kuttan ternary Sand-Silt-Clay (SSC) lithology model.

Implements a neutron-density crossplot projection for fine-grained clastic
sand-silt-clay sequences adapted from the Malay Basin litho-porosity framework
of Kuttan et al. (1980) and the Sand-Silt-Clay (SSC) three-component
matrix-fraction model of Ramli et al. (2008).
"""

import math
from typing import Optional

import numpy as np

from quick_pp import logger
from quick_pp.config import Config
from quick_pp.utils import length_a_b, line_intersection, min_max_line, remove_outliers


class SandSiltClay:
    """A ternary lithology model for sand-silt-clay clastic sequences.

    This model adapts Kuttan et al.'s (1980) Malay Basin density-neutron
    crossplot litho-porosity framework following the Sand-Silt-Clay (SSC)
    formulation of Ramli et al. (2008). Measured ``(NPHI, RHOB)``
    points are projected from the fluid point onto the dry sand-to-clay matrix
    baseline to compute normalized solid-matrix volume fractions satisfying
    $V_{sand}+V_{silt}+V_{clay}=1$.

    Unlike Kuttan et al.'s (1980) original binary-limb formulation (where sand
    and clay are mutually exclusive and reported as bulk-rock dry fractions
    summing to $1-\\phi_t$), this class outputs normalized matrix fractions
    ($V_{sandfrac}, V_{siltfrac}, V_{clayfrac}$, as used for matrix density in
    Ramli et al., 2008, Slide 8) and permits concurrent sand, silt, and clay across
    the reservoir limb.

    Assumptions:
        - Fine-grained quartz-silt-clay clastic formations where silt-size
          particles behave as a discrete mineral end-member on the
          density-neutron crossplot (default dry silt grain density
          $2.68\\text{ g/cc}$ per Kuttan et al., 1980).
        - Input ``NPHI`` (v/v) and ``RHOB`` (g/cc) are already environmentally
          corrected and hydrocarbon-corrected prior to invocation; iterative
          gamma-ray-guided hydrocarbon correction (Ramli et al., 2008, Slide 7) and
          badhole restoration are outside this class.
        - Carbonates, coals, evaporites, and heavy minerals are absent or
          flagged externally.
        - Porosity partitioning ($\\phi_t, \\phi_e$) and Waxman-Smits saturation
          ($BQ_v$ from constant $R_o$) described in Kuttan et al. (1980) are
          handled in separate modules rather than this class.

    References:
        - Kuttan, K., Stockbridge, C.P., Crocker, H., & Remfry, J.G. (1980).
          "Log Interpretation in the Malay Basin." SPWLA Twenty-First Annual
          Logging Symposium, July 8-11, 1980, pp. 1-27.
        - Ramli, A.H.A., Untam, E.F., Kyi, K.K., & Bonnye, Y. (2008). "Sand Silt
          Clay petrophysical model for evaluating shaly sand reservoirs in the
          Malay Basin." SPWLA Regional Technical Forum, Bangkok, Thailand,
          August 24-27, 2008.
    """

    def __init__(
        self,
        dry_sand_point: Optional[tuple[float, float]] = None,
        dry_silt_point: Optional[tuple[float, float]] = None,
        dry_clay_point: Optional[tuple[float, float]] = None,
        fluid_point: Optional[tuple[float, float]] = None,
        wet_clay_point: Optional[tuple[float, float]] = None,
        silt_line_angle: Optional[float] = None,
        silt_at_silt_point: float = 0.75,
        **kwargs,
    ):
        """Initializes the SandSiltClay model with specified or default endpoints.

        Args:
            dry_sand_point (tuple, optional): (NPHI, RHOB) for dry sand. Defaults to config values.
            dry_silt_point (tuple, optional): (NPHI, RHOB) for dry silt. Defaults to config values.
            dry_clay_point (tuple, optional): (NPHI, RHOB) for dry clay. Defaults to config values.
            fluid_point (tuple, optional): (NPHI, RHOB) for the formation fluid. Defaults to config values.
            wet_clay_point (tuple, optional): (NPHI, RHOB) for wet clay. Defaults to config values.
            silt_line_angle (float, optional): The angle of the silt line on the crossplot [degrees]. Defaults to config values.
            silt_at_silt_point (float, optional): Peak solid-matrix silt fraction $\\eta$ at the silt point $N$
                in ``[0, 1]`` (clay fraction at $N$ is $1 - \\eta$). Defaults to ``0.75`` (75% silt / 25% clay,
                consistent with Ramli et al., 2008, Slide 6, and Kuttan et al., 1980, Figs. 5-6 core sieve data;
                set ``1.0`` to recover Kuttan et al.'s original mutually exclusive sand-silt / silt-clay limbs).
            **kwargs: Additional keyword arguments accepted for interface compatibility.
        """
        # Initialize the endpoints
        self.dry_sand_point = (
            dry_sand_point
            if dry_sand_point is not None
            else Config.SSC_ENDPOINTS["DRY_SAND_POINT"]
        )
        self.dry_silt_point = (
            dry_silt_point
            if dry_silt_point is not None
            else Config.SSC_ENDPOINTS["DRY_SILT_POINT"]
        )
        self.dry_clay_point = (
            dry_clay_point
            if dry_clay_point is not None
            else Config.SSC_ENDPOINTS["DRY_CLAY_POINT"]
        )
        self.fluid_point = (
            fluid_point
            if fluid_point is not None
            else Config.SSC_ENDPOINTS["FLUID_POINT"]
        )
        self.wet_clay_point = (
            wet_clay_point
            if wet_clay_point is not None
            else Config.SSC_ENDPOINTS["WET_CLAY_POINT"]
        )
        self.silt_line_angle = (
            silt_line_angle
            if silt_line_angle is not None
            else Config.SSC_ENDPOINTS["SILT_LINE_ANGLE"]
        )
        silt_peak = 0.75 if silt_at_silt_point is None else float(silt_at_silt_point)
        if not np.isfinite(silt_peak) or not (0.0 <= silt_peak <= 1.0):
            raise ValueError(
                f"silt_at_silt_point must be finite and in [0, 1], got {silt_at_silt_point}"
            )
        self.silt_at_silt_point = silt_peak

        logger.debug(
            f"SandSiltClay model initialized with endpoints: sand_point={self.dry_sand_point}, "
            f"silt_point={self.dry_silt_point}, clay_point={self.dry_clay_point}, "
            f"fluid_point={self.fluid_point}, silt_line_angle={self.silt_line_angle}, "
            f"silt_at_silt_point={self.silt_at_silt_point}"
        )

    def estimate_lithology(self, nphi, rhob):
        """Estimate normalized sand, silt, and clay matrix volume fractions.

        Resolves any unspecified endpoints before projecting ``(nphi, rhob)``
        onto the dry sand-clay baseline:
        - Missing ``wet_clay_point`` is estimated heuristically from cleaned
          log envelopes (``min_max_line``).
        - Missing ``dry_clay_point`` NPHI is projected along the fluid-to-wet-clay
          line to the configured dry-clay ``RHOB`` (cf. collinear fluid, wet-clay,
          and dry-clay points in Ramli et al., 2008, Slide 6; differs from Kuttan et al.,
          1980, p. 13, which intersects extended ``KP`` with ``WL``).
        - Missing ``dry_silt_point`` NPHI is computed by intersecting the ray from
          ``fluid_point`` at ``silt_line_angle`` with the configured dry-silt
          ``RHOB`` (default $2.68\\text{ g/cc}$ per Kuttan et al., 1980, pp. 10, 13).

        Args:
            nphi (np.ndarray or float): Neutron porosity log [v/v], assumed
                environmentally and hydrocarbon-corrected.
            rhob (np.ndarray or float): Bulk density log [g/cc], assumed
                environmentally and hydrocarbon-corrected.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray, tuple]:
                ``(vsand, vsilt, vcld, (nphi_max_line, rhob_max_line))`` where
                ``vsand``, ``vsilt``, and ``vcld`` are dry-matrix volume
                fractions [v/v of solid matrix] summing to 1, and the final
                tuple holds the auto-estimated trend lines (or ``(None, None)``
                when ``wet_clay_point`` was explicitly provided).

        Assumptions:
            - ``nphi`` and ``rhob`` share the same shape and represent water-filled
              (or hydrocarbon-corrected) clastic rock responses.
            - Endpoint densities follow ``g/cc`` and neutron porosities follow
              ``v/v`` on a consistent limestone/sandstone calibration basis.

        References:
            - Kuttan, K., Stockbridge, C.P., Crocker, H., & Remfry, J.G. (1980).
              "Log Interpretation in the Malay Basin." SPWLA 21st Annual Logging
              Symposium, Fig. 8, pp. 10-16.
            - Ramli, A.H.A., Untam, E.F., Kyi, K.K., & Bonnye, Y. (2008). "Sand
              Silt Clay petrophysical model for evaluating shaly sand reservoirs
              in the Malay Basin." SPWLA Regional Technical Forum, Bangkok,
              Thailand, August 24-27, 2008, Slides 6-8.
        """
        logger.info(
            f"Estimating sand-silt-clay lithology for {np.size(nphi)} data points"
        )

        # Initialize the endpoints
        A = self.dry_sand_point
        B = self.dry_silt_point
        C = self.dry_clay_point
        D = self.fluid_point

        # Resolve dry silt point at its configured RHOB value before validating clay ordering.
        if B[0] is None:
            rad = math.radians(float(self.silt_line_angle))
            p_silt = (D[0] + math.cos(rad), D[1] + math.sin(rad))
            target_rhob = B[1] if B[1] is not None else 2.68
            silt_x, silt_y = line_intersection(
                (D, p_silt), ((0.0, target_rhob), (1.0, target_rhob))
            )
            if not np.isfinite(silt_x) or not np.isfinite(silt_y):
                raise ValueError(
                    "Cannot calculate dry silt point: silt line does not intersect "
                    f"RHOB={target_rhob:.3f} g/cc"
                )
            B = self.dry_silt_point = (float(silt_x), float(target_rhob))
            logger.debug(f"Updated dry silt point to: ({B[0]:.3f}, {B[1]:.3f})")

        # Redefine wetclay point
        nphi_max_line = None
        rhob_max_line = None
        wet_clay_auto = any(v is None for v in self.wet_clay_point)
        if wet_clay_auto:
            rhob_clean = remove_outliers(rhob)
            nphi_clean = remove_outliers(nphi)
            _, rhob_max_line = min_max_line(rhob_clean, 0.1)
            _, nphi_max_line = min_max_line(nphi_clean, 0.1)
            wetclay_RHOB = np.nanmin(rhob_max_line)
            wetclay_NPHI = np.nanmax(nphi_max_line)
            self.wet_clay_point = (wetclay_NPHI, wetclay_RHOB)
            logger.debug(
                f"Updated wet clay point to: ({wetclay_NPHI:.3f}, {wetclay_RHOB:.3f})"
            )

        # Define dryclay point
        if any(v is None for v in C):
            if C[1] is None:
                raise ValueError(
                    "Cannot calculate dry clay point: dry_clay_point RHOB must be specified"
                )
            dx_dc = float(D[0]) - float(self.wet_clay_point[0])
            dy_dc = float(D[1]) - float(self.wet_clay_point[1])
            if not (np.isfinite(dx_dc) and np.isfinite(dy_dc)) or abs(dy_dc) <= 1e-12:
                raise ValueError(
                    "Cannot calculate dry clay point: fluid and wet clay points must "
                    "have finite, distinct RHOB values"
                )
            # Calculate dryclay_NPHI given dryclay_RHOB along the fluid-wet_clay line
            dryclay_NPHI = float(D[0]) + (float(C[1]) - float(D[1])) * (dx_dc / dy_dc)
            candidate_c = (float(dryclay_NPHI), float(C[1]))
            # When wet_clay was auto-estimated on a sand-dominated interval, projecting
            # through the trend envelope can invert dry_clay to the left of dry_silt.
            # Fall back to the canonical shale NPHI endpoint in Config rather than
            # producing an inverted rock baseline.
            if wet_clay_auto:
                cand_rock_len = float(length_a_b(A, candidate_c))
                cand_inter = line_intersection((A, candidate_c), (D, B))
                cand_valid = (
                    np.isfinite(cand_rock_len)
                    and cand_rock_len > 0.0
                    and all(np.isfinite(coord) for coord in cand_inter)
                )
                cand_ratio = (
                    float(
                        (
                            (float(cand_inter[0]) - float(A[0]))
                            * (candidate_c[0] - float(A[0]))
                            + (float(cand_inter[1]) - float(A[1]))
                            * (candidate_c[1] - float(A[1]))
                        )
                        / (cand_rock_len**2)
                    )
                    if cand_valid
                    else np.nan
                )
                if not np.isfinite(cand_ratio) or not (0.0 < cand_ratio < 1.0):
                    fallback_nphi = float(Config.MINERALS_LOG_VALUE["SHALE"]["NPHI"])
                    logger.warning(
                        "Auto-derived dry_clay_point %s yields invalid reservoir ratio %.4f; "
                        "falling back to configured shale NPHI %.3f.",
                        candidate_c,
                        cand_ratio,
                        fallback_nphi,
                    )
                    candidate_c = (fallback_nphi, float(C[1]))
            C = self.dry_clay_point = candidate_c
            logger.debug(f"Updated dry clay point to: ({C[0]:.3f}, {C[1]:.3f})")

        # Calculate lithology fraction
        vsand, vsilt, vcld = self.lithology_fraction_kuttan_modified(nphi, rhob)

        if np.isfinite(vsand).any():
            logger.debug(
                f"Sand-silt-clay estimation completed - mean vsand: {np.nanmean(vsand):.3f}, "
                f"vsilt: {np.nanmean(vsilt):.3f}, vcld: {np.nanmean(vcld):.3f}"
            )

        return vsand, vsilt, vcld, (nphi_max_line, rhob_max_line)

    def lithology_fraction_kuttan_modified(self, nphi, rhob):
        """Project neutron-density samples onto the sand-clay baseline and solve SSC fractions.

        Following Kuttan et al. (1980, Fig. 8, Eqs. 9-10), let $A$ (quartz $Q$),
        $B$ (dry silt $X$), $C$ (dry clay $M$), and $D$ (fluid $W$) denote the
        configured ``(NPHI, RHOB)`` endpoints. The fluid-silt line $\\overline{DB}$
        intersects the dry matrix baseline $\\overline{AC}$ at point $N$, defining
        the reservoir-limb matrix ratio

        $$
        r=MR_x=\\frac{|AN|}{|AC|}
        $$

        Each log sample $P=(\\phi_N,\\rho_b)$ is projected along $\\overline{DP}$
        to intersect $\\overline{AC}$ at $Y$. The signed projected coordinate $p$
        is measured from the dry clay endpoint $C$ toward the dry sand endpoint
        $A$ along $\\overline{CA}$:

        $$
        p=\\frac{(Y-C)\\cdot(A-C)}{|AC|}
        $$

        For projections inside segment $\\overline{AC}$, $p/L=1-MR$, where
        $L=|AC|$ and $MR=|AY|/|AC|$ is Kuttan et al.'s matrix ratio measured
        from quartz. Samples whose ray intersection $Y$ falls behind $D$
        (negative ray dot product, e.g. extreme gas, coal, or washout near fluid
        density) fall back to orthogonal projection of $P$ onto $\\overline{CA}$
        to avoid sign inversion across infinity.

        Args:
            nphi (np.ndarray or float): Neutron porosity log [v/v].
            rhob (np.ndarray or float): Bulk density log [g/cc].

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Solid-matrix volume
                fractions ``(vsand, vsilt, vcld)`` [v/v of dry matrix] summing
                to 1 (matching the matrix-fraction basis in Ramli et al., 2008,
                Slide 8, rather than bulk-rock dry fractions summing to
                $1-\\phi_t$ as in Kuttan et al., 1980, Eqs. 11-17).

        Assumptions:
            - All four endpoints ($A, B, C, D$) are fully populated finite
              ``(NPHI, RHOB)`` tuples with non-parallel lines $\\overline{AC}$
              and $\\overline{DB}$ and intersection $N$ lying strictly between
              $A$ and $C$ ($0<r<1$).
            - Input ``nphi`` and ``rhob`` are hydrocarbon- and environmentally
              corrected prior to projection.

        References:
            - Kuttan, K., Stockbridge, C.P., Crocker, H., & Remfry, J.G. (1980).
              "Log Interpretation in the Malay Basin." SPWLA 21st Annual Logging
              Symposium, Fig. 8, Eqs. 9-17, pp. 12-16.
            - Ramli, A.H.A., Untam, E.F., Kyi, K.K., & Bonnye, Y. (2008). "Sand
              Silt Clay petrophysical model for evaluating shaly sand reservoirs
              in the Malay Basin." SPWLA Regional Technical Forum, Bangkok,
              Thailand, August 24-27, 2008, Slides 6 and 8.
        """
        logger.debug("Calculating lithology fractions using modified Kuttan model")

        nphi_arr = np.asarray(nphi, dtype=float)
        rhob_arr = np.asarray(rhob, dtype=float)
        if nphi_arr.shape != rhob_arr.shape:
            raise ValueError("nphi and rhob must have the same shape")

        A = self.dry_sand_point
        B = self.dry_silt_point
        C = self.dry_clay_point
        D = self.fluid_point

        rock_len = float(length_a_b(A, C))
        if not np.isfinite(rock_len) or rock_len <= 0.0:
            raise ValueError(
                "Cannot calculate rock baseline: dry_sand_point and dry_clay_point "
                "must be distinct finite coordinates"
            )
        reservoir_intersection = line_intersection((A, C), (D, B))
        if not all(np.isfinite(coord) for coord in reservoir_intersection):
            raise ValueError(
                "Cannot calculate reservoir length: fluid-silt line does not "
                "intersect the sand-clay line"
            )
        dx_ac = float(C[0]) - float(A[0])
        dy_ac = float(C[1]) - float(A[1])
        res_ratio = float(
            (
                (float(reservoir_intersection[0]) - float(A[0])) * dx_ac
                + (float(reservoir_intersection[1]) - float(A[1])) * dy_ac
            )
            / (rock_len**2)
        )
        if not np.isfinite(res_ratio) or not (0.0 < res_ratio < 1.0):
            raise ValueError(
                "Cannot calculate reservoir ratio: fluid-silt intersection must lie "
                f"strictly between dry sand and dry clay endpoints (got {res_ratio:.4f})"
            )

        valid_input = np.isfinite(nphi_arr) & np.isfinite(rhob_arr)
        safe_nphi = np.where(valid_input, nphi_arr, np.nan)
        safe_rhob = np.where(valid_input, rhob_arr, np.nan)
        var_pt = line_intersection((A, C), (D, (safe_nphi, safe_rhob)))
        dx_ca = float(A[0]) - float(C[0])
        dy_ca = float(A[1]) - float(C[1])
        # Parametric ray check from Fluid D -> Data P -> Intersection var_pt:
        # if var_pt lies behind D (ray parameter s < 0, e.g. extreme gas/coal/washout near fluid density),
        # project P orthogonally onto the rock line C -> A to avoid sign inversion across +/- infinity.
        ray_dot = (safe_nphi - float(D[0])) * (var_pt[0] - float(D[0])) + (
            safe_rhob - float(D[1])
        ) * (var_pt[1] - float(D[1]))
        proj_ray = (
            (var_pt[0] - float(C[0])) * dx_ca + (var_pt[1] - float(C[1])) * dy_ca
        ) / rock_len
        proj_ortho = (
            (safe_nphi - float(C[0])) * dx_ca + (safe_rhob - float(C[1])) * dy_ca
        ) / rock_len
        proj_len = np.where(
            valid_input,
            np.where(np.isfinite(proj_ray) & (ray_dot >= 0.0), proj_ray, proj_ortho),
            np.nan,
        )
        if nphi_arr.ndim == 0:
            proj_len = float(proj_len)
        vsand, vsilt, vcld = self.lithology_chart(proj_len, rock_len, res_ratio)

        logger.debug(
            f"Kuttan modified calculation completed for {np.size(vsand)} points"
        )
        return vsand, vsilt, vcld

    def lithology_chart(
        self,
        proj_len,
        rock_len,
        res_ratio,
        silt_at_silt_point: Optional[float] = None,
    ):
        """Evaluate piecewise-linear sand, silt, and clay matrix fractions along the rock line.

        Let $L$ (``rock_len``) be the dry-clay to dry-sand baseline length
        $|AC|$, $r$ (``res_ratio``) the reservoir-limb fraction $|AN|/L=MR_x$,
        $p$ (``proj_len``, clipped to $[0, L]$) the signed projected distance
        measured from the dry clay endpoint $C$ toward the dry sand endpoint $A$
        ($p=0$ at dry clay, $p=(1-r)L$ at the silt point $N$, and $p=L$ at dry
        sand; so $p/L=1-MR$), and $\\eta$ (``silt_at_silt_point``, default
        $0.75$) the peak solid-matrix silt fraction at the silt point $N$
        (corresponding to clay fraction $1-\\eta=0.25$ at $N$).

        In the reservoir (sand-silt) section ($p/L\\geq 1-r$, i.e. $MR\\leq MR_x$),

        $$
        V_{sand}=\\frac{p-(1-r)L}{rL},\\qquad
        V_{silt}=\\eta\\frac{L-p}{rL},\\qquad
        V_{clay}=(1-\\eta)\\frac{L-p}{rL}
        $$

        In the non-reservoir (silt-clay) section ($p/L<1-r$, i.e. $MR>MR_x$),

        $$
        V_{sand}=0,\\qquad
        V_{silt}=\\eta\\frac{p}{(1-r)L},\\qquad
        V_{clay}=1-V_{silt}
        $$

        Args:
            proj_len (float or np.ndarray): Signed projected distance $p$
                measured from the dry clay point $C$ toward the dry sand point
                $A$ along the rock line [crossplot units]. Non-finite entries
                propagate as ``NaN`` across all three outputs.
            rock_len (float): Total Euclidean length $L=|AC|$ of the dry rock
                baseline from sand to clay [crossplot units].
            res_ratio (float): Ratio $r=|AN|/|AC|=MR_x$ of the reservoir limb
                (dry sand to fluid-silt intersection) to the total baseline
                length [dimensionless, $0<r<1$].
            silt_at_silt_point (float, optional): Override for peak silt
                fraction $\\eta\\in[0, 1]$ at the silt point $N$. Defaults to
                ``self.silt_at_silt_point`` (``0.75``).

        Returns:
            tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray]:
                Solid-matrix volume fractions ``(vsand, vsilt, vcld)`` [v/v of
                dry matrix] summing to 1 (or ``NaN`` where ``proj_len`` is
                non-finite).

        Assumptions:
            - ``rock_len > 0`` and ``0 < res_ratio < 1`` so both limb lengths
              ($rL$ and $(1-r)L$) are strictly positive.
            - Out-of-bounds finite projections are clamped to $[0, L]$;
              downstream diagnostic QC should track points falling outside the
              clean sand-clay envelope (e.g., residual gas, coal, or badhole).
            - Relationship to source literature:
              - Setting $\\eta=1.0$ recovers the original Kuttan et al. (1980,
                Eqs. 11-17) mutually exclusive sand-silt / silt-clay limbs on a
                normalized solid-matrix basis (Kuttan et al. express volumes on
                a bulk-rock basis summing to $1-\\phi_t$).
              - The default $\\eta=0.75$ ($V_{silt}=0.75, V_{clay}=0.25$ at $N$)
                follows Ramli et al. (2008, Slide 6) and Kuttan et al. (1980, Figs.
                5-6 core sieve analyses), where Malay Basin silty reservoir
                rocks exhibit high silt and minor concurrent clay along the
                sand-silt limb.

        References:
            - Kuttan, K., Stockbridge, C.P., Crocker, H., & Remfry, J.G. (1980).
              "Log Interpretation in the Malay Basin." SPWLA 21st Annual Logging
              Symposium, Figs. 5, 6, 8, Eqs. 9-17, pp. 7-16.
            - Ramli, A.H.A., Untam, E.F., Kyi, K.K., & Bonnye, Y. (2008). "Sand
              Silt Clay petrophysical model for evaluating shaly sand reservoirs
              in the Malay Basin." SPWLA Regional Technical Forum, Bangkok,
              Thailand, August 24-27, 2008, Slides 6 and 8.
        """
        rock_len_f = float(rock_len)
        res_ratio_f = float(res_ratio)
        if not np.isfinite(rock_len_f) or rock_len_f <= 0.0:
            raise ValueError(f"rock_len must be finite and > 0, got {rock_len}")
        if not np.isfinite(res_ratio_f) or not (0.0 < res_ratio_f < 1.0):
            raise ValueError(
                f"res_ratio must be finite and strictly in (0, 1), got {res_ratio}"
            )
        silt_peak = (
            getattr(self, "silt_at_silt_point", 0.75)
            if silt_at_silt_point is None
            else float(silt_at_silt_point)
        )
        if not np.isfinite(silt_peak) or not (0.0 <= silt_peak <= 1.0):
            raise ValueError(
                f"silt_at_silt_point must be finite and in [0, 1], got {silt_at_silt_point}"
            )

        res_len = rock_len_f * res_ratio_f
        non_res_len = rock_len_f * (1.0 - res_ratio_f)

        if np.ndim(proj_len) == 0:
            proj_f = float(proj_len)
            if not np.isfinite(proj_f):
                return np.nan, np.nan, np.nan
            proj_clamped = float(np.clip(proj_f, 0.0, rock_len_f))
            pt_ratio = proj_clamped / rock_len_f
            if pt_ratio >= (1.0 - res_ratio_f):
                vsand = (proj_clamped - non_res_len) / res_len
                vsilt = silt_peak * (rock_len_f - proj_clamped) / res_len
                vcld = (1.0 - silt_peak) * (rock_len_f - proj_clamped) / res_len
            else:
                vsand = 0.0
                vsilt = silt_peak * proj_clamped / non_res_len
                vcld = 1.0 - vsilt
            return float(vsand), float(vsilt), float(vcld)

        proj_arr = np.asarray(proj_len, dtype=float)
        valid = np.isfinite(proj_arr)
        proj_clamped = np.where(valid, np.clip(proj_arr, 0.0, rock_len_f), np.nan)
        pt_ratio = proj_clamped / rock_len_f
        in_res = valid & (pt_ratio >= (1.0 - res_ratio_f))

        vsand = np.where(
            valid,
            np.where(in_res, (proj_clamped - non_res_len) / res_len, 0.0),
            np.nan,
        )
        vsilt = np.where(
            valid,
            np.where(
                in_res,
                silt_peak * (rock_len_f - proj_clamped) / res_len,
                silt_peak * proj_clamped / non_res_len,
            ),
            np.nan,
        )
        vcld = np.where(
            valid,
            np.where(
                in_res,
                (1.0 - silt_peak) * (rock_len_f - proj_clamped) / res_len,
                1.0 - (silt_peak * proj_clamped / non_res_len),
            ),
            np.nan,
        )
        return vsand, vsilt, vcld
