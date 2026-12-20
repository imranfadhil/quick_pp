"""Modified Kuttan ternary Sand-Silt-Clay (SSC) lithology model."""

import math
from typing import Optional

import numpy as np

from quick_pp import logger
from quick_pp.config import Config
from quick_pp.utils import length_a_b, line_intersection, min_max_line, remove_outliers


class SandSiltClay:
    """A ternary lithology model for sand-silt-clay sequences.

    This model is a modification of Kuttan's litho-porosity model. It uses a
    neutron-density crossplot to estimate the volumetric fractions of sand,
    silt, and clay. Unlike the original binary model, this implementation
    considers reservoir sections as a combination of sand, silt, and clay.
    Fractions are interpolated along a configured endpoint chart and satisfy
    $V_{sand}+V_{silt}+V_{clay}=1$.
    """

    def __init__(
        self,
        dry_sand_point: Optional[tuple[float, float]] = None,
        dry_silt_point: Optional[tuple[float, float]] = None,
        dry_clay_point: Optional[tuple[float, float]] = None,
        fluid_point: Optional[tuple[float, float]] = None,
        wet_clay_point: Optional[tuple[float, float]] = None,
        silt_line_angle: Optional[float] = None,
        **kwargs,
    ):
        """Initializes the SandSiltClay model with specified or default endpoints.

        Args:
            dry_sand_point (tuple, optional): (NPHI, RHOB) for dry sand. Defaults to config values.
            dry_silt_point (tuple, optional): (NPHI, RHOB) for dry silt. Defaults to config values.
            dry_clay_point (tuple, optional): (NPHI, RHOB) for dry clay. Defaults to config values.
            fluid_point (tuple, optional): (NPHI, RHOB) for the formation fluid. Defaults to config values.
            wet_clay_point (tuple, optional): (NPHI, RHOB) for wet clay. Defaults to config values.
            silt_line_angle (float, optional): The angle of the silt line on the crossplot. Defaults to config values.
            **kwargs: Additional keyword arguments accepted for interface compatibility.
        """
        # Initialize the endpoints
        self.dry_sand_point = dry_sand_point or Config.SSC_ENDPOINTS["DRY_SAND_POINT"]
        self.dry_silt_point = dry_silt_point or Config.SSC_ENDPOINTS["DRY_SILT_POINT"]
        self.dry_clay_point = dry_clay_point or Config.SSC_ENDPOINTS["DRY_CLAY_POINT"]
        self.fluid_point = fluid_point or Config.SSC_ENDPOINTS["FLUID_POINT"]
        self.wet_clay_point = wet_clay_point or Config.SSC_ENDPOINTS["WET_CLAY_POINT"]
        self.silt_line_angle = (
            silt_line_angle or Config.SSC_ENDPOINTS["SILT_LINE_ANGLE"]
        )

        logger.debug(
            f"SandSiltClay model initialized with endpoints: sand_point={self.dry_sand_point}, "
            f"silt_point={self.dry_silt_point}, clay_point={self.dry_clay_point}, "
            f"fluid_point={self.fluid_point}, silt_line_angle={self.silt_line_angle}"
        )

    def estimate_lithology(self, nphi, rhob):
        """Estimate sand silt clay lithology volumetrics.

        Args:
            nphi (np.ndarray or float): Neutron Porosity log [v/v].
            rhob (np.ndarray or float): Bulk Density log [g/cc].

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray, tuple]: A tuple containing the volumes of sand, silt, and clay,
                                                               and a tuple with the calculated min/max trend lines for NPHI and RHOB.
        """
        logger.info(f"Estimating sand-silt-clay lithology for {len(nphi)} data points")

        # Initialize the endpoints
        B = self.dry_silt_point
        C = self.dry_clay_point
        D = self.fluid_point

        # Redefine wetclay point
        nphi_max_line = None
        rhob_max_line = None
        if not all(self.wet_clay_point):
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
        if not all(C):
            # Calculate dryclay_NPHI given dryclay_RHOB
            m = (D[1] - self.wet_clay_point[1]) / (D[0] - self.wet_clay_point[0])
            dryclay_NPHI = ((C[1] - D[1]) / m) + D[0]
            C = self.dry_clay_point = (dryclay_NPHI, C[1])
            logger.debug(f"Updated dry clay point to: ({dryclay_NPHI:.3f}, {C[1]:.3f})")

        # Redefine the dry silt point at its configured RHOB value.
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

        # Calculate lithology fraction
        vsand, vsilt, vcld = self.lithology_fraction_kuttan_modified(nphi, rhob)

        logger.debug(
            f"Sand-silt-clay estimation completed - mean vsand: {np.nanmean(vsand):.3f}, "
            f"vsilt: {np.nanmean(vsilt):.3f}, vcld: {np.nanmean(vcld):.3f}"
        )

        return vsand, vsilt, vcld, (nphi_max_line, rhob_max_line)

    def lithology_fraction_kuttan_modified(self, nphi, rhob):
        """Estimate lithology volumetrics based on modified Kuttan's litho-porosity model.

        Args:
            nphi (np.ndarray or float): Neutron Porosity log [v/v].
            rhob (np.ndarray or float): Bulk Density log [g/cc].

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: A tuple containing the volumes of sand, silt, and clay.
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

        rock_len = length_a_b(A, C)
        reservoir_intersection = line_intersection((A, C), (D, B))
        if not all(np.isfinite(coord) for coord in reservoir_intersection):
            raise ValueError(
                "Cannot calculate reservoir length: fluid-silt line does not "
                "intersect the sand-clay line"
            )
        res_len = length_a_b(A, reservoir_intersection)
        res_ratio = res_len / rock_len

        var_pt = line_intersection((A, C), (D, (nphi_arr, rhob_arr)))
        dx_ca = float(A[0]) - float(C[0])
        dy_ca = float(A[1]) - float(C[1])
        # Parametric ray check from Fluid D -> Data P -> Intersection var_pt:
        # if var_pt lies behind D (ray parameter s < 0, e.g. extreme gas/coal/washout near fluid density),
        # project P orthogonally onto the rock line C -> A to avoid sign inversion across +/- infinity.
        ray_dot = (nphi_arr - float(D[0])) * (var_pt[0] - float(D[0])) + (
            rhob_arr - float(D[1])
        ) * (var_pt[1] - float(D[1]))
        proj_ray = (
            (var_pt[0] - float(C[0])) * dx_ca + (var_pt[1] - float(C[1])) * dy_ca
        ) / rock_len
        proj_ortho = (
            (nphi_arr - float(C[0])) * dx_ca + (rhob_arr - float(C[1])) * dy_ca
        ) / rock_len
        proj_len = np.where(
            np.isfinite(proj_ray) & (ray_dot >= 0.0), proj_ray, proj_ortho
        )
        vsand, vsilt, vcld = self.lithology_chart(proj_len, rock_len, res_ratio)

        logger.debug(f"Kuttan modified calculation completed for {len(vsand)} points")
        return vsand, vsilt, vcld

    def lithology_chart(self, proj_len, rock_len, res_ratio):
        """Estimate lithology fraction based on Kuttan's modified chart.

        Let $L$ be the sand-to-clay endpoint distance, $r$ the reservoir-length
        ratio, $p$ the projected distance from the sand endpoint, and
        $\\eta=0.25$ the implementation's empirical silt split. In the reservoir
        section ($p/L\\geq1-r$),

        $$
        V_{sand}=\\frac{p-(1-r)L}{rL},\\qquad
        V_{silt}=\\eta\\frac{L-p}{rL},\\qquad
        V_{clay}=(1-\\eta)\\frac{L-p}{rL}.
        $$

        In the non-reservoir section ($p/L<1-r$),

        $$
        V_{sand}=0,\\qquad
        V_{silt}=\\eta\\frac{p}{(1-r)L},\\qquad
        V_{clay}=1-V_{silt}.
        $$

        The coefficients and endpoint geometry describe this implementation;
        they are not universal mineralogical constants.

        Args:
            proj_len (float or np.ndarray): The signed length of the projected point from the dry clay point along the rock line.
            rock_len (float): The total length of the rock line (sand to clay).
            res_ratio (float): The ratio of the reservoir section length (sand to silt) to the total rock line length.

        Returns:
            tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray]: A tuple containing the volumes of sand, silt, and clay.
        """
        siltclayratio = 0.25  # empirical value
        res_len = rock_len * res_ratio
        non_res_len = rock_len * (1 - res_ratio)
        proj_len_clamped = np.clip(proj_len, 0.0, rock_len)
        pt_ratio = proj_len_clamped / rock_len
        if np.ndim(proj_len) == 0:
            if pt_ratio >= (1 - res_ratio):
                vsand = (proj_len_clamped - non_res_len) / res_len
                vsilt = (-siltclayratio / res_len) * proj_len_clamped + (
                    rock_len * siltclayratio / res_len
                )
                vcld = (-(1 - siltclayratio) / res_len) * proj_len_clamped + (
                    rock_len * (1 - siltclayratio) / res_len
                )
            else:
                vsand = 0.0
                vsilt = (siltclayratio / non_res_len) * proj_len_clamped
                vcld = (-siltclayratio / non_res_len) * proj_len_clamped + 1.0
            return vsand, vsilt, vcld

        in_res = pt_ratio >= (1 - res_ratio)
        vsand = np.where(in_res, (proj_len_clamped - non_res_len) / res_len, 0.0)
        vsilt = np.where(
            in_res,
            (-siltclayratio / res_len) * proj_len_clamped
            + (rock_len * siltclayratio / res_len),
            (siltclayratio / non_res_len) * proj_len_clamped,
        )
        vcld = np.where(
            in_res,
            (-(1.0 - siltclayratio) / res_len) * proj_len_clamped
            + (rock_len * (1.0 - siltclayratio) / res_len),
            (-siltclayratio / non_res_len) * proj_len_clamped + 1.0,
        )
        return vsand, vsilt, vcld
