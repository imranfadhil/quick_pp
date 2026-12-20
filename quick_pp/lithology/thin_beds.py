from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from quick_pp import logger
from quick_pp.config import Config
from quick_pp.porosity import neu_den_xplot_poro
from quick_pp.utils import length_a_b, line_intersection


class ThinBeds:
    """A model for analyzing thin-bedded sand-shale sequences.

    This class implements methods to estimate the volumes of laminated and
    dispersed shale, as well as sand porosity, from neutron-density crossplots
    and the analytical Thomas-Stieber (1975) model. It also includes forward
    and inverse resistivity modeling based on Hagiwara (1995, 1997) to account
    for macroscopic and microscopic electrical anisotropy.
    """

    def __init__(
        self,
        dry_sand_poro: Optional[float] = None,
        dry_shale_poro: Optional[float] = None,
        dry_sand_point: Optional[tuple[float, float]] = None,
        dry_clay_point: Optional[tuple[float, float]] = None,
        fluid_point: Optional[tuple[float, float]] = None,
        **kwargs,
    ):
        """Initializes the ThinBeds model with specified or default endpoints.

        Args:
            dry_sand_poro (float, optional): Porosity of dry sand. Defaults to config values.
            dry_shale_poro (float, optional): Porosity of dry shale. Defaults to config values.
            dry_sand_point (tuple, optional): (NPHI, RHOB) for dry sand. Defaults to config values.
            dry_clay_point (tuple, optional): (NPHI, RHOB) for dry clay. Defaults to config values.
            fluid_point (tuple, optional): (NPHI, RHOB) for the formation fluid. Defaults to config values.
        """
        # Initialize the endpoints
        self.dry_sand_poro = (
            float(dry_sand_poro)
            if dry_sand_poro is not None
            else float(Config.TS_ENDPOINTS["DRY_SAND_PORO"])
        )
        self.dry_shale_poro = (
            float(dry_shale_poro)
            if dry_shale_poro is not None
            else float(Config.TS_ENDPOINTS["DRY_SHALE_POINT_PORO"])
            if "DRY_SHALE_POINT_PORO" in Config.TS_ENDPOINTS
            else float(Config.TS_ENDPOINTS["DRY_SHALE_PORO"])
        )
        self.dry_sand_point = dry_sand_point or Config.TS_ENDPOINTS["DRY_SAND_POINT"]
        self.dry_clay_point = dry_clay_point or Config.TS_ENDPOINTS["DRY_SHALE_POINT"]
        self.fluid_point = fluid_point or Config.TS_ENDPOINTS["FLUID_POINT"]
        self.validate_vertices()
        self.last_lrlc_oob_flag: Optional[np.ndarray] = None
        self.last_oob_below_flag: Optional[np.ndarray] = None
        self.last_oob_above_flag: Optional[np.ndarray] = None
        self.last_laminar_singularity_flag: Optional[np.ndarray] = None

        logger.debug(
            f"ThinBeds model initialized with endpoints: sand_poro={self.dry_sand_poro}, "
            f"shale_poro={self.dry_shale_poro}, sand_point={self.dry_sand_point}, "
            f"clay_point={self.dry_clay_point}, fluid_point={self.fluid_point}"
        )

    def validate_vertices(self, eps: float = 1e-4) -> float:
        """Validate Thomas-Stieber triangle vertex non-degeneracy.

        Checks the signed area / determinant of the dispersed Thomas-Stieber
        triangle with vertices
        $A=(0,\\phi_{sd})$, $B=(1,\\phi_{sh})$, and
        $C=(\\phi_{sd},\\phi_{sd}\\phi_{sh})$:

        $$
        \\det(B-A,C-A)
        =(B_x-A_x)(C_y-A_y)-(B_y-A_y)(C_x-A_x)
        =-\\phi_{sd}(1-\\phi_{sd})
        $$

        Raises ``ValueError`` if $\\phi_{sd}$ / $\\phi_{sh}$ produce a degenerate simplex.

        References:
            Thomas, E.C., and Stieber, S.J. (1975). The Distribution of Shale
            in Sandstone Reservoirs and Its Effect upon Porosity. SPE 4735.
        """
        phi_sd = float(self.dry_sand_poro)
        phi_sh = float(self.dry_shale_poro)
        if not (np.isfinite(phi_sd) and np.isfinite(phi_sh)):
            raise ValueError(
                "Thomas-Stieber endpoints dry_sand_poro and dry_shale_poro must be finite."
            )
        if not (0.0 < phi_sd < 1.0):
            raise ValueError(
                f"Degenerate Thomas-Stieber vertex: dry_sand_poro={phi_sd} must lie strictly in (0, 1)."
            )
        if not (0.0 <= phi_sh < 1.0):
            raise ValueError(
                f"Degenerate Thomas-Stieber vertex: dry_shale_poro={phi_sh} must lie in [0, 1)."
            )
        v_ab = np.array([1.0, phi_sh - phi_sd], dtype=float)
        v_ac = np.array([phi_sd, phi_sd * phi_sh - phi_sd], dtype=float)
        det_abs = abs(float(v_ab[0] * v_ac[1] - v_ab[1] * v_ac[0]))
        if det_abs <= eps:
            raise ValueError(
                f"Degenerate Thomas-Stieber simplex (|det|={det_abs:.2e} <= {eps:.1e}) "
                f"for dry_sand_poro={phi_sd}, dry_shale_poro={phi_sh}."
            )
        return det_abs

    @staticmethod
    def _project_point_to_segment(
        px: np.ndarray, py: np.ndarray, ax: float, ay: float, bx: float, by: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dx, dy = bx - ax, by - ay
        denom = max(dx * dx + dy * dy, 1e-12)
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / denom, 0.0, 1.0)
        qx = ax + t * dx
        qy = ay + t * dy
        dist2 = (px - qx) ** 2 + (py - qy) ** 2
        return qx, qy, dist2

    def project_to_valid_simplex(
        self, phit: np.ndarray, vshale: np.ndarray, tol: float = 1e-6
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Classify out-of-simplex points and orthogonally project them onto the
        valid Thomas-Stieber quadrilateral ``A-C-B-D``.

        Returns ``(phit_proj, vsh_proj, lrlc_oob_flag)``.
        """
        phi_sd = float(self.dry_sand_poro)
        phi_sh = float(self.dry_shale_poro)
        vsh = np.asarray(vshale, dtype=float)
        phi = np.asarray(phit, dtype=float)

        # Valid quadrilateral boundaries:
        # Lower envelope: A(0, phi_sd) -> C(phi_sd, phi_sd*phi_sh) -> B(1, phi_sh)
        # Upper envelope: A(0, phi_sd) -> D(1-phi_sd, phi_sd + (1-phi_sd)*phi_sh) -> B(1, phi_sh)
        vsh_c = np.clip(vsh, 0.0, 1.0)
        phi_low = np.where(
            vsh_c <= phi_sd,
            phi_sd - vsh_c * (1.0 - phi_sh),
            vsh_c * phi_sh,
        )
        phi_high = np.where(
            vsh_c <= (1.0 - phi_sd),
            phi_sd + vsh_c * phi_sh,
            phi_sh + (1.0 - vsh_c) * (1.0 - phi_sh),
        )
        finite = np.isfinite(phi) & np.isfinite(vsh)
        oob_below = finite & (phi < phi_low - tol)
        oob_above = finite & (phi > phi_high + tol)
        self.last_oob_below_flag = oob_below.astype(np.int8)
        self.last_oob_above_flag = oob_above.astype(np.int8)
        oob = finite & ((vsh < -tol) | (vsh > 1.0 + tol) | oob_below | oob_above)
        if not np.any(oob):
            return phi.copy(), vsh.copy(), oob.astype(np.int8)

        A = (0.0, phi_sd)
        B = (1.0, phi_sh)
        C = (phi_sd, phi_sd * phi_sh)
        D = (1.0 - phi_sd, phi_sd + (1.0 - phi_sd) * phi_sh)
        edges = [(A, C), (C, B), (A, D), (D, B)]

        vsh_out = vsh.copy()
        phi_out = phi.copy()
        idx = np.where(oob)[0]
        px, py = vsh[idx], phi[idx]
        best_d2 = np.full(len(idx), np.inf, dtype=float)
        best_x = px.copy()
        best_y = py.copy()
        for (ax, ay), (bx, by) in edges:
            qx, qy, d2 = self._project_point_to_segment(px, py, ax, ay, bx, by)
            better = d2 < best_d2
            best_d2 = np.where(better, d2, best_d2)
            best_x = np.where(better, qx, best_x)
            best_y = np.where(better, qy, best_y)
        vsh_out[idx] = np.clip(best_x, 0.0, 1.0)
        phi_out[idx] = np.clip(best_y, 0.0, 1.0)
        return phi_out, vsh_out, oob.astype(np.int8)

    def estimate_litho_poro(self, nphi, rhob):
        """Estimate laminated, dispersed, and structural shale from neutron-density crossplot.

        Args:
            nphi (np.ndarray or float): Neutron Porosity log [v/v].
            rhob (np.ndarray or float): Bulk Density log [g/cc].

        Returns:
            tuple: A tuple containing volumes of sand, shale, total porosity, laminated shale,
                   dispersed shale, dispersed sand, sand porosity, structural shale,
                   sand-lamina porosity, and effective porosity.
        """
        logger.info(
            f"Estimating thin bed lithology and porosity for {len(nphi)} data points"
        )

        nphi_arr = np.asarray(nphi, dtype=float)
        rhob_arr = np.asarray(rhob, dtype=float)
        if nphi_arr.shape != rhob_arr.shape:
            raise ValueError("nphi and rhob must have the same shape")

        # Calculate porosity
        phit = neu_den_xplot_poro(
            nphi_arr,
            rhob_arr,
            model="ss",
            dry_min1_point=self.dry_sand_point,
            dry_clay_point=self.dry_clay_point,
        )

        A = self.dry_sand_point
        C = self.dry_clay_point
        D = self.fluid_point
        rocklithofrac = length_a_b(A, C)

        var_pt = line_intersection((A, C), (D, (nphi_arr, rhob_arr)))
        projlithofrac = length_a_b(var_pt, A)
        vshale = projlithofrac / rocklithofrac
        vsand = 1.0 - vshale

        (
            vsh_lam,
            vsh_dis,
            vsand_dis,
            phit_sand,
            vsh_str,
            phisand_ts,
            phie_ts,
        ) = self.litho_poro_fraction(phit, vshale)

        logger.debug(
            f"Thin bed estimation completed - mean vsand: {np.nanmean(vsand):.3f}, "
            f"vshale: {np.nanmean(vshale):.3f}, vsh_lam: {np.nanmean(vsh_lam):.3f}, "
            f"vsh_dis: {np.nanmean(vsh_dis):.3f}, vsh_str: {np.nanmean(vsh_str):.3f}"
        )

        return (
            vsand,
            vshale,
            phit,
            vsh_lam,
            vsh_dis,
            vsand_dis,
            phit_sand,
            vsh_str,
            phisand_ts,
            phie_ts,
        )

    def litho_poro_fraction(self, phit, vshale):
        """Estimate laminated, dispersed, and structural shale and sand porosity.

        The Thomas-Stieber endpoint construction uses clean-sand porosity
        $\\phi_{sd}$, shale porosity $\\phi_{sh}$, total porosity $\\phi_t$, and
        shale fraction $V_{sh}$. The dispersed, structural, and laminated
        boundaries are

        $$
        \\phi_{dis}=\\phi_{sd}-V_{sh}(1-\\phi_{sh}),\\qquad
        \\phi_{str}=\\phi_{sd}+V_{sh}\\phi_{sh},\\qquad
        \\phi_{lam}=\\phi_{sd}+(\\phi_{sh}-\\phi_{sd})V_{sh}.
        $$

        Points below the laminated boundary use the dispersed branch; points
        above it use the structural branch:

        $$
        V_{lam}^{dis}=\\frac{\\phi_t-\\phi_{dis}}{1-\\phi_{sd}},\\qquad
        V_{lam}^{str}=\\frac{\\phi_{sd}+V_{sh}\\phi_{sh}-\\phi_t}{\\phi_{sd}}.
        $$

        Component closure and intrinsic sand-lamina/effective porosity are

        $$
        V_{lam}+V_{dis}+V_{str}=V_{sh},\\qquad
        \\phi_{sand}=\\frac{\\phi_t-V_{lam}\\phi_{sh}}{1-V_{lam}},\\qquad
        \\phi_e=\\phi_t-(V_{lam}+V_{dis}+V_{str})\\phi_{sh}.
        $$

        Args:
            phit (np.ndarray or float): Total porosity [v/v].
            vshale (np.ndarray or float): Volume of shale [v/v].

        Returns:
            tuple: A tuple containing (vsh_lam, vsh_dis, vsand_dis, phit_sand,
                   vsh_str, phisand_ts, phie_ts), where vsh_str is structural
                   shale volume, phisand_ts mirrors phit_sand, and phie_ts is
                   the effective (non-clay-bound) porosity estimate.

        References:
            Thomas, E.C., and Stieber, S.J. (1975). The Distribution of Shale
            in Sandstone Reservoirs and Its Effect upon Porosity. SPE 4735.
            Mavko, G., Mukerji, T., and Dvorkin, J. (2009). The Rock Physics
            Handbook, 2nd ed. Cambridge University Press, Figs. 5.3.2 and 5.3.5.
        """
        logger.debug(
            "Calculating lithology-porosity fractions for thin beds using Thomas-Stieber model"
        )

        vsh_arr = np.asarray(vshale, dtype=float)
        phit_arr = np.asarray(phit, dtype=float)
        is_scalar = vsh_arr.ndim == 0 and phit_arr.ndim == 0
        vsh_arr = np.atleast_1d(vsh_arr)
        phit_arr = np.atleast_1d(phit_arr)

        if vsh_arr.shape != phit_arr.shape:
            raise ValueError("phit and vshale must have the same shape")

        phi_sd = float(self.dry_sand_poro)
        phi_sh = float(self.dry_shale_poro)

        # Project out-of-simplex samples onto the valid Thomas-Stieber quadrilateral
        phit_proj, vsh_proj, oob_flag = self.project_to_valid_simplex(phit_arr, vsh_arr)
        self.last_lrlc_oob_flag = oob_flag

        vsh_clipped = np.clip(vsh_proj, 0.0, 1.0)

        # Dispersed shale baseline: all sand pores filled by dispersed shale particles
        phi_dis = phi_sd - vsh_proj * (1.0 - phi_sh)
        # Laminated line A->B: separates dispersed (below) from structural (above)
        phi_lam = phi_sd + (phi_sh - phi_sd) * vsh_proj

        # Region-based classification: below the laminated line is the dispersed
        # triangle A-B-C; above it is the structural triangle A-B-D.
        dispersed_region = phit_proj <= phi_lam

        # Dispersed branch: laminated fraction from Phi = (1 - Vlam)*Phi_sand + Vlam*Phi_sh
        vsh_lam_dis = (phit_proj - phi_dis) / max(1.0 - phi_sd, 1e-4)
        vsh_lam_dis = np.clip(vsh_lam_dis, 0.0, vsh_clipped)

        # Structural branch: shale grains replace clean sand grains
        # Phi = (1 - Vsh)*Phi_sd + Vsh*Phi_sh with Vlam laminae:
        # Phi = (1 - Vlam)*(Phi_sd + Vstr*Phi_sh) + Vlam*Phi_sh
        vsh_lam_str = (phi_sd + vsh_proj * phi_sh - phit_proj) / max(phi_sd, 1e-4)
        vsh_lam_str = np.clip(vsh_lam_str, 0.0, vsh_clipped)

        vsh_lam = np.where(dispersed_region, vsh_lam_dis, vsh_lam_str)
        vsh_dis = np.where(dispersed_region, vsh_clipped - vsh_lam_dis, 0.0)
        vsh_str = np.where(dispersed_region, 0.0, vsh_clipped - vsh_lam_str)
        vsh_lam = np.clip(vsh_lam, 0.0, 1.0)
        vsh_dis = np.clip(vsh_dis, 0.0, 1.0)
        vsh_str = np.clip(vsh_str, 0.0, 1.0)

        # Guard laminar sand fraction (1 - Vlam < 0.02 singularity)
        laminar_singularity = (1.0 - vsh_lam) < 0.02
        self.last_laminar_singularity_flag = laminar_singularity.astype(np.int8)
        sand_lam_frac = np.maximum(1.0 - vsh_lam, 0.02)

        # Dispersed shale within sand lamina & dispersed sand fraction
        v_dis_sand = np.clip(vsh_dis / sand_lam_frac, 0.0, 1.0)
        vsand_dis = np.clip(1.0 - v_dis_sand, 0.0, 1.0)

        # Intrinsic sand lamina porosity Phi_sand:
        # In laminated shaly sand: Phi = (1 - Vlam)*Phi_sand + Vlam*Phi_sh
        # Hence: Phi_sand = (Phi - Vlam * Phi_sh) / (1 - Vlam)
        phit_sand = (phit_proj - vsh_lam * phi_sh) / sand_lam_frac

        # In pure shale limit (1 - Vlam < 0.02), phit_sand smoothly limits to phi_sd
        phit_sand = np.where(laminar_singularity | (vsh_lam >= 0.95), phi_sd, phit_sand)
        # Ensure physical bounds: Phi_sand >= bulk Phi in sands, capped at reasonable max
        phit_sand = np.clip(
            np.maximum(phit_sand, phit_proj),
            0.0,
            max(phi_sd * 1.15, 0.45),
        )

        # Effective porosity: total porosity minus clay-bound water held by all
        # shale modes (laminated + dispersed + structural):
        # Phi_e = Phi_T - (Vlam + Vdis + Vstr) * Phi_sh = (1 - Vlam) * Phi_e_sand
        phie_ts = np.clip(
            phit_proj - (vsh_lam + vsh_dis + vsh_str) * phi_sh,
            0.0,
            phit_proj,
        )

        logger.debug(
            f"Lithology-porosity fraction calculation completed for {len(vsh_lam)} points"
        )
        if is_scalar:
            return (
                float(vsh_lam[0]),
                float(vsh_dis[0]),
                float(vsand_dis[0]),
                float(phit_sand[0]),
                float(vsh_str[0]),
                float(phit_sand[0]),
                float(phie_ts[0]),
            )
        return vsh_lam, vsh_dis, vsand_dis, phit_sand, vsh_str, phit_sand, phie_ts

    def resistivity_modelling(self, vsh_lam, rsand, rv_shale, rh_shale, theta):
        """Calculate the apparent resistivity of laminated sand-shale based on Hagiwara (1995).

        Horizontal layers combine in parallel conductivity, and vertical layers
        in series resistivity. The apparent response at relative dip $\\theta$ is

        $$
        R_h=\\left(\\frac{V_{lam}}{R_{h,sh}}+
                   \\frac{1-V_{lam}}{R_{sand}}\\right)^{-1},\\qquad
        R_v=V_{lam}R_{v,sh}+(1-V_{lam})R_{sand},
        $$
        $$
        R_a=\\frac{R_h}{\\sqrt{\\cos^2\\theta+
                    (R_h/R_v)\\sin^2\\theta}}.
        $$

        Args:
            vsh_lam (np.ndarray or float): Fraction of laminated shale.
            rsand (np.ndarray or float): Resistivity of the sand layers [Ohm.m].
            rv_shale (np.ndarray or float): Vertical resistivity of the shale layers [Ohm.m].
            rh_shale (np.ndarray or float): Horizontal resistivity of the shale layers [Ohm.m].
            theta (np.ndarray or float): The relative dip angle in degrees.

        Returns:
            np.ndarray or float: The modeled apparent resistivity of the formation [Ohm.m].

        References:
            Moran, J.H., and Gianzero, S. (1979). Effects of formation
            anisotropy on resistivity-logging measurements. Geophysics, 44(7),
            1266-1286. https://doi.org/10.1190/1.1441006
            Hagiwara, T. (1995). Induction Log Analysis of Thinly Laminated
            Sand/Shale Formation. SPE Formation Evaluation, 10(2), 86-90.
            https://doi.org/10.2118/25361-PA
        """
        logger.debug(
            f"Calculating resistivity using Hagiwara (1995) model with theta={theta}°"
        )
        vsh_lam_arr = np.asarray(vsh_lam, dtype=float)
        is_scalar = vsh_lam_arr.ndim == 0
        vsh_lam_arr = np.atleast_1d(vsh_lam_arr)

        csd = 1.0 / np.maximum(rsand, 1e-4)
        csh = 1.0 / np.maximum(rh_shale, 1e-4)

        # Parallel horizontal conductivity
        ch = csh * vsh_lam_arr + csd * (1.0 - vsh_lam_arr)
        rh = 1.0 / np.maximum(ch, 1e-6)

        # Series vertical resistivity
        rv = rv_shale * vsh_lam_arr + rsand * (1.0 - vsh_lam_arr)

        # Apparent resistivity at relative dip angle theta (Moran & Gianzero 1979, Hagiwara 1995)
        rad = np.radians(theta)
        cos2 = np.cos(rad) ** 2
        sin2 = np.sin(rad) ** 2
        ratio = rh / np.maximum(rv, 1e-4)
        denom = np.sqrt(np.maximum(cos2 + ratio * sin2, 1e-6))
        ra = rh / denom

        if is_scalar:
            return float(ra[0])
        return ra

    def invert_sand_resistivity(
        self,
        rt: np.ndarray | float,
        vsh_lam: np.ndarray | float,
        rh_shale: float,
        rv_shale: Optional[float] = None,
        theta: float = 0.0,
        *,
        min_sand_frac: float = 0.02,
        min_rsand: float = 0.05,
        max_rsand: float = 5000.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Invert true sand-lamina resistivity ``Rsand`` from measured apparent resistivity ``Rt``.

        Inverts the exact Hagiwara (1995) / Moran and Gianzero (1979)
        anisotropic forward model:

        $$
        C_h=\\frac{V_{lam}}{R_{h,sh}}+
            \\frac{1-V_{lam}}{R_{sand}},\\qquad
        R_h=C_h^{-1},\\qquad
        R_v=V_{lam}R_{v,sh}+(1-V_{lam})R_{sand},
        $$
        $$
        R_a=\\frac{R_h}{\\sqrt{\\cos^2\\theta+
                    (R_h/R_v)\\sin^2\\theta}}.
        $$

        Unlike heuristic conductivity damping or $\\max(R_{inv},R_t)$ floors, this solver:
        - Preserves exact parallel-conductivity inversion at $\\theta=0$ (including saline
          wet sands where $R_{sand}<R_t<R_{h,sh}$).
        - Accounts for relative dip angle $\\theta$ and vertical shale resistivity
          $R_{v,sh}$ via monotonic log-space bracketed Newton-bisection when $\\theta>0$.
        - Flags and masks laminar singularities
          ($1-V_{lam}<f_{sand,min}$ or measured $R_t$ at/above
          $R_{h,sh}/(V_{lam}\\cos\\theta)$) as NaN rather than silently injecting
          an arbitrary hydrocarbon prior.

        References:
            Moran, J.H., and Gianzero, S. (1979). Effects of formation
            anisotropy on resistivity-logging measurements. Geophysics, 44(7),
            1266-1286. https://doi.org/10.1190/1.1441006
            Hagiwara, T. (1995). Induction Log Analysis of Thinly Laminated
            Sand/Shale Formation. SPE Formation Evaluation, 10(2), 86-90.
            https://doi.org/10.2118/25361-PA

        Returns:
            ``(rsand_inv, singularity_flag)`` arrays matching the broadcast shape of ``rt`` and ``vsh_lam``.
        """
        rt_arr = np.atleast_1d(np.asarray(rt, dtype=float))
        vlam_arr = np.atleast_1d(np.asarray(vsh_lam, dtype=float))
        rt_arr, vlam_arr = np.broadcast_arrays(rt_arr, vlam_arr)
        rt_arr = rt_arr.astype(float, copy=False)
        vlam_arr = np.clip(vlam_arr.astype(float, copy=False), 0.0, 1.0)

        rh_sh = max(float(rh_shale), 1e-4)
        rv_sh = max(float(rv_shale) if rv_shale is not None else rh_sh, 1e-4)
        theta_clamped = max(0.0, min(float(theta), 89.9))
        rad = np.radians(theta_clamped)
        cos_t = float(np.cos(rad))
        cos2 = cos_t * cos_t
        sin2 = float(np.sin(rad)) ** 2

        sand_frac = 1.0 - vlam_arr
        finite_in = np.isfinite(rt_arr) & (rt_arr > 0.0) & np.isfinite(vlam_arr)
        low_sand = (~np.isfinite(sand_frac)) | (sand_frac < float(min_sand_frac))

        rsand_out = np.full(rt_arr.shape, np.nan, dtype=float)
        singularity = np.zeros(rt_arr.shape, dtype=np.int8)
        singularity[finite_in & low_sand] = 1

        clean_mask = finite_in & (~low_sand) & (vlam_arr <= 1e-6)
        if np.any(clean_mask):
            rsand_out[clean_mask] = np.clip(rt_arr[clean_mask], min_rsand, max_rsand)

        work_mask = finite_in & (~low_sand) & (vlam_arr > 1e-6)
        if not np.any(work_mask):
            return rsand_out, singularity

        rt_w = rt_arr[work_mask]
        vl_w = vlam_arr[work_mask]
        sf_w = sand_frac[work_mask]

        if sin2 < 1e-8:
            # Closed-form horizontal parallel conductivity inverse (theta = 0 deg)
            c_sand = (1.0 / rt_w - vl_w / rh_sh) / sf_w
            valid_c = np.isfinite(c_sand) & (c_sand > (1.0 / max_rsand))
            r_inv = np.where(valid_c, 1.0 / np.where(valid_c, c_sand, 1.0), np.nan)
            r_inv = np.where(valid_c, np.clip(r_inv, min_rsand, max_rsand), np.nan)
            sing_w = (~valid_c).astype(np.int8)
        else:
            # Exact dip-aware monotonic inversion of Hagiwara (1995) R_a(Rsand) = Rt
            # Upper bound of achievable R_a at Rsand = max_rsand and lower bound at min_rsand
            def _eval_ra(r_s: np.ndarray) -> np.ndarray:
                ch = vl_w / rh_sh + sf_w / r_s
                rh = 1.0 / np.maximum(ch, 1e-9)
                rv = vl_w * rv_sh + sf_w * r_s
                ratio = rh / np.maximum(rv, 1e-9)
                return rh / np.sqrt(np.maximum(cos2 + ratio * sin2, 1e-9))

            ra_lo = _eval_ra(np.full_like(rt_w, min_rsand))
            ra_hi = _eval_ra(np.full_like(rt_w, max_rsand))

            # Singularity: measured Rt meets or exceeds the achievable high-Rsand ceiling
            above_max = rt_w >= ra_hi
            below_min = rt_w <= ra_lo
            solve_ok = (~above_max) & (~below_min)

            r_inv = np.full_like(rt_w, np.nan)
            r_inv[below_min] = min_rsand
            sing_w = above_max.astype(np.int8)

            if np.any(solve_ok):
                lo = np.full(int(np.sum(solve_ok)), np.log(min_rsand), dtype=float)
                hi = np.full(int(np.sum(solve_ok)), np.log(max_rsand), dtype=float)
                rt_sub = rt_w[solve_ok]
                vl_sub = vl_w[solve_ok]
                sf_sub = sf_w[solve_ok]
                log_rt = np.log(rt_sub)

                # Vectorized bisection in log-space (40 steps -> < 1e-10 relative error)
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    r_mid = np.exp(mid)
                    ch_m = vl_sub / rh_sh + sf_sub / r_mid
                    rh_m = 1.0 / np.maximum(ch_m, 1e-9)
                    rv_m = vl_sub * rv_sh + sf_sub * r_mid
                    ra_m = rh_m / np.sqrt(
                        np.maximum(cos2 + (rh_m / np.maximum(rv_m, 1e-9)) * sin2, 1e-9)
                    )
                    too_low = np.log(np.maximum(ra_m, 1e-12)) < log_rt
                    lo = np.where(too_low, mid, lo)
                    hi = np.where(too_low, hi, mid)

                r_inv[solve_ok] = np.clip(np.exp(0.5 * (lo + hi)), min_rsand, max_rsand)

        rsand_out[work_mask] = r_inv
        singularity[work_mask] = sing_w
        return rsand_out, singularity

    def apparent_resistivity(self, rv, rh, theta):
        """Calculate the apparent resistivity based on Hagiwara (1997) / Moran & Gianzero (1979).

        $$
        R_a=\\frac{R_h}{\\sqrt{\\cos^2\\theta+
                    (R_h/R_v)\\sin^2\\theta}}
        $$

        Args:
            rv (np.ndarray or float): Vertical resistivity of the formation [Ohm.m].
            rh (np.ndarray or float): Horizontal resistivity of the formation [Ohm.m].
            theta (np.ndarray or float): The relative dip angle in degrees.

        Returns:
            np.ndarray or float: The apparent resistivity [Ohm.m].

        References:
            Moran, J.H., and Gianzero, S. (1979). Effects of formation
            anisotropy on resistivity-logging measurements. Geophysics, 44(7),
            1266-1286. https://doi.org/10.1190/1.1441006
            Hagiwara, T. (1997). "Macroscopic Anisotropy" Approach to Analysis
            of Thinly Laminated Sand/Shale Sequences. SPE 38669-MS.
            https://doi.org/10.2118/38669-MS
        """
        logger.debug(
            f"Calculating apparent resistivity using Hagiwara (1997) with theta={theta}°"
        )
        rv_arr = np.asarray(rv, dtype=float)
        rh_arr = np.asarray(rh, dtype=float)
        is_scalar = rv_arr.ndim == 0 and rh_arr.ndim == 0
        rv_arr = np.atleast_1d(rv_arr)
        rh_arr = np.atleast_1d(rh_arr)

        rad = np.radians(theta)
        cos2 = np.cos(rad) ** 2
        sin2 = np.sin(rad) ** 2
        ratio = rh_arr / np.maximum(rv_arr, 1e-4)
        ra = rh_arr / np.sqrt(np.maximum(cos2 + ratio * sin2, 1e-6))

        if is_scalar:
            return float(ra[0])
        return ra

    def sand_resistivity_macro(self, rv, rh, rshale):
        """Calculate the macroscopic resistivity of the sand layers based on Hagiwara (1997).

        In a macroscopically anisotropic laminated medium:

        $$
        R_v=(1-V_{lam})R_{sand}+V_{lam}R_{sh},\\qquad
        \\frac{1}{R_h}=\\frac{1-V_{lam}}{R_{sand}}+
                       \\frac{V_{lam}}{R_{sh}}.
        $$

        Eliminating $V_{lam}$ gives

        $$
        R_{sand}=R_h\\frac{R_v-R_{sh}}{R_h-R_{sh}}.
        $$

        Args:
            rv (np.ndarray or float): Vertical resistivity of the formation [Ohm.m].
            rh (np.ndarray or float): Horizontal resistivity of the formation [Ohm.m].
            rshale (float): Resistivity of the shale [Ohm.m].

        Returns:
            np.ndarray or float: The macroscopic resistivity of the sand layers [Ohm.m].

        References:
            Hagiwara, T. (1997). "Macroscopic Anisotropy" Approach to Analysis
            of Thinly Laminated Sand/Shale Sequences. SPE 38669-MS.
            https://doi.org/10.2118/38669-MS
        """
        logger.debug("Calculating macroscopic sand resistivity")
        rv_arr = np.asarray(rv, dtype=float)
        rh_arr = np.asarray(rh, dtype=float)
        is_scalar = rv_arr.ndim == 0 and rh_arr.ndim == 0
        rv_arr = np.atleast_1d(rv_arr)
        rh_arr = np.atleast_1d(rh_arr)

        num = rv_arr - rshale
        den = rh_arr - rshale
        valid = np.abs(den) > 1e-4
        rsand = np.where(valid, rh_arr * (num / np.where(valid, den, 1.0)), rh_arr)
        rsand = np.clip(rsand, 0.05, 5000.0)

        if is_scalar:
            return float(rsand[0])
        return rsand

    def sand_resistivity_micro(self, rv, rh, rv_shale, rh_shale):
        """Calculate the microscopic anisotropy resistivity of the sand based on Hagiwara (1997).

        Accounts for intrinsic shale microscopic anisotropy (Rv_shale != Rh_shale) by
        solving the coupled laminated sand-shale tensor equations

        $$
        \\frac{1}{R_h}=\\frac{V_{lam}}{R_{h,sh}}+
                     \\frac{1-V_{lam}}{R_{sand}},\\qquad
        R_v=V_{lam}R_{v,sh}+(1-V_{lam})R_{sand}.
        $$

        Eliminating $V_{lam}$ yields

        $$
        \\left(1-\\frac{R_{h,sh}}{R_h}\\right)R_{sand}^2
        -\\left(R_v-\\frac{R_{h,sh}}{R_h}R_{v,sh}\\right)R_{sand}
        +R_{h,sh}(R_v-R_{v,sh})=0.
        $$

        Args:
            rv (np.ndarray or float): Vertical resistivity of the formation [Ohm.m].
            rh (np.ndarray or float): Horizontal resistivity of the formation [Ohm.m].
            rv_shale (float): Vertical resistivity of the shale [Ohm.m].
            rh_shale (float): Horizontal resistivity of the shale [Ohm.m].

        Returns:
            np.ndarray or float: The microscopic resistivity of the sand layers [Ohm.m].

        References:
            Hagiwara, T. (1997). "Macroscopic Anisotropy" Approach to Analysis
            of Thinly Laminated Sand/Shale Sequences. SPE 38669-MS.
            https://doi.org/10.2118/38669-MS
        """
        logger.debug("Calculating microscopic sand resistivity")
        rv_arr = np.asarray(rv, dtype=float)
        rh_arr = np.asarray(rh, dtype=float)
        is_scalar = rv_arr.ndim == 0 and rh_arr.ndim == 0
        rv_arr = np.atleast_1d(rv_arr)
        rh_arr = np.atleast_1d(rh_arr)

        rh_sh = max(float(rh_shale), 1e-4)
        rv_sh = max(float(rv_shale), 1e-4)
        ratio_h = rh_sh / np.maximum(rh_arr, 1e-4)
        a_coef = 1.0 - ratio_h
        b_coef = rv_arr - ratio_h * rv_sh
        c_coef = rh_sh * (rv_arr - rv_sh)

        disc = np.maximum(b_coef * b_coef - 4.0 * a_coef * c_coef, 0.0)
        valid_a = np.abs(a_coef) > 1e-4
        safe_a = np.where(valid_a, a_coef, 1.0)
        r_quad = (b_coef + np.sqrt(disc)) / (2.0 * safe_a)
        r_micro = np.where(valid_a & (r_quad > 0.0), r_quad, rh_arr)
        r_micro = np.clip(r_micro, 0.05, 5000.0)

        if is_scalar:
            return float(r_micro[0])
        return r_micro

    def intrinsic_sand_resistivity_and_sw(
        self,
        rt: np.ndarray,
        vsh_lam: np.ndarray,
        rshale: float,
        phit_sand: np.ndarray,
        rw: float,
        *,
        a: float = 1.0,
        m: float = 2.0,
        n: float = 2.0,
        min_sand_frac: float = 0.02,
    ) -> dict[str, np.ndarray]:
        """Compute intrinsic sand-lamina resistivity ``Rt_sand`` and water saturation ``Sw_sand``
        with an explicit ``(1 - Vlam) < min_sand_frac`` singularity guard.

        From parallel horizontal conductivity:

        $$
        \\frac{1}{R_t}=\\frac{V_{lam}}{R_{sh}}+
                      \\frac{1-V_{lam}}{R_{t,sand}},\\qquad
        R_{t,sand}=\\frac{1-V_{lam}}{1/R_t-V_{lam}/R_{sh}}.
        $$

        The derived water saturation follows Archie:

        $$
        S_{w,sand}=\\left(
        \\frac{aR_w}{\\phi_{sand}^mR_{t,sand}}\\right)^{1/n}.
        $$

        Samples with ``1 - Vlam < 0.02`` (pure shale limit) or non-positive sand conductivity
        are masked to ``NaN`` and flagged in ``laminar_singularity_flag`` instead of dividing
        by near-zero.

        References:
            Archie, G.E. (1942). The Electrical Resistivity Log as an Aid in
            Determining Some Reservoir Characteristics. Transactions of the
            AIME, 146(1), 54-62.
            Hagiwara, T. (1995). Induction Log Analysis of Thinly Laminated
            Sand/Shale Formation. SPE Formation Evaluation, 10(2), 86-90.
            https://doi.org/10.2118/25361-PA
        """
        rt_arr = np.atleast_1d(np.asarray(rt, dtype=float))
        vlam = np.atleast_1d(np.asarray(vsh_lam, dtype=float))
        phi_sd = np.atleast_1d(np.asarray(phit_sand, dtype=float))

        sand_frac = 1.0 - vlam
        singularity = (~np.isfinite(sand_frac)) | (sand_frac < float(min_sand_frac))
        valid_rt = np.isfinite(rt_arr) & (rt_arr > 0.0) & (float(rshale) > 0.0)
        c_sand = np.where(
            (~singularity) & valid_rt,
            (1.0 / np.where(valid_rt, rt_arr, 1.0) - vlam / max(float(rshale), 1e-6))
            / np.where(~singularity, sand_frac, 1.0),
            np.nan,
        )
        valid_cs = np.isfinite(c_sand) & (c_sand > 1e-6)
        rt_sand = np.where(valid_cs, 1.0 / np.where(valid_cs, c_sand, 1.0), np.nan)

        valid_sw = (
            np.isfinite(rt_sand)
            & (rt_sand > 0.0)
            & np.isfinite(phi_sd)
            & (phi_sd > 1e-4)
            & (float(rw) > 0.0)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            sw_raw = np.where(
                valid_sw,
                (
                    (float(a) * float(rw))
                    / (
                        np.power(np.where(valid_sw, phi_sd, 1.0), float(m))
                        * np.where(valid_sw, rt_sand, 1.0)
                    )
                )
                ** (1.0 / float(n)),
                np.nan,
            )
        sw_sand = np.where(np.isfinite(sw_raw), np.clip(sw_raw, 0.0, 1.0), np.nan)
        return {
            "RT_SAND": rt_sand,
            "SW_SAND": sw_sand,
            "LAMINAR_SINGULARITY_FLAG": singularity.astype(np.int8),
        }


def vsh_phit_xplot(vsh, phit, dry_sand_poro: float, dry_shale_poro: float, **kwargs):
    """Generate a Vshale vs. Porosity crossplot for thin bed analysis.

    This plot helps visualize the distribution of data points relative to
    laminated, dispersed, and structural shale models.

    Args:
        vsh (np.ndarray): An array of shale volume fractions.
        phit (np.ndarray): An array of total porosity values.
        dry_sand_poro (float): The porosity endpoint for clean sand.
        dry_shale_poro (float): The porosity endpoint for pure shale.

    Returns:
        matplotlib.figure.Figure: The generated Vshale-PHIT crossplot figure.
    """
    logger.info(f"Creating VSH-PHIT crossplot for {len(vsh)} data points")

    A = (0, dry_sand_poro)
    B = (1, dry_shale_poro)
    lower_vertex_phit = round(dry_sand_poro * dry_shale_poro, 4)
    lower_vertex_vshale = round(lower_vertex_phit / dry_shale_poro, 4)
    C = (lower_vertex_vshale, lower_vertex_phit)
    upper_vertex_vshale = round(1.0 - dry_sand_poro, 4)
    upper_vertex_phit = round(dry_sand_poro + upper_vertex_vshale * dry_shale_poro, 4)
    D_upper = (upper_vertex_vshale, upper_vertex_phit)

    # Plotting the NPHI-RHOB crossplot
    vsh_lam_from_pt = (A, B)
    vsh_dis_from_pt = (A, C)
    vsh_str_from_pt = (A, D_upper)
    vsh_lower_envlope_from_pt = ((0, 0), B)

    fig = plt.Figure(figsize=(7, 7))
    ax = fig.add_subplot(111)
    ax.set_title("NPHI-RHOB Crossplot")
    ax.scatter(vsh, phit, c=np.arange(0, len(vsh)), cmap="rainbow", marker=".")

    ax.plot(*zip(*vsh_lam_from_pt, strict=True), label="Laminated", color="blue")
    ax.plot(
        *zip(*vsh_dis_from_pt, strict=True),
        label="Dispersed (pore filling)",
        color="green",
    )
    ax.plot(
        *zip(*vsh_str_from_pt, strict=True),
        label="Structural (grain replacing)",
        color="red",
    )
    ax.plot(
        *zip(*vsh_lower_envlope_from_pt, strict=True),
        label="Clay-supported envelope",
        color="black",
    )

    # Add isolines parallel to vsh_lam_from_pt
    num_lines = 9
    for i in range(1, num_lines + 1):
        t = i / (num_lines + 1)
        intermediate_line = [
            (A[0] + t * (B[0] - A[0]), A[1] + t * (B[1] - A[1])),
            (C[0] + t * (B[0] - C[0]), C[1] + t * (B[1] - C[1])),
        ]
        ax.plot(
            *zip(*intermediate_line, strict=True),
            linestyle="--",
            color="blue",
            alpha=0.75,
        )
        ax.text(
            intermediate_line[0][0],
            intermediate_line[0][1] + 0.007,
            f"{int(t * 100)}%",
            fontsize=8,
            color="blue",
            ha="center",
            va="center",
        )

    # Add lines with different slopes originating from point B
    num_lines = 9
    for i in range(1, num_lines + 1):
        t = i / (num_lines + 1)
        intermediate_line = [
            (A[0] + t * (C[0] - A[0]), A[1] + t * (C[1] - A[1])),
            (B[0], B[1]),
        ]
        ax.plot(
            *zip(*intermediate_line, strict=True),
            linestyle="--",
            color="red",
            alpha=0.75,
        )
        ax.text(
            intermediate_line[0][0] - 0.03,
            intermediate_line[0][1],
            f"{int((1 - t) * 100 * (A[1] - C[1]))}%",
            fontsize=8,
            color="red",
            ha="center",
            va="center",
        )

    ax.scatter(A[0], A[1], label=f"Clean Sand: ({A[0]}, {A[1]})", color="orange")
    ax.scatter(B[0], B[1], label=f"Pure Shale: ({B[0]}, {B[1]})", color="black")
    ax.scatter(C[0], C[1], label=f"Lower vertex: ({C[0]}, {C[1]})", color="blue")
    ax.scatter(
        D_upper[0],
        D_upper[1],
        label=f"Upper vertex: ({D_upper[0]}, {D_upper[1]})",
        color="red",
    )

    ax.set_ylim(0, 0.5)
    ax.set_ylabel("PHIT (v/v)")
    ax.set_xlim(-0.05, 1)
    ax.set_xlabel("Vshale (v/v)")
    ax.legend(loc="upper left", prop={"size": 9})
    ax.minorticks_on()
    ax.grid(True, which="major", linestyle="--", linewidth="0.5", color="gray")
    ax.grid(True, which="minor", linestyle=":", linewidth="0.4", color="gray")
    fig.tight_layout()

    logger.debug("VSH-PHIT crossplot created successfully")
    return fig
