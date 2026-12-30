# Raw Log Resolution Enhancement & Nuclear Harmonization

> **Workflow Steps:** [Single-Well Step 2](../single_well.md#sw-step-2-qaqc) *(consumed downstream in Steps 3–5)*  
> **Code Modules:** `quick_pp.conditioning`  
> **Key Curves:** `GR_ENH`, `NPHI_ENH`, `RHOB_ENH`, `*_RECON`, `DECONV_WEIGHT`

---

## Mode Comparison Overview

| Dimension | Option | Physics / Algorithm | When to Use | Key Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **Target Mode** | `enhance_all` | Sharpens `GR`, `NPHI`, and `RHOB` onto the Shannon-Nyquist floor (`nyquist_factor * dz`, e.g. $0.3048\,\text{m}$ for $0.1524\,\text{m}$ LAS) | Thin-bed / laminated sand-shale evaluation & Thomas-Stieber | Clamped at `2.0 * dz` minimum; never deconvolves toward a Dirac impulse |
| **Target Mode** | `match_finest` | Harmonizes `GR` ($0.76\,\text{m}$) and `NPHI` ($0.55\,\text{m}$) onto the finest tool FWHM (`RHOB` $\approx 0.40\,\text{m}$) | Conservative harmonization when avoiding noise amplification on `RHOB` | `target_fwhm = max(min_tool_fwhm, nyquist_floor)` |
| **Solver** | `constrained_huber` *(default)* | L-BFGS-B box-constrained Huber-TV + bulk-volume conservation tether + Morozov auto-$\lambda$ | Production runs (edge-preserving, washout-weighted, physically bounded) | MAD noise floor capped at `DEFAULT_NOISE_CAP_MULT = 3.0` |
| **Solver** | `wiener` | FFT Tikhonov-Wiener deconvolution | Fast interactive preview only | No hard physical box bounds or edge-preserving Huber penalty |

---

## Why Nuclear Harmonization Exists & Forward Model {#method-resolution-enhancement}

`GR`, `NPHI`, and `RHOB` investigate different vertical rock volumes (legacy intrinsic vertical resolutions: `GR` $\approx 0.76\,\text{m}$, `NPHI` $\approx 0.55\,\text{m}$, `RHOB` $\approx 0.40\,\text{m}$ FWHM). At bed boundaries, transitions shift at different rates on the same depth grid, scattering laminated thin-bed points on the Thomas-Stieber $\phi_t$ vs. $V_{\text{sh}}$ crossplot into unphysical "boomerang" loops inside the dispersed-clay region.

`harmonize_nuclear_logs` deconvolves all three curves onto a **common target vertical resolution** before any non-linear transform. Each measurement is modeled as the true formation property convolved with a Gaussian (or double-exponential) Vertical Response Function (VRF) plus noise:

$$
\mathbf{y} = \mathbf{H}\mathbf{x} + \mathbf{n}, \qquad \mathbf{H}_{\text{eff}} = \operatorname{VRF}\!\left(\sqrt{\text{FWHM}_{\text{tool}}^2 - \text{FWHM}_{\text{target}}^2}\right)
$$

Boundary handling uses **edge-replicate padding** so constant and linear-ramp logs are reproduced exactly with zero top/base droop.

---

## Inverse Solvers, Morozov Auto-Tuning & Pre-Conditioning Guards {#method-deconv-solvers}

### Constrained Huber Objective (`constrained_huber`)

$$
\min_{\mathbf{x}} \; \tfrac{1}{2}\|\mathbf{W}(\mathbf{H}\mathbf{x} - \mathbf{y})\|_2^2 \;+\; \lambda \sum_i \phi_\delta\!\left((\mathbf{D}_1\mathbf{x})_i\right) \;+\; \tfrac{\lambda_v}{2}\|\mathbf{H}_v(\mathbf{x} - \mathbf{y})\|_2^2 \quad \text{s.t.} \quad \mathbf{l} \le \mathbf{x} \le \mathbf{u}
$$

with the normalized Huber edge-preserving penalty ($\delta = c_\delta \hat{\sigma}_n$):

$$
\phi_\delta(d) = \begin{cases} \dfrac{d^2}{2\delta}, & |d| \le \delta \\[4pt] |d| - \dfrac{\delta}{2}, & |d| > \delta \end{cases}
$$

- $\mathbf{W}$ holds per-sample borehole reliability weights (`DECONV_WEIGHT` $\in [0, 1]$ from caliper excess and `DRHO`) so washouts are downweighted and never mistaken for ultra-porous thin beds.
- $\mathbf{H}_v$ is a wide rolling **bulk-volume conservation tether** keeping macro-interval integrals unbiased.
- Solved via `scipy.optimize.minimize(method="L-BFGS-B", jac=True)` with an analytically exact adjoint $\mathbf{H}^T$.

### MAD Noise Estimator & Morozov Discrepancy Cap

Sensor noise is estimated from the median absolute deviation of second differences (canceling linear geological trends):

$$
\hat{\sigma}_n = \frac{\operatorname{MAD}(\mathbf{D}_2\mathbf{y})}{0.6745\sqrt{6}}
$$

When `lambda_reg` is omitted, $\lambda$ is auto-tuned by 6-step log-space bisection so weighted reconstruction RMSE converges to $\tau \hat{\sigma}_n$ ($\tau = 1.05$).

> [!WARNING]
> **Thin-Bed MAD Noise Cap (`DEFAULT_NOISE_CAP_MULT = 3.0`):** In densely laminated intervals (beds only a few samples thick), second differences are inflated by true bed contrast rather than sensor counting noise. $\hat{\sigma}_n$ is therefore capped at `3.0×` the tool noise floor (pass `noise_cap_mult=None` to disable). Without this cap, Morozov sets the noise target too high and over-regularizes `NPHI` and `RHOB`.

### Pre-Conditioning Guards & Downstream Opt-In

1. **Depth-grid uniformity:** Non-uniform sampling is linearly resampled onto a uniform grid with a warning (or rejected when `resample_nonuniform=False`).
2. **Nyquist floor:** $\text{FWHM}_{\text{target}} \ge \text{nyquist\_factor} \cdot \Delta z$ (default `2.0`); lower requests clamp with a warning.
3. **NaN segmentation:** Gaps $\le 2$ samples are interpolated; larger gaps split the log into independent contiguous segments so `NaN` boundaries never contaminate valid rock.
4. **Inter-log depth alignment check:** `check_interlog_depth_alignment` cross-correlates $|\partial_z \text{GR}|$, $|\partial_z \text{RHOB}|$, and $|\partial_z \text{NPHI}|$ over $[-5\Delta z, +5\Delta z]$ and warns on non-zero lags (deconvolution amplifies depth-shift errors).
5. **Explicit downstream opt-in (`use_enhanced_logs=true`, default off):**

| Endpoint | How `*_ENH` Curves Enter |
| :--- | :--- |
| `thomas_stieber` | `NPHI_ENH`, `RHOB_ENH` via `_select_nphi_rhob` |
| `lithology` | `NPHI_ENH`, `RHOB_ENH` for SSC & Multi-Mineral; `GR_ENH` for `VSH_GR` and bad-hole repair |
| `porosity` | `NPHI_ENH`, `RHOB_ENH` via `_select_nphi_rhob` |
| `saturation` | `NPHI_ENH`, `RHOB_ENH` for Juhasz `Qvn`; inherited transitively via `PHIT`/`VCLAY` |

---

## QC & Verification Gates

| Verification Gate | Pass Criterion |
| :--- | :--- |
| **Adjoint identity** | $\langle \mathbf{H}\mathbf{x}, \mathbf{r}\rangle = \langle \mathbf{x}, \mathbf{H}^T\mathbf{r}\rangle$ to machine precision |
| **Constant & ramp invariance** | Zero boundary droop on constant logs; no stair-casing on ramps |
| **Thin-bed recovery** | MAE reduction vs. truth; Gibbs overshoot $< 2\%$ of step contrast |
| **Washout isolation** | Ringing lobes adjacent to washouts $< 0.01\,\text{g/cm}^3$ |
| **Bulk volume & TS collapse** | $|\text{relative\_volume\_bias\_pct}| < 0.5\%$; reduced Thomas-Stieber laminated-line scatter |

- **Right-pane view:** *Enhanced vs raw* overlays raw curves, `*_ENH`, and forward-convolved parity `*_RECON` against depth.

---

## Primary References

- Ellis, D. V., & Singer, J. M. (2007). *Well Logging for Earth Scientists* (2nd ed.). Springer (nuclear-tool vertical response functions).
- Thomas, E. C., & Stieber, S. J. (1975). The Distribution of Shale in Sandstone Reservoirs and Its Effect upon Porosity. *SPWLA 16th Annual Logging Symposium* / SPE 4735 (thin-bed laminated vs. dispersed crossplot resolution sensitivity).
- See [Literature & Standards Bibliography](../references.md).
