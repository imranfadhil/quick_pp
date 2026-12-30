# Supervised Rock-Type Classification & Conformal Physics-Informed ML

> **Workflow Steps:** [Multi-Well RT Classifier](../multi_well.md#mw-standalone-rt-classifier), [Multi-Well Conformal ML](../multi_well.md#mw-standalone-ml-training), [Single-Well Step 3 PIML](../single_well.md#sw-step-3-litho-poro)  
> **Code Modules:** `quick_pp.rock_type`, `quick_pp.machine_learning.feature_engineering`, `quick_pp.machine_learning.train_pipeline`, `quick_pp.machine_learning.predict_pipeline`, `quick_pp.machine_learning.utils`  
> **Key Curves / Outputs:** `ROCK_FLAG_ML`, `PHIT_P10..P90`, `SWT_P10..P90`, `PERM_P10..P90`, `OIL_FLAG`, `GAS_FLAG`

---

## Mode Comparison Overview

| Module | Modes / Architectures | Inputs & Features | Targets & Outputs | Key Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **RT Classifier** (`MultiWellRtClassifierTrainer`) | `random_forest` / `extra_trees` / `gradient_boosting` | Up to 15 selectable raw, conditioned/HC/badhole-repaired & calculated logs | Discrete `ROCK_FLAG_ML` propagated into Step 3/4 | Excludes bad-hole & porosity-mismatched core plugs; auto-drops sparse `PEF`/`VDL` |
| **Conformal PIML** (`MultiWellMlTrainer`) | `clastic` vs. `carbonate` presets | Fixed 4 raw inputs (`GR`, `RT`, `NPHI`, `RHOB`) $\to$ 7 auto-engineered physics features | 6 continuous targets + locally weighted `[P10, P90]` conformal intervals + `OIL_FLAG`/`GAS_FLAG` | Mineral volumetric closure (`EnforceMineralSum`), monotonicity regularization, small-$n$ quantile guards, disabled in `QPP_DEMO_MODE` |

---

## Supervised Rock-Type (DRT) Classifier {#method-rt-classifier}

`train_and_validate_rock_type_classifier` and `predict_with_saved_rt_classifier` propagate core- or log-calibrated DRT classes (`fzi`, `winland`, `lucia`, or `vshale`) to uncored wells:

- **Algorithms (`classifier_model`):** `random_forest` (`RandomForestClassifier`), `extra_trees` (`ExtraTreesClassifier`), and `gradient_boosting` (`GradientBoostingClassifier`).
- **15 Selectable Features:**
  - *Raw & conditioned (10):* `GR`, `NPHI`, `RHOB`, `NPHI_HC`, `RHOB_HC`, `RHOB_DEN_CORR`, `NPHI_NEU_CORR`, `LOG_RT`, `PEF`, and `VDL` ($\phi_t - \phi_{\text{sonic}}$).
  - *Calculated (5):* `PHIT`, `VSAND`, `VSHALE`, `VSILT`, `VCLAY`.
  - *Missingness & sparse-channel guards:* Rows must have at least half of selected features non-NaN; `PEF`/`VDL` are auto-dropped if $<5$ valid points (or $<2$ when explicitly selected).
- **Training QC Filters:** Supports `exclude_badhole_core` (default on), `exclude_poro_mismatch` ($|\text{CPORE} - \phi_{\log}| > \text{poro\_mismatch\_threshold}$), and manual `/core_exclusions`.
- **Validation & Persistence:** Multi-well evaluation uses **blind-well `GroupKFold`** (`build_blind_well_groups`, preventing cross-well row leakage) alongside stratified holdout (`test_size` $\in [0.10, 0.50]$) reporting confusion matrix, accuracy, balanced accuracy, Cohen's $\kappa$, Macro-F1, per-class metrics, feature importances, and feature separability explainability (`/rock_typing/explain`). Staged models save explicitly to the named project registry (`/rock_typing/models/save`) for Step 3/4 propagation (`fill_missing` or `full_ml`).

---

## Conformal Physics-Informed Machine Learning (PIML) {#method-conformal-piml}

`quick_pp.machine_learning` trains continuous petrophysical regressors with finite-sample distribution-free uncertainty intervals:

### Fixed Physics Feature Engineering & Target Presets

- **4 Raw Inputs $\to$ 7 Engineered Physics Features (`generate_fe_features`):** `GR`, `RT`, `NPHI`, `RHOB` automatically generate `RHOB_INT` (`rhob_integral`), `DPHI` (`density_porosity`), `GAS_XOVER` (`gas_xover`), `RHOMA_APP` (`apparent_matrix_density`), `AI` (`acoustic_impedance_feature`, using Gardner synthetic `DTC` when sonic is absent), `M_LITH`, and `N_LITH`.
- **2 Target Presets (`architecture`):**
  - `clastic`: `PHIT`, `SWT`, `LOG_PERM`, `VSAND`, `VSILT`, `VCLAY` (+ `OIL_FLAG`, `GAS_FLAG`).
  - `carbonate`: `PHIT`, `SWT`, `LOG_PERM`, `VCALC`, `VCLAY`, `VDOLO` (+ `OIL_FLAG`, `GAS_FLAG`).
- **Training Data Filters:** Per-well/zone selection, `exclude_coal`, `exclude_bad_hole`, `exclude_tight`, and `ROCK_FLAG` filter. Training endpoints are disabled when `QPP_DEMO_MODE=true` (`is_training_disabled()`).

### Locally Weighted Split Conformal Prediction & Physics Constraints

`ConformalRegressor` / `ConformalMultiOutputRegressor` normalize calibration residuals by Random Forest ensemble tree dispersion $\hat{\sigma}(\mathbf{x})$:

$$
s_i = \frac{|y_i - \hat{f}(\mathbf{x}_i)|}{\max(\hat{\sigma}(\mathbf{x}_i), \sigma_{\min})}, \qquad \mathcal{C}(\mathbf{x}_{\text{new}}) = \left[\hat{f}(\mathbf{x}_{\text{new}}) - \hat{q}_{1-\alpha}\,\hat{\sigma}(\mathbf{x}_{\text{new}}),\;\; \hat{f}(\mathbf{x}_{\text{new}}) + \hat{q}_{1-\alpha}\,\hat{\sigma}(\mathbf{x}_{\text{new}})\right]
$$

Because intervals scale locally with $\hat{\sigma}(\mathbf{x})$, washed-out or complex lithology intervals automatically receive wider `[P10, P90]` bands than clean calibrated sands while preserving finite-sample coverage $\mathbb{P}(Y \in \mathcal{C}(X)) \ge 1 - \alpha$.

- **Small-sample & degenerate guards:** `_conformal_quantile_level(alpha, n_cal)` preserves monotonic $\hat{q}$ across $\alpha$ even for $n_{\text{cal}} < 10$; in-sample fits floor residuals at $0.5\hat{\sigma}$; constant score arrays ramp across `[0.85, 1.15]` to avoid collapsed zero-width intervals.
- **Physics constraints:** Applies `physics_informed_loss`, `compute_physics_sample_weights`, `enforce_physical_constraints` (monotonicity $\partial k/\partial \phi \ge 0$, $\partial k/\partial V_{\text{clay}} \le 0$ and physical bounds), and `EnforceMineralSum` (strict volumetric mineral closure to `1.0`).
- **Blind-well calibration & global bundle registry:** Multi-well training and conformal calibration use blind-well `GroupKFold` (`build_blind_well_groups`) rather than random row splits across wells. Staged evaluation (`POST /ml_models/train`) saves explicitly via `POST /ml_models/save` into the cross-project pretrained model suite (`predict_pipeline.py`), with all MLflow artifact loads validated through `safe_loader.py` allowlists.

---

## QC & Diagnostics

- **Views:** Confusion matrix & *RT Explainability* (`RtExplainabilityCanvas`) for the RT Classifier; coverage & parity summaries for Conformal PIML.

---

## Primary References

- Amaefule, J. O., et al. (1993) & Lucia, F. J. (1995). Hydraulic flow units and carbonate rock-fabric classes (*SPE 26436*; *AAPG Bulletin*, 79(9)).
- Gardner, G. H. F., Gardner, L. W., & Gregory, A. R. (1974). Formation Velocity and Density — The Diagnostic Basics for Stratigraphic Traps. *Geophysics*, 39(6), 770–780 (synthetic acoustic impedance feature when sonic is absent).
- Wyllie, M. R. J., Gregory, A. R., & Gardner, L. W. (1956). Elastic Wave Velocities in Heterogeneous and Porous Media. *Geophysics*, 21(1), 41–70.
- See [Literature & Standards Bibliography](../references.md).
