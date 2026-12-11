# Core Calibration, Description Facies & Capillary Pressure (`quick_pp.core_analysis`, `quick_pp.core_description`)

Core-to-log depth shifting (DTW / affine / tie-points), rule-based auto-facies classification from core lithological descriptions (`quick_pp.core_description`: `classify_core_descriptions`, `parse_core_descriptions`, `derive_facies`), power-law / semi-log exponential / multivariate porosity-permeability transforms (`fit_multivariate_poroperm`, `eval_multivariate_poroperm`), reservoir-rebased Leverett $J$-function (`Config.LEVERETT_J_CONST = 0.2166`, `auto_j_params`, profile-likelihood $J$ vs. $S_w$ with $S_{wr}$ estimation via `fit_j_sw_with_swr`), log-calibrated Pseudo-$J$ SHF (`calc_pseudo_j`, `sw_shf_pseudo_j`, `fit_pseudo_j_params`), Skelt-Harrison / Lambda fitting, and core plug QC.

## Core Analysis & Capillary Pressure (`quick_pp.core_analysis`)

::: quick_pp.core_analysis

## Core Description Auto-Facies (`quick_pp.core_description`)

::: quick_pp.core_description

