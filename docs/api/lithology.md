# Lithology Inversion (`quick_pp.lithology`)

Deterministic and optimization-based mineral volume models for clastics (SSC, Sand-Shale, Thomas-Stieber thin beds), single/double-mineral carbonates (Neutron-Density & linearized PEF $U = \text{PEF}\cdot\rho_b$ + separate-vug porosity), SP shale volume (`shale_volume_sp`), synthetic `spectral_cgr`, and multi-mineral formations.

> For solver comparisons (two-stage Active-Set BLS vs. SLSQP, bad-hole channel weights, carbonate separate-vug models, Thomas-Stieber & Hagiwara thin beds), see the Technical Method Spec: **[Lithology Inversion, Thin Beds, Shale Porosity & Kerogen](../workflows/methods/lithology_and_thin_beds.md)**.

## General Lithology Functions

::: quick_pp.lithology

## Sand-Silt-Clay (Modified Kuttan)

::: quick_pp.lithology.sand_silt_clay

## Carbonate

::: quick_pp.lithology.carbonate

## Multi-Mineral Solver

::: quick_pp.lithology.multi_mineral

## Sand-Shale

::: quick_pp.lithology.sand_shale

## Thin Beds

::: quick_pp.lithology.thin_beds
