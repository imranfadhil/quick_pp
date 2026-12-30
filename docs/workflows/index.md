# Domain Workflows & Technical Foundations

`quick_pp` provides a dual-space architecture that bridges single-well deterministic petrophysics with field-scale multi-well reservoir characterization. Both spaces distinguish between **Primary Sequential Workflow Steps** (numbered 1 through 7) and **Standalone Specialized Modules**, with full project state, curves, ancillary records, hole sections, and calibrated models portable via `.qpp` Handover Packages.

---

## Architectural Overview

=== "quick_pp Dual-Space Architecture"

    ```mermaid
    flowchart TD
        subgraph SingleWellSpace["Single-Well Space (Trajectory / Log Scale)"]
            direction TB
            subgraph SW_Seq["Primary Sequential Workflow (Steps 1–7)"]
                SW1["1. Well & Ancillary"] --> SW2["2. Data & QA/QC"]
                SW2 --> SW3["3. Lithology & Porosity"]
                SW3 --> SW4["4. Saturation"]
                SW4 --> SW5["5. Permeability"]
                SW5 --> SW6["6. Reservoir Summary"]
                SW6 --> SW7["7. Well CPI Report"]
            end
            subgraph SW_Stand["Standalone Specialized Modules"]
                SW_LAB["Core & Pc Prep<br/>(Depth Shift, Stress Corrections,<br/>Lab Pc, Grain Density)"]
                SW_TOC["Source Rock & TOC<br/>(Passey Delta Log R,<br/>LOM & Maturity)"]
            end
            SW_LAB -.->|Calibrated Core & Rho_ma| SW3
            SW_LAB -.->|Calibrated Core Perm| SW5
            SW_TOC -.->|TOC & Source Flags| SW3
        end

        subgraph MultiWellSpace["Multi-Well Space (Field Scale)"]
            direction TB
            subgraph MW_Seq["Primary Sequential Workflow (Steps 1–7)"]
                MW1["1. Field Inventory"] --> MW2["2. Data & Field QA/QC (Norm)"]
                MW2 --> MW3["3. Rock Typing (FZI / r35 / RFN / Vsh)"]
                MW3 --> MW4["4. Perm Transform (Power-Law / Semi-Log / Cloud)"]
                MW4 --> MW5["5. Saturation Height (SHF / Pseudo-J)"]
                MW5 --> MW6["6. Volumetric Assessment"]
                MW6 --> MW7["7. FDP Report"]
            end
            subgraph MW_Stand["Standalone Specialized Modules"]
                MW_BATCH["Multi-Well Evaluation<br/>(Shared single-well models)"]
                MW_SCAL["SCAL & Rel-Perm<br/>(Swirr, Corey, LET, SWOF Deck)"]
                MW_FPT["Pressure & Contacts<br/>(MDT/RFT Gradients, FWL/OWC/GOC)"]
                MW_RT["RT Classifier<br/>(Discrete Rock Type Predictor)"]
                MW_PIML["Conformal ML Trainer<br/>(P10–P90 Physics ML Bounds)"]
            end
            MW_FPT -.->|FWL & Fluid Densities| MW5
            MW_FPT -.->|Contacts & Uncertainties| MW6
            MW_SCAL -.->|Swirr & Capillary Parameters| MW5
            MW_RT -.->|Predicted RTs| MW4
            MW_PIML -.->|Conformal Bounds| MW6
        end

        SingleWellSpace -.->|Calibrated Key Wells, Curves & Cutoffs| MultiWellSpace
        MultiWellSpace -.->|Normalized Logs, PERM_TRANS & Contacts| SingleWellSpace

        style SingleWellSpace fill:#f8fafc,stroke:#0284c7,stroke-width:2px,color:#0f172a
        style MultiWellSpace fill:#f0fdf4,stroke:#16a34a,stroke-width:2px,color:#0f172a
        style SW_Seq fill:#ffffff,stroke:#0284c7,stroke-width:1px,color:#0f172a
        style SW_Stand fill:#f0f9ff,stroke:#0284c7,stroke-width:1px,stroke-dasharray: 4 4,color:#0f172a
        style MW_Seq fill:#ffffff,stroke:#16a34a,stroke-width:1px,color:#0f172a
        style MW_Stand fill:#f0fdf4,stroke:#16a34a,stroke-width:1px,stroke-dasharray: 4 4,color:#0f172a
    ```

=== "Petrophysical Interpretation Workflow"

    ![Petrophysical Interpretation & Formation Evaluation Workflow](../assets/images/petrophysics-interpretation-workflow.jpg){ loading=lazy }

    *A synthesized 10-phase petrophysical interpretation and formation evaluation workflow framework based on documented petroleum geoscience and petrophysical practices. See the [Workflow Phase Coverage Matrix](#petrophysical-workflow-coverage) below for how `quick_pp`'s Single-Well and Multi-Well modules map to each phase and where specialist external logs plug in.*

---

## Workflow Phase Coverage Matrix {#petrophysical-workflow-coverage}

`quick_pp` maps onto the 10-phase petrophysical interpretation and formation evaluation workflow shown in the **Petrophysical Interpretation Workflow** tab above—a synthesized framework grounded in documented petroleum geoscience and petrophysical practices (including Archie 1942, Waxman & Smits 1968, Thomas & Stieber 1975, Clavier et al. 1984, and Kay & Cuddy 2002) and organized into interactive Single-Well and Multi-Well spaces. Rather than claiming a single prescribed standard, the table below maps each workflow phase to its concrete `quick_pp` implementation and distinguishes native solvers from external specialist vendor-log inputs:

| Workflow Phase | `quick_pp` Space & Step / Module | Coverage | Implementation & Scope Notes |
| :--- | :--- | :--- | :--- |
| **Phase 1: Data Acquisition, QC, Normalization & Conditioning** | Single-Well [Step 1](single_well.md#sw-step-1-ancillary) & [Step 2](single_well.md#sw-step-2-qaqc); Multi-Well [Step 1](multi_well.md#mw-step-1-inventory) & [Step 2](multi_well.md#mw-step-2-qaqc) | **Native** *(vendor chartbooks approximated)* | LAS/DLIS/LIS79 ingestion, 4-criterion bad-hole flagging, generic WL/LWD environmental corrections (`*_ENV_CORR`, `*_SIGMA`, `*_QC_CONF`), inter-log depth alignment, splicing, 1D bounded Huber resolution harmonization, bad-hole log reconstruction, and multi-well stratigraphic quantile normalization ([Env & Borehole QC](methods/environment_and_borehole_qc.md), [Resolution Enhancement](methods/resolution_enhancement.md), [Bad-Hole & Coal](methods/badhole_and_coal.md)). ECS and NMR curves can be imported as external channels. |
| **Phase 2: A Priori Fluid, Mud & Pressure Gradient Setup** | Single-Well [Step 1](single_well.md#sw-step-1-ancillary); Multi-Well [FPT & Contacts](multi_well.md#mw-standalone-fpt) | **Native** | Depth-zoned Hole Sections ($R_m, R_{mf}, R_{mc}$, mud weight/salinity), onshore/offshore BHT geothermal profiles, project Fluid Systems per pressure system, SP $R_w$, and compartmentalized `TVDSS` MDT/RFT pressure gradients for $\rho_o, \rho_w, \rho_g$ and FWL/OWC/GOC ([Fluid Density](methods/fluid_density.md), [FPT & SHF](methods/fpt_and_shf.md)). |
| **Phase 3: Radial Invasion & True Resistivity Modeling** | Single-Well [Step 2](single_well.md#sw-step-2-qaqc) | **Native** *(step-profile)* | 2–4 curve step-profile radial invasion inversion resolving $R_t$, $R_{xo}$, and $d_i$ plus movable-HC diagnostics ([Env & Borehole QC](methods/environment_and_borehole_qc.md)). Vendor 2D/3D array electromagnetic inversions can be imported directly as `RT`/`RXO`. |
| **Phase 4: Lithology, Mineralogy & Shale/Clay Modeling** | Single-Well [Step 3](single_well.md#sw-step-3-litho-poro) & [Source Rock](single_well.md#sw-standalone-source-rock) | **Native** *(excl. ECS & triaxial $R_v/R_h$)* | Multi-indicator $V_{\text{sh}}$ (GR/CGR/SGR/SP), SSC ternary, Single/Double-Mineral Carbonate (N-D & PEF-$U$), SLSQP multi-mineral inversion separating dry clay ($V_{\text{clay}}$) from wet shale ($V_{\text{sh}}$), and Thomas-Stieber laminated/dispersed/structural thin-bed modeling ([Lithology & Thin Beds](methods/lithology_and_thin_beds.md)). ECS mineral weights and triaxial $R_v/R_h$ tensor outputs are external inputs. |
| **Phase 5: Total & Effective Porosity Determination** | Single-Well [Step 3](single_well.md#sw-step-3-litho-poro) & [Core & Pc Prep](single_well.md#sw-standalone-core-pc) | **Native** *(excl. NMR $T_2$ inversion)* | Clay-corrected density-neutron, multi-mineral $\phi_T/\phi_e$, project-wide [Porosity–Saturation Basis Contract](#porosity-saturation-basis-contract), core-to-log depth shifting, overburden stress & Dean-Stark/humidity drying calibration, and multi-log core grain density ($\rho_{ma}$) ([Core Prep & SCAL](methods/core_prep_and_scal.md)). Pre-processed NMR `CBW`/`BVI`/`FFI`/`SWIRR` curves are accepted as external inputs. |
| **Phase 6: Iterative Hydrocarbon & Fluid Correction Loop** | Single-Well [Step 3](single_well.md#sw-step-3-litho-poro) | **Native** | Coal/bad-hole-safe dynamic P-T NPHI–RHOB and flushed-zone ($S_{xo}$) hydrocarbon corrections coupled with the 3-tier continuous apparent fluid-density ($\rho_{fl}$) solver ([HC Correction](methods/hc_correction.md), [Fluid Density](methods/fluid_density.md)). |
| **Phase 7: Water Saturation ($S_w$) Computation** | Single-Well [Step 4](single_well.md#sw-step-4-saturation) | **Native** *(excl. dielectric)* | Dual-Water, Waxman-Smits ($Q_v$/CEC & Juhasz $Q_{vn}$), Indonesian, Simandoux, and Archie with HCPV-conserved `SWT`/`SWE`, 3-tier `SXOT`/`SXOE`, paired Pickett & linear Hingle plots ($R_w, m$), continuous $m(\phi)$, and SCAL electrical-property $n$ inputs ([Saturation & Fluid Typing](methods/saturation_and_fluid_typing.md)). Dielectric dispersion modeling is external. |
| **Phase 8: Rock Typing, Petrofacies & Permeability ($k$) Modeling** | Single-Well [Step 5](single_well.md#sw-step-5-perm); Multi-Well [Step 3](multi_well.md#mw-step-3-rock-typing), [Step 4](multi_well.md#mw-step-4-perm-transform), [RT Classifier](multi_well.md#mw-standalone-rt-classifier) & [Conformal PIML](multi_well.md#mw-standalone-ml-training) | **Native** *(excl. NMR SDR)* | Core/log Discrete Rock Typing (Amaefule FZI/RQI, Winland $r_{35}$, Lucia RFN, Vshale DRT), supervised RT classification & conformal PIML in uncored intervals, single-well empirical $k$ (Choo, Kozeny-Carman, Timur, Tixier, Coates, Morris-Biggs with Buckles/curve $S_{\text{wirr}}$), multi-well power-law/semi-log/geostatistical Cloud Transforms (`PERM_TRANS`), and single/commingled DST $kh$ reconciliation ([Permeability & DST](methods/permeability_and_dst.md), [Rock Typing & Perm Transforms](methods/rock_typing_and_perm_transforms.md), [ML & Conformal](methods/ml_rock_typing_and_conformal.md)). |
| **Phase 9: Saturation-Height Modeling, Calibration & Closure** | Multi-Well [Step 5](multi_well.md#mw-step-5-shf), [Step 6](multi_well.md#mw-step-6-volumetrics) & [SCAL & Rel-Perm](multi_well.md#mw-standalone-scal-relperm); Single-Well [Step 6](single_well.md#sw-step-6-ressum) | **Native** *(partial forward log QC)* | Reservoir-rebased Leverett-$J$, log-calibrated Pseudo-$J$, Skelt-Harrison SHF, 2-stage FWL optimization & log-$S_w$ reconciliation, plus Iman-Conover correlated LHS Monte Carlo uncertainty on log CPI and field STOIIP/GIIP ([FPT & SHF](methods/fpt_and_shf.md), [ResSum, Upscaling & Volumetrics](methods/ressum_upscaling_and_volumetrics.md)). Multi-mineral SLSQP provides log reconstruction residuals; general multi-physics forward log simulation is external. |
| **Phase 10: Deliverables & Downstream Reservoir Integration** | Single-Well [Step 6](single_well.md#sw-step-6-ressum) & [Step 7](single_well.md#sw-step-7-report); Multi-Well [Step 7](multi_well.md#mw-step-7-report) & [Deliverables](multi_well.md#mw-standalone-deliverables) | **Native** | Continuous CPI LAS/CSV/Parquet curves & bulk fluid volumes (`CBW`/`BVWE`/`BVHC`), empirical 95% HCPV cutoff sensitivity & zonal sums, Cardwell-Parsons log blocking, SCAL Corey/LET `SWOF`/`SGOF` decks, automated `CHK-01`–`CHK-13` & `GATE-01`–`GATE-11` checks, A4 PDF CPI/FDP dossiers, and `.qpp` / Petrel / ECLIPSE / CMG handover packages ([Gate Checks & Deliverables](methods/gate_checks_and_deliverables.md)). |

---

## Porosity–Saturation Basis Contract {#porosity-saturation-basis-contract}

Each project stores one `poro_sat_basis` (`quick_pp.basis`), and every downstream module reads it instead of choosing its own curves.

| Basis | Curves | Notes |
| :--- | :--- | :--- |
| `total` (**default**) | `PHIT` + `SWT` | Matches oven-dried / Dean-Stark core porosity |
| `effective` | `PHIE` + `SWE` | Matches humidity-dried core porosity |

- Both bases conserve hydrocarbon pore volume: $\phi_t(1-S_{wt}) = \phi_e(1-S_{we})$.
- Cross-basis pairs (`PHIE`+`SWT`, `PHIT`+`SWE`) are rejected with an error. Cutoffs must be keyed on the active basis.
- Rock typing, permeability transforms, SHF, reservoir summary, volumetrics, reports and Deliverables follow the project basis. Archie, Waxman-Smits and Dual Water compute natively on total; Simandoux and Indonesian on effective. Results are converted by HCPV conservation.
- Read or change the basis with `GET` / `PATCH /quick_pp/database/projects/{project_id}/basis`.

---

## Workflow Step Mapping Matrix

The tables below define the 1-to-1 correspondence between the SvelteKit workbench UI (`WorkflowStepper.svelte`), backend modules, and technical documentation anchors.

The right-pane crossplot selector lists plot **families**, not individual plots. A family groups related plots, called **views**, and a segmented control next to the dropdown switches between the views of the selected family. Only families supported by the active single- or multi-well space are listed. Families relevant to the current step appear first, ordered by relevance; the rest are grouped by workflow step or standalone module.

- **Auto** follows the current step and shows the family and view the step recommends, or an empty state when the step has no recommended crossplot.
- **Persistence.** A manual selection remains active across steps in the same space, and each family remembers its last view for the session. Switching spaces resets the selection to Auto if the plot is unavailable there. A remembered view that has become unavailable falls back to the first available view of the family.
- **Disabled views.** A view whose inputs are missing is greyed out in the segmented control, and its tooltip names the missing input, for example "Requires PEF". A family with no usable view stays in the dropdown with the reason. Inspector shortcuts can still open such a view, which then shows its own empty state.
- **Brushing.** Lasso or box select on a scatter view selects log samples. The selection is kept when you switch views, highlighted on every view that supports it, and highlighted as depth intervals on the log tracks. Clear it with **Clear Selection** or Escape. Brushing is a single-well feature.

| Family (single-well) | Views |
|---|---|
| Lithology ID | NPHI-RHOB, RHOB-PEF, M-N, Th-K, PEF-K, PEF-Th/K, Grain density |
| Shale & Clay | Vsh calibration, Thomas-Stieber |
| Correction QC | Env correction, Badhole reconstruction, HC correction, Enhanced vs raw, Depth alignment |
| Method Comparison | Porosity methods, Permeability methods, Sw composite |
| Saturation Diagnostics | Pickett / Hingle, BQv, Water-leg m, Fluid typing, Bulk Vol |
| Core QC | Core QC, Porosity vs permeability |
| Fluids & Pressure | Temperature & Pressure, Mud gas, SHF |
| Data Exploration | Histogram, Log vs depth |
| Source Rock (TOC) | TOC tracks |

| Family (multi-well) | Views |
|---|---|
| Rock Typing & Perm Transform | Porosity vs permeability, Core parity |
| Saturation Height | SHF |
| SCAL & Rel-Perm | Swirr & Pc fit, Rel-Perm |
| Multi-Well QAQC | Distribution |

Brushing support per view (single-well). **Lasso** views accept a lasso or box selection and highlight it. **Highlight** views show the selection but cannot create one. **None** views ignore the selection, show a note while one exists, and keep it.

| Support | Views |
|---|---|
| Lasso | NPHI-RHOB, RHOB-PEF, M-N, Th-K, PEF-K, PEF-Th/K, Vsh calibration, Thomas-Stieber, Pickett / Hingle, BQv, Water-leg m, Fluid typing, Bulk Vol, Porosity vs permeability |
| Highlight | Core QC, Sw composite, Log vs depth, Temperature & Pressure, HC correction |
| None | Grain density, Porosity methods, Permeability methods, Env correction, Badhole reconstruction, Depth alignment, Enhanced vs raw, Mud gas, SHF, Histogram, TOC tracks, and every multi-well view |

### Single-Well Space

| Step Category | Stepper ID | UI Component | Markdown Anchor | Primary Petrophysical Function |
| :--- | :--- | :--- | :--- | :--- |
| **Step 1** | `ancillary` | `InspectorAncillary.svelte` | [`#sw-step-1-ancillary`](single_well.md#sw-step-1-ancillary) | Well header ($R_{mf}$, BHT, datum), depth-zoned Hole Sections (`BS`, mud program, KCl/barite), tops (`fault_block` / `pressure_system`), project Fluids, **zoned Electrical Properties ($a, m, n$)**, harmonized LAS/ancillary RCA core (+ auto-facies, drying method), mud-gas peaks, SCAL, multi-fluid Rel-Perm, FPT (remark auto-QC), single/commingled DST/Perf tables, depth-linked grid editing & minimum curvature trajectory (`TVD`, `TVDSS`) |
| **Step 2** | `qaqc` | `InspectorQaqc.svelte` | [`#sw-step-2-qaqc`](single_well.md#sw-step-2-qaqc) | 4-criterion & RHOB–DTC bad-hole flagging, borehole env & 2–4 curve radial invasion corrections (`*_ENV_CORR`, `*_SIGMA`, `*_QC_CONF`), inter-log depth alignment QC, SP baseline QC, P&T/Invasion/Imputation QC plots, **depth-interval trimming/nullification with Parquet snapshot restore**, curve provenance & targeted staleness, imputation, resolution enhancement & splicing |
| **Step 3** | `litho-poro` | `InspectorLithoPoro.svelte` | [`#sw-step-3-litho-poro`](single_well.md#sw-step-3-litho-poro) | $V_{\text{sh}}$ (GR/CGR/SP/min GR-SP), SSC ternary, Single/Double-Mineral Carbonate (N-D / PEF-$U$ + vug porosity), Thomas-Stieber, multi-mineral SLSQP (per-channel bad-hole weights & `PHIT_CONSTRUCTED`), GR/RT-guarded coal & **tight-streak (`TIGHT_FLAG`) flagging**, bad-hole DTC/DTS/RHOB/NPHI reconstruction, source-rock **kerogen $\rho_{ma}$ stripping**, dynamic P-T NPHI-RHOB HC correction (skipping coal/badhole), $\phi_t$, $\phi_e$, continuous $\rho_{fl}$ & reversible manual overrides |
| **Step 4** | `saturation` | `InspectorSaturation.svelte` | [`#sw-step-4-saturation`](single_well.md#sw-step-4-saturation) | Archie, Waxman-Smits ($Q_v, B$, crossplot-calibrated CEC/$BQ_v$), Simandoux, Indonesian, Dual Water (exact closed-form/bracketed solver & `estimate_rwb`), **zoned electrical properties ($a, m, n$)**, `SWB` physical floor, SP $R_w$, Pickett & Hingle plots, water-leg $m$ (including Dual Water $m_0$) & empirical sandstone/carbonate $m(\phi)$, HCPV-conserved `SWE`/`SWT`, 3-tier flushed-zone `SXOT`/`SXOE` & mass-balanced Bulk Fluid Volumes (`CBW`/`BVWE`/`BVHC`/`BVH_RES`/`BVH_MOV`) track + Buckles/Mobility QC, Haworth/Pixler mud-gas fluid typing & manual overrides |
| **Step 5** | `perm` | `InspectorPerm.svelte` | [`#sw-step-5-perm`](single_well.md#sw-step-5-perm) | Empirical single-well permeability: Choo (with continuous `M_CALC` support), Kozeny-Carman, Timur, Tixier, Coates-Dumanoir, Morris-Biggs & Modified Morris-Biggs (Buckles-first $S_{\text{wirr}}$ with `SWB` floor & `SWIRR_BUCKLES` emission, Thomas-Stieber thin-bed weighting, carbonate matrix-porosity option, log₁₀ core calibration & live single/commingled DST/Perf $kh$ reconciliation) |
| **Step 6** | `ressum` | `InspectorResSum.svelte` | [`#sw-step-6-ressum`](single_well.md#sw-step-6-ressum) | Net Reservoir / Net Pay cutoffs on the project basis (`PHIT`/`SWT` default, or `PHIE`/`SWE`; optional $k_{\text{cut}}$), empirical 95% HCPV cutoff sensitivity, zonal summation, Cardwell-Parsons log blocking & base-anchored stochastic CPI uncertainty |
| **Step 7** | `report` | `InspectorReport.svelte` | [`#sw-step-7-report`](single_well.md#sw-step-7-report) | Automated Single-Well CPI report with log QC/invasion/depth-alignment/badhole-RHOB/HC/Hingle/mud-gas audits, subsurface gate checks (`CHK-01`–`CHK-13`), `m`/`ft` depth unit support & A4 PDF export |
| **Standalone** | `scal` | `InspectorScal.svelte` | [`#sw-standalone-core-pc`](single_well.md#sw-standalone-core-pc) | **Core & Pc Prep**: Core depth shifting (affine or interactive tie points), overburden/Klinkenberg corrections, lab-to-res $P_c$ scaling & multi-log grain-density ($\rho_{ma}$) correlation |
| **Standalone** | `toc` | `InspectorToc.svelte` | [`#sw-standalone-source-rock`](single_well.md#sw-standalone-source-rock) | **Source Rock & TOC**: Passey $\Delta\log R$, Hood LOM maturity, core geochemical calibration & log overlays |

### Multi-Well Space

| Step Category | Stepper ID | UI Component | Markdown Anchor | Primary Field Petrophysical Function |
| :--- | :--- | :--- | :--- | :--- |
| **Step 1** | `inventory` | `MultiWellInventory.svelte` | [`#mw-step-1-inventory`](multi_well.md#mw-step-1-inventory) | Field-wide & **zone-level data/ancillary inventory** (`quick_pp.core.zone_inventory`), canonical mnemonic aliasing & bulk LAS/ancillary ingestion |
| **Step 2** | `qaqc` | `MultiWellQaqc.svelte` | [`#mw-step-2-qaqc`](multi_well.md#mw-step-2-qaqc) | Key-well stratigraphic quantile normalization, multi-well bad-hole/environmental conditioning, pooled missing-data imputation & **Multi-Well Core vs. Porosity Parity Triage (`quick_pp.core_parity`)** |
| **Step 3** | `rock-typing` | `MultiWellRockTyping.svelte` | [`#mw-step-3-rock-typing`](multi_well.md#mw-step-3-rock-typing) | Discrete Rock Typing (`ROCK_FLAG`) on Core or Logs (project-basis porosity) via Amaefule FZI, Winland $r_{35}$, Lucia RFN, Vshale DRT & GMM/Lorenz cutoffs, plus Core Facies vs. DRT concordance QC |
| **Step 4** | `perm-transform` | `MultiWellPermTransform.svelte` | [`#mw-step-4-perm-transform`](multi_well.md#mw-step-4-perm-transform) | Per-RT or Global Power-Law ($k = a_k \phi^{b_k}$), Semi-Log Exponential, Multivariate, and Geostatistical Cloud Transform ($p$-field simulation with P10/P50/P90) generating field-wide `PERM_TRANS` |
| **Step 5** | `shf` | `MultiWellShf.svelte` | [`#mw-step-5-shf`](multi_well.md#mw-step-5-shf) | Saturation-Height Modeling (Reservoir-rebased Leverett $J$, Log-Calibrated Pseudo-$J$, Skelt-Harrison, Global or Per-RT) by hydraulic system (fault block × pressure system), LOD-tiered Multi-Well Section correlation, fluid contacts/limits & log reconciliation |
| **Step 6** | `volumetrics` | `MultiWellVolumetrics.svelte` | [`#mw-step-6-volumetrics`](multi_well.md#mw-step-6-volumetrics) | Probabilistic LHS STOIIP/GIIP (`AREA` / `GRV`, Log-Average vs. 1D Hypsometric SHF), empirical cutoff sensitivity, inherited contacts & Tornado |
| **Step 7** | `report` | `InspectorReport.svelte` | [`#mw-step-7-report`](multi_well.md#mw-step-7-report) | Field Development Plan (`FDP_FULL`, `QAQC_SUMMARY`, `RESSUM_ONLY`) dossier, subsurface gate-check audit & A4 PDF export |
| **Standalone** | `batch-evaluation` | `MultiWellEvaluation.svelte` | [`#mw-standalone-batch-evaluation`](multi_well.md#mw-standalone-batch-evaluation) | Preview and apply isolated single-well calculations by well and zone |
| **Standalone** | `swirr-corr` | `MultiWellSwirr.svelte` | [`#mw-standalone-scal-relperm`](multi_well.md#mw-standalone-scal-relperm) | **SCAL & Rel-Perm**: Field $S_{\text{wirr}}$ fit, $J$ vs. $S_w$ / $S_{wn}$ (profile-likelihood $S_{wr}$), PRT pore-throat distributions, multi-fluid (`water_oil`, `gas_oil`, `gas_water`, `SOF3`) Brooks-Corey/LET/ancillary Rel-Perm & ECLIPSE `SWOF`/`SGOF` decks |
| **Standalone** | `fpt` | `MultiWellFpt.svelte` | [`#mw-standalone-fpt`](multi_well.md#mw-standalone-fpt) | **Pressure & Contacts**: MDT/RFT gradients on `TVDSS` grouped by tops (fault block × pressure system), remark-driven auto-QC (`quick_pp.fpt_remarks`), excess pressure & `FWL`/`OWC`/`GOC` $\pm 1\sigma$ |
| **Standalone** | `rt-classifier` | `MultiWellRtClassifierTrainer.svelte` | [`#mw-standalone-rt-classifier`](multi_well.md#mw-standalone-rt-classifier) | **RT Classifier**: Supervised discrete rock-type classification (Random Forest / Gradient Boosting, raw or corrected logs) & model registry |
| **Standalone** | `ml-training` | `MultiWellMlTrainer.svelte` | [`#mw-standalone-ml-training`](multi_well.md#mw-standalone-ml-training) | **Conformal ML Trainer**: Physics-informed continuous ML with distribution-free P10–P90 bounds |

---

## Detailed Technical References (Two-Tier SSOT)

`quick_pp` structures its technical documentation in two indexed SSOT tiers backed by `SSOTReferenceRegistry` (`quick_pp/app/backend/services/ssot_reference.py`) and served to MkDocs, the AI Assistant/MCP server, and `GET /quick_pp/reference/{anchor}`:

### Tier 1 — Workflow SSOT (Step Sequence, Curve Contracts & Core Equations)

- [**Single-Well Petrophysical Workflow**](single_well.md):
  Covers the 7-step deterministic evaluation pipeline (starting from Well & Ancillary setup through Data & QA/QC to CPI reporting) and the 2 standalone modules (Core & Pc Prep, Source Rock & TOC).

- [**Multi-Well Field Evaluation Workflow**](multi_well.md):
  Covers the 7-step field characterization pipeline (including FZI/Winland/Lucia rock typing and power-law/cloud `PERM_TRANS` transforms), the 5 standalone specialized modules (Multi-Well Evaluation, SCAL & Rel-Perm, Formation Pressure & Contacts, RT Classifier, Conformal PIML), and the [Deliverables Export](multi_well.md#mw-standalone-deliverables) (static, dynamic and PRMS handover packages).

### Tier 2 — Technical Method Specifications (`docs/workflows/methods/`)

Deep-dive specifications comparing algorithmic modes, fallback tiers, P-T / basis conventions, and automated gate checks:

| Domain | Method Specification | Key Topics Covered |
| :--- | :--- | :--- |
| **QA/QC & Conditioning** | [Logging Environment, Borehole QC, Depth Alignment & Normalization](methods/environment_and_borehole_qc.md) | Onshore/offshore P-T, `WL`/`LWD` env corrections, 2–4 curve radial invasion, `*_SIGMA`/`*_QC_CONF`, depth alignment, SP QC, `quantile`/`histogram` normalization, 8-method imputation |
| **QA/QC & Conditioning** | [Resolution Enhancement & Nuclear Harmonization](methods/resolution_enhancement.md) | VRF forward model, `enhance_all` vs. `match_finest`, constrained Huber vs. Wiener, Morozov noise cap, verification gates |
| **QA/QC & Litho-Poro** | [Bad-Hole Flagging, Coal Flagging & Multi-Stage Reconstruction](methods/badhole_and_coal.md) | 4-criterion `BADHOLE`, multi-log `COAL_FLAG` guards, `DTC → RHOB/NPHI → DTS` chain, `nphi_scope`, anti-circularity |
| **Lithology & Porosity** | [Lithology Inversion, Thin Beds, Shale Porosity & Kerogen](methods/lithology_and_thin_beds.md) | SSC, Carbonate (`neu_den`/`den_pef`/vugs), Multi-Mineral 2-stage BLS vs. SLSQP, Thomas-Stieber/Hagiwara, 3-tier shale porosity, kerogen |
| **Lithology & Porosity** | [Continuous Apparent Fluid Density ($\rho_{fl}$) & Fluid Systems](methods/fluid_density.md) | `Static` vs. `Mud & Zonal` vs. `Auto Iterative` (`RHO_FL_TIER` 1/2/3), WBM/OBM/Gaymard-Poupon, `PRESSURE_SYSTEM` Fluid Systems |
| **Lithology & Porosity** | [Neutron-Density Hydrocarbon Correction](methods/hc_correction.md) | `Crossplot` vs. `Invaded Zone` vs. `Flushed Zone` (`sxo`), `Constant` vs. `Dynamic P-T`, `target_mode` (`bulk`/`solid`), coal/badhole skips |
| **Permeability** | [Single-Well Permeability & DST $kh$ Calibration](methods/permeability_and_dst.md) | Choo (`PHIT`-only) vs. basis-following empirical models, 3 `Swirr` sources, `lsq_linear` calibration, 3-tier commingled DST $kh$ |
| **Saturation & Fluids** | [Fluid Saturation Evaluation, $m(\phi)$, Flushed-Zone $S_{xo}$ & Fluid Typing](methods/saturation_and_fluid_typing.md) | 5 saturation models & HCPV closure, Dual Water/WS sub-modes, SP $R_w$, continuous $m(\phi)$, 3-tier `SXO` & bulk volumes, 7 fluid typing modes |
| **Core Lab & SCAL** | [Core Conditioning, Grain Density, Auto-Facies & SCAL / Rel-Perm](methods/core_prep_and_scal.md) | Depth shifting, overburden vs. log stress, Klinkenberg/CBW, grain density Ridge/Huber, auto-facies parser, Static SCAL & LET→Corey Rel-Perm |
| **Field Rock Typing** | [Multi-Well Rock Typing & Field Permeability Transforms](methods/rock_typing_and_perm_transforms.md) | FZI/Winland/Lucia/Vshale, GMM/Lorenz cutoffs, Facies concordance, Power-Law/Semi-Log/Multivariate vs. Geostatistical Cloud Transform |
| **Pressure & SHF** | [Formation Pressure Testing (FPT) & Saturation-Height Modeling (SHF)](methods/fpt_and_shf.md) | FPT compartments, ANCOVA offsets, `fpt_remarks` auto-QC, `SCAL` vs. `Pseudo-J` SHF, 2-stage `ContactOptimizer`, fluid limits |
| **Reserves & Upscaling** | [Reservoir Summary, Cutoff Sensitivity, Upscaling & Volumetrics](methods/ressum_upscaling_and_volumetrics.md) | 4-level flagging, 3-stage cascaded cutoff sensitivity, Cardwell-Parsons blocking, single-well LHS CPI & multi-well `log_average` vs. 1D hypsometric `shf` |
| **Machine Learning** | [Supervised Rock-Type Classification & Conformal PIML](methods/ml_rock_typing_and_conformal.md) | 3 RT ensemble classifiers (15 features, core QC filters), Conformal PIML (7 physics features, locally weighted `[P10, P90]`, mineral closure) |
| **QA Gates & Handover** | [Automated Subsurface Gate Checks & Deliverables Export](methods/gate_checks_and_deliverables.md) | Complete catalog of `CHK-01`–`CHK-13` & `GATE-01`–`GATE-11` (incl. 4-stage STOIIP reconciliation & ASCII deck gate), 6 export profiles, `SATNUM` lumping |

### Literature & Standards Bibliography

- [**Literature & Standards Bibliography**](references.md): Consolidated primary citations for all petrophysical equations, empirical correlations, SCAL/SHF models, rock-physics transforms, uncertainty methods, and formal industry specifications (API RP 40, CWLS LAS, Energistics UoM, SPE-PRMS). Each Tier 2 method specification also lists its domain-specific primary references.
