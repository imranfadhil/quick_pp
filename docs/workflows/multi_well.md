# Multi-Well Field Evaluation Workflow

The Multi-Well workspace harmonizes multi-vintage logging suites across the entire field, establishes consistent stratigraphic baselines, models discrete Petrophysical Rock Types (`ROCK_FLAG`) and power-law permeability transforms (`PERM_TRANS`), calculates field-wide Saturation-Height Functions ($\text{SHF}$), and runs probabilistic Monte Carlo volumetric uncertainty.

In Field QA/QC, **Missing Data Imputation** uses selected wells and the active depth and zone filters. Mean, median, most frequent, KNN, and iterative models fit pooled samples; KNN scales curves before computing distances. Forward/backward fill and depth-based linear interpolation operate independently within each well; interpolation leaves end gaps missing. Results are saved as separate `_IMP` curves by default. Alternatively, replace existing curves while preserving a full-well `_ORI` backup; existing backups are never overwritten. Replacement requires the source curve to exist in every selected well. Existing `_IMP` outputs must be renamed or deleted before re-running in new-curve mode, and curves with no observed values across the selected wells cannot be imputed. The right-pane **Missing Matrix** displays one selected well at a time, with deeper depths at the top and colors showing the missing fraction in each depth bin.

The workflow is structured into **7 Primary Sequential Steps** for end-to-end field evaluation, complemented by **5 Standalone Specialized Modules** (Multi-Well Evaluation, SCAL & Dynamic Relative Permeability, Formation Pressure & Contacts, Discrete Rock Type Classifier Trainer, and Conformal Physics-Informed ML Trainer). Project-scoped module parameters and curves persist seamlessly into `.qpp` Handover Packages, and [Deliverables Export](#mw-standalone-deliverables) builds static, dynamic and PRMS packages from them. All modules follow the project [porosity–saturation basis](index.md#porosity-saturation-basis-contract) (`PHIT`/`SWT` by default).

---

## 1. Workflow Architecture (Level 1 & Level 2) {#mw-level-1-2-diagrams}

#### Level 1: Macro Workflow

High-level progression from field data ingestion to probabilistic reserves, showing the 7 sequential steps and the 5 standalone modules.

```mermaid
flowchart TB
    subgraph Primary ["Primary Sequential Workflow (Steps 1 to 7)"]
        direction TB
        S1["1. Field Inventory<br/>(Multi-LAS, Hole Sections, Surveys, Tops)"] --> S2["2. Field QA/QC<br/>(Norm, Env/Badhole Conditioning, Imputation)"]
        S2 --> S3["3. Rock Typing<br/>(FZI, Winland r35, Lucia RFN, Vshale DRT)"]
        S3 --> S4["4. Perm Transform<br/>(Power-Law / Semi-Log / Cloud → PERM_TRANS)"]
        S4 --> S5["5. Saturation Height<br/>(Leverett J, Pseudo-J, Skelt-Harrison, Stick Plot)"]
        S5 --> S6["6. Volumetrics<br/>(LHS STOIIP/GIIP, Hypsometric SHF, Cutoffs)"]
        S6 --> S7["7. FDP Report<br/>(Executive Dossier, Gate Checks, PDF)"]
    end

    subgraph Standalone ["Standalone Specialized Modules"]
        direction TB
        M_BATCH["Multi-Well Evaluation<br/>(Shared single-well models)"]
        M_SCAL["SCAL & Rel-Perm<br/>(Swirr Fit, PRT PTSD, Corey, LET, SWOF)"]
        M_FPT["Pressure & Contacts (FPT)<br/>(Tops-Grouped MDT/RFT on TVDSS, FWL/OWC/GOC)"]
        M_CLF["RT Classifier<br/>(Supervised RF/GBM, Model Registry)"]
        M_ML["Conformal ML Trainer<br/>(PIML Continuous Regressors, P10-P90)"]
    end

    M_BATCH -.->|"Evaluated PHIT, PERM & SWT"| S3
    M_FPT -.->|"FWL & In-Situ Densities"| S5
    M_FPT -.->|"Contacts & Uncertainties"| S6
    M_SCAL -.->|"Calibrated Swirr & Pc Fits"| S5
    M_CLF -.->|"Propagated ROCK_FLAG_ML"| S4
    M_ML -.->|"Conformal Uncertainty Bounds"| S6

    style S1 fill:#f8fafc,stroke:#475569,stroke-width:1.5px,color:#0f172a
    style S2 fill:#f0f9ff,stroke:#0284c7,stroke-width:1.5px,color:#0f172a
    style S3 fill:#fefce8,stroke:#ca8a04,stroke-width:1.5px,color:#0f172a
    style S4 fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#0f172a
    style S5 fill:#fff7ed,stroke:#ea580c,stroke-width:1.5px,color:#0f172a
    style S6 fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#0f172a
    style S7 fill:#eff6ff,stroke:#2563eb,stroke-width:2px,color:#0f172a

    style M_BATCH fill:#f0fdfa,stroke:#0d9488,stroke-dasharray: 4 4,color:#0f172a
    style M_SCAL fill:#fffbeb,stroke:#b45309,stroke-dasharray: 4 4,color:#0f172a
    style M_FPT fill:#fff1f2,stroke:#be123c,stroke-dasharray: 4 4,color:#0f172a
    style M_CLF fill:#f0fdfa,stroke:#0f766e,stroke-dasharray: 4 4,color:#0f172a
    style M_ML fill:#faf5ff,stroke:#7e22ce,stroke-dasharray: 4 4,color:#0f172a
```

#### Level 2: Data Flow, Integration & Reconciliation Architecture

Detailed interaction showing how primary steps interact with the standalone modules to produce field-wide petrophysical evaluations.

```mermaid
flowchart TD
    subgraph S1_BOX["Step 1: Multi-Well Inventory (MultiWellInventory)"]
        LAS_IN["Multi-Well LAS/DLIS Catalog, Hole Sections & Surveys"]
        ALIAS["Mnemonic Aliasing & Canonical Mapping<br/>(GR, RHOB, NPHI, RT, DTC, CALI, PEF)"]
        LAS_IN --> ALIAS
    end

    subgraph S2_BOX["Step 2: Field QA/QC & Normalization (MultiWellQaqc)"]
        COND["Field Bad-Hole & Borehole Env Conditioning"]
        MARKER["Stratigraphic Anchor Selection<br/>(Key Well & Marker Zone Quantiles)"]
        NORM["Two-Point Quantile Rescaling<br/>(GR_NORM, NPHI_NORM, RHOB_NORM)"]
        COND --> MARKER --> NORM
    end

    subgraph S3_BOX["Step 3: Core & Log Rock Typing (MultiWellRockTyping)"]
        PHI_K_SRC["Dual Input Source: Core (CPORE, CPERM)<br/>or Calculated Logs (project-basis PHI, PERM)"]
        FZI_M["Amaefule FZI & RQI"]
        WIN_M["Winland r35 Pore-Throat Radius"]
        LUC_M["Lucia RFN (Interparticle φ_ip)"]
        VSH_M["Vshale DRT (Clay/Shale Quality Classes)"]
        PHI_K_SRC --> FZI_M & WIN_M & LUC_M & VSH_M
        FZI_M & WIN_M & LUC_M & VSH_M --> DISCRETE_RTS["GMM / Lorenz / K-Means Cutoffs + Core Facies QC<br/>ROCK_FLAG (RT 1..K + RT 0 Non-Res)"]
    end

    subgraph S4_BOX["Step 4: Field Permeability Transforms (MultiWellPermTransform)"]
        RT_REGS["Global or Per-RT Power-Law, Semi-Log, Multivariate<br/>& Geostatistical Cloud Transform (p-Field P10/P50/P90)"]
        PROP_MODE["Propagation Mode: Cutoff-Only, Hybrid, or Full ML"]
        RT_REGS & PROP_MODE --> PERM_TRANS["Continuous Field Permeability (PERM_TRANS)"]
    end

    subgraph S5_BOX["Step 5: Saturation Height Function (MultiWellShf)"]
        LEV_J["Reservoir-Rebased Leverett J, Log Pseudo-J & Skelt-Harrison"]
        STICK["Multi-Well Stick Plot<br/>(TVDSS Zonal Correlation, GR/Coal, Contacts)"]
        RECON["Log Sw vs Capillary Sw_SHF Reconciliation<br/>& Fluid Limits (GUT/GDT/GOC/GWC, OUT/ODT/OWC, WUT/FWL)"]
        LEV_J & STICK --> RECON
    end

    subgraph S6_BOX["Step 6: Volumetrics & Uncertainty (MultiWellVolumetrics)"]
        CUT_SENS["Multi-Well 95% HCPV Cutoff Sensitivity"]
        SAT_MODE["Log-Average vs 1D Hypsometric SHF Integration<br/>(AREA or GRV · Inherited Contacts)"]
        LHS_SIM["Latin Hypercube Monte Carlo + Iman-Conover<br/>P90 / P50 / P10 STOIIP, GIIP & Tornado"]
        CUT_SENS & SAT_MODE --> LHS_SIM
    end

    subgraph S7_BOX["Step 7: Field FDP Report (InspectorReport)"]
        DOSSIER["FDP_FULL / QAQC_SUMMARY / RESSUM_ONLY Dossier,<br/>Subsurface Gate Checks (CHK-01+) & A4 PDF"]
    end

    subgraph SA_FPT["Standalone: Pressure & Contacts (MultiWellFpt)"]
        FPT_CONTACT["Zone-Filtered MDT/RFT on TVDSS<br/>Gradients, Excess Pressure & FWL/GOC/OWC ±1σ"]
    end

    subgraph SA_SCAL["Standalone: SCAL & Rel-Perm (MultiWellSwirr)"]
        SWOF_DECK["Swirr Fit, PRT PTSD, Corey/LET Rel-Perm<br/>& ECLIPSE SWOF Deck"]
    end

    subgraph SA_CLF["Standalone: RT Classifier (MultiWellRtClassifierTrainer)"]
        CLF_REG["Supervised RF / GBM Training,<br/>Confusion Matrix & ROCK_FLAG_ML Registry"]
    end

    subgraph SA_ML["Standalone: Conformal ML Trainer (MultiWellMlTrainer)"]
        INTERVALS["Physics-Informed Regressors &<br/>Split Conformal [P10, P90] Bounds"]
    end

    ALIAS --> COND
    NORM --> CLF_REG
    NORM --> INTERVALS
    DISCRETE_RTS --> CLF_REG
    DISCRETE_RTS --> RT_REGS
    CLF_REG -.->|"ROCK_FLAG_ML"| PROP_MODE
    FPT_CONTACT -.->|"FWL & Fluid Densities"| LEV_J
    FPT_CONTACT -.->|"Contacts"| SAT_MODE
    SWOF_DECK -.->|"Swirr & Pc Fits"| LEV_J
    PERM_TRANS --> LEV_J
    RECON --> SAT_MODE
    INTERVALS -.->|"Property Uncertainty"| LHS_SIM
    LHS_SIM --> DOSSIER
```

---

## 2. Primary Sequential Steps (1 to 7)

### Step 1: Multi-Well Inventory & Mnemonic Standardization (`MultiWellInventory`) {#mw-step-1-inventory}

* **Objective:** Ingest heterogeneous well databases, resolve vendor curve mnemonics into canonical families, harmonize physical units, and perform a field-wide and **zone-level** completeness audit (`quick_pp.core.zone_inventory`, interactive **Multi-Well Curve Availability Matrix** in `MultiWellCoverageCanvas`) across log suites, Hole Sections, surveys, tops, core, SCAL, electrical properties, and pressure tables (also surfaced in Report Section 02).

* **Technical Foundation:**
  Enforces deterministic mapping into `quick_pp` canonical curve families:

    $$
    \text{Gamma Ray: } \{\text{GR, CGR, SGR, RGR, GRR}\} \to \text{GR (gAPI)}
    $$

    $$
    \text{Bulk Density: } \{\text{RHOB, RHOZ, ZDEN, DEN, RHO8}\} \to \text{RHOB (g/cm}^3)
    $$

    $$
    \text{Neutron Porosity: } \{\text{NPHI, TNPH, NPOR, CNC, NEU}\} \to \text{NPHI (dec or v/v)}
    $$

    $$
    \text{Deep Resistivity: } \{\text{RT, RD, ILD, RDEP, AT90, HRLD}\} \to \text{RT (ohm}\cdot\text{m)}
    $$

    $$
    \text{Compressional Sonic: } \{\text{DTC, DT, DTCO, AC, ITT}\} \to \text{DTC (}\mu\text{s/ft)}
    $$

* **Input Data:** Bulk LAS 2.0/3.0, DLIS & LIS79 files, Hole Sections, Deviation surveys (`MD`, `INC`, `AZI`), Formation tops, Core/SCAL/FPT CSVs, or `.qpp` Handover Packages.
* **Output Data:** Canonical multi-well data tree, completeness coverage matrix, `TVD`/`TVDSS` trajectory grids.

---

### Step 2: Field QA/QC & Stratigraphic Normalization (`MultiWellQaqc`) {#mw-step-2-qaqc}

* **Objective:** Harmonize borehole conditioning across project wells and eliminate tool calibration drift, mud salinity variations, and service vendor biases across multi-decade drilling campaigns prior to field-wide rock typing and ML modeling.

* **Technical Foundation:**

    * **Multi-Well Bad-Hole Flagging, Borehole Environmental Conditioning & Conditioning Audit Matrix (`conditioning_audit.py`, `MultiWellConditioningAuditPanel.svelte`):**
      Executes batch bad-hole detection (`BADHOLE`, `BS`, `DCALI` honoring per-well Hole Sections), generic `WL`/`LWD` borehole environmental and radial invasion corrections (`*_ENV_CORR`, `*_SIGMA`, `*_QC_CONF`), and pooled/per-well missing-data imputation across selected field wells. Surfaces unified single-well ↔ multi-well conditioning visibility via the **Conditioning Audit Matrix** and **Multi-Well Section conditioning lens**.

    * **Multi-Well Core vs. Porosity Parity & Static–Dynamic $kh$ Parity QC (`quick_pp.core_parity`, `quick_pp.dst_calibration`, `MultiWellCoreParityCanvas.svelte`, `MultiWellKhParityCanvas.svelte`):**
      Audits measured core porosity (`CPORE`) against project-basis log porosity (`PHIT` / `PHIE`) across all cored field wells and zones (reporting per-well/zone bias, RMSE, $R^2$, Lin's CCC, triage severity flags, 4-panel publication SVG/table exports, and FDP Report Section 04 injection) and reconciles log-integrated $kh$ against Perf/DST dynamic $kh$ across field wells.

    * **Key-Well Reference Marker Distribution:**
      A cored, high-integrity reference well ("Key Well") is selected within a regionally extensive, lithologically stable stratigraphic marker zone (e.g., marine condensed shale or regional clean aquifer sand) to establish target percentiles $(P_{\text{low}}^{\text{ref}}, P_{\text{high}}^{\text{ref}})$, typically $(P_{05}, P_{95})$ or $(P_{10}, P_{90})$.

    * **Two-Point Quantile Linear Rescaling:**
      For each subject well $w$ with marker percentiles $(P_{\text{low}}^{(w)}, P_{\text{high}}^{(w)})$:

        $$
        X_{w,\text{norm}} = P_{\text{low}}^{\text{ref}} + \left( \frac{X_w - P_{\text{low}}^{(w)}}{P_{\text{high}}^{(w)} - P_{\text{low}}^{(w)}} \right) \cdot \left( P_{\text{high}}^{\text{ref}} - P_{\text{low}}^{\text{ref}} \right)
        $$

* **Input Data:** Multi-well raw curves, Hole Sections, Reference key-well selection, Stratigraphic marker zones.
* **Output Data:** `GR_NORM`, `NPHI_NORM`, `RHOB_NORM`, field-wide `BADHOLE` & `*_ENV_CORR` curves, `*_IMP` imputed logs, multi-well quantile diagnostic distributions.
* **Method Deep-Dive (Tier 2):** [Stratigraphic Normalization, Imputation & Batch Env Conditioning](methods/environment_and_borehole_qc.md#method-stratigraphic-normalization)

---

### Step 3: Core & Log Rock Typing & Hydraulic Flow Units (`MultiWellRockTyping`) {#mw-step-3-rock-typing}

* **Objective:** Partition multi-well **Core Plugs (`CPORE`, `CPERM`)** or **Calculated Logs (project-basis porosity, `PERM`)** into discrete Petrophysical Rock Types (`ROCK_FLAG`: $RT_1, \dots, RT_K$ plus optional $RT_0$ Non-Reservoir) that share consistent pore-throat geometry, clay-sorting quality, and flow behavior, validated against described geological **Core Facies** when loaded.

* **Technical Foundation:**

    * **Hydraulic Flow Units — Amaefule FZI / RQI (`fzi`):**

        $$
        \text{RQI} = 0.0314 \sqrt{\frac{k}{\phi}}, \qquad \phi_z = \frac{\phi}{1 - \phi}, \qquad \text{FZI} = \frac{\text{RQI}}{\phi_z}
        $$

        Rearranging yields the Kozeny-Carman hydraulic unit permeability relation $k = 1014 \cdot \text{FZI}^2 \cdot \frac{\phi^3}{(1 - \phi)^2}$. Distinct flow units manifest as log-normal populations of $\log_{10}(\text{FZI})$.

    * **Winland $r_{35}$ Pore-Throat Radius (`winland`):**
      Estimates pore-throat radius ($\mu\text{m}$) at 35% mercury saturation from permeability (mD) and porosity percentage ($100\phi$):

        $$
        \log_{10}(r_{35}) = 0.732 + 0.588 \log_{10}(k) - 0.864 \log_{10}(100\phi)
        $$

        Classifies pore systems into Megaporous ($>10\,\mu\text{m}$), Macroporous ($2\text{–}10\,\mu\text{m}$), Mesoporous ($0.5\text{–}2\,\mu\text{m}$), Microporous ($0.1\text{–}0.5\,\mu\text{m}$), and Nanoporous ($<0.1\,\mu\text{m}$).

    * **Lucia Rock Fabric Number — Carbonates (`lucia`):**
      Links interparticle porosity ($\phi_{ip} = \phi_t - \phi_{\text{sec}}$, stripped via sonic Wyllie porosity when available) and permeability to grain-dominated vs. mud-dominated carbonate fabrics ($\text{RFN} \in [0.5, 4.0]$, where lower $\text{RFN}$ indicates superior rock quality):

        $$
        \log_{10}(k) = (9.7982 - 12.0838 \log_{10} \text{RFN}) + (8.6711 - 8.2965 \log_{10} \text{RFN}) \log_{10}(\phi_{ip})
        $$

        Supports automatic Lucia RFN override in carbonate-dominated intervals (`VCALC + VDOLO`).

    * **Vshale Discrete Rock Typing (`vshale`):**
      Bins shale/clay volume (`VSHALE` / `VCLAY` / `VSH_GR`) into ordered reservoir quality classes ($RT_1$ cleanest sand through $RT_K$ shaliest silt/sand), supporting core-limited fields and direct propagation to uncored wells (`ROCK_FLAG`), with grouped vs. global $\phi$–$K$ separation diagnostics (`compute_phi_k_separation_metrics`).

    * **Geological Core Facies vs. Estimated DRT Concordance QC (`compute_facies_drt_comparison`):**
      Cross-validates described RCA core facies (`CORE_FACIES`, ranked automatically by median FZI/permeability or via custom ordinal map) against assigned `ROCK_FLAG` classes using a row-normalized contingency matrix, modal purity, Spearman $\rho$, Kendall $\tau$, quadratic weighted Cohen's $\kappa$, Normalized Mutual Information (NMI), Cramér's $V$, and exact / $\pm 1$-class agreement percentages.

    * **Automated Cutoff Discovery & Non-Reservoir Isolation (`ROCK_FLAG = 0`):**
      Discovers optimal rock-type boundaries via **Gaussian Mixture Models (`GMM`)** with BIC/AIC cluster selection, **Modified Lorenz Plot** ($F_m = \frac{\sum k_i h_i}{\sum k h}$ vs. $\Phi_m = \frac{\sum \phi_i h_i}{\sum \phi h}$) inflection segmentation, or **K-Means**. Optionally isolates tight/shaly/coal intervals (project-basis porosity, `VSHALE`, `PERM` cutoffs & `COAL_FLAG`) into `ROCK_FLAG = 0` so non-reservoir rock does not distort reservoir poro-perm regressions.

* **Input Data:** Multi-well Core (`CPORE`, `CPERM`, optional `CORE_FACIES`) or Calculated Logs (project-basis porosity, `PERM`, `VSHALE`), optional Sonic (`DTC`) and Carbonate volumes.
* **Output Data:** `ROCK_FLAG` ($0, 1, \dots, K$), `CORE_FACIES_CODE`, `FZI`, `R35`, `RFN`, GMM/Lorenz cutoffs, Facies–DRT concordance metrics, synchronized SCAL plug rock-type tags.
* **Method Deep-Dive (Tier 2):** [Multi-Well Rock Typing, Cutoffs & Facies Concordance](methods/rock_typing_and_perm_transforms.md#method-rock-typing-methods)

---

### Step 4: Field Permeability Transforms (`MultiWellPermTransform`) {#mw-step-4-perm-transform}

* **Objective:** Fit Global or Rock-Type-partitioned deterministic regressions (**Power-Law**, **Semi-Log Exponential**, or **Multivariate**) or a stochastic **Geostatistical Cloud Transform ($p$-field simulation)** across cored or evaluated wells and apply them field-wide to generate continuous **`PERM_TRANS`** (plus optional `PERM_CLOUD_P10`/`P50`/`P90` envelopes).

* **Technical Foundation (`workspace_perm_transform_compute`, `quick_pp.geostatistics`):**

    * **Global or Rock-Type Partitioned Power-Law, Semi-Log & Multivariate Regressions:**
      Fits either a single shared **Global Fit** or per-DRT (`ROCK_FLAG >= 1`) relationship on **Core Data (`CPORE`, `CPERM`)** or **Calculated Logs (project-basis porosity, `PERM`)**:

        $$
        \text{Power-Law: } k = a_k \cdot \phi^{b_k} \quad \Longleftrightarrow \quad \log_{10}(k) = b_k \log_{10}(\phi) + \log_{10}(a_k)
        $$

        $$
        \text{Semi-Log Exponential: } k = a_k \cdot 10^{b_k \phi} \quad \Longleftrightarrow \quad \log_{10}(k) = b_k \phi + \log_{10}(a_k)
        $$

        Optional multivariate predictors (`VSHALE`, `SWIRR`, `DT` via `fit_multivariate_poroperm`) extend the transform with physically sign-constrained coefficients, and $(a_k, b_k)$ can be interactively edited per DRT with live $R^2$ recalculation.

    * **Geostatistical Cloud Transform ($p$-Field Simulation, Bashore et al.):**
      Preserves realistic permeability variance and Lorenz/Dykstra-Parsons heterogeneity that deterministic regression smooths out (`fit_cloud_transform`, `fit_vertical_variogram`, `simulate_pfield_1d`, `compute_cloud_qc_metrics`). Estimates the conditional cumulative distribution $F(\log_{10} K \mid \phi)$ via kernel-smoothed or binned CCDF, fits a 1D vertical variogram (exponential, spherical, or Gaussian), draws spatially correlated Gaussian $p$-field realizations (optionally conditioned exactly at core plugs and co-variable stratified), and emits `PERM_TRANS` alongside `PERM_CLOUD_P10`, `PERM_CLOUD_P50`, and `PERM_CLOUD_P90` with heterogeneity QC (core vs. simulated $\sigma(\log_{10} K)$, variance ratio, Lorenz $L_c$, KS $p$-value, and P10–P90 calibration coverage).

    * **Rock-Flag Propagation & Non-Reservoir Handling:**
      Applies fitted transforms to continuous well porosity (project basis) using the selected rock-flag source (`cutoff_only`, `hybrid` core + ML classifier, or `full_ml` from `ROCK_FLAG_ML`). Intervals flagged as non-reservoir (`ROCK_FLAG = 0`) are masked so tight shales and coals do not receive unphysical permeability extrapolations. Downstream modules (Single-Well Reservoir Summary, Multi-Well SHF, Volumetrics, and Reports) automatically prioritize `PERM_TRANS` when saved.

* **Primary Calibration — Core Parity (`perm-parity`):** The right-pane crossplot defaults to **Core Parity — CPERM vs. PERM_TRANS**, plotting measured core permeability (`CPERM`) against the transformed permeability (`PERM_TRANS`) at the same depth, coloured by `ROCK_FLAG`. The x-axis always uses the **raw measured core** permeability, independent of the chosen fitting data source, so the transform is validated against real core even when it is fitted on calculated logs. This is a widely used calibration check for a permeability transform: the 1:1 parity line, ±0.5 and ±1.0 decade envelopes, a log-log regression fit, and a summary strip (log₁₀ RMSE, bias, ±0.5-decade hit rate, $R^2$) quantify how well the transform reproduces the core data. The **Φ–K fit-curve crossplot** remains available as a complementary check of the fitted $a_k \cdot \phi^{b_k}$ curves (or Cloud P10/P50/P90 envelopes) against the porosity–permeability cloud.

* **Input Curves:** `ROCK_FLAG` / `ROCK_FLAG_ML`, Core (`CPORE`, `CPERM`) or Logs (project-basis porosity, `PERM`), optional `VSHALE`, `SWIRR`, `DTC`.
* **Output Curves:** `PERM_TRANS` (continuous field-calibrated permeability in mD saved across project wells), optional `PERM_CLOUD_P10`/`P50`/`P90`, per-RT/global coefficients $(a_k, b_k, R^2)$ or cloud variogram/QC metrics.
* **Method Deep-Dive (Tier 2):** [Field Permeability Transforms & Geostatistical Cloud Transform](methods/rock_typing_and_perm_transforms.md#method-perm-transform-models)

---

### Step 5: Saturation-Height Function (SHF) & Reconciliation (`MultiWellShf`) {#mw-step-5-shf}

* **Objective:** Construct a capillary-equilibrium water saturation profile $S_{w,\text{SHF}}(h)$ above the Free Water Level ($\text{FWL}$), correlate fluid contacts across wells on the **Multi-Well Stick Plot**, and reconcile capillary saturation against resistivity log saturation ($S_{w,\text{log}}$). Requires true `TVD` / `TVDSS` (`TVD` is never assumed equal to `MD`).

* **Technical Foundation:**

    * **Height Above FWL & Capillary Pressure:**
      Supports global $z_{\text{FWL}}$ or per-zone `fwlByZone`:

        $$
        h = \max\left(0, \;\; z_{\text{FWL}} - \text{TVDSS}\right), \qquad P_{c,\text{res}}(h) = 0.433527 \cdot (\rho_w - \rho_{\text{hc}}) \cdot h \quad (\text{psi})
        $$

    * **Reservoir-Rebased Leverett $J$-Function Model (Per-RT or Global Fit):**
      Collapses multi-rock-type capillary pressure curves rebased to reservoir $(\sigma\cos\theta)_{\text{res}}$ (`Config.LEVERETT_J_CONST = 0.2166`) using `PERM_TRANS` (or `PERM`) and project-basis porosity (`PHIT` default / `PHIE`), supporting both per-RT and shared **Global Fit** calibration:

        $$
        J(S_w) = \frac{0.2166 \cdot P_{c,\text{res}}}{\sigma_{\text{res}} \cos\theta_{\text{res}}} \sqrt{\frac{k}{\phi}}
        $$

        Fitting the power-law $J = A_J \cdot (S_w^*)^{-B_J}$ (where $S_w^* = \frac{S_w - S_{\text{wirr}}}{1 - S_{\text{wirr}}}$) yields continuous saturation at any structural elevation, with fitted $P_c$/$J$ parameters persisted to the project configuration:

        $$
        S_{w,\text{SHF}}(h, k, \phi) = S_{\text{wirr}} + (1 - S_{\text{wirr}}) \cdot \left( \frac{J(h, k, \phi)}{A_J} \right)^{-\frac{1}{B_J}}
        $$

    * **Log-Calibrated Pseudo-$J$ Calibration (`calc_pseudo_j`, `sw_shf_pseudo_j`, `fit_pseudo_j_params`):**
      When SCAL capillary pressure plugs are unavailable or sparse, calibrates a saturation-height function directly against wireline logs (the project-basis pair, `PHIT`/`SWT` or `PHIE`/`SWE`, + `PERM_TRANS`; `pseudo_j_pair` follows the basis) using either the **Buoyancy-Scaled Leverett $P_c$ Formulation** or the IFT-free **Height Formulation** ($J_{\text{pseudo}} = h\sqrt{k/\phi}$), with optional quantile binning, per-RT or global scope, and automatic persistence into FDP reports.

    * **Choo (2010) Dual-Water Analytical SHF (`calibration_source = 'choo'`, `sw_shf_choo`):**
      Computes a resistivity-independent dual-water capillary saturation-height profile directly from `PERM`, `PHIT`, `PHIE`, and clean-rock exponent $b_0$ (default `0.4`, SPWLA-2010-68417 eqs. 16–23) without requiring lab SCAL $P_c$ calibration; locked to the total-porosity (`PHIT`/`SWT`) basis and supported in `optimize_fwl` and `analyze_transition_zone`.

    * **Hydraulic System Grouping (`zone_groups`):**
      Zones that share one FWL and fluid column are analysed as a single hydraulic system, scoped by `fault_block` and `pressure_system` from the Step 1 tops so identical zone names in different blocks do not collide. Each system takes an optional fluid regime (`auto`, `oil`, `gas`, `gas_oil_water`), a `goc` for three-phase columns, and an MDT/FPT FWL prior (`mdt_fwl` ± `mdt_tolerance`). With `use_fluid_systems` on, project Fluids give per-system salinity, API, GOR and gas SG, and request values remain the fallback for untagged or blank intervals.

    * **Skelt-Harrison Analytical Model & FWL Inverse Optimization:**
      Provides a smooth 4-parameter saturation-height profile $S_{w,\text{SHF}}(h) = 1 - A \cdot \exp\!\left( - \left( \frac{B}{h + D} \right)^C \right)$ and nonlinear least-squares optimization (`workspace_optimize_fwl`) to invert $z_{\text{FWL}}$ against deep-resistivity log saturations across wells.

    * **Multi-Well Section (`WellSectionCanvas`) & Fluid Contact / Limits Delineation (`extract_fluid_contacts_and_limits`):**
      Displays interactive multi-well `TVDSS` (or stratigraphically flattened) cross-sections with 5 track presets (`geological`, `qaqc`, `reservoir`, `fluid`, `composite`), fault-block dividers, stratigraphic zone correlation polygons, well picker & ordering, interactive inspection line, PNG and true vector **SVG export** (`svgCanvasRecorder.ts`), and progressive **LOD tiering** (automatically streaming high-resolution viewport curve slices on zoom). Overlays fluid contact markers and limits:
      * **Gas Limits & Contacts:** `GUT` (Gas Up To), `GDT` (Gas Down To), `GOC` (Gas-Oil Contact), `GWC` (Gas-Water Contact)
      * **Oil Limits & Contacts:** `OUT` (Oil Up To), `ODT` (Oil Down To), `OWC` (Oil-Water Contact)
      * **Water Limits & Contacts:** `WUT` (Water Up To), `FWL` (Free Water Level) — *`WDT` is excluded as petrophysically uninformative.*

* **Input Data:** `TVDSS`, `PERM_TRANS`/`PERM`, project-basis `PHIT`/`SWT` (default) or `PHIE`/`SWE`, `FLUID_TYPE`, $z_{\text{FWL}}$ (global or per-zone), In-situ fluid densities ($\rho_w, \rho_{\text{hc}}$).
* **Output Data:** `SW_SHF`, Persisted fluid contacts & limits table, Stick Plot structural correlation, Reconciliation crossplots & error metrics ($\text{RMSE}, R^2$).
* **Method Deep-Dive (Tier 2):** [SHF Models (`SCAL`, `Pseudo-J`, `Choo`) & Multi-Well FWL Optimizer](methods/fpt_and_shf.md#method-shf-scal-models)

---

### Step 6: Probabilistic Field Volumetrics & Uncertainty (`MultiWellVolumetrics`) {#mw-step-6-volumetrics}

* **Objective:** Integrate multi-well zonal net-pay properties, inherited or custom fluid contacts (`FWL`, `OWC`, `GOC`, `GWC`), structural geometry (`AREA` or `GRV`), and PVT distributions in a correlated Latin Hypercube Sampling ($\text{LHS}$) Monte Carlo simulation to quantify PRMS P90 (1P), P50 (2P), and P10 (3P) Oil & Gas In Place and Recoverable Reserves.

* **Technical Foundation:**

    * **Multi-Well Empirical Cutoff Sensitivity (`workspace_multi_well_cutoffs_sensitivity`):**
      Pools evaluated logs across selected project wells and zones to sweep $V_{\text{sh}}$, project-basis porosity ($\phi_t$ default / $\phi_e$), and water saturation ($S_{wt}$ default / $S_{we}$) cutoffs against cumulative $\text{HCPV}$ recovery (default 95% threshold) before volumetric rollup.

    * **Governing Volumetric Equations (`AREA` vs. `GRV` Modes):**
      Supports Oil (`STOIIP`, Recoverable Oil via $RF_o$), Free Gas (`GIIP`, Recoverable Gas via $RF_g$), and Associated Solution Gas ($R_s$):

        $$
        \text{STOIIP (bbl)} = \frac{7758 \cdot A_{\text{acres}} \cdot H_{\text{gross,ft}} \cdot \text{NTG} \cdot \phi \cdot (1 - S_w)}{B_o}
        $$

        $$
        \text{GIIP (scf)} = \frac{43560 \cdot A_{\text{acres}} \cdot H_{\text{gross,ft}} \cdot \text{NTG} \cdot \phi \cdot (1 - S_w)}{B_g}
        $$

        $$
        \text{GRV Mode (m}^3\text{): } V_{hc} = \frac{10^6 \cdot \text{GRV}_{10^6\text{m}^3} \cdot \text{NTG} \cdot \phi \cdot (1 - S_w)}{B}
        $$

    * **Dual Saturation Assessment (`log_average` vs. `shf` 1D Hypsometric Integration):**
      * `log_average`: Samples lumped well-log porosity and pore-volume-weighted saturation distributions partitioned by fluid contacts (`inherit` from Step 5 SHF / FPT database contacts, or `custom` global/zonal overrides).
      * `shf`: Integrates capillary $S_{w,\text{SHF}}(h)$ across structural elevation slices from crest to contact using either a `structural_dome` conical/dome area-depth curve or `well_tracks` multi-well track integration, incorporating `fwl_uncertainty` ($\pm 1\sigma$ m) directly into each LHS realization.

    * **Latin Hypercube Sampling (LHS), Iman-Conover Correlation & PRMS Tornado:**
      Draws $N_{\text{sim}}$ stratified realizations across Normal, Log-Normal, Triangular, or PERT distributions with Iman-Conover Cholesky rank-correlation induction ($\mathbf{X}^* = \mathbf{X}\mathbf{L}^T$, e.g., negative $\phi$–$S_w$ correlation). Extracts PRMS exceedance percentiles—**P90 (1P / Proven)**, **P50 (2P / Probable)**, and **P10 (3P / Possible)**—and Spearman rank-correlation Tornado sensitivity charts.

* **Input Data:** Multi-well curves & cutoffs, Inherited/custom zonal contacts (`OWC`, `GOC`, `GWC`, `FWL`), Zonal `AREA` or `GRV` & PVT distributions ($B_o, B_g, R_s, RF_o, RF_g$), SHF parameters.
* **Output Data:** P90/P50/P10 `STOIIP`, `GIIP`, Associated Gas & Recoverable Reserves by zone and field total, Exceedance S-curves, Tornado sensitivity rankings.
* **Method Deep-Dive (Tier 2):** [Probabilistic Volumetrics (`AREA`/`GRV`, `log_average` vs. 1D Hypsometric `shf`) & LHS](methods/ressum_upscaling_and_volumetrics.md#method-volumetrics-and-lhs)

---

### Step 7: Field FDP Report (`InspectorReport` / Multi-Well Dossier) {#mw-step-7-report}

* **Objective:** Synthesize multi-well data inventory, borehole environmental & invasion QC audits, stratigraphic normalization shifts, FZI/Winland/Lucia rock typing, `PERM_TRANS` regressions, FPT pressure gradients, SHF & SCAL models, probabilistic volumetric reserves, cellular upscaling, and peer-review gate checks into an executive Field Development Plan (`FDP`) deliverable.

* **Report Presets & Audit Capabilities:**
  * **Multi-Well Presets:** `FDP_FULL` (complete 10-section Field Development Plan dossier + CPI appendices), `QAQC_SUMMARY` (Executive Summary, Data Inventory & Multi-Well Conditioning/Normalization Audit), and `RESSUM_ONLY` (Executive Summary, Zonal Reservoir Summary, Probabilistic Volumetrics & Upscaling).
  * **Automated Subsurface Gate-Check & Anomaly Remediation Log (`CHK-01`+):** Pre-render and in-report verification matrix auditing borehole conditioning, sensor confidence (`*_QC_CONF`), core parity, contact consistency across FPT/SHF/logs, and volumetric uncertainty bounds, paired with severity-graded remediation actions and paginated A4 PDF export.
* **Method Deep-Dive (Tier 2):** [Automated Subsurface Gate Checks (`CHK-01`–`CHK-13`) & Report Presets](methods/gate_checks_and_deliverables.md#method-report-gate-checks)

---

## 3. Standalone Specialized Modules

The Multi-Well workspace provides 5 standalone specialized modules accessible at any point during field evaluation.

```mermaid
flowchart TB
    subgraph Standalone_Modules ["Multi-Well Standalone Specialized Modules"]
        direction TB
        M0["Multi-Well Evaluation<br/>(MultiWellEvaluation.svelte)<br/>#mw-standalone-batch-evaluation"]
        M1["SCAL & Rel-Perm<br/>(MultiWellSwirr.svelte)<br/>#mw-standalone-scal-relperm"]
        M2["Pressure & Contacts (FPT)<br/>(MultiWellFpt.svelte)<br/>#mw-standalone-fpt"]
        M3["RT Classifier Trainer<br/>(MultiWellRtClassifierTrainer.svelte)<br/>#mw-standalone-rt-classifier"]
        M4["Conformal ML Trainer<br/>(MultiWellMlTrainer.svelte)<br/>#mw-standalone-ml-training"]
    end

    style M0 fill:#f0fdfa,stroke:#0f766e,stroke-width:1.5px,color:#0f172a
    style M1 fill:#fffbeb,stroke:#b45309,stroke-width:1.5px,color:#0f172a
    style M2 fill:#fff1f2,stroke:#be123c,stroke-width:1.5px,color:#0f172a
    style M3 fill:#f0fdfa,stroke:#0f766e,stroke-width:1.5px,color:#0f172a
    style M4 fill:#faf5ff,stroke:#7e22ce,stroke-width:1.5px,color:#0f172a
```

---

### Multi-Well Evaluation (`MultiWellEvaluation`) {#mw-standalone-batch-evaluation}

This optional utility repeats the current single-well lithology, porosity, permeability and
saturation settings independently for selected well/zone pairs. It is not a pooled field
calibration or a required step of the field workflow. Set the desired parameters in the
single-well modules, select wells and named zones, and preview before applying any results.
The left pane shows the selected wells, zones, and parameter template; expand the snapshot
for full settings. The current depth filter and
brushed interval are not used; each zone is resolved in each well.

For each well/zone pair, the backend evaluates optional hydrocarbon or density correction,
lithology, porosity, optional Thomas-Stieber analysis, permeability, and saturation in that
order. Preview calculations are isolated: they do not save curves or alter the well data
used by other evaluations. Zone labels must be available for each selected well, and
duplicate depths prevent reliable evaluation. A run may use only one correction; invaded-zone
correction, continuous apparent fluid density, and crossplot-calibrated $Q_v$ are excluded because they require well-specific inputs.
When a correction is selected, the lithology and porosity settings must use its corrected
logs. Thomas-Stieber settings are required when permeability or saturation requests that
model.

The preview reports failures per well/zone and compares paired valid values for `VCLAY`, `PHIT`,
`PERM` and `SWT`. The right-hand evaluation grid includes coverage and failures; select a
successful well/zone to load its full-resolution existing and preview curves in the center depth tracks.
`PHIT`, `PERM` and `SWT` can be shown together or individually, and `VCLAY` individually. `PERM`
uses a logarithmic track and changes are shown as a median ratio. The separate Reservoir Summary grid shows only an
in-session summary previously calculated for the active single well, not batch-preview
results; it can be stale and must be recomputed after curve changes.
Only checked successful results are applied, with parameter
snapshots saved per zone. Apply saves the previously calculated preview without recalculating,
after checking the input fingerprint against the current well data and settings; if input
data changed, preview again. Preview data is stored in shared Redis/disk preview storage (`batch_preview_store.py`) for multi-worker safety with a 30-minute TTL and is released on leaving or changing scope. Recompute reservoir summaries and dependent field interpretations after applying results.

---

### Standalone Module 1: SCAL & Dynamic Relative Permeability (`MultiWellSwirr`) {#mw-standalone-scal-relperm}

* **Objective:** Ingest field-wide Special Core Analysis ($\text{SCAL}$) capillary pressure plug experiments (MICP, Porous Plate, Centrifuge), synchronize Petrophysical Rock Type (`PRT`) classifications with Step 3 Rock Typing, fit irreducible water saturation ($S_{\text{wirr}}$) and Leverett $J$/$P_c$ correlations, model dynamic Relative Permeability ($k_r$) curves, compute fractional flow ($f_w$), and export ECLIPSE `SWOF` simulation decks.

* **Technical Foundation:**

    * **Lab-to-Reservoir $P_c$ Conversion, $J$ vs. $S_w$ / $S_{wn}$ Fitting & Multi-Well $S_{\text{wirr}}$ Correlation:**
      Converts plug capillary pressures using explicit laboratory test fluid-system parameters ($\sigma_{\text{lab}} \cos\theta_{\text{lab}}$ vs. $\sigma_{\text{res}} \cos\theta_{\text{res}}$, without assuming high-pressure curves $>200\,\text{psi}$ are automatically MICP) and extracts $S_{\text{wirr}}$ at a designated threshold pressure or asymptotic limit. Leverett $J$ fitting (`auto_j_params`) supports both normalized saturation (`sat_col='SWN'`) and raw saturation (`sat_col='SW'`), including profile-likelihood Huber M-estimation (`fit_j_sw_with_swr`) of $J = a \cdot \left(\frac{S_w - S_{wr}}{1 - S_{wr}}\right)^{-b}$ with an approximate 95% profile uncertainty interval on $S_{wr}$ (using plug-level design effect and fixed lab-$S_{wn}$ edge weights). Fits parametric $S_{\text{wirr}}$ models globally or per Rock Type (`PRT`):
      * **Power-Law Porosity / Permeability Model:** $S_{\text{wirr}} = c_1 \cdot \phi^{c_2} \cdot k^{c_3}$
      * **FZI Hydraulic Flow Unit Model:** $S_{\text{wirr}} = 1 - \frac{1}{a_{\text{FZI}} + b_{\text{FZI}} \cdot \text{FZI}^{-c_{\text{FZI}}}}$
      * **Logarithmic / Polynomial Fits:** $S_{\text{wirr}} = a \cdot \ln(k) + b$
      Applies calibrated continuous `SWIRR` curves across project wells (`workspace_swirr_apply`) and persists $J$/$P_c$ fit parameters for seamless Step 5 SHF consumption.

    * **Normalized Effective Phase Saturation:**

        $$
        S_{wn} = \frac{S_w - S_{\text{wirr}}}{1 - S_{\text{wirr}} - S_{or}}
        $$

    * **Pore Throat Size Distribution by PRT:** In the right-hand crossplot,
      select **Pore Throat by PRT** to display individual plug curves grouped
      by rock type (`plot_ptsd_by_prt`): Washburn pore-throat radius is
      calculated from reservoir $P_c$, IFT, and contact angle, and the vertical
      axis plots $dS_{wn} / d(\log_{10} R)$. Well, zone, depth, rock-type, and sample-focus filters apply; plugs excluded from fitting remain visible as dotted curves.

    * **Dynamic Relative Permeability Models & Fractional Flow ($f_w$):**

        * **Brooks-Corey & Modified Corey:** $k_{rw} = k_{rw,\max} S_{wn}^{n_w}$, $k_{ro} = k_{ro,\max} (1 - S_{wn})^{n_o}$ (with $n_w = \frac{2+3\lambda}{\lambda}, n_o = 2+\lambda$ for Modified Corey).
        * **LET Model (Lomeland, Ebeltoft, Thomas):**

            $$
            k_{rw}(S_{wn}) = k_{rw,\max} \cdot \frac{S_{wn}^{L_w}}{S_{wn}^{L_w} + E_w (1 - S_{wn})^{T_w}}, \qquad k_{ro}(S_{wn}) = k_{ro,\max} \cdot \frac{(1 - S_{wn})^{L_o}}{(1 - S_{wn})^{L_o} + E_o S_{wn}^{T_o}}
            $$

        * **Fractional Flow Curve:** $f_w(S_w) = \left[1 + \frac{k_{ro}(S_w)}{k_{rw}(S_w)} \cdot \frac{\mu_w}{\mu_o}\right]^{-1}$.
        * **Measured Multi-Fluid Rel-Perm (Step 1 ancillary):** Independent `water_oil`, `gas_oil` (canonical $S_g$ / $S_l = 1 - S_g$), and `gas_water` tests stored in the well's Rel-Perm table are fitted with Corey, Brooks-Corey, or LET (`fit_relperm`) with 3-phase `Stone I`/`Stone II`/`Baker` `SOF3` interpolation. `fit_relperm_by_rock_type` normalizes each test by its own endpoints, pools the shape per `PRT`, and averages the endpoints (`mean` or `median`), with `anchor_endpoints` holding measured endpoint maxima.

    * **Reservoir Simulation Export (ECLIPSE `SWOF` / `SGOF` / `SWFN`+`SGFN` Decks):**
      Formats monotonic validated tables of $(S_w, k_{rw}, k_{row}, P_{cow})$ and $(S_g, k_{rg}, k_{rog}, P_{cog})$ per Rock Type (`SATNUM`) conforming to ECLIPSE / CMG black-oil simulator syntax and passing `GATE-11` (`validate_simulator_deck_ascii`).

* **Input Data:** SCAL capillary pressure curves, Rock Type (`PRT`) assignments, Endpoints ($S_{\text{wirr}}, S_{or}, k_{rw,\max}, k_{ro,\max}$), Fluid viscosities ($\mu_o, \mu_w$).
* **Output Data:** Fitted $S_{\text{wirr}}$ & $J$/$P_c$ models, Continuous `SWIRR` well curves, Pore-throat distributions, Relative permeability & fractional flow plots, Formatted `SWOF` decks.
* **Method Deep-Dive (Tier 2):** [Static SCAL, Profile-Likelihood $S_{wr}$ & Dynamic Rel-Perm (`Corey`/`LET`)](methods/core_prep_and_scal.md#method-scal-pc-swirr)

---

### Standalone Module 2: Formation Pressure Testing (FPT) & Fluid Contacts (`MultiWellFpt`) {#mw-standalone-fpt}

* **Objective:** Regress zone-filtered MDT / RFT / RCI formation pressure measurements against true sub-sea elevation (`TVDSS`), determine in-situ phase densities ($\rho_g, \rho_o, \rho_w$), diagnose overpressure or depletion via excess pressure, and locate equilibrium fluid contacts ($\text{FWL}, \text{GOC}, \text{GWC}, \text{OWC}$) with covariance uncertainty bounds.

* **Technical Foundation:**

    * **Hydrostatic Phase Linear Regression on True `TVDSS` & Zone Grouping / Hydraulic Compartments:**
      Resolves true `TVDSS` from directional surveys and datum elevations (never inflating `TVDSS` with raw `MD` in deviated wells) and honors active stratigraphic zone filters, and groups points into **hydraulic compartments** (`group_mode`). `tops` / `block_system` (the Step 1 formation-tops `fault_block` × `pressure_system` tags, falling back to the raw zone for untagged points) is the primary mode. `pressure_system`, `fault_block`, `zone`, `custom` (user `zone_groups`) and `none` (pool all) are also available. Pooled zones are checked with ANCOVA inter-zone pressure offset detection (`_check_group_zone_offsets`, alert at $>20\,\text{psi}$ breaks). Excess pressure uses a `shared` or `per_group` reference baseline, and per-zone regression settings persist. Fitted gradients are compared with the densities expected from project **Fluids** (salinity, API, GOR, gas SG per pressure system) as a QC only, and do not change the fit. Results also overlay directly on the dedicated center-pane **FPT Analysis Track** in `LogTrackCanvas.svelte`. In each mobile phase $p \in \{\text{gas, oil, water}\}$:

        $$
        P_p(z) = m_p \cdot z + c_p, \qquad \rho_p = \frac{m_p}{0.433527} \quad (\text{g/cm}^3 \text{ from psi/ft})
        $$

    * **Remark-Driven Automatic FPT Quality Classification (`quick_pp.fpt_remarks`):**
      Parses free-text service-company remarks (`classify_fpt_remark`, `resolve_auto_qc`) alongside measured pressures (with negation awareness, e.g. `"not supercharged"`): non-positive/missing pressure or dry/tight/plugged remarks map to `TIGHT`, seal failures/leaks to `LOST_SEAL`, supercharging to `SUPERCHARGED`, invalid/aborted tests to `EXCLUDED`, and low-mobility/unstabilised remarks remain `VALID` with a review flag. Tracks provenance (`qc_source`: `remark`, `rule`, or `manual`) so user overrides are never overwritten, surfacing flag reasons transparently in `FptPlotCanvas.svelte` and the Pressure ancillary grid.

    * **Diagnostic Excess Pressure:**

        $$
        P_{\text{excess}}(z) = P(z) - \left( 0.433527 \cdot \rho_{\text{water,datum}} \cdot z \right)
        $$

    * **Equilibrium Fluid Contact Intersections, Covariance Error & OWC Offset:**

        $$
        z_{\text{FWL}} = \frac{c_w - c_o}{m_o - m_w}, \qquad z_{\text{GOC}} = \frac{c_o - c_g}{m_g - m_o}, \qquad z_{\text{GWC}} = \frac{c_w - c_g}{m_g - m_w}
        $$

        $$
        \sigma_{z_{\text{contact}}}^2 = \mathbf{J} \cdot \boldsymbol{\Sigma}_{(m,c)} \cdot \mathbf{J}^T, \qquad z_{\text{OWC}} = z_{\text{FWL}} - \frac{P_{d,\text{res}}}{0.433527 \cdot (\rho_w - \rho_o)}
        $$

* **Input Data:** MDT / RFT / RCI pressure survey table (`MD` / `TVDSS`, $P_{\text{form}}$, Fluid/Quality flags, Zone labels).
* **Output Data:** Phase gradients ($m_g, m_o, m_w$), In-situ densities ($\rho_g, \rho_o, \rho_w$), Contact depths ($z_{\text{FWL}}, z_{\text{GOC}}, z_{\text{GWC}}, z_{\text{OWC}}$) $\pm 1\sigma$ persisted for SHF & Volumetrics.
* **Method Deep-Dive (Tier 2):** [FPT Compartments, Regression & Remark-Driven Auto-QC](methods/fpt_and_shf.md#method-fpt-compartments)

---

### Standalone Module 3: Supervised Petrophysical Rock Type (DRT) Classifier (`MultiWellRtClassifierTrainer`) {#mw-standalone-rt-classifier}

* **Objective:** Train supervised machine learning models on cored Key Wells to predict discrete Petrophysical Rock Types (`ROCK_FLAG_ML`) across uncored field wells, validating performance via cross-validation and contingency/confusion matrices.

* **Technical Foundation:**
  * **Selectable Inputs & Corrected Logs:** Defaults are `GR`, `NPHI`, `RHOB`, $\log_{10}$`RT` (optional `PEF`, `VDL`). Corrected curves can be chosen explicitly: `NPHI_HC`, `RHOB_HC`, `RHOB_DEN_CORR` and `NPHI_NEU_CORR`. Training can exclude core plugs in `BADHOLE` intervals (`exclude_badhole_core`, default on) and plugs where $|\text{CPORE} - \phi_{\log}| >$ `poro_mismatch_threshold` (`exclude_poro_mismatch`). A core-explainability view (`/rock_typing/explain`) shows feature separability per rock type.
  * **Multi-Scale Feature Engineering:** Normalized logs (`GR_NORM`, `RHOB_NORM`, `NPHI_NORM`, `RT`, `DTC`), acoustic impedance surrogate $\text{AI} = \text{RHOB} \cdot (10^6 / \text{DTC})$, neutron-density separation $\Delta\phi_{ND}$, Burke $M$/$N$ indices, and multi-scale rolling standard deviations/gradients ($\pm 1\,\text{m}, \pm 3\,\text{m}$).
  * **Classifier Architectures & Registry:** Random Forest (with OOB error) and Gradient Boosting (XGBoost / LightGBM) evaluated via **blind-well `GroupKFold`** (`build_blind_well_groups`, preventing cross-well row leakage), multiclass confusion matrices, and Macro-F1 scores, saved into the project model registry for field-wide inference into Step 4 `PERM_TRANS`.

* **Input Data:** Normalized logs on cored Key Wells, Core Rock Type labels (`ROCK_FLAG`).
* **Output Data:** Registered classifier model, feature importances, confusion matrix audit, propagated `ROCK_FLAG_ML` curves.
* **Method Deep-Dive (Tier 2):** [Supervised Rock-Type (DRT) Classifier](methods/ml_rock_typing_and_conformal.md#method-rt-classifier)

---

### Standalone Module 4: Conformal Physics-Informed ML Trainer (`MultiWellMlTrainer`) {#mw-standalone-ml-training}

* **Objective:** Train continuous petrophysical property regressors ($\phi, k, S_w$) regularized with physical domain constraints, generating distribution-free P10–P90 uncertainty prediction intervals via Split Conformal Prediction.

* **Technical Foundation:**

    * **Physics-Informed Machine Learning (PIML) Regularization:**
      Enforces domain monotonicity ($\frac{\partial k}{\partial \phi} \ge 0$, $\frac{\partial k}{\partial V_{\text{clay}}} \le 0$) and physical clamping ($\phi \in [0, \phi_{\max}]$, $S_w \in [S_{\text{wirr}}, 1.0]$):

        $$
        \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{MSE}} + \lambda_{\text{phys}} \sum \max\left(0, -\frac{\partial \hat{y}}{\partial x_{\text{phys}}}\right)
        $$

    * **Split Conformal Prediction Engine (Finite-Sample Coverage Guarantee):**
      Computes calibration non-conformity residuals $s_i = |y_i - \hat{f}(\mathbf{x}_i)|$ and empirical quantile $\hat{q}_{1-\alpha} = \operatorname{Quantile}\!\left(\{s_i\}_{i=1}^n, \frac{\lceil(n+1)(1-\alpha)\rceil}{n}\right)$:

        $$
        \mathcal{C}(\mathbf{x}_{\text{new}}) = \left[ \hat{f}(\mathbf{x}_{\text{new}}) - \hat{q}_{1-\alpha}, \;\; \hat{f}(\mathbf{x}_{\text{new}}) + \hat{q}_{1-\alpha} \right], \qquad \mathbb{P}\!\left(Y_{\text{new}} \in \mathcal{C}(\mathbf{X}_{\text{new}})\right) \ge 1 - \alpha
        $$

* **Input Data:** Multi-well normalized logs, Core or key-well calibration targets.
* **Output Data:** Saved PIML model suites, continuous predicted curves with rigorous $[\text{P10}, \text{P90}]$ conformal uncertainty bands.
* **Method Deep-Dive (Tier 2):** [Conformal Physics-Informed ML (PIML)](methods/ml_rock_typing_and_conformal.md#method-conformal-piml)

---

## 4. Cross-Cutting: Deliverables Export (`DeliverablesExportModal`) {#mw-standalone-deliverables}

Builds profile-specific `.zip` packages from the evaluated project (`quick_pp.deliverables`, `POST /quick_pp/database/projects/{project_id}/export/deliverables`). All profiles share one context (`resolve_deliverables_context`) that resolves the project [porosity–saturation basis](index.md#porosity-saturation-basis-contract), `FIELD` / `METRIC` units and `TVDSS` sign.

* **Profiles (`profile`):** `full_handover` (default), `static_model`, `dynamic_model`, `resource_assessment`, `project_archive` (raw + interpretation round-trip backup) and `interpretation` (interpreted curves and parameters only, overlays an existing project).
* **Static model:** clean CPI/blocked logs with bias QC, SHF parameter and compartment tables, core calibration audit, reservoir summaries, upscaling QC spec and Petrel well-head/tops ASCII.
* **Dynamic model:** per-`SATNUM` rock-fluid tables (`SWOF`, `SGOF`, `SWFN`/`SGFN`/`SOF3`, `ENDSCALE`, `EHYSTR`, `JFUNC`, `ROCK`), equilibration/contact tables, $k$–$\phi$ and rock compressibility, RT-to-`SATNUM` mapping and DST $kh$ reconciliation (`dst_well_tests`). `simulator` selects ECLIPSE or CMG syntax.
* **Resource assessment & uncertainty:** PRMS classification (`RESERVES` / `CONTINGENT` / `PROSPECTIVE`) and a petrophysical uncertainty matrix with scenarios.
* **Pre-flight (`.../export/preflight`):** gate checks run before export and report the resolved basis. A `wells` scope never overwrites project-level settings on re-import.
* **Output:** Excel workbooks, simulator include files, LAS (`include_raw_logs`), QC plots and a Petrel import guide.
* **Method Deep-Dive (Tier 2):** [Deliverables Profiles, `SATNUM` Lumping & Pre-Flight Gates (`GATE-01`–`GATE-11`)](methods/gate_checks_and_deliverables.md#method-deliverables-gate-checks)
