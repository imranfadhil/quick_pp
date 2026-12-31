# Single-Well Petrophysical Workflow

The Single-Well space delivers deterministic, optimization-driven, and core-calibrated formation evaluation along a single wellbore trajectory. It is structured into **7 Primary Sequential Workflow Steps** culminating in a Computer Processed Interpretation (CPI) report, accompanied by **2 Standalone Specialized Modules**: **Core & Pc Prep** (`InspectorScal`) and **Source Rock & TOC** (`InspectorToc`).

When importing LAS logs, check the depth curve's **Source Unit** in the uploader. Feet are converted to meters by multiplying the depth values by 0.3048; edit the source unit if the LAS curve header is incorrect. Previously imported wells are not automatically corrected, and importing into an existing well merges data rather than replacing it.

For LAS imports through **Review / Commit**, renamed log curves retain a separate copy of their source values and unit alongside the standardized curve. Name collisions receive a `RAW_` prefix or a numeric suffix. The import summary and Well Header show each source file, mnemonic, stored curve, and raw copy; these records describe the import, not subsequent edits. Depth remains the shared, converted index rather than a separate raw curve. Optional grid regularization also applies to the raw copies. Existing imports are not backfilled.

The same log uploader also accepts DLIS and LIS79 (`.lis`) files. LIS Enhanced LIS/LIS84 variants are not supported by the current parser. Full project state—including well curves, headers, hole sections, tops, surveys, core/SCAL/Rel-Perm/FPT/DST tables, project Fluids, per-zone module parameters, and trained models—can be exported and re-imported via `.qpp` Handover Packages with full database persistence. Cutoffs, saturation and parity checks follow the project [porosity–saturation basis](index.md#porosity-saturation-basis-contract) (`PHIT`/`SWT` by default).

The **Depth Unit** selector (`m` or `ft`) applies consistently across single-well log plots (including center-pane well plot PNG/PDF export and conventional `1.95–2.95` vs. unconsolidated sandstone `1.85–2.85 g/cc` density scale toggle), right-pane depth crossplots, working interval and top-bar depth filters, core depth shifting, stick plots, FPT pressure plots, volumetrics, ancillary tables, and generated CPI/FDP reports. Table edits, pasted values, and ancillary quick-entry depths are converted back to internal meters for processing. The preference is saved in the browser without modifying stored database records.

Zone-filtered workspace calculations require resolved zone labels for the selected well, normally from its zone data or formation tops. If zone labels are unavailable, the calculation reports an error instead of evaluating the entire well. Module parameters are persisted per interval (`well`, `zone:<name>`, or `depth:<min>-<max>`) and restored automatically when switching wells or active filters. Calculated curve groups can be selectively cleared via **Clear Calc** in the top stepper across `Top–Bottom`, `By Formation`, or the `Active Filter`.

---

## 1. Workflow Architecture (Level 1 & Level 2) {#sw-level-1-2-diagrams}

#### Level 1: Macro Workflow

```mermaid
flowchart TB
    subgraph PrimarySeq["Primary Sequential Workflow (Steps 1–7)"]
        direction TB
        A["1. Well & Ancillary<br/>(Header, Hole Sections, Tops, Trajectory)"] --> B["2. Data & QA/QC<br/>(Bad-Hole, Env & Invasion Corr, Deconv, Repair)"]
        B --> C["3. Lithology & Porosity<br/>(Vsh, SSC, Thomas-Stieber, Multi-Mineral, Phit/Phie)"]
        C --> D["4. Saturation<br/>(Archie, Waxman-Smits, Simandoux, Indonesian, Dual Water)"]
        D --> E["5. Permeability<br/>(Choo, Kozeny-Carman, Timur, Tixier, Coates, Morris-Biggs)"]
        E --> F["6. Reservoir Summary<br/>(Cutoffs, Sensitivity, Zonal Sums, Log Blocking)"]
        F --> G["7. Well CPI Report<br/>(Automated CPI Dossier, QC Gate Checks, PDF)"]
    end

    subgraph StandaloneMods["Standalone Specialized Modules"]
        direction TB
        LAB["Core & Pc Prep<br/>(Depth Shift, Stress & Klinkenberg,<br/>Lab Pc, Grain Density)"]
        TOC["Source Rock & TOC<br/>(Passey Delta Log R,<br/>Hood LOM & Core Calibration)"]
    end

    LAB -.->|Depth-Aligned Core & Rho_ma| C
    LAB -.->|Stress-Corrected Perm| E
    TOC -.->|TOC & Source Flags| C

    style A fill:#f8fafc,stroke:#475569,stroke-width:1.5px,color:#0f172a
    style B fill:#f0f9ff,stroke:#0284c7,stroke-width:1.5px,color:#0f172a
    style C fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#0f172a
    style D fill:#fefce8,stroke:#ca8a04,stroke-width:1.5px,color:#0f172a
    style E fill:#fff1f2,stroke:#e11d48,stroke-width:1.5px,color:#0f172a
    style F fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#0f172a
    style G fill:#eff6ff,stroke:#2563eb,stroke-width:2px,color:#0f172a
    style LAB fill:#faf5ff,stroke:#9333ea,stroke-width:1.5px,stroke-dasharray: 4 4,color:#0f172a
    style TOC fill:#ecfdf5,stroke:#059669,stroke-width:1.5px,stroke-dasharray: 4 4,color:#0f172a
```

#### Level 2: Sub-Process & Curve Handoff Architecture

```mermaid
flowchart TD
    subgraph S1["1. Well & Ancillary Data (InspectorAncillary)"]
        HDR["Well Header & Datum<br/>(KB/DF, Water Depth, BHT, Mud Type, Rmf ↔ Salinity)"]
        HSEC["Hole Sections Table<br/>(Interval BS, Mud Type/Weight/Salinity, Rmf)"]
        SURV["Directional Survey<br/>(MD, INC, AZI)"] --> MINCURV["Minimum Curvature Solver<br/>TVD, TVDSS, DX, DY, DLS"]
        TOPS["Stratigraphic Tops, Fluid Contacts,<br/>RCA Core, SCAL Pc & FPT Mobility"]
    end

    subgraph S2["2. Data & QA/QC (InspectorQaqc)"]
        LAS["Raw LAS/DLIS Curves<br/>(GR, RHOB, DRHO, NPHI, RT, RMED, RXO, DTC, CALI)"]
        HSEC & LAS --> BAD["4-Criterion Bad-Hole Flag (BADHOLE)<br/>ΔCALI, |DRHO|, RHOB/NPHI Bounds & Rugosity"]
        HDR & HSEC & LAS --> ENVCORR["Borehole Env & Invasion Corrections<br/>(*_ENV_CORR, *_SIGMA, *_QC_CONF, RT/RXO/DI_IN)"]
        LAS --> DECONV["1D Bounded Huber Deconvolution<br/>(GR_ENH, NPHI_ENH, RHOB_ENH)"]
        BAD & LAS --> REPAIR["Imputation, Splice Runs & Curve Repair<br/>(*_IMP, *_ORI, Multi-Log Reconstruction)"]
    end

    subgraph S3["3. Lithology & Porosity Evaluation (InspectorLithoPoro)"]
        ENVCORR & DECONV & REPAIR --> VSH_MOD["Shale Volume (VSH_GR)<br/>Linear, Larionov, Clavier, Stieber (GR/CGR/SGR/CGR_SYN)"]
        ENVCORR & VSH_MOD --> LITHO_SOLVER{"Lithology Engine"}
        LITHO_SOLVER -->|Sand-Silt-Clay| SSC["SSC Ternary Model<br/>(VSAND, VSILT, VCLAY)"]
        LITHO_SOLVER -->|Thin Beds| TB["Thomas-Stieber Tensor Model<br/>(VSH_LAM, VSH_DIS, VSH_STR, PHIT_SAND)"]
        LITHO_SOLVER -->|Multi-Mineral| MM["SLSQP Matrix Inversion<br/>Selectable Input Logs"]
        SSC & TB & MM --> PORO_CALC["Total & Effective Porosity (PHIT, PHIE)<br/>+ Continuous RHO_FL & Coal/Badhole Overrides"]
    end

    subgraph S4["4. Fluid Saturation Evaluation (InspectorSaturation)"]
        MINCURV & HDR --> TEMP_GRAD["Geothermal Gradient & Rw(T)<br/>Arps / Bateman-Konen Conversion"]
        PORO_CALC & TB & TEMP_GRAD --> SAT_ENGINE{"Saturation & Fluid Typing"}
        SAT_ENGINE -->|Clean / Carbonate| ARCHIE["Archie + Continuous m(φ)<br/>(Calibrated Water-Leg, Borai, Shell/Lucia)"]
        SAT_ENGINE -->|Shaly Sand| SHALY["Waxman-Smits / Simandoux /<br/>Indonesian / Dual Water"]
        ARCHIE & SHALY --> FTYPE["Fluid Typing & Manual Overrides<br/>(FLUID_TYPE, GAS_FLAG, SWT/SWE, Bulk Volumes)"]
    end

    subgraph S5["5. Permeability Estimation (InspectorPerm)"]
        PORO_CALC & SSC & TB & FTYPE --> PERM_ENGINE{"Single-Well Empirical Perm"}
        PERM_ENGINE -->|Sand-Silt-Clay| CHOO["Choo Model<br/>f(PHIT, VCLAY, VSILT, m, A, B, C)"]
        PERM_ENGINE -->|Clean Sand| KC["Kozeny-Carman<br/>f(PHIT, S)"]
        PERM_ENGINE -->|Swirr Empirical| TIM_TIX_COA["Timur / Tixier / Coates / Morris-Biggs<br/>f(φ, Buckles/Curve Swirr, GAS_FLAG)"]
    end

    subgraph S6["6. Reservoir Summary & Log Blocking (InspectorResSum)"]
        PORO_CALC & PERM_ENGINE & FTYPE & TOPS --> CUTOFFS["Rock, Reservoir & Pay Cutoffs<br/>+ 95% HCPV Cutoff Sensitivity"]
        CUTOFFS --> SUMMARY["Zonal Summary & Stochastic MC Uncertainty<br/>(Gross, Net, NTG, Phit, Swt, BVHC, Perm Proxies)"]
        CUTOFFS --> BLOCKING["Cardwell-Parsons Log Blocking<br/>Arithmetic, Geometric, Harmonic, Power-Law ω"]
    end

    subgraph S7["7. Well CPI Report (InspectorReport)"]
        ENVCORR & SUMMARY & BLOCKING --> DOSSIER["Single-Well CPI Dossier, Env/Invasion QC Audit,<br/>Subsurface Gate Checks (CHK-01+) & A4 PDF"]
    end

    subgraph S_LAB["Standalone: Core & Pc Prep (InspectorScal)"]
        CORE_RAW["RCA Core Plugs<br/>(CPORE, CPERM, CGD)"] --> SHIFT["Core-to-Log Depth Shift Δz(MD)"]
        CORE_RAW --> STRESS["Overburden Stress & Klinkenberg Slippage"]
        CORE_RAW --> RHO_MA["Multi-Log Huber/Ridge Grain Density (RHOM)"]
        PC_LAB["Lab Capillary Pressure (Pc)"] --> PC_SCALE["Lab-to-Reservoir Pc Scaling"]
    end

    subgraph S_TOC["Standalone: Source Rock & TOC (InspectorToc)"]
        TOC_IN["RT + Sonic/Density/Neutron<br/>+ Ro% / LOM + Core TOC"] --> PASSEY["Passey ΔlogR & Continuous TOC (wt%)"]
    end

    SHIFT & RHO_MA -.-> PORO_CALC
    STRESS -.-> PERM_ENGINE
    PASSEY -.-> LITHO_SOLVER
```

---

## 2. Primary Sequential Steps (1 to 7)

### Step 1: Well Header, Hole Sections, Ancillary & Trajectory (`InspectorAncillary`) {#sw-step-1-ancillary}

* **Objective:** Establish well header metadata, depth-zoned borehole casing/bit-size and drilling-fluid intervals (**Hole Sections**), stratigraphic formation tops, fluid contacts, core/SCAL/pressure datasets, and the True Vertical Depth ($\text{TVD}$ / $\text{TVDSS}$) trajectory frame before log conditioning and petrophysical evaluation.

* **Well Header & Depth-Zoned Hole Sections (`hole_sections`):**
  The Well Header configures surface/offshore elevation datums ($\text{KB}, \text{DF}, \text{GL}$, water depth, air gap, seabed temperature) and reference coordinates, while **Hole Sections** serve as the primary depth-zoned mud-program source (`top`, `bottom`, `bit_size`, `mud_type`, `mud_weight`, `mud_salinity`, `rm`, `rm_temp`, `rmf`, `rmf_temp`, `rmc`, `rmc_temp`, `bht`, `bht_depth`, `kcl_pct`, `barite`). Editing $R_{mf}$ and temperature or mud filtrate salinity synchronizes the counterpart via Bateman-Konen and Arps temperature conversion, automatically synthesizing a continuous nominal Bit Size (`BS`) curve and depth-specific mud program across casing shoes for Step 2 environmental/invasion corrections and Step 3 continuous apparent fluid density ($\rho_{fl}$).

* **Core Facies, Auto-Facies from Core Descriptions & Mud-Gas Peaks (`core_samples.facies`, `quick_pp.core_description`, `mud_gas_peaks`):**
  Routine Core Analysis (RCA) imports and ancillary tables persist geological **Core Facies** (`CORE_FACIES`, used for Multi-Well Facies vs. DRT concordance QC). When terse lithological descriptions are loaded, deterministic rule-based **Auto-Facies** classification (`classify_core_descriptions`, `parse_core_descriptions`, `Config.CORE_DESCRIPTION_VOCAB` and `Config.CORE_FACIES_GROUPS`) splits clauses, resolves "as above" / "ditto" rows by well and depth, ignores minor qualifiers (`occ`, `little`), and assigns quality-ranked facies groups (worst limiting factor wins) alongside expanded descriptive detail. Ancillary **Mud-Gas Peaks** (`TGAS`, `C1`–`C5`) feed Step 4 Haworth/Pixler fluid typing and the center-pane mud-gas analysis track.

* **Tops, Pressure Systems & Fluids:**
  Each formation top can carry a `fault_block` and a `pressure_system` tag. These tags are the single source for hydraulic grouping: every FPT point and SHF zone group resolves its compartment from the tops, so identical zone names in different blocks stay separate. The project **Fluids** table holds one row per pressure system (`formation_water_salinity_ppm`, `oil_api`, `gor_scf_stb`, `gas_sg`, matched by case-insensitive name). Blank properties, untagged intervals and unknown systems fall back to the request-level values. Fluid contacts, not the Fluids table, decide the phase.

* **RCA, Electrical Properties ($a, m, n$), Perf/DST (Single & Commingled), FPT Remarks & Rel-Perm Tables:**
  RCA samples can store Archie $m$ and $n$ and the core drying method (see the basis-specific drying guidance in [`quick_pp.basis`](index.md#porosity-saturation-basis-contract)), and core data loaded from LAS files (`CPORE`, `CPERM`, `CGD`) is harmonized cleanly with ancillary `CoreSample` rows without introducing false depth-grid gaps. The **Electrical Properties** ancillary table (`electrical_zones`) persists depth- and zone-scoped Archie $(a, m, n)$ parameters across wells and `.qpp` handover packages for Step 4 Saturation and uncertainty propagation. The **Perf/DST** table holds single or commingled selective-perforation test intervals (`name`, `top`, `bottom`, `fluid_type`, `test_quality`) with a reported $kh$, or $k$ and $h$, or the oil rate, pressures, viscosity, FVF, $r_w$, $r_e$ and skin; rows sharing a non-empty test `name` are grouped into one logical DST without double-counting overlaps. Formation pressure test rows automatically classify service-company remarks (e.g., `"Dry Test"`, `"Seal Failure"`, `"Supercharged"`) via `quick_pp.fpt_remarks` (`qc_source`: `remark`/`rule`/`manual`, never overwriting manual edits). **Rel-Perm** holds measured multi-fluid (`water_oil`, `gas_oil`, `gas_water`) relative permeability tests per rock type for the multi-well [SCAL module](multi_well.md#mw-standalone-scal-relperm). Interactive `CompactDataGrid` editing supports inline cell editing, bulk paste, row depth navigation (`locate`/`zoom`/`pan` synced with center-pane log tracks), and undoable edits.

* **Formation-test mobility:** Enter or import optional drawdown mobility with formation pressure
  tests. The well plot displays positive mobility values as pink triangles at measured depth in
  Track 5, with a separate 0.01–10,000 mD/cP logarithmic scale and an FPT mobility toggle.
  Points outside that scale are counted as off-scale; depth and zone filters apply. Hover a
  point for its value, depth, and available fluid, quality, and remarks. Mobility is not
  permeability: matching numerical positions on the two scales do not imply equivalent
  properties, and no viscosity or permeability conversion is assumed.

* **Technical Foundation (Minimum Curvature Directional Survey Inversion):**
  Converts directional survey stations $(\text{MD}_i, I_i, A_i)$ (Measured Depth, Inclination, Azimuth) into continuous spatial coordinates $(\text{TVD}, \text{DX}, \text{DY})$ and dogleg severity using dogleg angle $\beta_i$ and ratio factor $RF_i$:

    $$
    \beta_i = \arccos\left(\cos I_{i-1} \cos I_i + \sin I_{i-1} \sin I_i \cos(A_i - A_{i-1})\right)
    $$

    $$
    RF_i = \frac{2}{\beta_i} \tan\left(\frac{\beta_i}{2}\right) \quad (\text{with } RF_i \to 1 \text{ as } \beta_i \to 0)
    $$

    $$
    \Delta \text{TVD}_i = \frac{\Delta \text{MD}_i}{2} (\cos I_{i-1} + \cos I_i) \cdot RF_i, \qquad \text{TVDSS} = \text{TVD} - \text{KB}
    $$

* **Input Data:** Well Header metadata, Hole Sections table, Stratigraphic Tops & Fluid Contacts, Directional survey (`MD`, `INC`, `AZI`), Routine Core (`CPORE`, `CPERM`, `CGD`), SCAL $P_c$ tables, FPT pressure/mobility points  
* **Output Data:** Synthesized `BS` & mud program, continuous `TVD`, `TVDSS`, `DX`, `DY`, Dogleg Severity (`DLS`), registered formation `ZONES`
* **Method Deep-Dives (Tier 2):** [Environment & Mud-Program QC](methods/environment_and_borehole_qc.md#method-env-corrections) · [Project Fluid Systems & P-T](methods/fluid_density.md#method-fluid-systems-pt) · [Core Description Auto-Facies](methods/core_prep_and_scal.md#method-core-description-autofacies) · [FPT Remark Auto-QC](methods/fpt_and_shf.md#method-fpt-remarks-qc)

---

### Step 2: Data & Log QA/QC (`InspectorQaqc`) {#sw-step-2-qaqc}

* **Objective:** Audit curve coverage and missingness, flag borehole washouts and pad-standoff intervals (`BADHOLE`), apply physics-based borehole environmental and radial invasion corrections with per-sample uncertainty ($\sigma$) and sensor confidence (`*_QC_CONF`), harmonize vertical resolution via 1D deconvolution, and edit, splice, or impute log curves.

* **Technical Foundation:**

    * **Four-Criterion Bad-Hole Flagging (`badhole_flagging`):**
      Combines Hole Section bit sizes (`BS`), `ruptures` KDE change-point auto-estimated bit sizes (when `BS` is absent), or nominal fallback bit size with four configurable criteria:
      1. *Differential Caliper:* $|\text{CALI} - \text{BS}| \ge \tau_{\text{cali}}$ (outputs `DCALI` and `BS`).
      2. *Density Compensation Standoff:* $|\text{DRHO}| > \tau_{\text{drho}}$ (default $0.15\,\text{g/cm}^3$).
      3. *Bulk Density / Neutron Pad-Standoff Bounds:* $\rho_b < \rho_{\min} \;\lor\; \rho_b > \rho_{\max} \;\lor\; \phi_N > \phi_{N,\max}$ (excluding coal seams when `exclude_coal=True`).
      4. *Local Rugosity & Caliper Spikes:* Flags sharp drops of $\rho_b$ below its rolling mean (`rhob_trend_factor`), steep caliper derivative (`cali_deriv_threshold`), or $|\text{CALI} - \operatorname{median}_w(\text{CALI})| > \tau_{\text{spike}}$.
      Emits `BADHOLE` and baseline `BADHOLE_BASE`.

    * **Inter-Log Depth Alignment & Run Tie-In QC (`quick_pp.depth_alignment`):**
      Evaluates gap-masked bed-boundary gradient (`|∂f/∂z|`) normalized cross-correlation (`evaluate_depth_alignment`, `apply_depth_alignment`, `seed_tie_points_from_alignment`) against a reference curve (typically `GR` or `RHOB`) across bulk shifts, strain-bounded two-stage bulk + residual dynamic shift-and-stretch (`auto`/`hybrid`/`dynamic`), toolstring `linked_groups`, and editable piecewise-linear `tie_points`, resampling from `*_ORI` backups so iterative refinements never double-interpolate.

    * **Spontaneous Potential (SP) Baseline Drift Removal & QC (`sp_baseline_shift`, `assess_sp_qc`, `is_conductive_mud`):**
      Detects conductive mud systems (`WBM` vs. `OBM`), removes linear or rolling-shale-baseline SP drift (`SP_NORM`), and qualifies SP suitability for downstream $V_{\text{sh,SP}}$ and $R_{w,\text{SP}}$ estimation.

    * **Unified Logging Environment, Borehole Corrections & Radial Invasion (`quick_pp.environment` & `quick_pp.borehole_corrections`):**
      Constructs a continuous onshore or offshore (`water_depth`, `air_gap`, `seabed_temp`) temperature $T(z)$ (anchored to BHT records when provided) and mud/hydrostatic pressure $P(z)$ profile, converting $R_m, R_{mf}, R_w$ to formation temperature via Arps' equation. Evaluates generic Wireline (`WL`) and Logging-While-Drilling (`LWD`) tool profiles:
      * *Gamma Ray (`GR_ENV_CORR`):* Compensates exponential mud-annulus attenuation across $d_{\text{hole}} - d_{\text{tool}}$ and strips KCl mud potassium background (~16 gAPI/%K scaled by annulus area fraction).
      * *Thermal Neutron (`NPHI_ENV_CORR`):* Additive borehole washout, temperature, pressure, mud weight, borehole/formation salinity, matrix-scale conversion (`nphi_matrix_conversion`), mudcake thickness (`mudcake_thickness_in`), and tool standoff (`standoff_in`) corrections.
      * *Bulk Density (`RHOB_ENV_CORR`) & Barite PEF Guard:* Preserves vendor spine-and-ribs compensated `RHOB` when `DRHO` is present (`detect_vendor_corrected_curves`) to avoid double-correcting mudcake; flags barite-weighted mud intervals (`pef_barite_limit`) where `PEF` is corrupted by barite absorption.
      * *Resistivity Borehole & Step-Profile Radial Invasion (`RT_ENV_CORR`, `RXO_INV`, `DI_IN`, `INVASION_FLAG`, `INVASION_PROFILE`):* Removes conductive washout-annulus mixing in `WBM`, then inverts 2-, 3-, or 4-curve induction/laterolog radial resistivity suites (`RT`, `RMED`, `RS`, `RXO`) via a Gaussian step-profile geometric factor $J_k(d_i) = 1 - \exp(-(d_i/r_k)^2)$ for true $R_t$, flushed $R_{xo}$, and invasion diameter $d_i$ ($6\text{–}120\,\text{in}$ grid for 3+ curves; $35\,\text{in}$ fixed for 2 curves). Compares $\log_{10}(R_{xo}/R_t)$ against $\log_{10}(R_{mf}/R_w)$ to classify water-like, movable hydrocarbon-like, anomalous, or tight/uninvaded intervals.
      * *Per-Sample Uncertainty ($\sigma$) & Sensor Confidence:* Perturbation root-sum-square propagation combines sensor precision, 25% model error, assumed-parameter uncertainty, and hole-severity penalties into `<LOG>_SIGMA`, `<LOG>_QC_CONF` $\in [0, 1]$, `<LOG>_QC_STATUS` (`GOOD`, `CORRECTED`, `UNRELIABLE`), `HOLE_SEVERITY`, and bitmask `ENV_QC_REASON` (including isolated MAD `SPIKE`, stuck `FLATLINE`, and Gardner-checked sonic `CYCLE_SKIP`). Downstream modules can consume `*_ENV_CORR` with confidence-weighted blending (`confidence_weighted_curve`, excluding flagged coal/badhole intervals via `build_qc_weighting_exclude_mask`), and `*_SIGMA` propagates into stochastic Monte Carlo log uncertainty.

    * **Right-Pane Environmental, Invasion & P&T QC Views:**
      Provides dedicated right-pane diagnostic views—**Borehole Env Correction QC** ($\pm 1\sigma$ ribbons, $\Delta$-correction tracks, confidence & reason flags), **Invasion Profile** ($R_t / R_m / R_{xo}$ radial separation, $d_i$, and $R_{xo}/R_t$ vs. $R_{mf}/R_w$ classification), and **P&T Profile** (formation temperature, BHT anchors, hydrostatic vs. mud-column pressure, and depth-varying $R_m / R_{mf} / R_w$).

    * **Raw Log Resolution Enhancement & Nuclear Log Harmonization:**
      Intrinsic sensor vertical resolutions differ (`GR` ≈ 0.76 m, `NPHI` ≈ 0.55 m, `RHOB` ≈ 0.40 m FWHM for legacy strings), creating inter-sensor footprint mismatches that scatter thin-bed laminated points on the Thomas-Stieber crossplot into unphysical boomerang loops. A 1D bounded deconvolution operator harmonizes all three logs onto a common target vertical resolution $\text{FWHM}_{\text{target}}$ subject to the Shannon-Nyquist limit ($2 \cdot \Delta z$). The forward model couples true formation property $\mathbf{x}$ to log response $\mathbf{y}$ through effective Gaussian Vertical Response Function (VRF) kernels:

        $$
        \mathbf{y} = \mathbf{H}_{\text{eff}}\mathbf{x} + \mathbf{n}, \qquad \mathbf{H}_{\text{eff}} = \text{VRF}\!\left(\sqrt{\text{FWHM}_{\text{tool}}^2 - \text{FWHM}_{\text{target}}^2}\right)
        $$

        The constrained objective solves:

        $$
        \min_{\mathbf{x}} \; \tfrac{1}{2}\|\mathbf{W}(\mathbf{H}\mathbf{x} - \mathbf{y})\|_2^2 + \lambda \sum_i \phi_\delta\!\left((\mathbf{D}_1\mathbf{x})_i\right) + \tfrac{\lambda_v}{2}\|\mathbf{H}_v(\mathbf{x} - \mathbf{y})\|_2^2 \quad \text{s.t.} \quad \mathbf{l} \le \mathbf{x} \le \mathbf{u}
        $$

        with normalized Huber edge-preserving penalty $\phi_\delta$, edge-replicate boundary padding, rolling bulk-volume conservation tether $\mathbf{H}_v$, and Morozov discrepancy parameter auto-tuning based on second-difference MAD sensor noise $\hat{\sigma}_n = \operatorname{MAD}(\mathbf{D}_2\mathbf{y}) / (0.6745\sqrt{6})$, capped at `noise_cap_mult` (default 3.0×) tool noise floor to protect against dense thin-bed inflation.

    * **Missing Data Imputation, Depth-Based Trimming & Curve Provenance (`quick_pp.imputation`, `quick_pp.core.depth_interval`, `quick_pp.core.curve_provenance`):**
      **Missing Data Imputation** saves selected logs as new `_IMP` curves by default, or replaces selected curves while preserving a full-well `_ORI` backup (existing backups are never overwritten). Supports mean, median, most frequent, forward/backward fill, depth-based linear interpolation (interior gaps only), KNN, or iterative multivariate imputation (requiring $\ge 2$ curves), with a dedicated right-pane **Imputation QC** view alongside the **Missing Matrix**. **Depth-Based Data Trimming & Nullification** (`DepthIntervalTrimPanel.svelte`, `/api/v1/wells/projects/{project_id}/wells/{well_name}/depth-interval/*`) previews and applies `trim_well` (cropping the well depth grid) or `nullify_curves` across `below`, `above`, `between`, or `outside` rules with Energistics depth-unit validation, automatic pre-trim Apache Parquet snapshots with 1-click restore, and opt-in ancillary pruning. **Curve Provenance & Targeted Staleness** (`quick_pp.core.lineage_dag`) tracks curve lineage and `CalcRun` IDs, marking only affected downstream steps stale when upstream curves change, and every evaluation step exposes an interactive **Calculation Provenance Drawer** linking parameters and equations directly to SSOT anchors (`/quick_pp/reference/{anchor}`). Corrupted washout intervals can also be reconstructed via multivariate regression or Random Forest models trained on in-gauge intervals ($\text{BADHOLE} = 0$).

* **Curve editing and splicing:** In Curve Editor & Management, select **View log vs depth in
  right pane** to compare the selected curve with its original backup or edit source. In **Splice
  Runs**, optionally enter a top and/or bottom depth in metres for each run; blank limits use the
  full run and both limits include their boundary samples. The overlap mode resolves
  samples covered by both intervals; uncovered depths stay empty unless gap interpolation is
  enabled. Auto-level uses only overlap within the selected intervals. Diagnostics compare the
  first two runs. Click **Apply Splice** after changing the settings to update the preview, then
  **Save** to persist it. Log-versus-depth plots lock the horizontal scale; the mouse wheel zooms depth.

* **Input Curves:** `CALI`, `BS`, `GR`, `RHOB`, `DRHO`, `NPHI`, `RT`, `RMED`, `RXO`, `DTC`, Hole Sections & Header Environment  
* **Output Curves:** `BADHOLE`, `BADHOLE_BASE`, `BS`, `DCALI`, `*_ENV_CORR`, `*_CORR_DELTA`, `*_SIGMA`, `*_QC_CONF`, `*_QC_STATUS`, `ENV_QC_REASON`, `HOLE_SEVERITY`, `ENV_TEMP_C`, `INVASION_FLAG`, `INVASION_PROFILE`, `DI_IN`, `GR_ENH`, `NPHI_ENH`, `RHOB_ENH`, `DECONV_WEIGHT`, `*_IMP`, `*_ORI`, `*_RECON`
* **Method Deep-Dives (Tier 2):** [Environment, Borehole QC, Invasion & Depth Alignment](methods/environment_and_borehole_qc.md) · [Resolution Enhancement & Huber Deconvolution](methods/resolution_enhancement.md) · [Bad-Hole Flagging & Reconstruction](methods/badhole_and_coal.md)

---

### Step 3: Lithology & Porosity Evaluation (`InspectorLithoPoro`) {#sw-step-3-litho-poro}

* **Objective:** Partition the rock matrix into mineral volumes ($V_{\text{sh}}, V_{\text{sand}}, V_{\text{silt}}, V_{\text{clay}}, V_{\text{calc}}, V_{\text{dolo}}$) and calculate Total Porosity ($\phi_t$) and Effective Porosity ($\phi_e$) corrected for shale, coal seams, bad-hole intervals, and light hydrocarbon effects.

* **Technical Foundation:**

    * **Gamma Ray Index & Empirical $V_{\text{sh}}$ Models (`vsh_gr`):**

        $$
        I_{GR} = \text{clip}\left(\frac{\text{GR} - \text{GR}_{\text{clean}}}{\text{GR}_{\text{shale}} - \text{GR}_{\text{clean}}}, 0, 1\right)
        $$

        $$
        \text{Linear: } V_{\text{sh}} = I_{GR}, \qquad \text{Larionov (Tertiary): } V_{\text{sh}} = 0.083 \left( 2^{3.7 \cdot I_{GR}} - 1 \right)
        $$

        $$
        \text{Larionov (Older / Mesozoic): } V_{\text{sh}} = 0.33 \left( 2^{2 \cdot I_{GR}} - 1 \right)
        $$

        $$
        \text{Clavier (1971): } V_{\text{sh}} = 1.7 - \sqrt{3.38 - (I_{GR} + 0.7)^2}, \qquad \text{Stieber (1970): } V_{\text{sh}} = \frac{I_{GR}}{3 - 2 \cdot I_{GR}}
        $$

    * **Sand-Silt-Clay (SSC) Ternary & Sand-Shale Models:**
      Resolves the barycentric triangle of Clean Quartz Sand $(\text{NPHI}_{\text{sd}}, \rho_{\text{sd}})$, Dry Silt $(\text{NPHI}_{\text{slt}}, \rho_{\text{slt}})$, and Dry Clay $(\text{NPHI}_{\text{cl}}, \rho_{\text{cl}})$. Saved lithology fractions (`VSAND`, `VSILT`, `VCLAY`, `VCALC`, `VDOLO`, etc.) are **matrix-relative** ($\sum V_{\text{mineral}} = 1$); the composite log plot scales them by $(1 - \phi_t)$ for bulk-volume visualization.

    * **Neutron-Density Crossplot Shale Volume ($V_{\text{sh,ND}}$):**
      Calculated from parametric projection along the matrix line in $(\phi_N, \rho_b)$ crossplot space from clean sand endpoint $\mathbf{A} = (\phi_{N,\text{sd}}, \rho_{\text{sd}})$ to dry clay endpoint $\mathbf{C} = (\phi_{N,\text{cl}}, \rho_{\text{cl}})$:

        $$
        V_{\text{sh,ND}} = \text{clip}\left(\frac{(\mathbf{x}_{\text{int}} - \mathbf{A}) \cdot (\mathbf{C} - \mathbf{A})}{\|\mathbf{C} - \mathbf{A}\|^2}, 0, 1\right)
        $$

        where $\mathbf{x}_{\text{int}}$ is the intersection of the line from fluid point $\mathbf{D} = (\phi_{N,\text{fl}}, \rho_{\text{fl}})$ through $(\phi_N, \rho_b)$ with line $\mathbf{AC}$.

    * **M-N Lithology Identification Parameters (Burke et al., 1969):**
      Combines sonic, density, and neutron measurements into porosity-independent mineralogical indices:

        $$
        M = \frac{\Delta t_{\text{fl}} - \Delta t}{\rho_b - \rho_{\text{fl}}} \times 0.01, \qquad N = \frac{\phi_{N,\text{fl}} - \phi_N}{\rho_b - \rho_{\text{fl}}}
        $$

        Standard endpoints (Quartz: $M=0.810, N=0.898$; Calcite: $M=0.827, N=0.585$; Dolomite: $M=0.778, N=0.524$; Anhydrite: $M=0.702, N=0.505$) establish diagnostic ternary triangles and feed the dynamic `M_LITH`/`N_LITH` drivers for core grain-density calibration.

    * **Thin-Bed Thomas-Stieber & Hagiwara Tensor Resistivity:**
      Partitions shale into laminated ($V_{\text{lam}}$), dispersed ($V_{\text{disp}}$), and structural ($V_{\text{struct}}$) forms (`VSH_LAM`, `VSH_DIS`, `VSH_STR`, `PHIT_SAND`, `RSAND_TS`), with explicit selection of the input $V_{\text{sh}}$ source curve (`vshale_source`, e.g., `VSHALE`, `VSH_GR`, `VSH_ND`, `VSH_SP`). On the $\phi_t$ vs. $V_{\text{sh}}$ crossplot, points below the laminated line $\phi_{\text{lam}} = \phi_{\text{sd}} + (\phi_{\text{sh}} - \phi_{\text{sd}}) V_{\text{sh}}$ fall in the dispersed triangle ($V_{\text{lam}} + V_{\text{disp}}$); points above it fall in the structural triangle bounded by $\phi_{\text{str}} = \phi_{\text{sd}} + \phi_{\text{sh}} V_{\text{sh}}$ ($V_{\text{lam}} + V_{\text{struct}}$):

        $$
        V_{\text{lam}} = \begin{cases} \dfrac{\phi_t - \phi_{\text{sd}} + V_{\text{sh}}(1-\phi_{\text{sh}})}{1-\phi_{\text{sd}}} & \phi_t \le \phi_{\text{lam}} \\[2ex] \dfrac{\phi_{\text{sd}} + V_{\text{sh}}\,\phi_{\text{sh}} - \phi_t}{\phi_{\text{sd}}} & \phi_t > \phi_{\text{lam}} \end{cases}, \quad V_{\text{disp}} + V_{\text{struct}} = V_{\text{sh}} - V_{\text{lam}}
        $$

        $$
        R_h^{-1} = \frac{1 - V_{\text{lam}}}{R_{\text{sand}}} + \frac{V_{\text{lam}}}{R_{h,\text{shale}}}, \qquad R_v = (1 - V_{\text{lam}}) R_{\text{sand}} + V_{\text{lam}} R_{v,\text{shale}}
        $$

    * **Single- & Double-Mineral Carbonate Models & Separate-Vug Porosity (`quick_pp.lithology.carbonate`):**
      Supports **Single-Mineral Carbonate** (Limestone–Clay or Dolostone–Clay) and **Double-Mineral Carbonate** (Calcite–Dolomite–Clay) via Neutron–Density (`neu_den`) or linearized Photoelectric Absorption Factor (`den_pef`, volumetric $U = \text{PEF} \cdot \rho_b = \sum_i V_i U_i$) with selectable `gamma` or `neu_den` $V_{\text{clay}}$ source. Computes optional **Separate-Vug Porosity** (`PHI_VUG`, Lucia-Conti / Wang-Lucia from total vs. sonic porosity `PHIS`) for carbonate rock fabric characterization.

    * **Spontaneous Potential Shale Volume (`shale_volume_sp`) & Combined `min(Vsh_GR, Vsh_SP)`:**
      In radioactive sands (feldspathic/micaceous/uranium-bearing), `Vshale Calibration` supports `SP` ($V_{\text{sh,SP}} = \operatorname{clip}\!\left(\frac{\text{SP} - \text{SP}_{\text{clean}}}{\text{SP}_{\text{shale}} - \text{SP}_{\text{clean}}}, 0, 1\right)$) and `min(GR, SP)` alongside `GR`, `CGR`, `SGR`, and synthetic `CGR_SYN`.

    * **Multi-Mineral Constrained Optimization (Two-Stage Active-Set BLS / SLSQP):**
      Given selectable log measurements $\mathbf{b}$ (`input_logs`, minimum 2 curves among `GR`, `NPHI`, `RHOB`, `PEF`, `DTC`, `POTA`, `THOR`, `URAN`) and mineral response matrix $\mathbf{A}$:

        $$
        \min_{\mathbf{v}} \sum_{j=1}^N w_j \left( \frac{\sum_{i=1}^M A_{ji} v_i - b_j}{\sigma_j} \right)^2 \quad \text{s.t.} \quad \sum_{i=1}^{M+1} v_i = 1, \quad 0 \le v_i \le 1
        $$

        Supports selectable compressional sonic forward models (`wyllie` vs. Raymer-Hunt-Gardner `rhg`), flag-gated mineral sub-models, per-zone mineral configurations (`zone_configs`), and the `brent_subarkose_calcite_4log` preset. In bad-hole intervals, `bad_hole_channel_weights` strongly down-weights pad tools (`RHOB`, `PEF`, `U` by `bad_hole_weight = 0.05`) and moderately down-weights `NPHI` (`0.30`) and `DTC` (`0.50`), exposing convergence and misfit summaries via `last_diagnostics`.

    * **Total Porosity ($\phi_t$) & Effective Porosity ($\phi_e$):**
      With the multi-mineral model, `phit_source` selects the `PHIT` source: `method` (the chosen porosity method, default) or `multi_mineral` (the solver's `PHIT_CONSTRUCTED`, falling back to the method where it is missing).

        $$
        \text{Density Porosity: } \phi_{D} = \frac{\rho_{\text{ma}} - \rho_b}{\rho_{\text{ma}} - \rho_{\text{fl}}}, \qquad \text{Sonic (Wyllie): } \phi_S = \frac{\Delta t - \Delta t_{\text{ma}}}{\Delta t_{\text{fl}} - \Delta t_{\text{ma}}}
        $$

        $$
        \text{Hunt-Raymer: } \phi_S = -c - \sqrt{c^2 + \frac{\Delta t_{\text{ma}}}{\Delta t} - 1}, \quad c = \frac{\Delta t_{\text{ma}}}{2\Delta t_{\text{fl}}} - 1
        $$

        $$
        \phi_e = \max\left(0, \;\phi_t - V_{\text{clay}} \cdot \phi_{\text{clay}}\right) \quad \text{or} \quad \phi_e = \phi_t (1 - V_{\text{sh}})
        $$

* **Continuous Fluid Density ($\rho_{fl}$), HC Correction & Bad-Hole Treatment Modes:**
  * **Fluid Density Modes** ([full spec](methods/fluid_density.md#method-fluid-density-modes)): `Static` scalar $\rho_{fl}$; `Mud & Zonal Profile` (Batzle & Wang brine for WBM or P-T base oil for OBM/SBM wired to Hole Sections + zonal $S_{hr}$); or `Auto Iterative (Rxo / Sw^0.2)` (coupled fixed-point $\rho_{fl}$–$\phi_D$ solver auto-degrading per sample across Tier 1 `Rxo` $\to$ Tier 2 Poupon $S_w^c$ $\to$ Tier 3 zonal $S_{hr}$, emitting `RHO_FL`, `RHO_MF`, `SXO_EST`, `PHID_RAW_100`, `RHO_FL_TIER`).
  * **HC Correction Modes** ([full spec](methods/hc_correction.md#method-hc-correction-modes)): `Crossplot` (analytical `VSH_GR` ray projection), `Invaded Zone Standard` (`S_hi` grid search + Segesman-Liu excavation), or `Flushed Zone (Sxo)` (direct $(1-S_{xo})$ stripping without `GR` anchor, for radioactive sands/carbonates), paired with `Constant` vs. `Dynamic P-T` fluid profiles ([P-T comparison](methods/hc_correction.md#method-hc-pt-profiles)). All modes automatically skip `COAL_FLAG` and `BADHOLE`.
  * **Coal Flagging, Tight-Streak / Cement Flagging, Source-Rock Kerogen & Multi-Stage Bad-Hole Reconstruction** ([full spec](methods/badhole_and_coal.md)): Multi-log guarded `COAL_FLAG` (rejecting high-`GR`, low-`RT`, low-`DTC`, high-`PEF`, or washout candidates); **Tight-Streak & Diagenetic Cement Flagging** (`TIGHT_FLAG`, `TIGHT_FLAG_BASE`) with dense-matrix + optional sonic-density candidate detection, enlarged-hole sonic+`RT` rescue, shale-confirmed micaceous-safe `GR` guard, moderate barite `PEF` detection, matrix partition modes (`replace_matrix`, `pore_filling_fixed`, `pore_filling_sonic_density`, `keep`), and optional RHG sonic porosity cap; optional **Source-Rock Kerogen** matrix-density stripping (`VKERO`, `kerogen_corrected_density_porosity`) linking standalone TOC evaluation into Step 3 porosity; `badhole_treatment` (`reconstruct`, `interpolate`, `ignore`, `none`); and ordered reconstruction chain **`DTC` $\to$ `RHOB`/`NPHI` $\to$ `DTS`** (plus RHOB–DTC bad-hole flagging) with `nphi_scope` (`severe_only` default, `all_badhole`, `rhob_only`), anti-circularity (never using raw `NPHI` to predict `RHOB` or vice versa), and reversible interval **Manual Overrides** preserving `COAL_BASE`, `TIGHT_FLAG_BASE`, and `BADHOLE_BASE`.

* **Vsh Calibration, Porosity Comparison (`CPORE` vs. Project-Basis Porosity) & Spectral Crossplots:**
  Select `GR`, `SGR`, `CGR`, `CGR_SYN = a_Th × THOR + a_K × POTA`, `SP`, or `min(GR, SP)` in **Vshale Calibration**. Core-to-log porosity parity (`CPORE`) uses the porosity curve of the project [basis](index.md#porosity-saturation-basis-contract) (`PHIT` by default), shown in the top bar. Use **Porosity Methods vs Depth + Core** to compare density, neutron-density crossplot, Wyllie/Hunt-Raymer sonic, and weighted/arithmetic/RMS (`avg_gaymard`) porosity methods against `CPORE` (matched within 0.5 m, excluding flagged coal and badhole samples). Spectral right-pane crossplots (`THOR` vs `POTA`, `PEF` vs `POTA`, `PEF` vs `Th/K`) provide clay mineralogical diagnostics.

* **Input Curves:** `GR`, `CGR`, `SGR`, `SP`, `RHOB`, `NPHI`, `PEF`, `DTC`, `POTA`, `THOR`, `URAN`, optional `*_ENV_CORR` / `*_ENH`  
* **Output Curves:** `VSHALE`, `VSH_SP`, `VSAND`, `VSILT`, `VCLAY`, `VCALC`, `VDOLO`, `PHIT`, `PHIE`, `PHIS`, `PHI_VUG`, `RHOM`, `COAL_FLAG`, `TIGHT_FLAG`, `DTC_CORR`, `RHOB_DEN_CORR`, `RHOB_SYN`, `DEN_CORR_FLAG`, `NPHI_NEU_CORR`, `NEU_CORR_FLAG`, `PHIT_CONSTRUCTED`, `NPHI_HC`, `RHOB_HC`, optional `VSH_LAM`, `VSH_DIS`, `VSH_STR`, `PHIT_SAND`, `RSAND_TS`, `RHO_FL`, `RHO_MF`, `VKERO`
* **Method Deep-Dives (Tier 2):** [Lithology, Thin Beds & Multi-Mineral](methods/lithology_and_thin_beds.md) · [Fluid Density ($\rho_{fl}$) Modes](methods/fluid_density.md) · [HC Correction Modes & Dynamic P-T](methods/hc_correction.md) · [Bad-Hole & Coal Reconstruction](methods/badhole_and_coal.md)

---

### Step 4: Fluid Saturation Evaluation (`InspectorSaturation`) {#sw-step-4-saturation}

* **Objective:** Quantify Total Water Saturation ($S_{wt}$) and Effective Water Saturation ($S_{we}$) across clean sands, carbonates, laminated thin beds, and conductive shaly formations, paired with multi-criteria reservoir fluid typing. Runs **before** Step 5 Permeability in the Single-Well pipeline because resistivity-based saturation is independent of permeability, while Step 5 empirical permeability consumes `SWT`/`SWE` (for Buckles $S_{\text{wirr}}$ estimation and DST net-pay cutoffs) and `GAS_FLAG`/`FLUID_TYPE` (for Morris-Biggs `auto` fluid constants). *(In Multi-Well Field Space, the order is intentionally reversed—Step 4 Perm Transform precedes Step 5 SHF—because capillary Leverett $J$ saturation-height modeling requires core-calibrated `PERM_TRANS`.)*

* **Technical Foundation:**

    * **Geothermal Gradient, Bateman-Konen Salinity & Arps Brine Resistivity ($R_w(T)$):**

        $$
        T(z) = T_{\text{surf}} + g_T \cdot \text{TVD}(z), \qquad R_w(T) = R_w(T_{\text{ref}}) \cdot \frac{T_{\text{ref}} + 21.5}{T(z) + 21.5} \quad (^\circ\text{C})
        $$

    * **Archie Equation (Clean Sands & Carbonates):**

        $$
        S_{wt} = \left( \frac{a \cdot R_w}{\phi_t^m \cdot R_t} \right)^{\frac{1}{n}}
        $$

    * **Waxman-Smits Shaly Sand Model:**
      Solves for excess electrical conduction via Cation Exchange Capacity ($Q_v$, in $\text{meq/mL}$, derived from clay CEC & $\rho_{\text{dry,clay}}$, Juhasz normalized $Q_{vn}$, or crossplot calibration) and counter-ion mobility ($B$, in $\text{mho}\cdot\text{m}^2/\text{meq}$):

        $$
        Q_v = \frac{\text{CEC} \cdot (1 - \phi_t) \cdot \rho_{\text{ma,clay}} \cdot V_{\text{clay}}}{\phi_t}, \qquad \frac{1}{R_t} = \frac{\phi_t^{m^*} S_{wt}^{n^*}}{a^*} \left( \frac{1}{R_w} + \frac{B \cdot Q_v}{S_{wt}} \right)
        $$

        Solved via Newton-Raphson iteration for $S_{wt}$, followed by clay-bound water stripping:

        $$
        S_{we} = \text{clip}\left(\frac{S_{wt} \cdot \phi_t - V_{\text{clay}} \phi_{\text{clay}}}{\phi_e}, 0, 1\right)
        $$

    * **Simandoux, Indonesian & Dual Water Shaly Sand Models:**

        $$
        \text{Simandoux (1963, default): } \frac{1}{R_t} = \frac{V_{\text{sh}}}{R_{\text{sh}}} + \frac{\phi_e^m}{a \cdot R_w} S_w^n \;\Rightarrow\; S_w = \left[\left(\frac{1}{R_t} - \frac{V_{\text{sh}}}{R_{\text{sh}}}\right)\frac{a R_w}{\phi_e^m}\right]^{1/n}
        $$

        Where $V_{\text{sh}}/R_{\text{sh}} \ge 1/R_t$ the original form has no positive root and $S_w$ is set to 0 (its known shale over-correction). Set `simandoux_variant` to `bardon_pied` (Bardon & Pied 1969: shale term $\frac{V_{\text{sh}}}{R_{\text{sh}}} S_w$) or `modified` (clean-sand term divided by $1 - V_{\text{sh}}$, shale term $\frac{V_{\text{sh}}}{R_{\text{sh}}} S_w$) to use the Sw-dependent forms.

        $$
        \text{Indonesian: } \frac{1}{\sqrt{R_t}} = \left( \sqrt{\frac{V_{\text{sh}}^{2 - V_{\text{sh}}}}{R_{\text{sh}}}} + \sqrt{\frac{\phi_e^m}{a \cdot R_w}} \right) \cdot S_w^{n/2}
        $$

        $$
        \text{Dual Water: } C_t = \frac{\phi_t^m S_{wt}^n}{a} \left( \frac{1}{R_w} + \frac{S_{wb}}{S_{wt}} \left( \frac{1}{R_{wb}} - \frac{1}{R_w} \right) \right)
        $$

        `dual_water_saturation` uses the exact closed-form quadratic root for $n=2$ and a guaranteed-monotonic bracketed solver for general $n>0$ (reducing continuously to bound-water Archie when conductivity falls below the clay-bound floor $S_{wt} < S_{wb}$). Bound-water resistivity `estimate_rwb` supports pure-shale calibration ($R_{wb} = \phi_{t,\text{sh}}^m R_{\text{sh}} / a$) or Clavier-Arps temperature scaling ($R_{wb}(T) = 0.146 \cdot \frac{25 + 21.5}{T + 21.5}$), and Dual Water is supported in both water-leg $m_0$ calibration and Monte Carlo log uncertainty (`run_log_uncertainty`).

        Supports Thomas-Stieber thin-bed evaluation (`use_thomas_stieber=True`) using sand-lamina porosity `PHIT_SAND`, dispersed shale `VSH_DIS`, and Hagiwara horizontal/vertical tensor-inverted sand resistivity `RSAND_TS`.

    * **Model-Consistent Flushed-Zone Saturation (`SXOT`/`SXOE`) & Mass-Balanced Bulk Fluid Volumes (`estimate_flushed_zone_saturation`, `compute_bulk_volumes`):**
      Evaluates flushed-zone saturation with the active saturation model under a 3-tier guard: **Tier 1 (`SXO_TIER_RXO = 1`)** measured $R_{xo}$ + downhole $R_{mf}$ in good-hole WBM; **Tier 2 (`SXO_TIER_POUPON = 2`)** Poupon fallback ($S_{xoe} = S_{we}^c$, mapped to `SXOT` via HCPV invariance) when $R_{xo}$/$R_{mf}$ is absent or in badhole washouts; and **Tier 0 (`SXO_TIER_OBM = 0`)** in OBM/SBM where oil-based filtrate miscibly displaces mobile hydrocarbon so `SXO` is `NaN` and hydrocarbon collapses to Total `BVHC`. Partitions total porosity with exact volumetric closure:

        $$
        \text{CBW} + \text{BVWE} = \text{BVW}, \qquad \text{CBW} + \text{BVWE} + \text{BVHC} = \phi_t, \qquad \text{BVH\_RES} + \text{BVH\_MOV} = \text{BVHC} \;\; (\text{WBM})
        $$

        Displayed on the dedicated center-pane **Bulk Fluid Volume Track** (`LogTrackCanvas.svelte`, also rendering capillary-bound vs. free mobile water when `SWIRR` or `SWIRR_BUCKLES` is present) and audited in the right-pane **Bulk Volumes QC** view (`Bulk Vol`: provenance & closure audit strip, Buckles $\phi$ vs. $S_w$ plot with constant-BVW hyperbolas, and flushed-zone $S_{xo}$ vs. $S_w$ mobility QC / OBM zonal stacked breakdown).

    * **Native Saturation Basis & HCPV-Conserved `SWE` $\leftrightarrow$ `SWT` Conversion (`swe_from_swt`, `swt_from_swe`):**
      Archie, Waxman-Smits, and Dual Water evaluate natively on `PHIT` to produce `SWT`; Simandoux and Indonesian evaluate natively on `PHIE` to produce `SWE`. Both `SWT` and `SWE` are persisted using strict Hydrocarbon Pore Volume (HCPV) conservation:

        $$
        \phi_t (1 - S_{wt}) = \phi_e (1 - S_{we}), \qquad S_{wb} = 1 - \frac{\phi_e}{\phi_t}, \qquad S_{we} = \operatorname{clip}\!\left(\frac{S_{wt} - S_{wb}}{1 - S_{wb}}, 0, 1\right)
        $$

        The right-pane **Saturation Comparison** plot overlays every model's native curve side-by-side without basis mixing. Downstream Reservoir Summary, Volumetrics and Reports follow the project [basis](index.md#porosity-saturation-basis-contract) (`PHIT`/`SWT` by default).

    * **SP Formation Water Resistivity (`estimate_rw_from_sp`), Pickett & Hingle Diagnostic Plots (`rt_phit_xplot`, `hingle_plot`):**
      Estimates formation water resistivity $R_w$ from static spontaneous potential $\text{SSP} = -K_c(T) \log_{10}(R_{mf,e}/R_{we})$ in conductive WBM intervals. Pairs the classic log-log **Pickett Plot** ($\log R_t$ vs. $\log \phi$) with the linearized **Hingle Plot** ($R_t^{-1/m}$ vs. $\phi$, `RHOB`, or `DTC`) where iso-$S_w$ lines radiate linearly from the matrix intercept ($\phi = 0$) to visually verify matrix density/transit time and $R_o$ slope simultaneously.

    * **Zoned Electrical Properties ($a, m, n$), Water-Leg $m$ Calibration & Continuous Empirical $m(\phi)$:**
      Consumes depth/zone-scoped Archie $(a, m, n)$ parameters from Step 1 **Electrical Properties** (`electrical_zones`) when enabled, or inverts Archie or Indonesian assuming $S_w = 1.0$ across depth- or zone-filtered water legs (with optional `SWB` physical floor $S_{wt} \ge S_{wb} = 1 - \phi_e/\phi_t$):

        $$
        \text{Archie: } m = \frac{\ln(a \cdot R_w / R_t)}{\ln(\phi)}, \qquad \text{Indonesian: } m = \frac{2}{\ln(\phi_e)} \ln\left(\sqrt{R_w}\left(\frac{1}{\sqrt{R_t}} - \frac{V_{\text{sh}}^{1 - 0.5 V_{\text{sh}}}}{\sqrt{R_{\text{sh}}}}\right)\right)
        $$

        Supports continuous $m(z)$ (`compute_continuous_m`, writing `M_CALC`) via calibrated linear trend ($m = a\phi + b$), empirical **Sandstone** correlations—**Sethi (1979)** ($m = 2.05 - \phi$), **Humble / Winsauer (1952)** ($F = 0.62/\phi^{2.15}$), **Tixier**, **Unconsolidated Sandstone**, and **Byrnes & Cluff (2009)** tight-gas sandstone—and **Carbonate** correlations—**Borai (1987)** ($m = 2.2 - \frac{0.035}{\phi + 0.042}$) and **Shell / Lucia (1983)** ($m = 1.87 + \frac{0.019}{\phi}$).

    * **Reservoir Fluid Typing, Revisited Mud-Gas Composition (`gas_composition_analysis`) & Manual Overrides:**
      Differentiates `GAS`, `OIL`, `UNCONFIRMED`, and `WATER` intervals via Neutron-Density crossover ($\Delta\phi = \phi_D - \phi_N$), apparent hydrocarbon density ($\rho_{hc}$), dipole sonic $V_p/V_s$, revisited **Haworth (1985)** mud-gas Wetness ($W_h$), Balance ($B_h$), Character ($C_h$), `TGAS` Gas Quality Ratio (`GAS_GQR`, `GQ_FLAG`), and **Pixler** ($C_1/C_2$, $C_1/C_3$) ratios (with lumped `C4`/`C5` support, `HC_TYPE_FLAG` categories 0–6, and a dedicated center-pane **Mud-Gas Analysis Track**), or `oil_only`/`gas_only` constraints. Enforces gravity segregation (`fix_fluid_segregation`) within continuous compartments and supports well-scoped, compact scrollable interval **Manual Overrides** for both saturation and `FLUID_TYPE`.

* **Input Curves:** `RT`, `PHIT`, `PHIE`, `VSHALE`, `VCLAY`, `TVDSS`/`TVD`, `NPHI`, `RHOB`, `SP`, optional `RSAND_TS`, `DTC`, `DTS`, `TGAS`, `C1`–`NC5` / mud-gas peaks  
* **Output Curves:** `SWT`, `SWE`, `SXOT`, `SXOE`, `SXO_TIER`, `CBW`, `BVWE`, `BVW`, `BVW_IRR`, `BVHC`, `BVH_RES`, `BVH_MOV`, `M_CALC`, `FLUID_TYPE`, `HC_FLAG`, `HC_TYPE_FLAG`, `GQ_FLAG`, `GAS_WH`, `GAS_BH`, `GAS_CH`, `GAS_GQR`, `GAS_C1_C2`, `GAS_C1_C3`, `GAS_FLAG`, `OIL_FLAG`, `UNC_FLAG`, `RHO_HC`, `VOIL`, `VGAS`, `VUNC`
* **Method Deep-Dive (Tier 2):** [Saturation Models, Dual Water/WS, $m(\phi)$, Flushed-Zone $S_{xo}$ & Fluid Typing](methods/saturation_and_fluid_typing.md)

---

### Step 5: Permeability Estimation (`InspectorPerm`) {#sw-step-5-perm}

* **Objective:** Generate continuous single-well absolute permeability (`PERM`, in mD) profiles from evaluated porosity, clay/silt fractions, or depth-varying irreducible water saturation ($S_{\text{wirr}}$, defaulting to the **Buckles hyperbola** $S_{\text{wirr}}(z) = \text{BVW}_{\text{irr}}/\phi(z)$ informed by Step 4 Saturation), calibrated against routine core permeability (`CPERM`) and reconciled against DST $kh$.

> [!NOTE]
> **Scope Boundary — Single-Well Empirical Perm vs. Multi-Well Rock-Type Perm:** Single-Well Step 5 evaluates continuous log-based empirical correlations (`Choo`, `Kozeny-Carman`, `Timur`, `Tixier`, `Coates`, `Morris-Biggs`, `Modified Morris-Biggs`). Discrete Hydraulic Flow Units (**Amaefule FZI / RQI**, **Winland $r_{35}$**, **Lucia RFN**) and rock-type-partitioned power-law regressions ($k = a_k \cdot \phi^{b_k}$ → `PERM_TRANS`) belong to the **Multi-Well Workflow** ([Step 3: Rock Typing](multi_well.md#mw-step-3-rock-typing) and [Step 4: Field Permeability Transforms](multi_well.md#mw-step-4-perm-transform)), where multi-well core datasets establish statistically representative flow units across the field.

* **Technical Foundation (`quick_pp.permeability`):**

    * **Choo (2010) Sand-Silt-Clay Shaly Clastic Model (`choo_permeability`):**
      Relates total porosity ($\phi_t$) and grain-size tortuosity penalties from clay ($V_{\text{clay}}$) and silt ($V_{\text{silt}}$) fractions:

        $$
        k_{\text{Choo}} = \frac{A \cdot \phi_t^B}{10^{\left(6 V_{\text{clay}} + 3 V_{\text{silt}}\right)}}
        $$

        where $A$ is the grain-size constant ($A \approx 0.125 \cdot r_{\text{grain}}^2 / 10$, library default $1.65 \times 10^7$, UI default $10^6$), and $B$ is the porosity compaction/cementation exponent. When $B$ is not explicitly specified, it is derived from scalar or continuous depth-varying cementation exponent $m$ (`M_CALC`, default $2.0$) and constant $C$ (default $1.78$) via:

        $$
        B = m \left( \frac{2}{C} + 1 \right) + 2
        $$

        Step 5 also provides an inline **Choo (2010) SHF cross-check** (`api/v1/routers/choo_shf.py`) against the evaluated Step 4 `SWT` curve to verify capillary-height consistency directly from the permeability parameters.

    * **Kozeny-Carman Clean / Unconsolidated Sand Model (`kozeny_carman_permeability`):**

        $$
        k_{\text{KC}} = \frac{\phi_t^3}{5 S^2 (1 - \phi_t)^2}
        $$

        where $S$ is the specific grain surface area factor (default $0.01$).

    * **Timur (1968) Empirical Sandstone Model (`timur_permeability`):**

        $$
        k_{\text{Timur}} = \frac{0.136 \cdot (100\phi_t)^{4.4}}{(100 S_{\text{wirr}})^2}
        $$

        where $\phi_t$ and $S_{\text{wirr}}$ are passed as decimal fractions ($\text{v/v}$) and scaled internally to percentages ($0.136 \cdot 100^{2.4} \cdot \phi_t^{4.4} / S_{\text{wirr}}^2$).

    * **Tixier (1949) Irreducible Saturation Model (`tixier_permeability`):**

        $$
        k_{\text{Tixier}} = \left(\frac{250 \cdot \phi_t^3}{S_{\text{wirr}}}\right)^2 = \frac{62{,}500 \cdot \phi_t^6}{S_{\text{wirr}}^2}
        $$

        with $\phi_t$ and $S_{\text{wirr}}$ expressed as decimal fractions ($\text{v/v}$).

    * **Coates (1974) / Coates-Dumanoir Free-Fluid Model (`coates_permeability`):**

        $$
        k_{\text{Coates}} = \left( \frac{100\,\phi_e^2}{a} \cdot \frac{1 - S_{\text{wirr}}}{S_{\text{wirr}}} \right)^2 \quad (a = 1 \text{ default})
        $$

    * **Morris-Biggs (1967) & Modified Morris-Biggs (`morris_biggs_permeability`, `morris_biggs_modified_permeability`):**
      Standard Morris-Biggs ($k = (C \cdot \phi^3 / S_{\text{wirr}})^2$, $C=250$ oil, $C=79$ gas, or `auto` from Step 4 `GAS_FLAG`/`FLUID_TYPE`) and Modified Morris-Biggs for shaly sands ($k = (C \cdot \phi_e^2 \cdot \max(\phi_t - V_{bwi}, 0) / V_{bwi})^2$ where $V_{bwi} = \text{CBW} + \phi_e S_{\text{wirr},e}$). `quick_pp.permeability` also provides Park Jones / Pirson relative-permeability & water-cut screening utilities (`estimate_krw`, `estimate_kro`, `estimate_wor`, `estimate_wc`) for scripting workflows.

    * **Buckles-First $S_{\text{wirr}}$ Hierarchy, Basis Alignment & Physical Guards:**
      Defaults to **Buckles BVW** ($S_{\text{wirr}}(z) = \text{clip}(\text{BVW}_{\text{irr}}/\phi(z))$), with inline irreducibility, `TVDSS`/`TVD` transition-zone, and water-bearing (`Sw > swPayCutoff`) QC diagnostics, automatic `PHIE` $\leftrightarrow$ `PHIT` basis alignment (`convert_swirr_basis`), physical clay-bound water floor ($S_{\text{wirr},t} \ge S_{wb} = 1 - \phi_e/\phi_t$), and optional `SWIRR_BUCKLES` emission for Bulk Volumes free-water display. Promotes independent measured NMR or core-calibrated SCAL `SWIRR` curves when present (with a circularity guard against `PERM`-driven `SWIRR`) and keeps `Constant` (with SCAL presets) as the wet-well fallback. Collinearity-safe $\log_{10}$ core calibration (`calibrate_empirical_permeability`) holds $c$ fixed when $\log\phi$ and $\log S_{\text{wirr}}$ are collinear ($|r| \ge 0.95$).

    * **Thomas-Stieber Thin-Bed, Carbonate Vug Guard & Physical Clamping:**
      When Thomas-Stieber curves (`PHIT_SAND`, `VSH_LAM`, `VSH_DIS`) are present, evaluates clean sand-lamina permeability $k_{\text{sand}}(\phi_{t,\text{sand}}, V_{\text{sh,dis}})$ and scales horizontal thin-bed permeability by net sand fraction:

        $$
        k_h = (1 - V_{\text{sh,lam}}) \cdot k_{\text{sand}}
        $$

        For carbonates with separate-vug porosity (`PHI_VUG`), optionally evaluates matrix permeability on $\max(\phi - \phi_{\text{vug}}, 0)$ with an applicability notice. Configurable physical bounds (`perm_min`, `perm_max`) prevent extreme outliers, and flagged coal beds (`COAL_FLAG` or `VCOAL >= 0.5`) and non-porous intervals ($\phi_t \le 0$) are clamped to $0.001\,\text{mD}$.

* **DST / Perf $kh$ Calibration — Single & Commingled Intervals (`quick_pp.dst_calibration`):**
  Groups selective-perforation rows sharing a non-empty test `name` (`group_perf_tests`, `compare_test_group`, `compare_tests`) and compares each logical DST against log $kh = \sum k\,\Delta z$ (mD·m, arithmetic sum for flow parallel to bedding) across the boolean union of perforated intervals (excluding unperforated interbeds and never double-counting overlaps). Integrates over true vertical depth step $\Delta z_{\text{TVD}}$ when a valid non-horizontal survey `TVD` is available (`thickness_basis = 'TVD'`, reporting `tvd_md_ratio`), falling back to MD otherwise, using basis-aware net samples (`build_net_mask`, including Step 4 `SWT`/`SWE` net-pay cutoff) when cutoffs are set and gross otherwise. The test $kh$ is taken in order of reliability: reported $kh$, then $k \cdot h$, then an oil-only pseudo-steady-state screening estimate:

    $$
    kh\,[\text{mD·ft}] = \frac{q\,\mu\,B\,\left(\ln(r_e/r_w) - 0.75 + s\right)}{0.00708\,(\bar{p} - p_{wf})}
    $$

    Each test returns the ratio, $\log_{10}$ residual, multiplier, per-interval `kh_share` for commingled perfs, and QC warnings when test and log $kh$ differ by more than half a log cycle or when repeated group attributes conflict. DST comparison runs live against either active working `PERM` or saved `PERM` without requiring a prior save. Tests marked `EXCLUDED`, `INVALID` or `FAILED`, or with fewer than 3 `PERM` samples, are not used. The multiplier is a calibration aid for dynamic-model $kh$ reconciliation, and `PERM` is not changed.

* **Input Curves:** `PHIT`, `PHIE`, `VCLAY`, `VSILT` (or `VSHALE` fallback), Step 4 `SWT`/`SWE` & `GAS_FLAG`/`FLUID_TYPE`, `SWIRR` / Buckles `BVW_irr`, optional `PHI_VUG`, `PHIT_SAND`, `VSH_LAM`, `VSH_DIS`, Core `CPERM`, Perf/DST table  
* **Output Curves:** `PERM` (mD), optional `SWIRR_BUCKLES`, Core calibration metrics ($\log_{10}\text{RMSE}$, $\log_{10}\text{MAE}$, Factor Error $10^{\text{RMSE}}$, $R^2$), per-test DST $kh$ comparison (`PERM_DST`)
* **Method Deep-Dive (Tier 2):** [Single-Well Permeability, $S_{\text{wirr}}$ Sources & DST $kh$ Calibration](methods/permeability_and_dst.md)

* **Permeability comparison:** Run Permeability, then select **Permeability Composite vs Depth (+ Vsh, Φ, Swirr, Core)** from the Crossplot dropdown to overlay Choo, Kozeny-Carman, Timur, Tixier, Coates-Dumanoir, Morris-Biggs, and Modified Morris-Biggs curves against `CPERM` on a logarithmic permeability axis (fixed at 0.1–100,000 mD). The first track shows `VSHALE` (clay plus silt for the SSC model), matching the saturation comparison plot. Use the mouse wheel to zoom depth. Toggle methods and use the emphasized active method as a reference. The comparison uses the current model parameters, porosity and lithology inputs, including Thomas-Stieber inputs when enabled, without changing working or saved `PERM`. Only positive values are displayed or included in the matched-core metrics. RMSE and bias are in $\log_{10}$ permeability units; bias is $\log_{10}(\text{PERM}) - \log_{10}(\text{CPERM})$. Coal and badhole samples are excluded from metrics. Core is matched to the nearest log sample within 0.5 m, with markers at matched log depths. Depth and zone filters apply; brushed calculation selections are not supported.

---

### Step 6: Reservoir Summary & Log Blocking (`InspectorResSum`) {#sw-step-6-ressum}

* **Objective:** Apply petrophysical cutoffs (including optional permeability cutoffs) and empirical cutoff sensitivity analysis to delineate Net Rock, Net Reservoir, and Net Pay, compute thickness- and pore-volume-weighted zonal averages, quantify stochastic log uncertainty, and upscale fine logs onto cellular simulation grids.

* **Technical Foundation (`quick_pp.ressum` & `quick_pp.upscaling`):**

    * **Rock, Reservoir & Pay Interval Flagging (`flag_interval`) — Project Basis (`PHIT`/`SWT` Default, or `PHIE`/`SWE`):**
      Evaluates shale volume (`VCLAY` or `VSHALE`), active-basis porosity (`PHIT` default, or `PHIE`), active-basis water saturation (`SWT` default, or `SWE`), and permeability (`PERM_TRANS` when present, otherwise `PERM`) with strict basis pairing (never mixing `PHIE` with `SWT` or `PHIT` with `SWE`):

        $$
        F_{\text{rock}} = \mathbb{I}\left(V_{\text{sh}} \le V_{\text{sh,cut}}\right), \qquad F_{\text{res}} = F_{\text{rock}} \;\land\; \mathbb{I}\left(\phi \ge \phi_{\text{cut}}\right) \;\land\; \mathbb{I}\left(k \ge k_{\text{cut}} \text{ if enabled}\right)
        $$

        $$
        F_{\text{pay}} = F_{\text{res}} \;\land\; \mathbb{I}\left(S_w \le S_{w,\text{cut}}\right)
        $$

    * **Empirical Cutoff Sensitivity Analysis (`cutoffs_analysis`):**
      Sweeps candidate $V_{\text{sh}}$, $\phi$, and $S_w$ cutoffs on the active basis (`PHIT`/`SWT` or `PHIE`/`SWE`) against cumulative Hydrocarbon Pore Volume ($\text{HCPV}$) and Net Pay thickness to identify inflection knees at a target HCPV recovery percentile (default 95%).

    * **Thickness- and Pore-Volume-Weighted Zonal Integration (`calc_reservoir_summary`):**
      Integrates gross and net intervals on a true vertical depth / thickness (`TVD`/`TVT`) basis (with step-thickness capping $\le 1.5 \times \text{median step}$ so depth gaps are never interpolated across):

        $$
        H_{\text{gross}} = \sum_{i \in \text{Zone}} h_i, \qquad H_{\text{net}} = \sum_{i \in \text{Pay}} h_i, \qquad \text{NTG} = \frac{H_{\text{net}}}{H_{\text{gross}}}
        $$

        $$
        \overline{\phi} = \frac{\sum_{i \in \text{Pay}} \phi_i h_i}{H_{\text{net}}}, \qquad \overline{S_w} = \frac{\sum_{i \in \text{Pay}} S_{w,i} \phi_i h_i}{\sum_{i \in \text{Pay}} \phi_i h_i}, \qquad \overline{\text{BVHC}} = \frac{\sum_{i \in \text{Pay}} \phi_i (1 - S_{w,i}) h_i}{H_{\text{net}}}
        $$

    * **Cardwell-Parsons Directional Log Blocking & Upscaling (`upscale_logs`):**
      Upscales fine-scale logs onto fixed cell thicknesses or geological zones using thickness-weighted arithmetic averaging ($\phi, V_{\text{sh}}, \text{NTG}$), pore-volume-weighted saturation averaging ($\overline{S_w}$, strictly conserving $\text{BVHC}$), majority-vote discrete rock-type upscaling, and Cardwell-Parsons (1945) permeability laws:

        $$
        \bar{k}_{\text{arith}} = \frac{\sum h_i k_i}{\sum h_i} \;(\omega=1), \qquad \bar{k}_{\text{geom}} = \exp\!\left(\frac{\sum h_i \ln k_i}{\sum h_i}\right) \;(\omega \to 0), \qquad \bar{k}_{\text{harm}} = \frac{\sum h_i}{\sum h_i / k_i} \;(\omega=-1)
        $$

        $$
        \bar{k}_{\omega} = \left( \frac{\sum h_i k_i^{\omega}}{\sum h_i} \right)^{1/\omega} \quad (\omega \in [-1, 1]), \qquad \frac{k_v}{k_h} = \frac{\bar{k}_{\text{harm}}}{\bar{k}_{\text{arith}}}
        $$

    * **Base-Anchored Stochastic Single-Well Monte Carlo Uncertainty (`run_cpi_uncertainty`, `calc_stochastic_reservoir_summary`):**
      Perturbs porosity and saturation around the evaluated deterministic base curves using input log uncertainties (including per-sample `*_SIGMA` from Step 2 environmental corrections when present) across $N$ realizations to produce P10/P50/P90 curves (`PHIT_P10..P90`, `SW_P10..P90`, `BVHC_P10..P90`) and probabilistic zonal summaries.

* **Input Data:** `VCLAY`/`VSHALE`, `PHIT`/`SWT` (default) or `PHIE`/`SWE`, `PERM_TRANS`/`PERM`, `FLUID_TYPE`, Stratigraphic `ZONES`  
* **Output Data:** `RES_FLAG`, `PAY_FLAG`, Zonal rollup table, Cutoff sensitivity curves, Blocked cellular & step-profile logs, Stochastic P10/P50/P90 CPI bands
* **Method Deep-Dive (Tier 2):** [Reservoir Summary, Cutoff Sensitivity, Log Blocking & Stochastic Uncertainty](methods/ressum_upscaling_and_volumetrics.md)

---

### Step 7: Well CPI Report & Dossier Generation (`InspectorReport`) {#sw-step-7-report}

* **Objective:** Assemble all continuous single-well evaluations, borehole environmental & radial invasion QC audits, crossplots, core calibration metrics, cutoffs, zonal summaries, and subsurface gate checks into a publishable Single-Well CPI Dossier (`SINGLE_WELL_CPI`) in Markdown, interactive preview, and print-ready A4 PDF.

* **Key Capabilities:**
  * **Borehole QC & Invasion Audit Integration:** Automatically tabulates mud-program Hole Sections, bad-hole percentages, per-sensor environmental correction deltas, `*_SIGMA` uncertainty, `*_QC_CONF` sensor reliability, documented assumptions, and radial invasion ($R_{xo}/R_t$ vs. $R_{mf}/R_w$) movable-hydrocarbon statistics alongside high-DPI QC plots.
  * **Pre-Render Subsurface Gate-Check Audit (`CHK-01`+):** Executes automated QA/QC verification gates across borehole conditioning, depth alignment, core parity, saturation physics, and uncertainty propagation, flagging anomalies with severity ratings and required handover remediation actions.
  * **Customizable Sections & Export:** Supports per-section petrophysicist notes, optional AI narrative synthesis, high-DPI composite CPI plots, and paginated A4 PDF compilation.
* **Method Deep-Dive (Tier 2):** [Automated Subsurface Gate Checks (`CHK-01`–`CHK-13`) & Report Presets](methods/gate_checks_and_deliverables.md#method-report-gate-checks)

---

## 3. Standalone Lab Module: Core & Pc Prep (`InspectorScal`) {#sw-standalone-core-pc}

> [!NOTE]
> **Architecture Note:** Dynamic multiphase **Relative Permeability modeling and ECLIPSE `SWOF` deck generation are consolidated into the Multi-Well Space** ([MultiWellSwirr](multi_well.md#mw-standalone-scal-relperm)), where rock-type partitioned $S_{\text{wirr}}$ fits and Corey/LET functions are calibrated consistently across the field. The Single-Well `InspectorScal` module serves as the **dedicated laboratory conditioning workbench** for core depth alignment, stress/Klinkenberg corrections, lab capillary pressure scaling, and core grain-density ($\rho_{ma}$) calibration.

* **Objective:** Condition Routine Core Analysis ($\text{RCA}$) ground-truth samples, apply overburden stress and gas slippage corrections, scale laboratory MICP / porous plate / centrifuge capillary pressure measurements to in-situ reservoir conditions, and calibrate multi-log matrix density trends.

* **Technical Foundation:**

    * **Interactive Core-to-Log Dynamic Depth Shifting:**
      Aligns core plugs ($\phi_{\text{core}}, k_{\text{core}}$) to wireline logs ($\rho_b, \text{GR}$) in one of two modes:

        * **`affine`:** a constant shift $\delta$ plus an optional stretch about a pivot depth, applied to all plugs or the active zone only.
        * **`tie-points`:** interactive (core depth, log depth) pairs define a piece-wise linear warp $\Delta z(\text{MD})$. Each segment reports its stretch factor, and inverted or duplicate-core-depth segments are flagged.

        $$
        \text{MD}_{\text{shifted}} = \text{MD}_{\text{core}} + \Delta z(\text{MD})
        $$

        A lag correlogram (RMSE of porosity and $\log_{10}k$, and CCC against the log) guides the shift. Parity statistics use $\text{RMSE}$, unbiased RMSE, bias, $R^2$ (Nash-Sutcliffe efficiency against the 1:1 line), Lin's concordance (CCC) and Pearson $r$. Permeability is floored at $10^{-3}$ mD before the log, and a narrow core range (porosity std $< 0.02$, $\log_{10}k$ std $< 0.5$) is flagged because $R^2$ is unreliable there.

    * **Overburden Confining Stress Corrections:**
      Converts ambient laboratory porosity ($\phi_{\text{amb}}$) and permeability ($k_{\text{amb}}$) to effective reservoir confining stress $\sigma_{\text{net}}$:

        $$
        \phi_{\text{res}} = \phi_{\text{amb}} \cdot (1 - C_\phi \cdot \sigma_{\text{net}}), \qquad k_{\text{res}} = k_{\text{amb}} \cdot \exp(-C_k \cdot \sigma_{\text{net}})
        $$

        **Log-derived option:** Integrates bulk density over positive-down TVD to calculate vertical stress (`SV_EST`), estimates pore pressure (`PP_EST`) from a user-selected gradient, computes dynamic Poisson's ratio (`NU_DYN`) from `DTC`/`DTS` when available, and derives mean effective confining stress (`NCS_EST`).

    * **Klinkenberg Gas Slippage Correction:**
      Corrects air permeability ($k_{\text{air}}$) to equivalent liquid permeability ($k_{\infty}$) using either the Jones or Heithaus formulation:

        $$
        k_{\infty} = \frac{k_{\text{air}}}{1 + \frac{b_K}{P_{\text{mean}}}}
        $$

    * **Lab-to-Reservoir Capillary Pressure ($P_c$) Scaling:**
      Rescales laboratory air-mercury, air-brine, or oil-water capillary pressures ($P_{c,\text{lab}}$) to reservoir fluid conditions ($P_{c,\text{res}}$) using explicit lab fluid-system interfacial tension and contact angle without hardcoded pressure-threshold assumptions:

        $$
        P_{c,\text{res}} = P_{c,\text{lab}} \cdot \frac{(\sigma \cos\theta)_{\text{res}}}{(\sigma \cos\theta)_{\text{lab}}}
        $$

    * **Core-Calibrated Grain / Matrix Density ($\rho_{ma}$) Correlation:**
      Calibrates a project-wide matrix density trend from core grain density (`CGD`) that overrides the mineral-model $\rho_{ma}$ in Step 3 density porosity and persists `RHOM`. Supports a single anchored gamma driver:

        $$
        \rho_{ma}(z) = \rho_{ma,\text{clean}} + k \cdot \left(\text{driver}(z) - \text{driver}_{\text{clean}}\right)
        $$

        or the default **multi-log ridge / Huber IRLS regression** across `GR`/`CGR`/`SGR`, `RHOB`, `NPHI`, Burke's `M_LITH`/`N_LITH`, and acoustic impedance `AI`:

        $$
        \rho_{ma}(z) = b_0 + \sum_j \beta_j \frac{\text{log}_j(z) - c_j}{s_j}
        $$

        reporting $R^2$, RMSE, per-driver VIF collinearity, Breusch-Pagan heteroscedasticity, IQR swing weightage, and native-unit slopes.

* **Input Data:** Core plugs table (`DEPTH`, `CPORE`, `CPERM`, `CGRAIN_DENSITY`), Overburden stress parameters, Lab/Reservoir IFT and contact angles, driver logs (`GR`, `CGR`, `SGR`, `RHOB`, `NPHI`, `M_LITH`, `N_LITH`, `AI`)  
* **Output Data:** `CPOR_SHIFTED`, `CPERM_SHIFTED`, `SV_EST`, `PP_EST`, `NU_DYN`, `NCS_EST`, Stress/Klinkenberg-corrected core properties, Scaled $P_c$ curves, Project-scoped grain-density correlation (`RHOM`)
* **Method Deep-Dive (Tier 2):** [Core Depth Shifting, Overburden/Klinkenberg, Grain Density & Auto-Facies](methods/core_prep_and_scal.md)

---

## 4. Standalone Module: Source Rock & Total Organic Carbon (TOC) (`InspectorToc`) {#sw-standalone-source-rock}

* **Objective:** Identify organic-rich source rock intervals, model thermal maturity, and quantify continuous Total Organic Carbon ($\text{TOC}$, in wt%) profiles from wireline resistivity and porosity logs calibrated against core pyrolysis geochemical data.

* **Technical Foundation:**

    * **Passey et al. (1990) $\Delta\log R$ Technique:**
      Overlays a scaled porosity log ($\Delta t$, $\rho_b$, or $\phi_N$) on deep resistivity ($R_t$) such that one logarithmic resistivity decade corresponds to $50\,\mu\text{s/ft}$ sonic transit time ($0.02$), $-0.25\,\text{g/cm}^3$ ($-2.5$ scaling) bulk density, or $0.25\,\text{v/v}$ ($+4.0$ scaling) neutron porosity:

        $$
        \Delta\log R = \log_{10}(R_t / R_{\text{baseline}}) + \text{coeff} \cdot (\phi_{\text{log}} - \phi_{\text{baseline}})
        $$

        where $R_{\text{baseline}}$ and $\phi_{\text{baseline}}$ represent lean, water-saturated non-source shale (selectable manually or via auto-detection).

    * **Hood et al. (1975) Level of Organic Metamorphism (LOM) & Continuous TOC:**

        $$
        \text{LOM} = 10.59 + 4.54 \cdot \ln(R_o), \qquad \text{TOC} = \Delta\log R \cdot 10^{\left(2.297 - 0.1688 \cdot \text{LOM}\right)} + \text{TOC}_{\text{baseline}}
        $$

        Negative $\Delta\log R$ separations in non-source rocks are clamped to $\text{TOC}_{\text{baseline}}$ (default 0.8 wt%) when `clamp_negative=True`.

    * **Core Geochemical Calibration (`calibrate_toc_to_core`):**
      Regresses measured core TOC (`CTOC`) against log-derived $\Delta\log R$ ($\text{TOC}_{\text{core}} = a \cdot \Delta\log R + b$), deriving implied maturity $\text{LOM}_{\text{implied}} = (2.297 - \log_{10} a) / 0.1688$.

    * **Composite Log & Crossplot Diagnostics:**
      Track 2 overlays $R_t$ and porosity-equivalent resistivity $R_{\text{poro}}$ ($0.2\text{–}2000\,\Omega\cdot\text{m}$); Track 4 displays `TOC` (0–10 wt%) with source-rock shading (`TOC >= 2.0 wt%`), paired with right-pane $\Delta\log R$ vs. core calibration crossplots.

* **Input Data:** `RT`, Porosity Log (`DT`, `RHOB`, or `NPHI`), $R_{\text{baseline}}$, $\phi_{\text{baseline}}$, $R_o$ (%) or LOM, $\text{TOC}_{\text{baseline}}$, optional Core TOC (`CTOC`)  
* **Output Data:** `DELTA_LOG_R`, `TOC`, `TOC_PASSEY`, `TOC_SHALE_FLAG`
