# Master Technical Audit & Harmonized Implementation Plan: `quick_pp`

**Target Repository:** `imranfadhil/quick_pp` (`quick_pp-improve_perm` branch)  
**Scope:** Harmonization of Prior Audits (Audit A & Audit B) + Full Deep-Dive Audit of the 10 Uncovered Production Subsystems + Master Engineering Roadmap  
**Standards Baseline:** SPWLA / CWLS LAS 2.0 & 3.0, Energistics UoM, API RP 40 (Core), SPE-PRMS 2018, OSDU WellLog Lineage, and RFC 7807 / RFC 8259 API Contracts.

---

## Executive Summary

`quick_pp` has grown into a comprehensive subsurface evaluation and Field Development Planning (FDP) platform spanning classical deterministic petrophysics, multi-mineral optimization, borehole conditioning, core-log integration, Formation Pressure Testing (FPT), SCAL/dynamic simulation deck generation, Physics-Informed Machine Learning (PIML) with conformal prediction, an MCP AI Assistant, and a rich reactive Svelte 5 Canvas Workbench.

Cross-checking **Audit A** (*End-to-End Petrophysical & Full-Stack Architectural Audit*) and **Audit B** (*Calculation Audit: Gaps and Refactoring Priorities*) against the live repository revealed three critical truths:
1. **Phase 0 Physics Fixes Are Already Merged:** Many point-level equations flagged in Audit B (Hill-Shirley-Klein $Q_v$ normality, Juhasz $B(T, R_w)$, Simandoux variants, NMR 2D axis summing, Schmoker fractional units, Archie `a`/`m`/`n` exposure, and `quick_pp.basis` cutoff enforcement) have already been fixed in this branch and should be removed from active rework.
2. **Architectural & Contract Drift Remain Open:** Split frontend/backend computation ownership (R1 leaks in TVD trajectory, $HI_{hc}$, and geothermal gradients), `NaN`/`null` coercion hazards, mutable parameter overwrites without `CalcRun` database lineage or downstream `STALE` DAG invalidation, and massive monolith files (`workspace.py` at 1.58 MB, `CrossplotCanvas.svelte` at 613 KB) remain primary production risks.
3. **55% of the Codebase Was Previously Unaudited:** Ten critical subsystems—including the Workbench Canvases, MCP AI Server, Badhole Reconstruction/Deconvolution, SCAL/Simulator Decks, FPT/Fluid Contacts, Core Alignment, Multi-Mineral/Thin-Bed Solvers, Upscaling/DST, Rock Physics/Geomechanics/TOC, and ML Leakage/Multi-Tenant Auth—require targeted scientific and software guardrails to ensure end-to-end compliance.

---

## Part 1: Harmonized Baseline (Reconciling Audit A & Audit B)

### 1.1 Completed Items (Verified in `quick_pp-improve_perm` — Do Not Duplicate)
* **Hill-Shirley-Klein $Q_v$ Normality:** `saturation.py::estimate_qv_hill` converts `ppm` to normality (`eq/L`) via `nacl_ppm_to_normality`.
* **Waxman-Smits $B(T, R_w)$ & $Q_v$ Warnings:** `waxman_smits_saturation` accepts `temp_c`, defaults to Juhasz (1981) `estimate_b_waxman_smits`, and warns when falling back to 25 °C $B$ or default `Qv = 0.3`.
* **Simandoux Variants:** `simandoux_saturation` implements `"original"` (1963), `"bardon_pied"` (1969), and `"modified"` variants with literature citations.
* **Non-Linear $V_{sh}$ Clamping:** `gr_index`, Clavier, Steiber, and Larionov transforms already clamp $I_{GR} \in [0, 1]$ while preserving `NaN`.
* **NMR 2D Summing, Schmoker Fraction, & Cutoff Basis:** `nmr_porosity` sums along `axis=-1` with `nmr_bin_porosities` (`MPHI`/`CBW`/`BVI`/`FFI`); `porosity_trend` returns fractional `v/v`; `ressum.py::flag_interval` enforces `quick_pp.basis` matching.
* **SHF & Rmf Extensions:** Brooks-Corey, Thomeer, and Lambda saturation-height models plus Overton-Lipson $R_{mf}$ salinity estimation are present and tested.

### 1.2 Harmonized Architectural Decisions Across Audit A & Audit B

| Domain | Harmonized Standard | Rationale |
|---|---|---|
| **Frontend vs. Backend Math Ownership** | **Enforce R1 / R2 / R3 Contract + Shared JSON Golden Vectors.** Backend exclusively computes **R1** (any saved curve, persisted parameter, TVD, $HI_{hc}$, deliverables). Frontend keeps **R2** (60 fps interactive slider/overlay previews) locked to Python via shared `tests/golden/*.json` vectors tested in both `pytest` and Node CI. | Eliminates network lag on interactive Pickett/Hingle/water-leg sliders while guaranteeing zero numerical drift on save. |
| **Invalid vs. Tight-Rock Saturation** | **Strict Tri-State Semantics:** (1) Missing/non-physical log inputs $\rightarrow$ `NaN` (never `0.0` via `_safe_float` or `1.0` via `np.ones`); (2) Valid tight rock ($\phi \le 10^{-4}$ with finite $R_t$) $\rightarrow$ `FLAG_TIGHT = 1`, `PHIE = 0.0`, `SW_UNCLIPPED = NaN`, `SW = 1.0` (optional volumetric convention); (3) Persist `SW_UNCLIPPED` alongside `SW` $[0, 1]$. | Prevents missing log intervals from turning into fake water zones while preserving `SW > 1.0` wet-sand diagnostics for $R_w$ / $m$ QA/QC. |
| **Provenance, Storage & Lineage** | **Hybrid Relational Audit + Columnar Curve Storage + Dependency DAG.** Store immutable `CalcRun` and append-only `ParameterSet` records in SQLite/PostgreSQL, emit self-describing calculation JSON envelopes, track upstream-to-downstream curve dependencies via a **Lineage DAG (`STALE` flags)**, and store bulk float arrays in **Apache Parquet**. | Combines regulatory/PRMS database auditability ("who ran what, when, with which parameter source") with `<5 ms` multi-well curve I/O and automatic stale-curve detection. |
| **Units & Ingestion Gatekeeper** | **Energistics UoM Registry + Deterministic Boundary Conversion + Gap-Capped `DZ_CELL`.** Convert LAS/DLIS/CSV inputs to canonical internal units (`m`, `v/v`, `g/cm3`, `ohm.m`, `mD`, `degC`, `psi`) on ingest using explicit header mapping (never max-value heuristics), sweep multi-vendor null sentinels, and cap sample thickness `DZ_CELL` across unlogged run gaps. | Prevents $3.28084\times$ metric/imperial thickness corruption in multi-well volumetrics and $100\times$ porosity/permeability scaling errors. |

---

## Part 2: Deep-Dive Audit of the 10 Uncovered Subsystems

### Subsystem 1: Workbench Canvas, Client QC Engines & Svelte State Monoliths
* **Target Files:** `CrossplotCanvas.svelte` (612.9 KB), `LogTrackCanvas.svelte` (344.4 KB), `projectData.svelte.ts` (221.0 KB), `wellData.svelte.ts` (214.9 KB), `fpt.svelte.ts` (76.1 KB), `workbench.svelte.ts` (74.9 KB), `hcCorrQc.ts` (103.2 KB), `rhobReconQc.ts` (92.6 KB), `envCorrQc.ts` (67.4 KB), `wellPlotExport.ts` (57.6 KB), `bulkVolumesQc.ts` (43.8 KB), `zoneFilter.ts` (40.0 KB), `manualOverrides.ts` (7.8 KB), and `frontend/tests/*.test.mjs` (44 test files).
* **Findings & Technical Risks:**
  1. **Orphaned Frontend Test Suite:** `quick_pp/app/frontend/tests/` already contains 44 `.test.mjs` test suites, yet `package.json` defines no `"test"` script and `.github/workflows/ci.yml` never executes them. Regressions in client-side math modules (`hcCorrQc.ts`, `rhobReconQc.ts`, `envCorrQc.ts`) can merge silently.
  2. **Un-audited Interval Overrides (`manualOverrides.ts`):** Users can apply depth-interval curve splices or constant/multiplier overrides in the workbench. If manual overrides mutate curve arrays in `wellData.svelte.ts` and persist via `saveModuleComputed` without writing an explicit `source_type = "manual_override"` record (with analyst rationale, depth range, and pre-override SHA-256 hash), raw vs. interpreted auditability is broken.
  3. **JavaScript `null` Coercion & Canvas Decimation:** In `CrossplotCanvas.svelte` and `LogTrackCanvas.svelte`, high-density logs (e.g., 2-inch image/LWD curves across 3,000 m) risk thin-bed pay erasure if stride-decimated, false straight lines across unlogged casing gaps if `null` breaks are bridged, and `Number(null) === 0` coercion inside client-side histogram/regression filters (`zoneFilter.ts`, `bulkVolumesQc.ts`).
  4. **Monolithic Reactive Blast Radius:** Keeping 215+ KB of deeply nested state inside `wellData.svelte.ts` and `projectData.svelte.ts` couples UI layout state (zoom, active tab, cursor depth) with domain data arrays, causing redundant reactive recalculations across 600 KB canvas components.
* **Remediations:**
  * Wire `node --test tests/*.test.mjs` (or Vitest) into `package.json` and GitHub Actions CI immediately.
  * Require every action in `manualOverrides.ts` to capture `{user_id, md_top, md_bottom, operation, reason_comment, prior_curve_hash}` and persist as a dedicated `CalcRun` (`method="manual_interval_override"`).
  * Enforce depth-bucketed **Min-Max / LTTB decimation** (preserving local extrema and exact `null` gap boundaries) in `LogTrackCanvas.svelte` and strict `Number.isFinite(v)` guards in all `.ts` QC modules.

---

### Subsystem 2: MCP Server & AI Petrophysical Assistant
* **Target Files:** `quick_pp/app/backend/mcp_server.py` (71.0 KB), `quick_pp/app/backend/services/chat.py` (59.8 KB), `PetrophysicalAssistantDrawer.svelte` (35.8 KB).
* **Findings & Technical Risks:**
  1. **Dual Execution Path & Schema Drift:** `mcp_server.py` defines tool wrappers that invoke core Python calculations and mutate workspace state directly. Because MCP tool parameter signatures and default values are maintained separately from FastAPI Pydantic schemas (`app/backend/schemas/*.py`), invoking a saturation or porosity evaluation via the AI Assistant can apply different parameter defaults or skip validation bounds compared to the Svelte Inspector.
  2. **Unlogged Agentic Mutations (Shadow Edits):** In an auditable FDP workflow (SPE-PRMS / corporate peer review), any curve or parameter modified by an LLM agent/MCP tool **must** be distinguishable from human analyst edits. Currently, agent-triggered mutations do not stamp `actor_type="ai_assistant"` or record the prompt/tool-call trace in `AuditLog` / `CalcRun`.
  3. **Prompt/Tool Safety & Authorization:** `services/chat.py` and `mcp_server.py` must enforce identical `ProjectMember` RBAC permissions and `demo_guard` read-only/quota locks as standard REST endpoints so an AI tool call cannot overwrite locked project baselines or cross tenant boundaries.
* **Remediations:**
  * Refactor `mcp_server.py` tools to call the **exact same stateless `domain_services` and Pydantic input schemas** used by the FastAPI routers (zero duplicated default literals).
  * Add `triggered_by: Literal["ui", "api", "cli", "mcp_agent"]` and `agent_tool_call_id` to `CalcRun`. Require human confirmation ("Apply Preview to Well") in `PetrophysicalAssistantDrawer.svelte` before persisting R1 curve writes.

---

### Subsystem 3: Borehole Corrections, Badhole Reconstruction & Vertical Deconvolution
* **Target Files:** `quick_pp/qaqc.py` (315.9 KB), `borehole_corrections.py` (80.1 KB), `conditioning.py` (52.0 KB), `imputation.py` (40.3 KB), `environment.py` (25.2 KB), `services/qaqc.py` (15.6 KB).
* **Findings & Technical Risks:**
  1. **Out-of-Distribution (OOD) Extrapolation in Badhole Reconstruction (`qaqc.py`, `imputation.py`):** Multivariate Ridge/ML reconstruction of washed-out `RHOB`, `NPHI`, and `DTC` trains on `FLAG_BADHOLE == 0` intervals and predicts across `FLAG_BADHOLE == 1`. When washouts occur preferentially in specific lithologies (e.g.,ductile shales, coals, or unconsolidated pay sands not well-represented in the clean-hole training set), linear/Ridge models extrapolate unphysical densities (e.g., $\rho_b < 1.7\text{ g/cm}^3$ or $> 2.95\text{ g/cm}^3$). While OOD counters exist, silent unclipped splices corrupt downstream porosity.
  2. **Feather-Splicing Provenance Mask (`anchor_and_splice_curve`):** Blending reconstructed curves into raw curves across transition shoulders modifies samples *outside* the strict binary `FLAG_BADHOLE` mask. Without an explicit sample-by-sample `CURVE_SOURCE_FLAG` (`0 = raw`, `1 = env_corrected`, `2 = feather_blended`, `3 = reconstructed`), auditors cannot tell which pay samples are measured vs. synthetic.
  3. **1D Vertical Deconvolution Ringing & Bed-Boundary Artifacts (`conditioning.py`):** Constrained regularized deconvolution sharpens thin-bed `RT` or `RHOB` responses, but high regularization sensitivity near sharp high-contrast boundaries (e.g., anhydrite/carbonate stringers or casing shoes) can induce Gibbs ringing (oscillatory negative resistivity spikes or artificial high-porosity halos) and fails if depth step $\Delta z$ is irregular across spliced runs.
  4. **Vendor Chartbook Applicability Limits (`borehole_corrections.py`):** Generic environmental corrections (mud weight, caliper, salinity, temperature, standoff) are parameterized approximations of Schlumberger/Halliburton/Baker Hughes tool-specific chartbooks. Applying generic corrections outside valid borehole diameter/mud-type envelopes (e.g., barite-weighted OBM vs. KCl WBM on photoelectric factor $PEF$ or thermal neutron `NPHI`) introduces systematic bias.
* **Remediations:**
  * Enforce physical mineralogical/fluid bounding boxes on all reconstructed and deconvolved outputs (`RHOB` $\in [1.05, 3.05]\text{ g/cm}^3$, `NPHI` $\in [-0.05, 0.75]\text{ v/v}$, `RT` $> 0$), emit a `*_RECON_UNCERTAINTY` curve, and persist an integer `*_PROVENANCE_MASK` curve.
  * Require uniform depth resampling checks prior to `conditioning.py` FFT/Toeplitz deconvolution operators, and enforce mass/conductivity conservation ($\int \sigma_{\text{deconv}} dz \approx \int \sigma_{\text{raw}} dz$ over sliding windows).
  * Tag `borehole_corrections.py` methods explicitly as `"generic_chartbook_approx"` unless vendor tool code is specified, clamping inputs to published chart validity ranges (and warning when `PEF` is used in barite mud where $Ba$ atomic number $Z=56$ invalidates lithology $PEF$).

---

### Subsystem 4: SCAL, Dynamic Simulation Decks & FDP Handover Packages
* **Target Files:** `quick_pp/scal.py` (164.8 KB), `services/scal.py` (65.6 KB), `handover.py` (204.2 KB), `deliverables/dynamic_model.py` (87.5 KB), `deliverables/uncertainty_matrix.py` (88.8 KB), `deliverables/static_model.py` (53.7 KB), `deliverables/validators.py` (48.3 KB), `deliverables/resource_assessment.py` (41.3 KB), `deliverables/formats/{eclipse.py, cmg.py, petrel.py, excel.py}`.
* **Findings & Technical Risks:**
  1. **Simulator Deck Fatal Load Errors (`eclipse.py`, `cmg.py`):** Commercial reservoir simulators (Eclipse/Intersect, CMG IMEX/GEM, OPM Flow, tNavigator) enforce unforgiving tabular invariants on `SWOF`, `SGOF`, `SWFN`, `SGFN`, and `JFUNC` keywords:
     * Saturation column ($S_w$ or $S_g$) must be **strictly monotonically increasing** (no duplicate saturation rows after rounding to 4–6 decimal places!).
     * Relative permeabilities ($k_{rw}, k_{row}, k_{rg}, k_{rog}$) must be bounded in $[0.0, 1.0]$ and strictly monotonic ($k_{rw}$ non-decreasing, $k_{row}$ non-increasing).
     * Capillary pressure ($P_{cow}$) in `SWOF` must be **monotonically non-increasing** with increasing $S_w$ ($\frac{dP_c}{dS_w} \le 0$). Rounding small tail values can accidentally produce slight upward ticks or duplicate $S_w$ keys that crash simulator initialization.
  2. **Three-Phase Consistency & Endpoint Scaling (`ENDSCALE` / Hysteresis):** Connate water ($S_{wc}$), critical water ($S_{wcr}$), residual oil to water ($S_{orw}$), residual oil to gas ($S_{org}$), and critical gas ($S_{gc}$) must satisfy $0 < S_{wc} \le S_{wcr} < 1 - S_{orw}$ and $S_{wc} + S_{org} + S_{gc} < 1.0$ across every Rock Type (`SATNUM`) and uncertainty realization (`Low`/`Mid`/`High`). Furthermore, Land's trapping constant $C$ in imbibition hysteresis must guarantee trapped non-wetting saturation never exceeds $1 - S_{wc}$.
  3. **Interfacial Tension ($\sigma \cos \theta$) & Lab-to-Reservoir Unit Conversion:** Converting laboratory air-mercury or air-brine $P_c$ to reservoir hydrocarbon-brine $P_c$ and Leverett $J$-function requires explicit tracking of dyne/cm (= mN/m), psi vs. bar, and mD vs. $\mu\text{m}^2$. Mixing psi and bar in `JFUNC` alters transition zone thickness by $14.5038\times$.
* **Remediations:**
  * Build a hard **Pre-Export Deck Compiler Gate** inside `deliverables/validators.py` that parses generated `SWOF`/`SGOF` tables *post-string-formatting* (checking rounded ASCII floats, not just pre-rounded NumPy floats) for strict monotonicity, endpoint sum $< 1.0$, non-negative Stone I/II three-phase $k_{ro}$, and zero `NaN`/`Inf` tokens.
  * Embed OSDU-compatible `ancestry` + `CalcRun` SHA-256 manifest hashes inside `handover.py` zip bundles so every exported Eclipse `.inc` and Petrel ASCII file traces cryptographically to the exact well curves and rock-type definitions.

---

### Subsystem 5: Formation Pressure Testing (FPT), Fluid Contacts & Zone Parameter Cascades
* **Target Files:** `services/fpt.py` (115.5 KB), `quick_pp/fluid_type.py` (106.5 KB), `fpt_remarks.py` (9.4 KB), `services/fluid_systems.py` (18.7 KB), `services/electrical_zones.py` (23.3 KB), `MultiWellFpt.svelte` (63.2 KB), `fpt.svelte.ts` (76.1 KB).
* **Findings & Technical Risks:**
  1. **Datum & TVDSS Reference Drift:** Multi-well pressure gradient intersections (FWL, OWC, GOC, GWC) require all pressure measurements (MDT/RFT/XPT/RCI) to be referenced to a single subsea datum (**TVDSS** relative to MSL), **not** MD or TVD below KB/DFE. If a well is missing `KB` / permanent datum elevation in `well_metadata.py`, falling back silently to `KB = 0` shifts that well's pressure points vertically by 15–40 m (offshore rig air gap), fabricating false compartmentalization or tilted contacts!
  2. **Supercharging & Seal Outliers in Ordinary Least Squares (OLS):** Fitting fluid gradients ($\text{psi/ft}$ or $\text{bar/m}$) via unweighted OLS across mobility-impaired points (< 1 mD/cP) biases fluid densities high (e.g., mistaking supercharged tight gas points for oil/water gradients). Furthermore, contact depth uncertainty ($\pm \Delta z_{\text{FWL}}$) depends on covariance of both intersecting regression lines and their shallow intersection angle (especially oil-water contacts for heavy oil).
  3. **Ambiguous Parameter Precedence Across Overlapping Zones:** `quick_pp` supports Stratigraphic Formation Tops, `fluid_systems` (reservoir compartments/fluid contacts), and `electrical_zones` ($a, m, n, R_w$). When depth intervals overlap or leave gaps, parameter resolution order (`DepthOverride > ElectricalZone > FluidSystem > StratigraphicZone > WellConfig > ProjectDefault > GlobalConstant`) must be deterministic, single-sourced on the backend, and explicitly echoed per zone in the calculation response.
* **Remediations:**
  * Block multi-well FPT gradient regression whenever any participating well lacks an explicit `datum_elevation` (`KB`/`DFE`) or `TVDSS` curve (raise `MissingDatumError` rather than defaulting to `0.0`).
  * Default FPT gradient fitting to mobility-weighted / Huber-robust regression (auto-excluding points flagged `supercharged`, `tight`, `lost_seal`, or `mud_gradient` by `fpt_remarks.py`), and compute analytical/Monte Carlo FWL intersection confidence intervals (P90/P50/P10 contact depths) directly feeding `MultiWellShf.svelte` and `uncertainty.py`.
  * Centralize zone parameter cascade resolution in a single Python resolver (`core/zone_resolver.py`) returning `(resolved_array, provenance_source_per_zone)`.

---

### Subsystem 6: Core Analysis, Interactive Depth Alignment & Core-Log Parity
* **Target Files:** `quick_pp/core_analysis.py` (139.8 KB), `core_parity.py` (67.5 KB), `depth_alignment.py` (31.2 KB), `core_description.py` (26.7 KB), `services/ancillary.py` (204.1 KB), `coreDepthShift.ts` (22.3 KB), `coreParityMetrics.ts`, `mudGas.ts` (29.8 KB).
* **Findings & Technical Risks:**
  1. **R1/R2 Split in Core Depth Shifting (`coreDepthShift.ts` vs `depth_alignment.py`):** Interactive tie-point picking (matching core gamma or core porosity to wireline `GR`/`PHIT`) previews shifts in TypeScript (`coreDepthShift.ts`). Piecewise linear interpolation between tie-points can silently **invert core sample order** if two tie-points cross, or induce **unphysical core stretch/compression** (e.g., $> 15\%$ local strain $\left|\frac{dz_{\text{shifted}}}{dz_{\text{driller}}} - 1\right| > 0.15$) across missing core recovery intervals.
  2. **API RP 40 Stress & Klinkenberg Corrections (`core_analysis.py`):** Routine Core Analysis (RCA) ambient porosity and air permeability ($k_{\text{air}}$) must be corrected to net overburden confining stress (NOB) and Klinkenberg liquid-equivalent permeability ($k_\infty$) *before* calibrating log porosity, FZI rock types, or permeability transforms. Mixing ambient and stressed plugs within the same multi-well `MultiWellPermTransform.svelte` regression introduces 5–15% porosity bias and 20–50% permeability overestimation in tight gas rocks.
  3. **Resolution Mismatch in Core-Log Parity (`core_parity.py`):** Comparing 1-inch core plugs directly against 2-foot vertical-resolution wireline logs without vertical upscaling/Gaussian smoothing of core plugs (or only nearest-neighbor depth matching) inflates RMSE and penalizes thin-bedded reservoirs unfairly.
* **Remediations:**
  * Enforce monotonicity ($\frac{dz_{\text{log}}}{dz_{\text{core}}} > 0$) and maximum stretch/squeeze strain warnings (e.g., $>10\%$ strain flagged yellow, $\le 0$ blocked red) identically in both `depth_alignment.py` and `coreDepthShift.ts` (backed by shared golden vectors), and never overwrite raw `CORE_DEPTH_DRILLER`.
  * Add mandatory metadata flags `stress_state: Literal["ambient", "nob_corrected"]` and `perm_basis: Literal["k_air", "k_klinkenberg", "k_brine"]` to core datasets in `ancillary.py`, blocking mixed-basis calibration without explicit conversion.

---

### Subsystem 7: Multi-Mineral Optimization & LRLC Thin-Bed Solvers
* **Target Files:** `quick_pp/lithology/multi_mineral.py` (94.4 KB), `thin_beds.py` (19.9 KB), `carbonate.py` (22.4 KB), `sand_silt_clay.py` (10.5 KB), `hc_correction.py`.
* **Findings & Technical Risks:**
  1. **Under-Determined Systems & Silent Ill-Conditioning (`multi_mineral.py`):** Probabilistic/optimizing multi-mineral solvers solve $A \mathbf{v} = \mathbf{b}$ subject to $\mathbf{v} \ge 0$ and $\sum_{i} v_i = 1.0$ (minerals + fluids). When a tool drops out over a depth interval (e.g., `PEF` or `DTC` becomes `NaN`, leaving only `RHOB` and `NPHI` to solve for Quartz + Calcite + Dolomite + Clay + Water + Gas), the system becomes rank-deficient / under-determined ($\text{rank}(A) < N_{\text{components}} - 1$). Without condition-number monitoring ($\kappa(A)$) and automatic model fallback or `NaN` masking, least-squares solvers distribute volume arbitrarily among collinear minerals (e.g., Quartz vs. Dolomite+Gas).
  2. **Lack of Reconstructed Tool Forward-Modeling Curves for QC:** Commercial multi-mineral solvers (Techlog Quanti.Elan, IP Mineral Solver, Geolog Multimin) always output **reconstructed logs** (`RHOB_RECON`, `NPHI_RECON`, `DTC_RECON`, `PEF_RECON`) plus normalized **Incoherence / Cost Function residual** ($\chi^2$) so the petrophysicist can spot unmodeled heavy minerals (pyrite, siderite, barite) on log tracks.
  3. **Thomas-Stieber LRLC Singularity & Dispersed/Structural Transitions (`thin_beds.py`):** In Low-Resistivity Low-Contrast (LRLC) laminated sand-shale sequences, solving horizontal/vertical resistivity anisotropy ($R_h / R_v$) or Thomas-Stieber $\phi_t$–$V_{sh}$ triangles breaks down when clean-sand porosity $\phi_{\max}$ and pure-shale porosity $\phi_{sh}$ vertices are mispicked (degenerate triangle area $\rightarrow 0$) or when points fall outside the laminated-dispersed envelope due to washout/gas effects, risking negative laminar sand porosity ($\phi_{\text{sand,lam}} < 0$) or division by zero in $S_{w,\text{sand}}$ calculations when $F_{\text{lam}} \rightarrow 0$.
* **Remediations:**
  * Vectorize `multi_mineral.py` by active-curve availability bitmasks, enforce degrees-of-freedom checks ($N_{\text{valid\_logs}} + 1 \ge N_{\text{unknowns}}$, or explicit prior regularization weights), and always return forward-modeled `*_SYNTH` curves + `SOLVER_INCOHERENCE` residual curve.
  * Validate Thomas-Stieber vertex non-degeneracy ($\det([\mathbf{v}_{\text{sand}}, \mathbf{v}_{\text{shale}}, \mathbf{v}_{\text{disp}}]) > \epsilon$), classify points outside the triangle via orthogonal projection onto the valid simplex with an `LRLC_OOB_FLAG`, and guard laminar sand fraction $1 - V_{\text{lam}} < 0.02$ before computing intrinsic sand $R_{t,\text{sand}}$ and $S_{w,\text{sand}}$.

---

### Subsystem 8: Log Upscaling, Geostatistics & DST Permeability Calibration
* **Target Files:** `quick_pp/upscaling.py` (59.7 KB), `geostatistics.py` (52.7 KB), `dst_calibration.py` (27.5 KB), `services/upscaling.py` (5.0 KB).
* **Findings & Technical Risks:**
  1. **Intrinsic vs. Bulk Weighting Errors in Log Blocking (`upscaling.py`):** Upscaling fine-scale CPI logs (0.1524 m) to cellular static/dynamic grid layers (1–5 m) must obey strict physical conservation laws:
     * $\text{NTG}_{\text{cell}} = \frac{\sum_{\text{net}} \Delta z}{\sum_{\text{gross}} \Delta z}$
     * $\phi_{\text{upscaled}} = \frac{\sum_{\text{net}} \phi_i \Delta z_i}{\sum_{\text{net}} \Delta z_i}$ (thickness-weighted over **net** reservoir samples if exporting net-rock properties, or gross-weighted if $\text{NTG} \equiv 1$; mixing net-weighted $\phi$ with $\text{NTG}$ double-discounts or fails to discount non-net rock!).
     * $S_{w,\text{upscaled}} = \frac{\sum_{\text{net}} \phi_i S_{w,i} \Delta z_i}{\sum_{\text{net}} \phi_i \Delta z_i}$ (**strictly pore-volume weighted**, never arithmetic thickness weighted!).
     * Horizontal vs. Vertical Permeability: $k_h$ requires thickness-weighted arithmetic/power-law averaging over permeable streaks, whereas vertical permeability $k_v$ is controlled by thin shale baffles; if a single 0.15 m tight streak has $k = 0.0\text{ mD}$, pure harmonic averaging yields $k_v = 0.0\text{ mD}$ across the entire 5 m grid block unless a physical shale background floor ($k_{\text{shale,min}} \approx 10^{-5}\text{ mD}$) or Deutsch power-law $\omega$ exponent is explicitly documented.
  2. **DST Effective vs. Absolute Klinkenberg Permeability (`dst_calibration.py`):** Drill Stem Test / Well Test interpretation yields **in-situ effective fluid flow capacity** ($k_{\text{eff}} \cdot h$ at reservoir stress and fluid saturation, e.g., $k_o = k_{\text{abs}} \cdot k_{ro}(S_w)$), whereas log/core transforms predict **single-phase absolute brine/Klinkenberg permeability** ($k_{\text{abs}}$). Calibrating $\sum k_{\text{abs}} \Delta z$ directly against DST $(kh)_{\text{DST}}$ without multiplying by relative permeability $k_{ro}(S_w)$ (or flagging the ratio $k_{ro}$) systematically biases absolute permeability downward in transition zones!
  3. **Variogram Stationarity & 3D Coordinate Frame (`geostatistics.py`):** Computing experimental variograms across multi-well logs using MD or TVDSS rather than stratigraphic normalized depth ($Z_{\text{norm}} \in [0, 1]$ between correlated zone tops) mixes dipping beds across wells and distorts horizontal/vertical range ratios.
* **Remediations:**
  * Explicitly declare `averaging_domain: Literal["net_only", "gross_interval"]` in `upscaling.py` outputs, enforce HCPV conservation assertions ($\text{HCPV}_{\text{fine}} == \text{HCPV}_{\text{upscaled}}$ within `1e-6`), and enforce pore-volume weighting for $S_w$.
  * Add an optional `kr_curve` / `kro_at_sw` coupling in `dst_calibration.py` so log-integrated $\sum k_{\text{abs}} \cdot k_{ro}(S_w) \cdot \Delta z$ matches physical DST effective $(kh)_{\text{eff}}$.
  * Require stratigraphic flattening (`Z_STRAT_NORM`) for multi-well variogram estimation in `geostatistics.py`.

---

### Subsystem 9: Rock Physics, Geomechanics & Source Rock (TOC)
* **Target Files:** `quick_pp/rock_physics/geomechanics.py` (33.3 KB), `rock_physics/geophysics.py` (21.1 KB), `rock_physics/rpm.py` (13.9 KB), `source_rock.py` (18.9 KB), `InspectorToc.svelte` (21.9 KB).
* **Findings & Technical Risks:**
  1. **Sonic & Elastic Moduli Unit Traps (`geophysics.py`, `rpm.py`, `geomechanics.py`):**
     * Sonic slowness (`DT` / `DTC` / `DTS`) arrives in $\mu\text{s/ft}$ (`40–200`) or $\mu\text{s/m}$ (`130–650`), while Gassmann fluid substitution, Mavko-Dvorkin rock physics templates, and dynamic elastic moduli ($K, \mu, E, \nu$) operate in SI ($\text{m/s}$, $\text{kg/m}^3$, $\text{GPa}$). Any unguarded slowness-to-velocity conversion ($V_p = \frac{304.8}{\Delta t_{\mu\text{s/ft}}}\text{ km/s}$) applied to a metric $\mu\text{s/m}$ log underestimates $V_p$ by $3.28\times$ and underestimates dynamic Bulk/Shear Moduli ($\rho V^2$) by **$10.76\times$**!
     * **Gassmann Physical Bounds:** If bulk modulus of porous frame $K_{\text{dry}}$ inferred from noisy sonic/density logs exceeds mineral modulus $K_0$ or drops below $0$ (violating Voigt-Reuss-Hill bounds, common in washouts or gas cycle-skipping), Gassmann's equation produces negative fluid-substituted $K_{\text{sat}}$ or complex $V_p$ (`NaN`) and unphysical Poisson's ratio ($\nu < 0$ or $\nu \ge 0.5$).
  2. **Overburden Integration From Mudline/Seabed (`geomechanics.py`):** Integrating vertical overburden stress $\sigma_v(z) = g \int_0^z \rho_b(z') dz'$ when `RHOB` starts at 1,500 m below mudline requires an explicit **water-column hydrostatic weight** ($\rho_{\text{seawater}} g z_{\text{wd}}$ for offshore wells) plus a **shallow sediment density compaction trend** (e.g., Amoco/Gardner surface-to-top-log extrapolation). Integrating `RHOB` only over the logged interval without water depth and shallow sediment extrapolation underestimates $\sigma_v$, Eaton pore pressure, and fracture gradient severely!
  3. **Passey $\Delta \log R$ Baseline & Maturity Scale (`source_rock.py`, `InspectorToc.svelte`):** Passey et al. (1990) defines $\Delta \log R = \log_{10}(R / R_{\text{baseline}}) + 0.02 \cdot (\Delta t - \Delta t_{\text{baseline}})$ strictly for $\Delta t$ in **$\mu\text{s/ft}$** (or $-2.5 \cdot (\rho_b - \rho_{\text{baseline}})$ for $\text{g/cm}^3$, $+4.0 \cdot (\phi_N - \phi_{N,\text{baseline}})$ for fractional `v/v`). Passing metric $\Delta t$ ($\mu\text{s/m}$) or percentage `NPHI` (`%`) into the `0.02` / `4.0` prefactors blows up $\text{TOC}$ by $3\times$ to $400\times$! Furthermore, LOM (Level of Organic Metamorphism) vs. $R_o$ (% Vitrinite Reflectance) conversion polynomials must clamp maturity to valid $[LOM \in 6, 18]$ windows.
* **Remediations:**
  * Route `rock_physics/*` and `source_rock.py` strictly through the `core/units.py` Canonical Unit Gatekeeper (`DTC`/`DTS` normalized to `us/ft` or `m/s` explicitly typed at function boundaries).
  * Assert Voigt-Reuss-Hill bounds ($K_{\text{Reuss}} \le K_{\text{sat}} \le K_{\text{Voigt}}$ and $0 \le K_{\text{dry}} \le K_0$) prior to Gassmann substitution, flagging sonic cycle-skips rather than emitting negative moduli.
  * Require explicit `water_depth_m`, `air_gap_m`, and `shallow_density_profile` parameters in `geomechanics.py` overburden stress integration.

---

### Subsystem 10: Machine Learning Data Leakage, Multi-Tenant Auth/UAM, MLflow Security & CLI Parity
* **Target Files:** `quick_pp/machine_learning/*` (175.6 KB), `rock_type.py` (106.7 KB), `app/backend/fastapi_mlflow/*`, `mlflow_model_deployment.py`, `services/auth.py` (39.0 KB), `utils/auth.py` (23.0 KB), `services/demo_guard.py` (29.0 KB), `UamConsoleModal.svelte` (39.2 KB), `cli.py` (32.0 KB).
* **Findings & Technical Risks:**
  1. **Spatial Autocorrelation Data Leakage in ML & Conformal Prediction (`machine_learning/`, `rock_type.py`):** Well log samples spaced every `0.1524 m` (`0.5 ft`) exhibit extreme vertical spatial autocorrelation (a tool with 0.6 m vertical resolution shares 75% of its physical measurement volume across adjacent samples!). Any random row-wise `train_test_split` or random `KFold` split places sample $z = 2000.00\text{ m}$ in training and $z = 2000.15\text{ m}$ in test/calibration. This yields:
     * Artificially inflated $R^2 > 0.98$ / F1 $> 0.97$ on training reports that collapse to $R^2 < 0.45$ on blind offset wells.
     * **Invalid Conformal Prediction Coverage:** Conformal calibration residuals computed on row-split holdouts severely underestimate true blind-well prediction error, breaking the nominal $90\%$ ($P_{10}$–$P_{90}$) coverage guarantee!
  2. **Unrestricted Deserialization Risk in MLflow Model Loading (`fastapi_mlflow/`, `mlflow_model_deployment.py`):** Loading arbitrary pickle/cloudpickle/joblib MLflow artifacts uploaded or pointed to via user configuration enables Remote Code Execution (RCE) unless model URIs are restricted to trusted internal registry paths or safe serialization formats (`ONNX`, `skops`, XGBoost/LightGBM JSON/UBJ).
  3. **IDOR / Tenant Authorization Coverage Across `workspace.py` (37,620 LOC):** While `services/auth.py` and `demo_guard.py` implement solid JWT/session and RBAC primitives, having 100+ endpoints concentrated inside a 1.58 MB `workspace.py` makes manual authorization checks (`verify_project_access(user, project_id, required_role)`) prone to omission on newly added sub-routes (Insecure Direct Object Reference via `well_id` without checking that `well.project_id` belongs to the authenticated user).
  4. **CLI Drift (`cli.py`):** Batch CLI execution paths must consume `quick_pp/constants.py` and emit the identical `CPI_Parameters_Manifest.json` / `CalcRun` sidecar provenance as the web application.
* **Remediations:**
  * **Mandate `GroupKFold(n_splits=...)` / Leave-One-Well-Out (`groups=well_id`)** as the *only* permitted default validation and conformal calibration splitter in `machine_learning/` and `rock_type.py` (blocking row-wise random splits in multi-well trainers unless single-well spatially-blocked chunks $\ge 15\text{ m}$ are explicitly opted into with a warning).
  * Enforce FastAPI router-level dependency injection (`Depends(require_well_read_access)` / `Depends(require_well_write_access)`) rather than ad-hoc in-body checks when decomposing `workspace.py`, and restrict MLflow artifact loading to allowlisted server-managed directories / safe formats.

---

## Part 3: Unified Master Implementation Plan (6-Sprint Production Roadmap)

This master roadmap merges all surviving items from **Audit A**, **Audit B**, and the **10 Uncovered Subsystems Audit** into six ordered, non-overlapping engineering sprints.

### Sprint 1: Contract Lock, CI Quality Gates & R1/R2 Parity (Weeks 1–2)
* **Goal:** Stop drift between Python and TypeScript before refactoring internals.
* **Deliverables:**
  1. **Activate Frontend & OpenAPI CI Gates (`.github/workflows/ci.yml`):**
     * Wire `quick_pp/app/frontend/tests/*.test.mjs` into `package.json` (`npm test`) and run on every PR.
     * Auto-export FastAPI `app.openapi()` in CI, regenerate `src/lib/api/schema.d.ts` via `openapi-typescript`, and fail CI on `git diff --exit-code`.
  2. **Cross-Language Golden Test Vectors (`tests/golden/*.json`):**
     * Create deterministic JSON test vectors verified by both `pytest` and `npm test` covering: `Rw(T, S)`, Arps, `saturation.ts`, `waterLegCalibration.ts`, `continuousM.ts`, `trajectory.ts` (minimum curvature + duplicate MD + extrapolation), `hcCorrQc.ts`, `coreDepthShift.ts`, `permTransform.ts`, and `bulkVolumes.ts`.
  3. **Close R1 Authoritative Calculation Leaks:**
     * **Trajectory (`InspectorAncillary.svelte`):** Always call backend `calculate_tvd` on survey save; surface errors via toast/banner instead of `console.warn`. Keep `trajectory.ts` strictly for unsaved preview.
     * **Hydrocarbon HI:** Compute `hi_hc` authoritatively on the backend from `rho_hc` + `hc_fluid_type` (accepting user override only via explicit `hi_hc_override`).
     * **Single Geothermal Model:** Replace `75 °F + 1.5 °F/100 ft` (`tempPressureProfile.ts`) with a single project-level geothermal model shared across T/P QC plots and $R_w$/$S_w$.
  4. **Single Constants Registry & Safe JSON Float Serialization:**
     * Centralize all physical constants, default cutoffs, mineral densities, and citations in `quick_pp/constants.py`, exposed via `GET /api/v1/meta/constants`.
     * Eliminate `_safe_float -> 0.0` coercion in backend services; serialize `NaN`/`±Inf` strictly to JSON `null`; apply `filterValidLogPairs` (`Number.isFinite`) across all TypeScript array consumers.

---

### Sprint 2: Canonical Unit Gatekeeper, Ingestion Hygiene & Core/Datum Safety (Weeks 3–4)
* **Goal:** Guarantee unit and spatial/depth integrity from raw file ingest to multi-well integration.
* **Deliverables:**
  1. **Energistics UoM Registry & Boundary Converter (`quick_pp/core/units.py`):**
     * Enforce explicit unit normalization on LAS 2.0/3.0, DLIS, and CSV core/pressure ingest (`m`, `v/v`, `g/cm3`, `ohm.m`, `mD`, `us/ft`, `degC`, `psi`, `ppm_wt`). Reject unrecognized unit strings with an interactive UI unit-mapping prompt instead of falling back to metres or max-value heuristics.
  2. **5-Stage LAS Ingestion Hygiene (`las_handler.py`):**
     * Sweep declared header `NULL` plus residual vendor sentinels (`-999.25`, `-9999.25`, `-9999.0`, `-999.0`).
     * Sort monotonic ascending `DEPTH`, log/deduplicate casing-shoe splice duplicates, and compute gap-capped `DZ_CELL` ($\le 1.5 \times \Delta z_{\text{median}}$) so unlogged run gaps never inflate pay thickness in `ressum.py` or `MultiWellVolumetrics.svelte`.
  3. **TVDSS Datum & Core Basis Enforcement (`fpt.py`, `ancillary.py`, `depth_alignment.py`):**
     * Require explicit `KB`/`DFE` datum elevation before multi-well FPT contact regressions (`TVDSS` mandatory).
     * Enforce monotonic non-crossing tie-points and strain warnings ($>10\%$) in core depth shifting, and enforce explicit `ambient` vs `nob_corrected` / `k_air` vs `k_klinkenberg` basis tags on core datasets.

---

### Sprint 3: Auditability, `CalcRun` Provenance, Dependency DAG & MCP Parity (Weeks 5–7)
* **Goal:** Zero "black boxes"—every curve, override, and AI assistant action is 100% traceable and reproducible.
* **Deliverables:**
  1. **Self-Describing Calculation Response Envelope:**
     * Standardize compute endpoints to return `{values, diagnostic_curves, method, ssot_anchor, params_used (with origin: user|zone|calibrated|project|default), inputs, units, qc (n_valid, n_nan, n_clipped), warnings, run_id, code_version}`.
     * Add a collapsible **"Calculation & Equation Provenance"** drawer in every Svelte Inspector linked to `ssot_reference.py`.
  2. **Database Provenance Schema (`CalcRun`, `ParameterSet`, Versioned `Curve`):**
     * Create `CalcRun` (storing `user_id`, `triggered_by`, `ts_utc`, `module`, `method`, `params_resolved`, `input_curve_hashes`, `output_curve_ids`, `seed`, `code_version`, `git_sha`) and append-only `ParameterSet` tables with typed UTC timestamps (backed by Alembic migrations).
     * Route `manualOverrides.ts` interval edits and `mcp_server.py` / `services/chat.py` AI tool executions through the exact same `domain_services` and `CalcRun` logger.
  3. **Curve Dependency Lineage DAG (`STALE` Detection):**
     * Model the petrophysical dependency graph (`RAW` $\rightarrow$ `ENV_CORR / RECON` $\rightarrow$ `VSH / LITHO` $\rightarrow$ `PHIT / PHIE` $\rightarrow$ `TVD / TEMP / RW` $\rightarrow$ `SW` $\rightarrow$ `PERM` $\rightarrow$ `RESSUM / UPSCALING / DECK`). Automatically flag downstream curves `is_stale = True` in the UI StatusBar whenever an upstream input or zone parameter changes.
  4. **Centralized Zone Parameter Cascade Resolver (`core/zone_resolver.py`):**
     * Unify precedence across Depth Overrides, Electrical Zones, Fluid Systems, Stratigraphic Tops, Well Config, and Project Defaults.

---

### Sprint 4: Subsurface Physics Hardening, Simulator Gates & Blind-Well ML (Weeks 8–10)
* **Goal:** Harden advanced petrophysical, geophysical, dynamic simulation, and ML modules to industry peer-review standards.
* **Deliverables:**
  1. **Conditioning, Multi-Mineral & Thin-Bed Safeguards:**
     * Emit `*_PROVENANCE_MASK` and `*_RECON_UNCERTAINTY` curves from `qaqc.py` badhole reconstruction; clamp OOD predictions to mineral/fluid bounds; enforce uniform grid & conductivity conservation checks in `conditioning.py` deconvolution; warn on barite mud `PEF`.
     * Vectorize `multi_mineral.py` by active-log bitmask, enforce rank/DOF guards, and output forward-modeled `*_SYNTH` curves + `SOLVER_INCOHERENCE`. Protect Thomas-Stieber (`thin_beds.py`) against degenerate vertices and $1 - V_{\text{lam}} \rightarrow 0$ singularities.
  2. **Rock Physics, Geomechanics, TOC & Upscaling/DST Physics:**
     * Enforce Voigt-Reuss-Hill bounds in Gassmann fluid substitution (`rpm.py`), water-depth + shallow compaction integration in `geomechanics.py`, and canonical `us/ft` + `v/v` inputs in Passey $\Delta \log R$ (`source_rock.py`).
     * Assert HCPV conservation and pore-volume-weighted $S_w$ in `upscaling.py`; add $k_{ro}(S_w)$ effective permeability coupling in `dst_calibration.py`; enforce stratigraphic normalized depth (`Z_STRAT_NORM`) in `geostatistics.py`.
  3. **Simulator Deck Compiler Gate & Correlated Uncertainty:**
     * Add post-formatting ASCII validation in `deliverables/validators.py` for Eclipse/CMG `SWOF`/`SGOF`/`JFUNC` strict monotonicity, endpoint sums $< 1.0$, and Stone I/II stability.
     * Upgrade `uncertainty.py` with Iman-Conover rank correlation (e.g., $\phi$–$S_w$ negative correlation), GIIP ($B_g$), NTG, lognormal/triangular distributions, and FPT contact depth uncertainty.
  4. **Mandatory Blind-Well (`GroupKFold`) ML & Conformal Calibration:**
     * Enforce `groups=well_id` across `machine_learning/` and `rock_type.py` training and conformal prediction splitters, and restrict MLflow model loading to safe formats/allowlisted paths.

---

### Sprint 5: Analytical Benchmarks, Synthetic Golden Well & Property-Based Testing (Weeks 11–12)
* **Goal:** Achieve mathematical proof of correctness and $>85\%$ automated test coverage before structural decomposition.
* **Deliverables:**
  1. **Tier 1 — Published Analytical Benchmarks:** Worked textbook verification tests (Schlumberger Chartbooks, Crain, Asquith & Krygowski, Waxman-Smits 1968 Table 1, Juhasz 1981, Passey 1990, Batzle-Wang 1992) asserted to `rtol=1e-4`.
  2. **Tier 2 — 7-Zone Synthetic Golden Benchmark Well:** Deterministic synthetic well containing exact known physical layers (100% wet sand, light oil sand, gas crossover sand, laminated Thomas-Stieber shaly sand, 0% tight anhydrite/calcite streak, barite-mud caliper washout, and `-999.25` unlogged splice gap) verifying end-to-end pipeline conservation from LAS ingest to Eclipse deck export.
  3. **Tier 3 — `hypothesis` Property-Based Physical Invariant Fuzzing:** 1,000-case CI fuzzing asserting $\sum V_i + \phi_t = 1.0$, $0 \le S_w \le 1$, Waxman-Smits $S_w(Q_v > 0) \le S_{w,\text{Archie}}$, Gassmann VRH bounds, and `SWOF` monotonicity under arbitrary float perturbations.

---

### Sprint 6: Monolith Decomposition, Columnar Curve Storage & Canvas Modularization (Weeks 13–16)
* **Goal:** Production scalability, sub-10 ms multi-well I/O, clean security boundaries, and maintainable `<500 LOC` modules.
* **Deliverables:**
  1. **Backend Hexagonal Split (`workspace.py` 1.58 MB & `report.py` 498 KB):**
     * Extract pure NumPy/SciPy kernels into `quick_pp/core/` (zero DB/HTTP/plotting imports; lazy-load optional ML/plotting dependencies in `quick_pp/__init__.py`).
     * Split `workspace.py` into domain routers (`api/v1/routers/{wells, qaqc, litho_poro, saturation, rock_typing_perm, fpt_shf_scal, ressum_volumetrics, reports}.py`) backed by router-level RBAC dependencies (`Depends(require_project_role)`).
     * Replace all 189 broad `except Exception:` blocks in `workspace.py` and `report.py` with typed RFC 7807 `PetrophysicsDomainError` subclasses.
     * Migrate bulk float curve storage from relational rows/JSON blobs to **Apache Parquet** keyed by `(project_id, well_id, curve_version)`, and offload Matplotlib PDF/HTML report rendering in `report.py` to an isolated `ProcessPoolExecutor`.
  2. **Frontend Workbench & Store Decomposition:**
     * Split `CrossplotCanvas.svelte` (613 KB) and `LogTrackCanvas.svelte` (344 KB) into modular Canvas/WebGL track renderers (with Min-Max/LTTB decimation and `connectgaps: false`), overlay geometry managers, and interactive tool controllers.
     * Split `wellData.svelte.ts` (215 KB) and `projectData.svelte.ts` (221 KB) into decoupled UI viewport stores vs. typed curve/provenance repositories, and decompose the 140–213 KB `Inspector*.svelte` files into `<400 LOC` domain panels.

---

## Master Coverage & Readiness Checklist

| Subsystem | Prior Audits (A & B) | Covered in Master Plan | Target Sprint |
|---|---|---|---|
| Core Deterministic Petrophysics (`Vsh`, `Phi`, `Sw`, `Perm`, `ResSum`) | Covered (Phase 0 mostly complete) | Harmonized + Tri-state Tight/NaN rules | Sprints 1 & 5 |
| LAS/DLIS Ingestion & Canonical Units (`pint` / Energistics UoM) | Covered | Harmonized + Gap-capped `DZ_CELL` | Sprint 2 |
| Provenance (`CalcRun`, `ParameterSet`), Response Envelope & `STALE` DAG | Partial in each | Unified Relational + DAG + Parquet | Sprints 3 & 6 |
| Workbench Canvases (`CrossplotCanvas`, `LogTrackCanvas`), Stores & Overrides | **Uncovered** | Audited + LTTB + Override Provenance | Sprints 1, 3 & 6 |
| MCP Server & AI Petrophysical Assistant (`mcp_server.py`, `chat.py`) | **Uncovered** | Audited + Shared Schemas + Agent Audit Tag | Sprint 3 |
| Borehole Corrections, Badhole Reconstruction & 1D Deconvolution | **Uncovered** | Audited + OOD Bounds + Provenance Mask | Sprint 4 |
| SCAL, Dynamic Simulation Decks (`SWOF`/`SGOF`) & Handover Packages | **Uncovered** | Audited + ASCII Post-Format Deck Compiler Gate | Sprint 4 |
| FPT Pressure Gradients, Fluid Contacts & Zone Precedence Cascades | **Uncovered** | Audited + Mandatory TVDSS + Robust Fit + Cascade | Sprints 2, 3 & 4 |
| Core Analysis (API RP 40), Tie-Point Depth Shifting & Core-Log Parity | **Uncovered** | Audited + Strain Guards + Stress/Klinkenberg Tags | Sprint 2 |
| Multi-Mineral Optimization & Thomas-Stieber LRLC Thin Beds | **Uncovered** | Audited + Rank Guards + Forward `*_SYNTH` Logs | Sprint 4 |
| Log Upscaling, Geostatistics & DST Effective Permeability Calibration | **Uncovered** | Audited + PV-Weighted $S_w$ + $k_{ro}$ DST Coupling | Sprint 4 |
| Rock Physics (Gassmann), Geomechanics ($\sigma_v$, PP/FG) & Passey TOC | **Uncovered** | Audited + VRH Bounds + Mudline $\sigma_v$ + Unit Guards | Sprint 4 |
| ML Blind-Well (`GroupKFold`) Conformal Calibration, RBAC Auth & MLflow | **Uncovered** | Audited + Mandatory Well Grouping + Router RBAC | Sprints 4 & 6 |