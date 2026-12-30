# Automated Subsurface Gate Checks (`CHK-01`–`CHK-13`, `GATE-01`–`GATE-11`) & Deliverables Export

> **Workflow Steps:** [Single-Well Step 7](../single_well.md#sw-step-7-report), [Multi-Well Step 7](../multi_well.md#mw-step-7-report), [Deliverables Export](../multi_well.md#mw-standalone-deliverables)  
> **Code Modules:** `quick_pp.app.backend.services.report`, `quick_pp.deliverables.validators`, `quick_pp.deliverables.dynamic_model`, `quick_pp.deliverables.uncertainty_matrix`  
> **Key Outputs:** `SINGLE_WELL_CPI`, `FDP_FULL`, `QAQC_SUMMARY`, `RESSUM_ONLY`, `.qpp` / `.zip` Handover Packages, Petrel / ECLIPSE / CMG / PRMS Deliverables

---

## Report Presets & Pre-Render Gate Checks (`CHK-01`–`CHK-13`) {#method-report-gate-checks}

`quick_pp.app.backend.services.report` supports **4 report presets** (`REPORT_TYPE_PRESETS`): `FDP_FULL` (all 11 chapters), `SINGLE_WELL_CPI` (7 chapters: `01, 03, 04, 06, 08, 10, 11`), `QAQC_SUMMARY` (`01, 02, 03`), and `RESSUM_ONLY` (`01, 08, 09`).

Before rendering, `validate_fdp_report_payload` runs **13 automated subsurface gate checks** (`CHK-01`–`CHK-13`):

| Gate ID | Audit Scope | Pass / Alert Criterion | Possible Statuses |
| :---: | :--- | :--- | :--- |
| **`CHK-01`** | Null-padding integrity outside target zones | Auto-strips constant-padded `PHIE`/`PHIT`/`SWT`/`SWE`/`PERM*` where `RT` is `NaN` | `PASS`, `REMEDIATED` |
| **`CHK-02`** | FWL structural plausibility | $\|z_{\text{FWL}} - \text{median target TVDSS}\| < 300\,\text{m}$ | `PASS`, `FLAGGED` |
| **`CHK-03`** | Core-to-Log porosity parity (`CPORE` vs. project-basis $\phi$) | $n \ge 3$, $R^2 \ge 0.40$, $\text{RMSE} \le 0.040\,\text{v/v}$ (suppresses "strong parity" claims on alert) | `PASS`, `N/A (Log-Only)`, `QA ALERT` |
| **`CHK-04`** | Monotonic uncertainty percentiles | $\text{P90}_{\text{HCPT}} \le \text{P50}_{\text{HCPT}} \le \text{P10}_{\text{HCPT}}$ across all zones | `PASS`, `FAIL` |
| **`CHK-05`** | Zero-pay HCPT consistency | $\text{P50}_\phi = 0 \implies \text{P50}_{\text{HCPT}} = 0$ | `PASS`, `FAIL` |
| **`CHK-06`** | CPI & upscaling plot vertical span | Target-zoomed plot window $\le 500.0\,\text{m MD}$ | `PASS`, `FAIL` |
| **`CHK-07`** | Fluid contact consistency | $\|z_{\text{FWL,model}} - z_{\text{committed}}\| \le 10.0\,\text{m TVDSS}$ | `PASS`, `QA ALERT` |
| **`CHK-08`** | SHF vs. log $S_w$ reconciliation | $\text{RMSE}(S_{w,\text{SHF}}, S_{w,\log}) \le 0.12\,\text{v/v}$ | `PASS`, `QA ALERT` |
| **`CHK-09`** | Core permeability parity (`CPERM` vs. `PERM_TRANS` else `PERM`) | $n \ge 3$, $R^2 \ge 0.40$, factor error $\le 5\times$ (appends Cloud `P10–P90` coverage, `VarRatio`, Lorenz) | `PASS`, `N/A (Log-Only)`, `QA ALERT` |
| **`CHK-10`** | Project-calibrated rock typing & Facies concordance | Non-default DRT cutoffs and all classes fitted; appends Facies–DRT Spearman $\rho$ & weighted $\kappa$ | `PASS`, `REVIEW`, `QA ALERT` |
| **`CHK-11`** | Formation pressure gradients & contacts *(conditional on FPT)* | Physical gradient bounds, inter-zone pressure offset check, and committed contacts | `PASS`, `REVIEW`, `QA ALERT` |
| **`CHK-12`** | Borehole env & HC correction sensor confidence | `UNRELIABLE` $\le 10\%$ (warn) / $>25\%$ (alert), mean conf $\ge 0.65$, zero `RES_MUD_MISMATCH`, barite `PEF` check | `PASS`, `REVIEW`, `QA ALERT`, `N/A (Raw Logs)` |
| **`CHK-13`** | Inter-log depth alignment & run tie-in | Bed-boundary lag $\|\Delta z\| \le 0.25\,\text{m}$ ($\le 1.5$ samples) at conf $\ge 0.45$; `OFF_DEPTH` & $>0.50\,\text{m}$ $\to$ `QA ALERT` | `PASS`, `REVIEW`, `QA ALERT` |

- **Overall Rollup (`summarize_gate_checks`):** Any blocking status (`QA ALERT`, `FLAGGED`, `FAIL`, `FAILED`) $\to$ **`NOT READY`**; any `REVIEW` $\to$ **`CONDITIONAL`**; otherwise **`READY`**.

---

## Deliverables Pre-Flight Gate Checks (`GATE-01`–`GATE-11`) {#method-deliverables-gate-checks}

`quick_pp.deliverables.validators` executes **11 pre-flight handover checks** prior to building static, dynamic, or PRMS deliverable archives:

| Gate ID | Check Name | What It Verifies |
| :---: | :--- | :--- |
| **`GATE-01`** | Porosity–Saturation Basis Contract | Verifies consistent `PHIT`/`SWT` vs. `PHIE`/`SWE` pairing across curves, cutoffs, and SCAL drying basis |
| **`GATE-02`** | Water-Leg `NTG_RES` Protection | Confirms no $S_w$ cutoff leaked into grid `NTG_RES` (uses fine-sample confirmation to avoid heterolithic false positives) |
| **`GATE-03`** | Rock-Fluid Table Monotonicity & Endpoints | Validates monotonic `SWOF` / `SGOF` saturation and relative-permeability tables and endpoint consistency |
| **`GATE-04`** | Calibration Provenance Disclosure | Flags any uncalibrated default fallback `Pc`, `RelPerm`, or `ROCK` compressibility entries |
| **`GATE-05`** | `ROCK_FLAG → SATNUM` Coverage & Hygiene | Confirms contiguous `SATNUM 1..K` mapping coverage and checks recommended region count (3–6 `SATNUM`s) |
| **`GATE-06`** | `EQUIL` & Structural `TVD`/`TVDSS` Completeness | Validates `EQUIL` pressure/contact sanity and confirms true directional `TVD`/`TVDSS` (never `MD`) |
| **`GATE-07`** | Well-to-Grid Upscaling Bias | Flags excessive saturation inflation ($3\text{–}5\,\text{s.u.}$) or thin-bed porosity drift introduced by cell blocking |
| **`GATE-08`** | **4-Stage Static-vs-Dynamic STOIIP Reconciliation** | Audits volume drift (`2%` WARN / `5%` FAIL) across 4 explicit stages: (1) `HCPV_LOG` $\to$ (2) `HCPV_SHF_FINE` $\to$ (3) `HCPV_SHF_BLOCKED` (isolates blocking bias) $\to$ (4a) `HCPV_DYNAMIC_SWOF` (isolates `SATNUM` lumping & $P_d$) and (4b) `HCPV_DYNAMIC_JFUNC` (shows J-function lumping reduction); skips negligible columns ($< 0.05\,\text{ft}$ / $0.015\,\text{m}$) |
| **`GATE-09`** | Interpretation Freshness | Detects missing computed curves or unsaved edits (prompts confirmation in UI for non-archive profiles) |
| **`GATE-10`** | Export Scope Coverage | Warns when project-level deliverables are exported on a strict subset of project wells |
| **`GATE-11`** | Simulator Deck ASCII Compiler Gate | Post-formatting `validate_simulator_deck_ascii` check on emitted `SWOF`, `SGOF`, and `JFUNC` Eclipse/CMG ASCII tables for strict saturation monotonicity, endpoint bounds, positive IFT, and absence of duplicate knots |

---

## Deliverables Export Profiles, `SATNUM` Lumping & 3D Scenarios {#method-deliverables-profiles}

`quick_pp.deliverables` supports **6 export profiles (`PROFILES`)**, configurable by `unit_system` (`FIELD`/`METRIC`), `tvdss_sign` (`positive_down`/`negative_down` Petrel), `simulator` (`eclipse`/`cmg`), `curve_set` (`all`/`interpretation`/`cpi_clean`), `cell_size`, `perm_upscale_method`, and PRMS classification (`RESERVES`/`CONTINGENT`/`PROSPECTIVE`):

| Profile | Category | Key Contents |
| :--- | :--- | :--- |
| **`project_archive`** *(alias `petrophysics_archive`)* | Re-importable archive | Raw + interpreted LAS, all ancillary tables, per-zone params, trained models (full DB round-trip via `.qpp`/`.zip`) |
| **`interpretation`** | Re-importable overlay | Interpreted curves only by default; overlays an existing project |
| **`static_model`** | Geomodel handover | CPI & blocked LAS, TVT Ressum, SHF by RT, Petrel ASCII loader files |
| **`dynamic_model`** | Simulation handover | ECLIPSE (`SWOF`/`SGOF`/`SWFN`/`SGFN`/`SOF3`/`JFUNC`/`ENDSCALE`/`EQUIL`/`ROCK`/`EHYSTR`) or CMG (`SWT`/`SLT`/`ROCK`), $k$–$\phi$, DST $kh$ reconciliation |
| **`resource_assessment`** | PRMS audit package | SPE-PRMS PIIP & Recoverable Reserves, `LKH`/`HKW` contacts, cutoff justification, exceedance & Tornado PNGs |
| **`full_handover`** | Complete dossier | Bundles all static, dynamic, PRMS, and archive deliverables |

### Dynamic `SATNUM` Lumping & Low/Base/High 3D Scenarios

- **`build_rt_to_satnum_mapping` (`dynamic_model.py`):** Maps positive `ROCK_FLAG`s to contiguous `SATNUM 1..K` respecting interactive user lumping (defaults to single `SATNUM 1` when no `ROCK_FLAG` exists), resolving per-`SATNUM` tables from saved rel-perm RT sets $\to$ lab SCAL $\to$ SHF curves.
- **3D Static Handoff Scenarios (`uncertainty_matrix.py`):** Combines OAT sensitivity Tornado, correlated LHS, and bundled **Low / Base / High** deterministic 3D handoff realizations (Low = $\phi - 0.015$, $V_{\text{sh}} + 0.04$, $S_{\text{wirr}} + 0.03$, $a + 15\%$, $0.60\times k$, shallower FWL; High = opposite).

---

## Primary References

- API RP 40 (1998). *Recommended Practices for Core Analysis* (2nd ed.). American Petroleum Institute.
- Cardwell, W. T., Jr., & Parsons, R. L. (1945). Average Permeabilities of Heterogeneous Oil Sands. *Trans. AIME*, 160(1), 34–42.
- CWLS LAS 2.0/3.0 & Energistics Units of Measure (UoM) specifications.
- SPE, WPC, AAPG, SPEE, SEG, SPWLA, & EAGE (2018). *Petroleum Resources Management System (PRMS)*, Version 1.01.
- Worthington, P. F., & Cosentino, L. (2005). The Role of Cutoffs in Integrated Reservoir Studies. *SPE Reservoir Evaluation & Engineering*, 8(4), 276–290.
- See [Literature & Standards Bibliography](../references.md).
