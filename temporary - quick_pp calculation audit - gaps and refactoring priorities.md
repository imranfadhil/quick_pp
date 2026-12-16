# quick_pp calculation audit: gaps and refactoring priorities

Scope: the Python library (`quick_pp/`), the FastAPI backend (`quick_pp/app/backend/`), the SvelteKit frontend (`quick_pp/app/frontend/src/`), the database models and the tests. Items marked ✔ I checked in the code myself. Items without the mark come from a codebase survey that I did not re-check line by line.

Effort sizes: **S** is under 1 day, **M** is 1–5 days, **L** is more than a week.

---

## 1. Should the backend do every calculation the frontend does?

**For anything that matters, yes.** That means any number that is saved, exported, reported, or used as an input to another calculation. The frontend does not need to give up all its math. These rules split the work:

| Rule | What it covers | Where it runs |
|---|---|---|
| **R1. Authoritative** | Saved curves, report and deliverable numbers, and any parameter derived from data (e.g. `hi_hc`, calibrated m, TVD) | Backend only. The frontend shows what the backend returns. |
| **R2. Interactive preview** | Pickett/Hingle overlays, slider previews, water-leg fit previews | Frontend may compute, but only if (a) shared golden test vectors cover the function, (b) the UI labels it as a preview, and (c) the backend recomputes it on save. |
| **R3. Presentation** | Axis scaling, display unit conversion, plot geometry, colours, mobility-to-track mapping | Frontend only |

I don't recommend running the Python code in the browser (Pyodide/WASM). It adds 10 MB or more of download and seconds of numpy start-up time. Golden test vectors fix the drift problem for much less.

### What the frontend computes today

- **Most physics is R2, and nothing enforces parity.** `saturation.ts`, `continuousM.ts`, `waterLegCalibration.ts`, `poreThroat.ts`, `permTransform.ts`, `coreParityMetrics.ts` and `bulkVolumes.ts` copy Python functions by hand. The only guard is a "Mirrors quick_pp.X, keep in sync" comment. The frontend has no `*.test.ts` files and no vitest setup. `tests/test_ssot_reference.py` checks documentation anchors and formula *strings*, not numbers.
- **These break R1:**
  - **Trajectory / TVD ✔.** `InspectorAncillary.svelte` (around lines 1684 and 2872) runs minimum curvature in TS (`trajectory.ts`) and writes `TVD`/`TVDSS` into `wellData.curves`.
    - The tab-save path never calls the backend `calculate_tvd`.
    - The recalculate path calls it, but swallows errors (`console.warn`).
    - The DB table `WellSurvey` stores only md/inc/azim, so whatever TVD is in use downstream comes from TS.
    - TS and Python differ on duplicate-MD handling and on extrapolation above and below the survey.
    - TVD feeds temperature, which feeds Rw, which feeds Sw and SHF height.
  - **`hi_hc`.** The frontend computes it (`effectiveHcHydrogenIndex`) and sends the value as a parameter. The backend already has `qaqc.estimate_hc_hydrogen_index` and also receives `rho_hc` and `hc_fluid_type`, so it could compute HI itself.
  - **Calibrated m / slope** from `waterLegCalibration.ts` becomes a backend input. In TS, Rwb is only floored at 1e-4; Python also clips Rwb to 100 and temperature to [2, 250] °C.
- **Two temperature models exist.**
  - `tempPressureProfile.ts` uses 75 °F surface and 1.5 °F/100 ft.
  - `saturation.ts` / `formation_temperature_c` use 25 °C surface and 30 °C/km.
  - The same well can therefore show different temperatures in the T/P QC plot and in the Rw/Sw calculation.

---

## 2. Physics and technical correctness

| # | Issue | Location | Effect | Fix | Effort |
|---|---|---|---|---|---|
| P1 ✔ | **Hill-Shirley-Klein Qv uses ppm where the equation needs eq/L (normality).** Code: `(vclb/phit)/(0.084*ppm**-0.5 + 0.22)` | `saturation.py::estimate_qv_hill` | Qv is overestimated about 1.9× at 10,000 ppm and about 1.3× at 100,000 ppm. Waxman-Smits Sw comes out too low (optimistic). | Convert ppm to normality first: `N = ppm·ρw/58,443`. Add a reference-value test. | S |
| P2 ✔ | **Waxman-Smits default B is the 25 °C form** (`3.83(1-0.83e^{-0.5/Rw})`), applied to Rw at formation temperature. The default `Qv = 0.3` is applied silently. | `saturation.py::waxman_smits_saturation` | At 90 °C, Juhasz B is about 3.5× higher than the 25 °C value. Swt is pessimistic whenever a caller leaves out B. | Add a `temp_c` argument and default to `estimate_b_waxman_smits(T, Rw)`. Make Qv required, or warn when it is defaulted. | S |
| P3 ✔ | **`estimate_temperature_gradient` returns a temperature, not a gradient.** The imperial branch returns °F while the docs say °C, and the 32 °C surface value is hidden. `/saturation/rw` feeds the `temp_grad` field straight into a function that expects formation °C. The endpoint's own example (`0.025`) would be treated as 0.025 °C. | `saturation.py:868`, `services/saturation.py` `/temp_grad`, `/rw`, `schemas/saturation_rw.py` | Wrong Rw for any client of these legacy endpoints | Deprecate both endpoints in favour of `/rw_at_depth` (already correct), or rename the field to `temp_c` and use `formation_temperature_c`. | S |
| P4 ✔ | **The Archie endpoint hardcodes a=1 and n=2.** The schema doesn't expose them and the response doesn't report them. | `services/saturation.py::estimate_swt_archie` | Hidden parameters, so results can't be traced | Expose a and n with bounds and echo them in the response. | S |
| P5 ✔ | **Invalid inputs are handled differently by each solver.** Waxman-Smits and Dual-Water start from `np.ones`, so missing data becomes **Sw = 1.0**. Simandoux returns NaN. Archie and Indonesian don't mask or clip, so they can return Sw > 1 or inf. | `saturation.py` | Missing logs turn into fake water, which biases averages and pay flags. | One rule for all solvers: NaN for invalid input, optional `clip=True` that returns the clipped count. Run a regression check first, because saved curves will change. | S–M |
| P6 ✔ | **The "Simandoux" function is a modified form.** It uses `Vsh/Rsh·Sw`, while the 1963 original has no Sw in the shale term. Neither documented variant (original, or modified with `(1-Vsh)`) is offered, and there are no references. | `saturation.py::simandoux_saturation` | Mislabelled method. An auditor comparing against Techlog or IP will see a mismatch. | Rename it (e.g. `simandoux_modified`). Add the variants with a `variant=` key and add citations. | S |
| P7 ✔ | **NMR:** `np.sum(t2_dist)` has no `axis`, so a depth×bins array collapses to one number. The "PHIE" it returns is really FFI (cutoff ≥ 33 ms). | `porosity.py::nmr_porosity` | Wrong for logs, and the porosity label is wrong | Use `axis=-1`. Return MPHI/CBW/BVI/FFI with a 3 ms CBW cutoff. | S |
| P8 ✔ | **Schmoker trend returns percent**, while the rest of the library uses fractions. It is a carbonate correlation, and the docstring doesn't say so. | `porosity.py::porosity_trend` | 100× scaling error for callers | Return a fraction and document the scope. | S |
| P9 ✔ | **Net-pay cutoff key fallback.** A `PHIE` cutoff key is compared against the `phit` array. | `ressum.py::flag_interval` | Applies an effective-porosity cutoff to total porosity, which is optimistic in shaly sands | Raise an error when the cutoff basis doesn't match the curve basis (`quick_pp.basis` already has the contract). | S |
| P10 | `porosity_correction_averaging`: the default `weighted` method `(2φD+φN)/3` is not a standard method. `gaymard` and `gas` are the same formula. | `porosity.py` | Confusing method list | Drop the duplicate and document each method. | S |
| P11 | Monte Carlo samples parameters independently. Oil only (no GIIP / Bg), no NTG term, no lognormal or triangular distributions. | `uncertainty.py` | The P10–P90 spread is wrong whenever inputs are correlated (e.g. φ and Sw). | Add Iman-Conover rank correlation, a GIIP formula, NTG, and lognormal/triangular distributions. | M |
| P12 | Kozeny-Carman calls its output mD, but with a dimensionless S it has no physical unit. | `permeability.py` | Misleading units | Give S in 1/cm, or label the function as calibration-only. | S |
| P13 ✔ | `effective_porosity` doesn't clip at 0, and `estimate_qv_ward` leaves out `a`. | `porosity.py`, `saturation.py` | Edge cases | Clip and add `a`. | S |

**Checked and correct ✔:**
- Larionov, Clavier and Steiber Vsh transforms, with clipping and NaN preserved.
- Density porosity, Wyllie, and the root choice in Raymer-Hunt-Gardner.
- The Waxman-Smits solver (closed form when n = 2, bisection otherwise).
- Bateman-Konen Gen-9 plus Arps, and its exact inverse.
- Juhasz B.
- Swe↔Swt conversion that conserves HCPV.
- Timur, Coates and Tixier in fraction units.
- Pore-volume-weighted Sw, and HCPV = Σ φ(1−Sw)h.
- Cardwell-Parsons permeability averages.
- Leverett J constant 0.2166, with its derivation documented.

**Standard methods still missing:**
- Shale-corrected density porosity
- Iterative neutron-density gas correction (Gaymard-Poupon)
- Thomas, Brooks-Corey and Lambda (Wright-Woody) saturation-height functions
- Overton-Lipson Rmf
- The NMR CBW/BVI/FFI split

---

## 3. Transparency and auditability

| # | Gap | Evidence | Industry practice |
|---|---|---|---|
| A1 ✔ | **Calculations are not logged.** `AuditLog` exists, but only auth code writes to it (`utils/auth.py::record_audit_event`). | `database/models.py` `AuditLog`; every caller is in `services/auth.py` | Every derived curve should trace to who, when, which method and parameters, which inputs, and which code version. Techlog and IP do this with versioned parameter sets. OSDU records carry `ancestry.parents`. |
| A2 ✔ | **Derived curves are overwritten in place.** `Curve` has only `mnemonic/unit/description`, and `uq_well_id_mnemonic` lets a new PHIT replace the old one. `CurveData` has no revision. | `models.py` `Curve`, `CurveData` | Curves should carry source type (raw, derived, edited), run id and version, and earlier versions should be kept. |
| A3 | **Parameter sets are mutable JSON** in `Well.config_data` / `Project.config_data`, merged and overwritten at about 10 call sites. Timestamps are `Text`, naive local time, with no `updated_by`. | `workspace.py`, `database.py`, `rock_typing.py` | Parameter sets should be append-only and versioned, with UTC timestamps and the user recorded. |
| A4 ✔ | **Calculation endpoints return bare arrays** (`[{"SWT": x}]`). The response has no method, equation, the parameters actually used (defaults included), units, or counts of NaN or clipped samples. `_safe_float` turns conversion failures into `0.0`. | `services/saturation.py::_parse_and_respond`, `services/porosity.py` | The response should explain itself, so users can see what the backend did. |
| A5 | **No code fingerprint on stored results.** `__version__` appears in exports only. There is no git SHA, dependency lock hash or input-data hash. | grep: no `hashlib`/`sha256` in the backend | A stored result should be reproducible from (code version, parameters, input hash). |
| A6 | **No unit system.** There is no pint. `meas_system` is a free string. `UnitSpec.depth_scale_from` treats any unknown string as metres. Salinity basis (ppm by weight vs mg/L) is not explicit at the API. | `config.py` `VARS`, `deliverables/units.py` | Energistics Unit of Measure Standard symbols, with conversion at the system boundary |
| A7 | **The same constants have different defaults in different places:** | `config.py`, `schemas/*` | One registry of named constants, each with a citation |
| | • Reservoir-summary cutoffs: 0.4/0.05/0.95 (`Config`), 0.3/0.1/0.75 (`schemas/ressum.InputData`), 0.4/0.01/0.9 (uncertainty/upscale schemas) | | |
| | • Silt-line angle: 119 vs 117 | | |
| | • Quartz density: 2.64 vs 2.65 | | |
| | • Water density: 1.0 vs 1.02 | | |
| | • Default salinity: 30k vs 35k ppm | | |
| | • Temperature: 25 °C/30 °C/km vs 75 °F/1.5 °F/100 ft | | |
| A8 | **Schemas don't validate ranges** in Archie, porosity and ressum (no bounds on φ, Rw, m). Cutoffs are untyped `dict`. Method fields are free `str`. `fluid_density.py` is the good example to copy. | `schemas/` | Validate inputs at the trust boundary |
| A9 | **OpenAPI descriptions have no equations or citations**, even though the docstrings have them (Juhasz, Bateman-Konen, Archie). | `services/*` | `/docs` should explain the methods. |
| A10 | **No numeric regression tests against published or golden results.** Only Batzle-Wang is checked against a published reference. | `tests/` | Golden CPI regression tests plus textbook worked examples (Crain, Asquith/Krygowski, Gen-9 chart points) |

**Already done well:**
- `curve_lineage` on LAS import, and raw curves kept alongside `*_MOD` curves.
- The handover `CPI_Parameters_Manifest.json` (version stamp, UTC time).
- PRMS-aligned resource assessment with cutoff justification.
- Validation gates, including GATE-04 for calibration provenance.
- The core-calibration audit.
- `swirr_provenance` / `perm_provenance`.
- The `quick_pp.basis` contract tests.
- The SSOT markdown registry, which is a good place to hang the "explain this calculation" UI.

---

## 4. Prioritised plan

### Phase 0: correctness fixes (about 1 week; high impact, low effort)
1. P1 HSK Qv units, P2 Waxman-Smits B temperature and default Qv, P3 temperature/Rw legacy endpoints, P4 Archie hidden a and n, P7 NMR, P8 Schmoker units, P9 cutoff basis check. **S each.**
2. P5 one invalid-input rule for all saturation solvers. **S–M.** First capture a baseline of current outputs on the demo wells, because saved curves will change.
3. P6 Simandoux rename and variants. **S.**

Each fix gets a test against a published or hand-calculated reference value.

### Phase 1: one source of truth between frontend and backend (about 2 weeks)
4. **Shared golden vectors** (`tests/golden/*.json`) asserted by both pytest and a new vitest suite. Cover: Rw(T, S), salinity↔Rw, Arps, the m models, Clavier Rwb, HC HI, minimum-curvature cases (duplicate MD, extrapolation, deviated well), bulk volumes, permeability transforms and core-parity metrics. Run them in CI (`.github/workflows/ci.yml`). **M.** This change gives the most consistency for the effort.
5. **Trajectory follows R1:**
   - Every survey save calls `calculate_tvd` and uses its TVD/TVDSS. Errors are shown to the user, not swallowed.
   - TS minimum curvature is kept for preview only.
   - Agree on one rule for duplicate MDs and one for extrapolation.
   
   **S–M.**
6. **`hi_hc` follows R1:** the backend derives it from `rho_hc` + `hc_fluid_type`. A user override is accepted only as a named field, `hi_hc_override`. **S.**
7. **One geothermal model per project**, served by the backend and used by both the T/P QC plot and Rw. Remove the 75 °F / 1.5 °F/100 ft defaults from TS. **M.**
8. **Constants registry:** a single `quick_pp/constants.py` with a value, unit and citation for each constant. Serve it at `GET /quick_pp/constants` so the frontend reads it instead of hardcoding. Point all schema defaults at it. **M.**

### Phase 2: transparency for users (about 2–3 weeks)
9. **A standard response envelope for calculations:**
   ```json
   {
     "method": "waxman_smits", "equation": "Swt^n + Rw·B·Qv·Swt^(n-1) = a·Rw/(φt^m·Rt)",
     "reference": "Waxman & Smits (1968) SPEJ 8(2)", "ssot_anchor": "method-waxman-smits",
     "params_used": {"a": {"value": 1.0, "source": "default"}, "B": {"value": 7.9, "source": "juhasz_1981(T,Rw)"}},
     "inputs": {"RT": {"curve_id": 12, "unit": "ohm.m"}, "PHIT": {...}},
     "units": {"SWT": "v/v"},
     "qc": {"n": 4000, "n_nan_in": 37, "n_clipped_hi": 12, "n_clipped_lo": 0},
     "warnings": ["Qv defaulted to 0.3 meq/cm3"],
     "run_id": "…", "code_version": "x.y.z+gitsha",
     "values": [...]
   }
   ```
   Record where each parameter came from (`user`, `project`, `zone`, `calibrated`, `default`). In practice, a hidden default is the most common audit finding. **M.**
10. **A "Calculation details" panel** in each Inspector that renders the envelope and links to the existing SSOT anchor, which already contains the LaTeX equations. **M.**
11. **Range validation** with `ge/le/gt` bounds and `Literal` enums across the schemas, using `fluid_density.py` as the template. Generate OpenAPI descriptions from the docstrings so equations and citations appear in `/docs`. **S–M.**

### Phase 3: audit trail and reproducibility (about 3–4 weeks; needs DB migrations, so back up first)
12. **A `CalcRun` table:**

    | Field | Contents |
    |---|---|
    | `run_id` | run identifier |
    | `user_id` | who ran it |
    | `ts_utc` | when |
    | `module` | which module |
    | `method` | which method |
    | `params_resolved` | JSON, defaults included |
    | `input_curves` | ids plus a content hash of each |
    | `output_curves` | ids |
    | `qc` | QC counts |
    | `warnings` | warnings raised |
    | `code_version`, `git_sha` | code fingerprint |

    Write a row from `saveModuleComputed` and the workspace compute paths. **M–L.**
13. **Versioned parameter sets:** an append-only `ParameterSet(version, parent_version, author, ts_utc, payload)` table. `config_data` keeps only a pointer to the active version. **M–L.**
14. **Curve lineage:** add `source_type`, `run_id` and `version` to `Curve`. Keep earlier derived versions (or N of them) instead of replacing them through `uq_well_id_mnemonic`. **L.**
15. **Report appendix:** methods, equations, parameters by zone, cutoffs, parameter-set version, run ids, code version, and an analyst/reviewer sign-off block. **M.**
16. **UTC timestamps** stored as typed columns, plus `updated_by`. **S–M** (migration).

### Phase 4: extend to industry standards (as needed)
17. **Units:** Energistics UoM symbols on `Curve.unit`, pint at the API boundary, strict enums for depth and temperature units, and an explicit salinity basis (`ppm_wt` NaCl-equivalent). **M–L.**
18. **Uncertainty:** correlated Monte Carlo, GIIP, NTG, lognormal/triangular distributions (P11). **M.**
19. **Missing methods** listed in §2. **M each.**
20. **Standards references in reports and exports:** LAS 2.0/3.0 conformance on export, API RP 40 for core data, SPE-PRMS 2018 (already present), and OSDU WellLog-style `ancestry` in handover packages. **M.**

### Impact vs effort

| | Low effort | Medium effort | High effort |
|---|---|---|---|
| **High impact** | Phase 0 (1–3), 5, 6 | 4, 7, 8, 9, 10 | 12, 13, 14 |
| **Medium impact** | 11, 16 | 15, 18 | 17 |
| **Lower impact** | P10, P12, P13 | 19, 20 | |

Recommended order: Phase 0, then golden vectors (4), then the R1 fixes (5–6), then the response envelope and Calculation details panel (9–10), then `CalcRun` and versioned parameters (12–13). Golden vectors should come before any further moving of code between frontend and backend, because they are what catch drift during that work.
