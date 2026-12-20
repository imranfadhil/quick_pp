"""AST guardrails for petrophysical literature provenance and citation hygiene.

Designed as a non-blocking ratchet:
1. `[CITATION NEEDED]` placeholders always fail across `quick_pp/` so agents
   cannot merge unverified or half-finished references.
2. Public math functions in `PHYSICS_MODULES` must include `References` and
   `Assumptions` (or `Notes`) sections in their docstrings, UNLESS they are:
   - Listed in `LEGACY_PROVENANCE_BASELINE` (pre-existing tech debt ratchet), or
   - Pure non-equation plumbing prefixed with `_` or tagged `# provenance: exempt`
     on the `def` line / decorator.

To generate the initial baseline for existing code so CI passes on day one:
    python tests/test_petrophysics_provenance_guardrails.py --print-baseline
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REPO_ROOT / "quick_pp"

# Scope ONLY to core subsurface physics/math modules (adjust filenames to match your tree).
# Non-existent paths are safely skipped so this never breaks if a module lives under core/.
PHYSICS_MODULES: tuple[str, ...] = (
    "porosity.py",
    "saturation.py",
    "permeability.py",
    "ressum.py",
    "rock_type.py",
    "uncertainty.py",
    "upscaling.py",
    "depth_alignment.py",
    "rock_physics/geomechanics.py",
    "scal.py",
    "borehole_corrections.py",
    "source_rock.py",
    "fluid_type.py",
    "lithology/multi_mineral.py",
)

# Plumbing/IO prefixes that typically do not implement subsurface equations
UTILITY_NAME_PREFIXES: tuple[str, ...] = (
    "plot_",
    "load_",
    "save_",
    "export_",
    "format_",
    "parse_",
    "validate_columns",
    "to_",
    "from_",
)

# Populate once via `--print-baseline` so legacy code doesn't block CI.
# Ratchet rule: never add NEW functions here; remove entries as docstrings are upgraded.
LEGACY_PROVENANCE_BASELINE: frozenset[str] = frozenset(
    {
        "borehole_corrections.py::apply_environmental_corrections",
        "borehole_corrections.py::build_qc_weighting_exclude_mask",
        "borehole_corrections.py::classify_invasion_profile",
        "borehole_corrections.py::confidence_weighted_curve",
        "borehole_corrections.py::density_mudcake_correction",
        "borehole_corrections.py::detect_flatline",
        "borehole_corrections.py::detect_sonic_cycle_skip",
        "borehole_corrections.py::detect_spikes",
        "borehole_corrections.py::detect_vendor_corrected_curves",
        "borehole_corrections.py::get_tool_profile",
        "borehole_corrections.py::gr_borehole_correction",
        "borehole_corrections.py::invert_invasion_profile",
        "borehole_corrections.py::nphi_environmental_correction",
        "borehole_corrections.py::nphi_matrix_conversion",
        "borehole_corrections.py::resistivity_borehole_correction",
        "borehole_corrections.py::resistivity_invasion_correction",
        "fluid_type.py::brine_apparent_density",
        "fluid_type.py::brine_density",
        "fluid_type.py::classify_fluid_types",
        "fluid_type.py::density_to_gradient",
        "fluid_type.py::estimate_fluid_properties",
        "fluid_type.py::estimate_rho_mf_at_depth",
        "fluid_type.py::fit_pressure_gradient",
        "fluid_type.py::fix_fluid_segregation",
        "fluid_type.py::fluid_contact_plot",
        "fluid_type.py::gas_composition_analysis",
        "fluid_type.py::gas_hydrogen_mass_fraction",
        "fluid_type.py::gradient_to_density",
        "fluid_type.py::hydrocarbon_apparent_density",
        "fluid_type.py::hydrostatic_pressure",
        "fluid_type.py::live_oil_hydrogen_mass_fraction",
        "fluid_type.py::obm_filtrate_density",
        "scal.py::brooks_corey_gas_oil_relperm",
        "scal.py::brooks_corey_relperm",
        "scal.py::carlson_scanning_curve",
        "scal.py::compute_welge_diagnostics",
        "scal.py::corey_gas_oil_relperm",
        "scal.py::corey_relperm",
        "scal.py::correct_core_data",
        "scal.py::craig_wettability_summary",
        "scal.py::dean_stark_cbw_correction",
        "scal.py::estimate_cbw_from_qv",
        "scal.py::estimate_rock_compressibility",
        "scal.py::evaluate_three_phase_grid",
        "scal.py::extract_endscale_endpoints",
        "scal.py::extract_relperm_endpoints",
        "scal.py::fit_endpoint_rock_quality_correlation",
        "scal.py::fit_grain_density_correlation",
        "scal.py::fit_grain_density_correlation_multivariate",
        "scal.py::fit_land_trapping",
        "scal.py::fit_relperm",
        "scal.py::fit_relperm_by_rock_type",
        "scal.py::gas_water_relperm",
        "scal.py::generate_jfunc_table",
        "scal.py::generate_scal_uncertainty_cases",
        "scal.py::generate_sgof_table",
        "scal.py::generate_swfn_sgfn_tables",
        "scal.py::generate_swgf_tables",
        "scal.py::generate_swof_table",
        "scal.py::grain_density_from_correlation",
        "scal.py::grain_density_from_correlation_multivariate",
        "scal.py::humidity_to_total_porosity",
        "scal.py::killough_scanning_curve",
        "scal.py::klinkenberg_permeability_correction",
        "scal.py::land_trapped_saturation",
        "scal.py::let_gas_oil_relperm",
        "scal.py::let_relperm",
        "scal.py::normalize_gas_saturation",
        "scal.py::normalize_water_saturation",
        "scal.py::overburden_permeability_correction",
        "scal.py::overburden_poroperm_correction",
        "scal.py::overburden_porosity_correction",
        "scal.py::pc_lab_to_reservoir",
        "scal.py::predict_endpoint_from_correlation",
        "scal.py::qc_relperm_sample",
        "scal.py::rebase_relperm_curves",
        "scal.py::skjaeveland_imbibition_pc",
        "scal.py::three_phase_kro",
    }
)

_REF_HEADER_RE = re.compile(r"(?im)^\s*references?\s*(?::|\n\s*-{3,})")
_ASSUMP_HEADER_RE = re.compile(
    r"(?im)^\s*(?:assumptions?|validity|notes?)\s*(?::|\n\s*-{3,})"
)
_CITATION_PLACEHOLDER_RE = re.compile(r"\[CITATION\s+NEEDED\]", re.IGNORECASE)
_EXEMPT_COMMENT_RE = re.compile(r"#\s*provenance:\s*exempt\b", re.IGNORECASE)


def _is_exempt_utility(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef, source_lines: list[str]
) -> bool:
    if func_node.name.startswith("_") or func_node.name.startswith(
        UTILITY_NAME_PREFIXES
    ):
        return True
    # Check def line and immediately preceding decorator/comment lines for `# provenance: exempt`
    start_idx = max(0, func_node.lineno - 3)
    end_idx = min(len(source_lines), func_node.lineno + 1)
    snippet = "\n".join(source_lines[start_idx:end_idx])
    return bool(_EXEMPT_COMMENT_RE.search(snippet))


def collect_missing_provenance() -> list[tuple[str, str]]:
    """Return `(key, reason)` pairs for physics functions missing provenance."""
    violations: list[tuple[str, str]] = []

    for rel_mod in PHYSICS_MODULES:
        mod_path = PACKAGE_ROOT / rel_mod
        if not mod_path.is_file():
            continue

        source = mod_path.read_text(encoding="utf-8")
        source_lines = source.splitlines()
        tree = ast.parse(source, filename=str(mod_path))

        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if _is_exempt_utility(node, source_lines):
                continue

            key = f"{rel_mod}::{node.name}"
            doc = ast.get_docstring(node) or ""

            missing_parts: list[str] = []
            if not _REF_HEADER_RE.search(doc):
                missing_parts.append("References:")
            if not _ASSUMP_HEADER_RE.search(doc):
                missing_parts.append("Assumptions: (or Validity:/Notes:)")

            if missing_parts:
                violations.append((key, f"missing {', '.join(missing_parts)}"))

    return violations


def test_no_unresolved_citation_placeholders_in_quick_pp() -> None:
    """Block merge if an agent left `[CITATION NEEDED]` anywhere in quick_pp/."""
    hits: list[str] = []
    if not PACKAGE_ROOT.is_dir():
        return

    for py_file in PACKAGE_ROOT.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _CITATION_PLACEHOLDER_RE.search(line):
                rel = py_file.relative_to(REPO_ROOT).as_posix()
                hits.append(f"{rel}:{lineno}: {line.strip()}")

    assert not hits, (
        "Unresolved [CITATION NEEDED] markers found. Supply a verified primary "
        "citation before finishing:\n  " + "\n  ".join(hits)
    )


def test_new_petrophysics_functions_include_literature_provenance() -> None:
    """Enforce literature References + Assumptions on new physics functions."""
    raw_violations = collect_missing_provenance()
    unbaselined = [
        f"{key} ({reason})"
        for key, reason in raw_violations
        if key not in LEGACY_PROVENANCE_BASELINE
    ]

    assert not unbaselined, (
        "Public petrophysical calculation functions must document primary "
        "literature `References:` and `Assumptions:` (or `Validity:`/`Notes:`).\n"
        "If a function is pure non-physics plumbing, prefix with `_` or add "
        "`# provenance: exempt` above `def`.\n"
        "Violations:\n  " + "\n  ".join(unbaselined)
    )


def test_legacy_provenance_baseline_has_no_stale_entries() -> None:
    """Ratchet: once a legacy function gets documented or removed, drop it from baseline."""
    current_missing_keys = {key for key, _ in collect_missing_provenance()}
    resolved_or_missing = sorted(
        key
        for key in LEGACY_PROVENANCE_BASELINE
        if (PACKAGE_ROOT / key.split("::")[0]).is_file()
        and key not in current_missing_keys
    )
    assert not resolved_or_missing, (
        "Great news—these legacy functions now satisfy provenance (or were renamed)! "
        "Remove them from LEGACY_PROVENANCE_BASELINE to tighten the ratchet:\n  "
        + "\n  ".join(resolved_or_missing)
    )


if __name__ == "__main__":
    if "--print-baseline" in sys.argv:
        items = sorted(key for key, _ in collect_missing_provenance())
        print("LEGACY_PROVENANCE_BASELINE: frozenset[str] = frozenset({")
        for item in items:
            print(f'    "{item}",')
        print("})")
