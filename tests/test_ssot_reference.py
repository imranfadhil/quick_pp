"""Tests for Petrophysical Single-Source-of-Truth (SSOT) synchronization, Tier 2 methods, and drift guards."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from quick_pp.app.backend.mcp_server import tool_get_workflow_technical_reference
from quick_pp.app.backend.services.ssot_reference import (
    METHOD_ALIASES,
    STEP_ALIASES,
    SSOTReferenceRegistry,
    get_method_reference,
    get_reference_by_anchor,
    get_step_reference,
    query_workflow_reference,
)
from quick_pp.app.backend.services.ssot_reference import router as reference_router

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_WORKFLOWS = REPO_ROOT / "docs" / "workflows"
DOCS_METHODS = DOCS_WORKFLOWS / "methods"
DOCS_API = REPO_ROOT / "docs" / "api"
MKDOCS_YML = REPO_ROOT / "mkdocs.yml"
FRONTEND_SHELL = (
    REPO_ROOT / "quick_pp" / "app" / "frontend" / "src" / "lib" / "components" / "shell"
)


def test_single_well_step_1_and_2_swapped_in_ssot():
    """Step 1 must be Well & Ancillary and Step 2 must be Data & QA/QC across SSOT."""
    reg = SSOTReferenceRegistry()

    sw1_num = reg.get_step_reference("single-well", "1")
    sw1_id = reg.get_step_reference("single-well", "ancillary")
    assert "{#sw-step-1-ancillary}" in sw1_num
    assert sw1_num == sw1_id
    assert "Hole Sections" in sw1_num
    assert "Minimum Curvature" in sw1_num

    sw2_num = reg.get_step_reference("single-well", "2")
    sw2_id = reg.get_step_reference("single-well", "qaqc")
    assert "{#sw-step-2-qaqc}" in sw2_num
    assert sw2_num == sw2_id
    assert "BADHOLE" in sw2_num
    assert "INVASION_PROFILE" in sw2_num


def test_all_step_aliases_resolve_to_existing_markdown_anchors():
    """Every alias in STEP_ALIASES must resolve to a parsed Tier 1 anchor with non-empty body."""
    reg = SSOTReferenceRegistry()
    reg._ensure_loaded()

    for scope, alias_map in STEP_ALIASES.items():
        anchors = reg._cache[scope]["anchors"]
        for alias, target_anchor in alias_map.items():
            assert target_anchor in anchors, (
                f"Alias '{alias}' in scope '{scope}' points to missing anchor '{target_anchor}'"
            )
            section_text = reg.get_step_reference(scope, alias)
            lines = [ln.strip() for ln in section_text.splitlines() if ln.strip()]
            assert len(lines) >= 2, (
                f"Anchor '{target_anchor}' for '{scope}:{alias}' has an empty body"
            )


def test_all_method_aliases_resolve_to_existing_tier2_anchors():
    """Every alias in METHOD_ALIASES must resolve to a non-empty Tier 2 anchor in docs/workflows/methods/."""
    reg = SSOTReferenceRegistry()
    reg._ensure_loaded()

    method_anchors = reg._cache["methods"]["anchors"]
    assert method_anchors, (
        "Expected Tier 2 anchors parsed from docs/workflows/methods/*.md"
    )

    for alias, target_anchor in METHOD_ALIASES.items():
        assert target_anchor in method_anchors, (
            f"METHOD_ALIASES['{alias}'] points to missing Tier 2 anchor '{target_anchor}'"
        )
        content = get_method_reference(alias)
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        assert len(lines) >= 3, (
            f"Tier 2 anchor '{target_anchor}' (alias '{alias}') has an empty/stub body"
        )
        meta = get_reference_by_anchor(target_anchor)
        assert meta is not None
        assert meta["scope"] == "methods"
        assert meta["source"].startswith("docs/workflows/methods/")


def test_single_well_step_4_and_5_swapped_in_ssot():
    """Step 4 must be Saturation and Step 5 must be Permeability across SSOT."""
    reg = SSOTReferenceRegistry()

    sw4_num = reg.get_step_reference("single-well", "4")
    sw4_id = reg.get_step_reference("single-well", "saturation")
    assert "{#sw-step-4-saturation}" in sw4_num
    assert sw4_num == sw4_id
    assert "Archie" in sw4_num
    assert "FLUID_TYPE" in sw4_num

    sw5_num = reg.get_step_reference("single-well", "5")
    sw5_id = reg.get_step_reference("single-well", "perm")
    assert "{#sw-step-5-perm}" in sw5_num
    assert sw5_num == sw5_id
    assert "Buckles" in sw5_num
    assert "SWIRR_BUCKLES" in sw5_num


def test_permeability_ssot_accuracy_and_fzi_scope_placement():
    """Single-well perm must reflect Choo/KC/Timur/Tixier/Coates accurately; FZI belongs in multi-well."""
    sw_perm = get_step_reference("single-well", "perm")
    assert "{#sw-step-5-perm}" in sw_perm
    # Choo equation: A * phit^B / 10^(6*Vclay + 3*Vsilt) and B = m * ((2/C) + 1) + 2
    assert "6 V_{\\text{clay}} + 3 V_{\\text{silt}}" in sw_perm
    assert "\\frac{2}{C} + 1" in sw_perm
    # Kozeny-Carman, Timur, Tixier, Coates (matching quick_pp/permeability.py fraction v/v formulas)
    assert "5 S^2 (1 - \\phi_t)^2" in sw_perm
    assert "0.136 \\cdot (100\\phi_t)^{4.4}" in sw_perm
    assert "62{,}500 \\cdot \\phi_t^6" in sw_perm
    assert "100\\,\\phi_e^2" in sw_perm
    # FZI should not be claimed as a single-well Step 4 output curve
    output_line = next(ln for ln in sw_perm.splitlines() if "**Output Curves:**" in ln)
    assert "FZI" not in output_line
    assert "RQI" not in output_line

    # FZI and power-law PERM_TRANS live in Multi-Well Steps 3 & 4
    mw_rt = get_step_reference("multi-well", "fzi")
    assert "{#mw-step-3-rock-typing}" in mw_rt
    assert "0.0314" in mw_rt
    assert "ROCK_FLAG" in mw_rt

    mw_pt = get_step_reference("multi-well", "perm-transform")
    assert "{#mw-step-4-perm-transform}" in mw_pt
    assert "PERM_TRANS" in mw_pt
    assert "a_k \\cdot \\phi^{b_k}" in mw_pt


def test_frontend_stepper_and_guide_anchors_match_ssot_markdown():
    """Anchors referenced in WorkflowStepper.svelte and WorkflowGuideSheet.svelte must match Tier 1 SSOT."""
    reg = SSOTReferenceRegistry()
    reg._ensure_loaded()
    all_doc_anchors = set(reg._cache["single-well"]["anchors"]) | set(
        reg._cache["multi-well"]["anchors"]
    )

    stepper_src = (FRONTEND_SHELL / "WorkflowStepper.svelte").read_text(
        encoding="utf-8"
    )
    guide_src = (FRONTEND_SHELL / "WorkflowGuideSheet.svelte").read_text(
        encoding="utf-8"
    )

    stepper_anchors = set(
        re.findall(
            r"'(sw-(?:step|standalone)-[\w\-]+|mw-(?:step|standalone)-[\w\-]+)'",
            stepper_src,
        )
    )
    guide_ids = set(
        re.findall(
            r'id=["\']((?:sw|mw)-(?:level-1-2-diagrams|step-[\w\-]+|standalone-[\w\-]+))["\']',
            guide_src,
        )
    )

    assert stepper_anchors, "Expected step anchors in WorkflowStepper.svelte"
    assert guide_ids, "Expected section IDs in WorkflowGuideSheet.svelte"
    assert stepper_anchors.issubset(all_doc_anchors), (
        f"Stepper anchors missing in docs/workflows: {stepper_anchors - all_doc_anchors}"
    )
    assert guide_ids == all_doc_anchors, (
        f"Mismatch between WorkflowGuideSheet IDs and docs/workflows anchors: "
        f"only_in_guide={guide_ids - all_doc_anchors}, only_in_docs={all_doc_anchors - guide_ids}"
    )

    # Verify Choo formula in WorkflowGuideSheet matches quick_pp implementation (default 6/3 or tunable c_clay/c_silt)
    assert (
        "10^(c_clay·V_clay + c_silt·V_silt)" in guide_src
        or "10^(6·V_clay + 3·V_silt)" in guide_src
    )
    assert "PERM_TRANS" in guide_src


def test_query_workflow_reference_tier1_step_routing():
    """Tier 1 step-scoped queries should route accurately to the corresponding workflow steps."""
    hs_hits = query_workflow_reference(
        "hole sections bit size rmf", scope="single-well", include_methods=False
    )
    assert hs_hits and hs_hits[0]["anchor"] == "sw-step-1-ancillary"

    inv_hits = query_workflow_reference(
        "radial invasion rxo di sigma sensor confidence",
        scope="single-well",
        include_methods=False,
    )
    assert inv_hits and inv_hits[0]["anchor"] == "sw-step-2-qaqc"

    sens_hits = query_workflow_reference(
        "cutoff sensitivity prms hcpv cardwell parsons",
        scope="single-well",
        include_methods=False,
    )
    assert sens_hits and sens_hits[0]["anchor"] == "sw-step-6-ressum"

    da_hits = query_workflow_reference(
        "inter-log depth alignment tie-in cross-correlation",
        scope="single-well",
        include_methods=False,
    )
    assert da_hits and da_hits[0]["anchor"] == "sw-step-2-qaqc"

    hingle_hits = query_workflow_reference(
        "hingle plot sethi haworth mud-gas pixler",
        scope="single-well",
        include_methods=False,
    )
    assert hingle_hits and hingle_hits[0]["anchor"] == "sw-step-4-saturation"

    cloud_hits = query_workflow_reference(
        "cloud transform p-field variogram geostatistics perm_cloud",
        scope="multi-well",
        include_methods=False,
    )
    assert cloud_hits and cloud_hits[0]["anchor"] == "mw-step-4-perm-transform"

    pj_hits = query_workflow_reference(
        "pseudo-j leverett global fit height formulation",
        scope="multi-well",
        include_methods=False,
    )
    assert pj_hits and pj_hits[0]["anchor"] == "mw-step-5-shf"

    fac_hits = query_workflow_reference(
        "vshale drt core facies spearman concordance",
        scope="multi-well",
        include_methods=False,
    )
    assert fac_hits and fac_hits[0]["anchor"] == "mw-step-3-rock-typing"

    desc_hits = query_workflow_reference(
        "auto-facies core_description classify_core_descriptions ditto",
        scope="single-well",
        include_methods=False,
    )
    assert desc_hits and desc_hits[0]["anchor"] == "sw-step-1-ancillary"

    dst_hits = query_workflow_reference(
        "dst_calibration commingled kh_share group_perf_tests",
        scope="single-well",
        include_methods=False,
    )
    assert dst_hits and dst_hits[0]["anchor"] == "sw-step-5-perm"

    bv_hits = query_workflow_reference(
        "bulk volumes sxo_tier_rxo cbw bvwe bvh_mov buckles estimate_rwb",
        scope="single-well",
        include_methods=False,
    )
    assert bv_hits and bv_hits[0]["anchor"] == "sw-step-4-saturation"

    sec_hits = query_workflow_reference(
        "wellsectioncanvas lod tiering track presets",
        scope="multi-well",
        include_methods=False,
    )
    assert sec_hits and sec_hits[0]["anchor"] == "mw-step-5-shf"

    swr_hits = query_workflow_reference(
        "fit_j_sw_with_swr profile-likelihood huber",
        scope="multi-well",
        include_methods=False,
    )
    assert swr_hits and swr_hits[0]["anchor"] == "mw-standalone-scal-relperm"

    rem_hits = query_workflow_reference(
        "fpt_remarks classify_fpt_remark lost_seal supercharged",
        scope="multi-well",
        include_methods=False,
    )
    assert rem_hits and rem_hits[0]["anchor"] == "mw-standalone-fpt"

    deliv_hits = query_workflow_reference(
        "deliverables full_handover static_model dynamic_model satnum petrel cmg",
        scope="multi-well",
        include_methods=False,
    )
    assert deliv_hits and deliv_hits[0]["anchor"] == "mw-standalone-deliverables"


def test_tier2_method_retrieval_and_mcp_routing():
    """Deep-dive queries and MCP calls must retrieve granular Tier 2 method specs with real sources."""
    rho_hits = query_workflow_reference(
        "auto iterative rho_fl_tier mud zonal profile batzle wang gaymard poupon",
        scope="single-well",
    )
    assert rho_hits and rho_hits[0]["scope"] == "methods"
    assert rho_hits[0]["source"] == "docs/workflows/methods/fluid_density.md"

    hc_hits = query_workflow_reference(
        "invaded zone standard sxo flushed zone dynamic p-t constant scalar hi_hc",
        scope="single-well",
    )
    assert hc_hits and hc_hits[0]["scope"] == "methods"
    assert hc_hits[0]["source"] == "docs/workflows/methods/hc_correction.md"

    bh_hits = query_workflow_reference(
        "reconstruct_badhole_nd anti-circularity nphi_scope severe_only castagna",
        scope="single-well",
    )
    assert bh_hits and bh_hits[0]["scope"] == "methods"
    assert bh_hits[0]["source"] == "docs/workflows/methods/badhole_and_coal.md"

    gate_hits = query_workflow_reference(
        "GATE-08 4-stage static dynamic stoiip reconciliation hcpv_dynamic_swof",
        scope="multi-well",
    )
    assert gate_hits and gate_hits[0]["scope"] == "methods"
    assert (
        gate_hits[0]["source"]
        == "docs/workflows/methods/gate_checks_and_deliverables.md"
    )

    # MCP tool returns accurate Tier 2 source path on both query and direct method alias
    mcp_q = tool_get_workflow_technical_reference(
        scope="single-well",
        query="crossplot vs invaded zone vs flushed zone dynamic p-t hc correction",
    )
    assert mcp_q["found"] is True
    assert mcp_q["source"] == "docs/workflows/methods/hc_correction.md"

    mcp_m = tool_get_workflow_technical_reference(
        scope="methods",
        step="rho-fluid",
    )
    assert mcp_m["source"] == "docs/workflows/methods/fluid_density.md"
    assert "Auto Iterative" in mcp_m["reference_content"]


def test_all_tier1_and_api_links_to_tier2_methods_resolve():
    """Every markdown link pointing to docs/workflows/methods/ must resolve to an existing file and anchor."""
    reg = SSOTReferenceRegistry()
    reg._ensure_loaded()
    method_anchors = set(reg._cache["methods"]["anchors"])

    link_re = re.compile(
        r"\((?:\.\./workflows/)?methods/([\w\-]+\.md)(?:#([\w\-]+))?\)"
    )
    files_to_check = [
        DOCS_WORKFLOWS / "index.md",
        DOCS_WORKFLOWS / "single_well.md",
        DOCS_WORKFLOWS / "multi_well.md",
        *sorted(DOCS_METHODS.glob("*.md")),
        *sorted(DOCS_API.glob("*.md")),
    ]

    checked_links = 0
    for md_file in files_to_check:
        text = md_file.read_text(encoding="utf-8")
        for target_file, target_anchor in link_re.findall(text):
            checked_links += 1
            assert (DOCS_METHODS / target_file).is_file(), (
                f"Broken Tier 2 file link in {md_file.relative_to(REPO_ROOT)}: methods/{target_file}"
            )
            if target_anchor:
                assert target_anchor in method_anchors, (
                    f"Broken Tier 2 anchor link in {md_file.relative_to(REPO_ROOT)}: "
                    f"methods/{target_file}#{target_anchor}"
                )

    assert checked_links >= 20, (
        "Expected Tier 1 & Tier 3 docs to cross-link Tier 2 method specs"
    )


def test_all_tier2_method_files_registered_in_mkdocs():
    """Every file in docs/workflows/methods/*.md must be registered in mkdocs.yml and vice versa."""
    disk_files = {p.name for p in DOCS_METHODS.glob("*.md")}
    mkdocs_src = MKDOCS_YML.read_text(encoding="utf-8")
    nav_files = set(re.findall(r"workflows/methods/([\w\-]+\.md)", mkdocs_src))

    assert disk_files, (
        "Expected Tier 2 method markdown files in docs/workflows/methods/"
    )
    assert disk_files == nav_files, (
        f"Mismatch between docs/workflows/methods/ and mkdocs.yml: "
        f"unregistered={disk_files - nav_files}, missing_on_disk={nav_files - disk_files}"
    )


def test_gate_checks_parity_with_codebase():
    """Every CHK-* in services/report/ and GATE-* in deliverables/validators.py must be documented in Tier 2."""
    report_dir = REPO_ROOT / "quick_pp" / "app" / "backend" / "services" / "report"
    report_src = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted(report_dir.glob("*.py"))
    )
    validators_src = (
        REPO_ROOT / "quick_pp" / "deliverables" / "validators.py"
    ).read_text(encoding="utf-8")
    gates_doc = (DOCS_METHODS / "gate_checks_and_deliverables.md").read_text(
        encoding="utf-8"
    )

    code_chks = set(re.findall(r"\bCHK-\d{2}\b", report_src))
    code_gates = set(re.findall(r"\bGATE-\d{2}\b", validators_src))

    assert code_chks, "Expected CHK-XX checks in report.py"
    assert code_gates, "Expected GATE-XX checks in deliverables/validators.py"

    missing_chks = {c for c in code_chks if c not in gates_doc}
    missing_gates = {g for g in code_gates if g not in gates_doc}

    assert not missing_chks, f"Undocumented report gate checks: {sorted(missing_chks)}"
    assert not missing_gates, (
        f"Undocumented deliverables gate checks: {sorted(missing_gates)}"
    )


def test_tier3_api_docs_stay_thin():
    """Tier 3 docs/api/*.md files should remain concise pointers + mkdocstrings directives."""
    bloated = []
    for api_file in sorted(DOCS_API.glob("*.md")):
        line_count = len(api_file.read_text(encoding="utf-8").splitlines())
        if line_count > 45:
            bloated.append((api_file.name, line_count))
    assert not bloated, (
        f"Tier 3 API docs exceed thinness budget (>45 lines) — move theory prose to Tier 2: {bloated}"
    )


def test_reference_api_endpoints():
    """Read-only /quick_pp/reference endpoints should serve Tier 1 and Tier 2 anchors cleanly."""
    app = FastAPI()
    app.include_router(reference_router, prefix="/quick_pp")
    client = TestClient(app)

    list_resp = client.get("/quick_pp/reference", params={"scope": "methods"})
    assert list_resp.status_code == 200
    payload = list_resp.json()
    assert payload["count"] >= len(set(METHOD_ALIASES.values()))

    anchor_resp = client.get("/quick_pp/reference/method-hc-pt-profiles")
    assert anchor_resp.status_code == 200
    anchor_data = anchor_resp.json()
    assert anchor_data["anchor"] == "method-hc-pt-profiles"
    assert anchor_data["source"] == "docs/workflows/methods/hc_correction.md"
    assert "Dynamic P-T" in anchor_data["content"]

    alias_resp = client.get("/quick_pp/reference/rho-fluid")
    assert alias_resp.status_code == 200
    assert alias_resp.json()["anchor"] == "method-fluid-density-modes"

    search_resp = client.get(
        "/quick_pp/reference/search", params={"q": "let corey fallback"}
    )
    assert search_resp.status_code == 200
    assert search_resp.json()["count"] >= 1

    missing_resp = client.get("/quick_pp/reference/does-not-exist-anchor")
    assert missing_resp.status_code == 404


def test_petrophysical_workflow_coverage_anchor_and_asset():
    """Synthesized 10-phase workflow coverage matrix and visual asset must stay intact in SSOT."""
    ref = get_reference_by_anchor("petrophysical-workflow-coverage")
    assert ref is not None
    assert ref["scope"] == "overview"
    assert ref["source"] == "docs/workflows/index.md"
    for phase_num in range(1, 11):
        assert f"**Phase {phase_num}:" in ref["content"]
    assert "External" in ref["content"] or "external" in ref["content"]
    assert (
        "SPWLA / SPE / PRMS petrophysical interpretation standard" not in ref["content"]
    )

    legacy_ref = get_reference_by_anchor("industry-reference-workflow")
    assert legacy_ref is not None
    assert legacy_ref["anchor"] == "petrophysical-workflow-coverage"

    index_text = (DOCS_WORKFLOWS / "index.md").read_text(encoding="utf-8")
    assert "Industry-Standard Reference Workflow" not in index_text
    img_paths = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", index_text)
    assert img_paths, "Expected embedded workflow image in docs/workflows/index.md"
    for rel_path in img_paths:
        resolved = (DOCS_WORKFLOWS / rel_path).resolve()
        assert resolved.is_file(), f"Missing workflow documentation image: {rel_path}"


def test_docs_display_math_arithmatex_hygiene():
    """Display math blocks in MkDocs markdown must use properly indented multi-line $$ fences.

    Python-Markdown uses 4-space list indentation and pymdownx.arithmatex requires block
    ``$$`` delimiters at column 0 of the detented block with surrounding blank lines;
    otherwise Arithmatex falls back to inline ``$...$`` matching and renders literal outer
    dollar signs around equations.
    """
    docs_root = REPO_ROOT / "docs"
    violations: list[str] = []
    for md_path in sorted(docs_root.rglob("*.md")):
        lines = md_path.read_text(encoding="utf-8").splitlines()
        in_code = False
        in_math = False
        open_indent = 0
        rel = md_path.relative_to(REPO_ROOT)
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            if "$$" not in stripped:
                continue
            if stripped != "$$":
                violations.append(
                    f"{rel}:{idx}: use multi-line $$ fences, not inline $$"
                )
                continue
            indent = len(line) - len(line.lstrip(" "))
            if indent % 4 != 0:
                violations.append(
                    f"{rel}:{idx}: $$ indent ({indent}) must be a multiple of 4 spaces"
                )
            if not in_math:
                in_math = True
                open_indent = indent
                if idx > 1 and lines[idx - 2].strip() != "":
                    violations.append(
                        f"{rel}:{idx}: missing blank line before opening $$"
                    )
            else:
                if indent != open_indent:
                    violations.append(
                        f"{rel}:{idx}: closing $$ indent ({indent}) != opening ({open_indent})"
                    )
                if idx < len(lines) and lines[idx].strip() != "":
                    violations.append(
                        f"{rel}:{idx}: missing blank line after closing $$"
                    )
                in_math = False
        if in_math:
            violations.append(f"{rel}: unclosed $$ display math block")

    assert not violations, "Display math formatting issues:\n" + "\n".join(violations)


def test_provenance_drawer_and_step_ssot_anchors_resolve():
    """Provenance drawer must target /quick_pp/reference/{anchor} and all declared anchors must resolve."""
    drawer_path = (
        REPO_ROOT
        / "quick_pp"
        / "app"
        / "frontend"
        / "src"
        / "lib"
        / "components"
        / "workbench"
        / "CalculationProvenanceDrawer.svelte"
    )
    drawer_src = drawer_path.read_text(encoding="utf-8")
    assert "/quick_pp/reference/by-anchor/" not in drawer_src
    assert "/quick_pp/reference/{anchor}" in drawer_src

    single_pat = re.compile(r"ssot_anchor\s*[:=]\s*['\"]([^'\"]+)['\"]")
    list_pat = re.compile(r"ssot_anchors\s*[:=]\s*\[([^\]]+)\]", re.DOTALL)
    str_pat = re.compile(r"['\"]([^'\"]+)['\"]")

    referenced: dict[str, set[str]] = {}
    for root in (
        REPO_ROOT / "quick_pp" / "app" / "backend",
        REPO_ROOT / "quick_pp" / "app" / "frontend" / "src",
    ):
        for path in root.rglob("*"):
            if path.suffix not in {".py", ".svelte", ".ts"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for match in single_pat.finditer(text):
                referenced.setdefault(match.group(1), set()).add(
                    str(path.relative_to(REPO_ROOT))
                )
            for match in list_pat.finditer(text):
                for anchor in str_pat.findall(match.group(1)):
                    referenced.setdefault(anchor, set()).add(
                        str(path.relative_to(REPO_ROOT))
                    )

    assert referenced, "Expected ssot_anchor/ssot_anchors declarations across modules"
    missing = {
        anchor: sorted(files)
        for anchor, files in sorted(referenced.items())
        if get_reference_by_anchor(anchor) is None
    }
    assert not missing, f"Unresolvable provenance SSOT anchors: {missing}"


def test_depth_trim_tight_streak_electrical_and_zone_inventory_ssot_routing():
    """Depth trimming, tight streaks, electrical zones, zone inventory, core parity & SGOF must resolve cleanly."""
    trim_ref = get_step_reference("single-well", "depth-trim")
    assert "{#sw-step-2-qaqc}" in trim_ref
    assert "DepthIntervalTrimPanel" in trim_ref

    tight_ref = get_step_reference("single-well", "tight-streak")
    assert "{#sw-step-3-litho-poro}" in tight_ref
    assert "TIGHT_FLAG" in tight_ref

    elec_ref = get_method_reference("electrical-zones")
    assert "electrical_zones" in elec_ref

    zinv_ref = get_step_reference("multi-well", "zone-inventory")
    assert "{#mw-step-1-inventory}" in zinv_ref
    assert "zone_inventory" in zinv_ref

    parity_ref = get_step_reference("multi-well", "core-parity")
    assert "{#mw-step-2-qaqc}" in parity_ref
    assert "core_parity" in parity_ref

    sgof_ref = get_method_reference("sgof")
    assert "gas_oil" in sgof_ref and "SGOF" in sgof_ref
