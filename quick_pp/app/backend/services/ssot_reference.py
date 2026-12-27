"""Petrophysical Single-Source-of-Truth (SSOT) Reference Service.

Implements a two-tier SSOT backed by ``docs/workflows/``:

- **Tier 1 (Workflow SSOT):** ``index.md``, ``single_well.md``, and ``multi_well.md``
  contain step-level overviews, curve I/O contracts, core governing equations, and
  compact mode comparison tables. ``get_step_reference()`` returns Tier 1 sections
  so automatic per-turn chat grounding stays compact.
- **Tier 2 (Technical Method Specs):** ``docs/workflows/methods/*.md`` are
  auto-discovered and indexed by ``{#method-...}`` anchors. ``get_method_reference()``,
  ``get_reference_by_anchor()``, and ``query_workflow_reference()`` serve these
  deep-dive specs on demand to the AI assistant, MCP server, and UI popovers.

Sections are addressed by their ``{#anchor}`` tags, so renaming an anchor requires
updating ``STEP_ALIASES`` or ``METHOD_ALIASES``. The porosity-saturation basis
contract is defined in ``index.md`` and enforced in code by ``quick_pp.basis``.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query

from quick_pp import logger


def _resolve_docs_workflows_dir() -> Path:
    """Locate ``docs/workflows`` across editable checkouts and Docker site-packages mounts."""
    candidates = [
        Path(__file__).resolve().parents[4] / "docs" / "workflows",
        Path.cwd() / "docs" / "workflows",
        Path("/code/docs/workflows"),
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


_DOCS_WORKFLOWS_DIR = _resolve_docs_workflows_dir()

# Tier 1 step aliases to normalize step IDs between frontend state and markdown anchors
STEP_ALIASES: Dict[str, Dict[str, str]] = {
    "single-well": {
        "overview": "sw-level-1-2-diagrams",
        "diagrams": "sw-level-1-2-diagrams",
        "ancillary": "sw-step-1-ancillary",
        "header": "sw-step-1-ancillary",
        "hole-sections": "sw-step-1-ancillary",
        "hole_sections": "sw-step-1-ancillary",
        "fluids": "sw-step-1-ancillary",
        "fluid-systems": "sw-step-1-ancillary",
        "pressure-system": "sw-step-1-ancillary",
        "fault-block": "sw-step-1-ancillary",
        "rca": "sw-step-1-ancillary",
        "electrical-zones": "sw-step-1-ancillary",
        "electrical_zones": "sw-step-1-ancillary",
        "core-description": "sw-step-1-ancillary",
        "auto-facies": "sw-step-1-ancillary",
        "fpt-remarks": "sw-step-1-ancillary",
        "trajectory": "sw-step-1-ancillary",
        "survey": "sw-step-1-ancillary",
        "tops": "sw-step-1-ancillary",
        "1": "sw-step-1-ancillary",
        "qaqc": "sw-step-2-qaqc",
        "conditioning": "sw-step-2-qaqc",
        "env-corr": "sw-step-2-qaqc",
        "env_corr": "sw-step-2-qaqc",
        "invasion": "sw-step-2-qaqc",
        "depth-alignment": "sw-step-2-qaqc",
        "depth_alignment": "sw-step-2-qaqc",
        "tie-in": "sw-step-2-qaqc",
        "sp-qc": "sw-step-2-qaqc",
        "imputation": "sw-step-2-qaqc",
        "depth-trim": "sw-step-2-qaqc",
        "depth-interval": "sw-step-2-qaqc",
        "curve-provenance": "sw-step-2-qaqc",
        "splice": "sw-step-2-qaqc",
        "deconv": "sw-step-2-qaqc",
        "resolution": "sw-step-2-qaqc",
        "enhancement": "sw-step-2-qaqc",
        "enhancer": "sw-step-2-qaqc",
        "2": "sw-step-2-qaqc",
        "litho-poro": "sw-step-3-litho-poro",
        "litho_poro": "sw-step-3-litho-poro",
        "lithology": "sw-step-3-litho-poro",
        "porosity": "sw-step-3-litho-poro",
        "vsh": "sw-step-3-litho-poro",
        "vshale": "sw-step-3-litho-poro",
        "carbonate": "sw-step-3-litho-poro",
        "rhob-recon": "sw-step-3-litho-poro",
        "badhole-recon": "sw-step-3-litho-poro",
        "dtc-recon": "sw-step-3-litho-poro",
        "sonic-recon": "sw-step-3-litho-poro",
        "nphi-recon": "sw-step-3-litho-poro",
        "coal": "sw-step-3-litho-poro",
        "coal-flag": "sw-step-3-litho-poro",
        "tight-streak": "sw-step-3-litho-poro",
        "tight_flag": "sw-step-3-litho-poro",
        "kerogen": "sw-step-3-litho-poro",
        "multi-mineral": "sw-step-3-litho-poro",
        "rhg": "sw-step-3-litho-poro",
        "raymer-hunt-gardner": "sw-step-3-litho-poro",
        "hc-corr": "sw-step-3-litho-poro",
        "thomas-stieber": "sw-step-3-litho-poro",
        "3": "sw-step-3-litho-poro",
        "saturation": "sw-step-4-saturation",
        "sat": "sw-step-4-saturation",
        "archie": "sw-step-4-saturation",
        "waxman-smits": "sw-step-4-saturation",
        "dual-water": "sw-step-4-saturation",
        "rwb": "sw-step-4-saturation",
        "bulk-volumes": "sw-step-4-saturation",
        "bulk_volumes": "sw-step-4-saturation",
        "sxo": "sw-step-4-saturation",
        "simandoux": "sw-step-4-saturation",
        "indonesian": "sw-step-4-saturation",
        "fluid-typing": "sw-step-4-saturation",
        "fluid_typing": "sw-step-4-saturation",
        "hingle": "sw-step-4-saturation",
        "pickett": "sw-step-4-saturation",
        "sp": "sw-step-4-saturation",
        "rw-sp": "sw-step-4-saturation",
        "sethi": "sw-step-4-saturation",
        "humble": "sw-step-4-saturation",
        "byrnes-cluff": "sw-step-4-saturation",
        "mud-gas": "sw-step-4-saturation",
        "gas-composition": "sw-step-4-saturation",
        "haworth": "sw-step-4-saturation",
        "basis": "sw-step-4-saturation",
        "hcpv": "sw-step-4-saturation",
        "4": "sw-step-4-saturation",
        "perm": "sw-step-5-perm",
        "permeability": "sw-step-5-perm",
        "choo": "sw-step-5-perm",
        "kozeny-carman": "sw-step-5-perm",
        "kozeny_carman": "sw-step-5-perm",
        "timur": "sw-step-5-perm",
        "tixier": "sw-step-5-perm",
        "coates": "sw-step-5-perm",
        "morris-biggs": "sw-step-5-perm",
        "morris_biggs": "sw-step-5-perm",
        "buckles": "sw-step-5-perm",
        "dst": "sw-step-5-perm",
        "commingled": "sw-step-5-perm",
        "kh": "sw-step-5-perm",
        "5": "sw-step-5-perm",
        "ressum": "sw-step-6-ressum",
        "summary": "sw-step-6-ressum",
        "cutoffs": "sw-step-6-ressum",
        "blocking": "sw-step-6-ressum",
        "upscaling": "sw-step-6-ressum",
        "netpay": "sw-step-6-ressum",
        "6": "sw-step-6-ressum",
        "report": "sw-step-7-report",
        "cpi": "sw-step-7-report",
        "gate-checks": "sw-step-7-report",
        "7": "sw-step-7-report",
        # Standalone Lab Module
        "scal": "sw-standalone-core-pc",
        "core": "sw-standalone-core-pc",
        "pc": "sw-standalone-core-pc",
        "shift": "sw-standalone-core-pc",
        "depth-shift": "sw-standalone-core-pc",
        "tie-points": "sw-standalone-core-pc",
        "core-parity": "sw-standalone-core-pc",
        "lab": "sw-standalone-core-pc",
        # Standalone Source Rock / TOC Module
        "toc": "sw-standalone-source-rock",
        "source_rock": "sw-standalone-source-rock",
        "source-rock": "sw-standalone-source-rock",
        "passey": "sw-standalone-source-rock",
    },
    "multi-well": {
        "overview": "mw-level-1-2-diagrams",
        "diagrams": "mw-level-1-2-diagrams",
        "inventory": "mw-step-1-inventory",
        "zone-inventory": "mw-step-1-inventory",
        "curve-availability": "mw-step-1-inventory",
        "1": "mw-step-1-inventory",
        "qaqc": "mw-step-2-qaqc",
        "conditioning-audit": "mw-step-2-qaqc",
        "normalization": "mw-step-2-qaqc",
        "norm": "mw-step-2-qaqc",
        "strat-norm": "mw-step-2-qaqc",
        "core-parity": "mw-step-2-qaqc",
        "2": "mw-step-2-qaqc",
        "rock-typing": "mw-step-3-rock-typing",
        "rock_typing": "mw-step-3-rock-typing",
        "fzi": "mw-step-3-rock-typing",
        "winland": "mw-step-3-rock-typing",
        "lucia": "mw-step-3-rock-typing",
        "rqi": "mw-step-3-rock-typing",
        "vshale-drt": "mw-step-3-rock-typing",
        "facies": "mw-step-3-rock-typing",
        "basis": "mw-step-3-rock-typing",
        "3": "mw-step-3-rock-typing",
        "perm-transform": "mw-step-4-perm-transform",
        "perm_transform": "mw-step-4-perm-transform",
        "perm": "mw-step-4-perm-transform",
        "cloud-transform": "mw-step-4-perm-transform",
        "p-field": "mw-step-4-perm-transform",
        "geostatistics": "mw-step-4-perm-transform",
        "variogram": "mw-step-4-perm-transform",
        "global-fit": "mw-step-4-perm-transform",
        "4": "mw-step-4-perm-transform",
        "shf": "mw-step-5-shf",
        "leverett": "mw-step-5-shf",
        "pseudo-j": "mw-step-5-shf",
        "pseudo_j": "mw-step-5-shf",
        "choo": "mw-step-5-shf",
        "choo-shf": "mw-step-5-shf",
        "skelt": "mw-step-5-shf",
        "saturation-height": "mw-step-5-shf",
        "well-section": "mw-step-5-shf",
        "lod": "mw-step-5-shf",
        "5": "mw-step-5-shf",
        "volumetrics": "mw-step-6-volumetrics",
        "uncertainty": "mw-step-6-volumetrics",
        "stoiip": "mw-step-6-volumetrics",
        "giip": "mw-step-6-volumetrics",
        "monte-carlo": "mw-step-6-volumetrics",
        "lhs": "mw-step-6-volumetrics",
        "6": "mw-step-6-volumetrics",
        "report": "mw-step-7-report",
        "fdp": "mw-step-7-report",
        "dossier": "mw-step-7-report",
        "7": "mw-step-7-report",
        # Cross-cutting Deliverables Export
        "deliverables": "mw-standalone-deliverables",
        "export": "mw-standalone-deliverables",
        "handover": "mw-standalone-deliverables",
        "petrel": "mw-standalone-deliverables",
        "eclipse": "mw-standalone-deliverables",
        "cmg": "mw-standalone-deliverables",
        "prms": "mw-standalone-deliverables",
        # Standalone Modules
        "batch-evaluation": "mw-standalone-batch-evaluation",
        "batch_evaluation": "mw-standalone-batch-evaluation",
        "evaluation": "mw-standalone-batch-evaluation",
        "batch": "mw-standalone-batch-evaluation",
        "swirr-corr": "mw-standalone-scal-relperm",
        "swirr": "mw-standalone-scal-relperm",
        "swr": "mw-standalone-scal-relperm",
        "scal": "mw-standalone-scal-relperm",
        "relperm": "mw-standalone-scal-relperm",
        "swof": "mw-standalone-scal-relperm",
        "sgof": "mw-standalone-scal-relperm",
        "gas-oil": "mw-standalone-scal-relperm",
        "let": "mw-standalone-scal-relperm",
        "brooks-corey": "mw-standalone-scal-relperm",
        "corey": "mw-standalone-scal-relperm",
        "fpt": "mw-standalone-fpt",
        "pressure": "mw-standalone-fpt",
        "contacts": "mw-standalone-fpt",
        "fwl": "mw-standalone-fpt",
        "goc": "mw-standalone-fpt",
        "owc": "mw-standalone-fpt",
        "compartment": "mw-standalone-fpt",
        "fault-block": "mw-standalone-fpt",
        "pressure-system": "mw-standalone-fpt",
        "gradient": "mw-standalone-fpt",
        "mdt": "mw-standalone-fpt",
        "rft": "mw-standalone-fpt",
        "fpt-remarks": "mw-standalone-fpt",
        "remarks": "mw-standalone-fpt",
        "rt-classifier": "mw-standalone-rt-classifier",
        "classifier": "mw-standalone-rt-classifier",
        "drt": "mw-standalone-rt-classifier",
        "ml-training": "mw-standalone-ml-training",
        "ml_training": "mw-standalone-ml-training",
        "ml": "mw-standalone-ml-training",
        "piml": "mw-standalone-ml-training",
        "conformal": "mw-standalone-ml-training",
    },
}

# Tier 2 technical method aliases -> {#method-...} anchors in docs/workflows/methods/*.md
METHOD_ALIASES: Dict[str, str] = {
    # 1. Environment & Borehole QC
    "env-corr": "method-env-corrections",
    "borehole-env": "method-env-corrections",
    "radial-invasion": "method-radial-invasion",
    "sensor-confidence": "method-sensor-confidence",
    "depth-alignment": "method-depth-alignment",
    "sp-qc": "method-sp-baseline-qc",
    "strat-norm": "method-stratigraphic-normalization",
    "imputation": "method-imputation-modes",
    "depth-trim": "method-imputation-modes",
    "depth-interval": "method-imputation-modes",
    "curve-provenance": "method-imputation-modes",
    # 2. Resolution Enhancement
    "resolution-enhancement": "method-resolution-enhancement",
    "deconv": "method-resolution-enhancement",
    "huber-deconv": "method-deconv-solvers",
    # 3. Bad-Hole & Coal
    "badhole-flagging": "method-badhole-flagging",
    "coal-flagging": "method-coal-flagging",
    "tight-streak": "method-coal-flagging",
    "badhole-recon": "method-badhole-reconstruction",
    "badhole-treatment": "method-badhole-reconstruction",
    # 4. Lithology & Thin Beds
    "lithology-models": "method-lithology-models",
    "multi-mineral": "method-multi-mineral-solver",
    "carbonate": "method-carbonate-and-vugs",
    "thomas-stieber": "method-thomas-stieber",
    "shale-porosity": "method-shale-porosity-and-kerogen",
    # 5. Fluid Density & Fluid Systems
    "rho-fluid": "method-fluid-density-modes",
    "fluid-density": "method-fluid-density-modes",
    "rho-fl-iterative": "method-fluid-density-iterative",
    "fluid-systems": "method-fluid-systems-pt",
    # 6. Hydrocarbon Correction
    "hc-corr": "method-hc-correction-modes",
    "hc-correction": "method-hc-correction-modes",
    "hc-pt": "method-hc-pt-profiles",
    "hc-targets": "method-hc-target-modes",
    # 7. Permeability & DST
    "perm-models": "method-perm-empirical-models",
    "swirr-sources": "method-perm-swirr-sources",
    "dst-calibration": "method-dst-kh-calibration",
    # 8. Saturation & Fluid Typing
    "water-saturation": "method-saturation-models",
    "saturation-models": "method-saturation-models",
    "dual-water": "method-dual-water-waxman-smits",
    "waxman-smits": "method-dual-water-waxman-smits",
    "rw-sp": "method-rw-and-sp",
    "continuous-m": "method-continuous-m",
    "electrical-zones": "method-continuous-m",
    "sxo-bulk-volumes": "method-sxo-and-bulk-volumes",
    "fluid-typing": "method-fluid-typing-modes",
    # 9. Core Prep & SCAL
    "core-depth-shift": "method-core-depth-shift",
    "core-stress-klinkenberg": "method-core-overburden-klinkenberg",
    "grain-density": "method-grain-density-correlation",
    "auto-facies": "method-core-description-autofacies",
    "scal-swirr": "method-scal-pc-swirr",
    "relperm": "method-relperm-and-swof",
    "sgof": "method-relperm-and-swof",
    "gas-oil-relperm": "method-relperm-and-swof",
    # 10. Rock Typing & Perm Transforms
    "rock-typing": "method-rock-typing-methods",
    "drt-cutoffs": "method-rock-typing-cutoffs",
    "perm-transforms": "method-perm-transform-models",
    "cloud-transform": "method-cloud-transform",
    # 11. FPT & SHF
    "fpt-compartments": "method-fpt-compartments",
    "fpt-remarks": "method-fpt-remarks-qc",
    "shf-scal": "method-shf-scal-models",
    "pseudo-j": "method-shf-pseudo-j",
    "shf-choo": "method-shf-choo",
    "choo-shf": "method-shf-choo",
    "fwl-optimizer": "method-fwl-contact-optimizer",
    # 12. Ressum, Upscaling & Volumetrics
    "ressum-cutoffs": "method-ressum-cutoffs",
    "upscaling": "method-log-blocking-upscaling",
    "volumetrics": "method-volumetrics-and-lhs",
    # 13. ML Rock Typing & Conformal
    "rt-classifier": "method-rt-classifier",
    "conformal-piml": "method-conformal-piml",
    # 14. Gate Checks & Deliverables
    "report-gates": "method-report-gate-checks",
    "deliverables-gates": "method-deliverables-gate-checks",
    "deliverables-profiles": "method-deliverables-profiles",
    "gate-checks": "method-report-gate-checks",
}

# Backwards-compatible aliases for renamed overview / Tier 1 anchors
OVERVIEW_ANCHOR_ALIASES: Dict[str, str] = {
    "industry-reference-workflow": "petrophysical-workflow-coverage",
    "workflow-coverage": "petrophysical-workflow-coverage",
}


class SSOTReferenceRegistry:
    """In-memory cache and parser for quick_pp Tier 1 workflow & Tier 2 method docs."""

    def __init__(self, docs_dir: Optional[Path] = None):
        self.docs_dir = docs_dir or _DOCS_WORKFLOWS_DIR
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._anchor_index: Dict[str, Dict[str, Any]] = {}
        self._last_loaded: float = 0.0

    def _ensure_loaded(self) -> None:
        """Reload docs if files have been modified or cache is empty."""
        now = time.time()
        if self._cache and (now - self._last_loaded < 5.0):
            return

        single_file = self.docs_dir / "single_well.md"
        multi_file = self.docs_dir / "multi_well.md"
        index_file = self.docs_dir / "index.md"
        methods_dir = self.docs_dir / "methods"

        if not single_file.is_file() and not multi_file.is_file():
            logger.warning("SSOT docs directory not found at: %s", self.docs_dir)
            return

        single_data = self._parse_markdown_file(
            single_file, "Single-Well Petrophysics", "docs/workflows/single_well.md"
        )
        multi_data = self._parse_markdown_file(
            multi_file, "Multi-Well Field Evaluation", "docs/workflows/multi_well.md"
        )
        overview_data = self._parse_markdown_file(
            index_file, "Dual-Space Workflow Architecture", "docs/workflows/index.md"
        )
        methods_data = self._parse_methods_dir(methods_dir)

        cache: Dict[str, Dict[str, Any]] = {
            "single-well": single_data,
            "multi-well": multi_data,
            "overview": overview_data,
            "methods": methods_data,
        }

        anchor_index: Dict[str, Dict[str, Any]] = {}
        for scope_key, sc_data in cache.items():
            sources = sc_data.get("anchor_sources", {})
            titles = sc_data.get("anchor_titles", {})
            for anchor_id, content in sc_data.get("anchors", {}).items():
                anchor_index[anchor_id] = {
                    "anchor": anchor_id,
                    "scope": scope_key,
                    "title": titles.get(anchor_id, anchor_id),
                    "source": sources.get(anchor_id, sc_data.get("source", "")),
                    "content": content,
                }

        self._cache = cache
        self._anchor_index = anchor_index
        self._last_loaded = now

    def _parse_methods_dir(self, methods_dir: Path) -> Dict[str, Any]:
        """Auto-discover and parse all Tier 2 markdown specs in docs/workflows/methods/."""
        combined_sections: Dict[str, str] = {}
        combined_anchors: Dict[str, str] = {}
        combined_sources: Dict[str, str] = {}
        combined_titles: Dict[str, str] = {}
        files: Dict[str, Dict[str, Any]] = {}

        if methods_dir.is_dir():
            for md_path in sorted(methods_dir.glob("*.md")):
                rel_source = f"docs/workflows/methods/{md_path.name}"
                parsed = self._parse_markdown_file(
                    md_path,
                    md_path.stem.replace("_", " ").title(),
                    rel_source,
                )
                files[md_path.stem] = parsed
                combined_sections.update(parsed["sections"])
                combined_anchors.update(parsed["anchors"])
                combined_sources.update(parsed["anchor_sources"])
                combined_titles.update(parsed["anchor_titles"])

        return {
            "title": "Technical Method Specifications",
            "source": "docs/workflows/methods/",
            "raw": "",
            "sections": combined_sections,
            "anchors": combined_anchors,
            "anchor_sources": combined_sources,
            "anchor_titles": combined_titles,
            "files": files,
        }

    def _parse_markdown_file(
        self, path: Path, title: str, source: str = ""
    ) -> Dict[str, Any]:
        """Extract structured sections and anchor blocks from a workflow markdown file."""
        if not path.is_file():
            return {
                "title": title,
                "source": source,
                "raw": "",
                "sections": {},
                "anchors": {},
                "anchor_sources": {},
                "anchor_titles": {},
            }

        raw = path.read_text(encoding="utf-8")
        sections: Dict[str, str] = {}
        anchors: Dict[str, str] = {}
        anchor_sources: Dict[str, str] = {}
        anchor_titles: Dict[str, str] = {}

        # Split on headers of level 2 or 3: ## or ###
        header_pattern = re.compile(r"^(#{2,3}\s+.*)$", re.MULTILINE)
        splits = header_pattern.split(raw)

        # First chunk before any header
        if splits:
            preamble = splits[0].strip()
            if preamble:
                sections["preamble"] = preamble

        blocks: List[Dict[str, Any]] = []
        for i in range(1, len(splits), 2):
            header_line = splits[i].strip()
            body_text = splits[i + 1].strip() if i + 1 < len(splits) else ""
            level = len(header_line) - len(header_line.lstrip("#"))
            anchor_match = re.search(r"\{#([\w\-]+)\}", header_line)
            anchor_tag = anchor_match.group(1) if anchor_match else None
            clean_title = re.sub(r"\{#[\w\-]+\}", "", header_line).lstrip("#").strip()
            combined_sec = f"{header_line}\n\n{body_text}".strip()
            blocks.append(
                {
                    "level": level,
                    "anchor": anchor_tag,
                    "title": clean_title,
                    "text": combined_sec,
                }
            )

        for idx, blk in enumerate(blocks):
            # Include nested deeper subheadings (e.g., ### under ##) that belong to this section
            parts = [blk["text"]]
            for nxt in blocks[idx + 1 :]:
                if nxt["level"] <= blk["level"]:
                    break
                if nxt["anchor"] is not None:
                    break
                parts.append(nxt["text"])
            full_sec = "\n\n".join(p for p in parts if p).strip()

            sections[blk["title"]] = full_sec
            if blk["anchor"]:
                anchor_tag = blk["anchor"]
                anchors[anchor_tag] = full_sec
                anchor_sources[anchor_tag] = source
                anchor_titles[anchor_tag] = blk["title"]

        return {
            "title": title,
            "source": source,
            "raw": raw,
            "sections": sections,
            "anchors": anchors,
            "anchor_sources": anchor_sources,
            "anchor_titles": anchor_titles,
        }

    def get_step_reference(self, scope: str, step: str) -> str:
        """Retrieve grounded Tier 1 markdown reference for a specific scope and step.

        When ``scope`` is ``"methods"`` (or ``step`` is a ``method-*`` anchor),
        resolves from Tier 2 method specifications.
        """
        self._ensure_loaded()
        scope_lower = scope.lower().strip()
        step_norm = step.lower().strip()

        if scope_lower == "methods" or step_norm.startswith("method-"):
            method_text = self.get_method_reference(step_norm)
            if method_text:
                return method_text

        scope_key = "multi-well" if "multi" in scope_lower else "single-well"

        # Map step ID to anchor tag
        anchor_tag = STEP_ALIASES.get(scope_key, {}).get(step_norm)
        scope_data = self._cache.get(scope_key, {})
        anchors = scope_data.get("anchors", {})

        if anchor_tag and anchor_tag in anchors:
            return anchors[anchor_tag]

        # Try partial match on section titles
        for title, content in scope_data.get("sections", {}).items():
            if step_norm in title.lower():
                return content

        # Fallback to overview or preamble
        if "sw-level-1-2-diagrams" in anchors and scope_key == "single-well":
            return anchors["sw-level-1-2-diagrams"]
        if "mw-level-1-2-diagrams" in anchors and scope_key == "multi-well":
            return anchors["mw-level-1-2-diagrams"]

        return scope_data.get("raw", "")[:2500]

    def get_method_reference(self, topic_or_anchor: str) -> str:
        """Retrieve a Tier 2 Technical Method Spec section by alias, anchor, or file stem."""
        self._ensure_loaded()
        key = topic_or_anchor.lower().strip().lstrip("#")
        methods_data = self._cache.get("methods", {})
        anchors = methods_data.get("anchors", {})

        # 1. Exact anchor
        if key in anchors:
            return anchors[key]

        # 2. Alias lookup
        mapped = METHOD_ALIASES.get(key) or METHOD_ALIASES.get(key.replace("_", "-"))
        if mapped and mapped in anchors:
            return anchors[mapped]

        # 3. File stem lookup (returns whole method file)
        files = methods_data.get("files", {})
        stem_key = key.replace("-", "_")
        if stem_key in files:
            return files[stem_key].get("raw", "")

        # 4. Partial match on method anchor or title
        for anchor_id, content in anchors.items():
            if key in anchor_id.lower():
                return content
        for title, content in methods_data.get("sections", {}).items():
            if key in title.lower():
                return content

        return ""

    def get_reference_by_anchor(self, anchor: str) -> Optional[Dict[str, Any]]:
        """Resolve any Tier 1 or Tier 2 anchor (or method alias) with provenance metadata."""
        self._ensure_loaded()
        key = anchor.lower().strip().lstrip("#")
        if key in self._anchor_index:
            return dict(self._anchor_index[key])

        mapped = (
            OVERVIEW_ANCHOR_ALIASES.get(key)
            or OVERVIEW_ANCHOR_ALIASES.get(key.replace("_", "-"))
            or METHOD_ALIASES.get(key)
            or METHOD_ALIASES.get(key.replace("_", "-"))
        )
        if mapped and mapped in self._anchor_index:
            return dict(self._anchor_index[mapped])

        return None

    def list_anchors(self, scope: Optional[str] = None) -> List[Dict[str, str]]:
        """List available SSOT anchors across Tier 1 and Tier 2."""
        self._ensure_loaded()
        items: List[Dict[str, str]] = []
        for anchor_id, meta in self._anchor_index.items():
            if scope and meta["scope"] != scope:
                continue
            items.append(
                {
                    "anchor": anchor_id,
                    "scope": meta["scope"],
                    "title": meta["title"],
                    "source": meta["source"],
                }
            )
        return items

    def query_reference(
        self,
        query: str,
        scope: Optional[str] = None,
        max_results: int = 3,
        include_methods: bool = True,
    ) -> List[Dict[str, Any]]:
        """Search SSOT Tier 1 workflow and Tier 2 method docs for keywords or formulas."""
        self._ensure_loaded()
        stopwords = {
            "a",
            "about",
            "above",
            "after",
            "again",
            "against",
            "all",
            "am",
            "an",
            "and",
            "any",
            "are",
            "as",
            "at",
            "be",
            "because",
            "been",
            "before",
            "being",
            "below",
            "between",
            "both",
            "but",
            "by",
            "can",
            "could",
            "did",
            "do",
            "does",
            "doing",
            "down",
            "during",
            "each",
            "few",
            "for",
            "from",
            "further",
            "had",
            "has",
            "have",
            "having",
            "he",
            "her",
            "here",
            "hers",
            "herself",
            "him",
            "himself",
            "his",
            "how",
            "i",
            "if",
            "in",
            "into",
            "is",
            "it",
            "its",
            "itself",
            "just",
            "me",
            "more",
            "most",
            "my",
            "myself",
            "no",
            "nor",
            "not",
            "now",
            "of",
            "off",
            "on",
            "once",
            "only",
            "or",
            "other",
            "our",
            "ours",
            "ourselves",
            "out",
            "over",
            "own",
            "same",
            "she",
            "should",
            "so",
            "some",
            "such",
            "than",
            "that",
            "the",
            "their",
            "theirs",
            "them",
            "themselves",
            "then",
            "there",
            "these",
            "they",
            "this",
            "those",
            "through",
            "to",
            "too",
            "under",
            "until",
            "up",
            "very",
            "was",
            "we",
            "were",
            "what",
            "when",
            "where",
            "which",
            "while",
            "who",
            "whom",
            "why",
            "with",
            "would",
            "you",
            "your",
            "yours",
            "yourself",
            "yourselves",
            "tell",
            "please",
            "average",
            "value",
        }
        raw_tokens = re.findall(r"\b[a-z0-9_-]{2,}\b", query.lower())
        meaningful_tokens = [t for t in raw_tokens if t not in stopwords]
        if not meaningful_tokens:
            return []

        results: List[Dict[str, Any]] = []
        if scope == "methods":
            scopes_to_search = ["methods"]
        elif scope and scope in self._cache:
            scopes_to_search = [scope]
            if include_methods and scope != "methods":
                scopes_to_search.append("methods")
        else:
            scopes_to_search = ["single-well", "multi-well"]
            if include_methods:
                scopes_to_search.append("methods")

        for sc in scopes_to_search:
            sc_data = self._cache.get(sc, {})
            anchors = sc_data.get("anchors", {})
            sources = sc_data.get("anchor_sources", {})

            for anchor_id, content in anchors.items():
                content_lower = content.lower()
                first_line = content.splitlines()[0] if content else anchor_id
                clean_header = (
                    re.sub(r"\{#[\w\-]+\}", "", first_line).lstrip("#").strip()
                )
                header_lower = clean_header.lower()

                title_matches = sum(
                    1
                    for token in meaningful_tokens
                    if token in header_lower or token in anchor_id.lower()
                )
                unique_body_matches = sum(
                    1 for token in set(meaningful_tokens) if token in content_lower
                )
                body_matches = sum(
                    content_lower.count(token) for token in meaningful_tokens
                )
                if title_matches > 0 or body_matches > 0:
                    # Reward covering more distinct query terms + header hits
                    score = (
                        title_matches * 6
                        + unique_body_matches * 3
                        + min(body_matches, 25)
                    )
                    results.append(
                        {
                            "scope": sc,
                            "anchor": anchor_id,
                            "title": clean_header,
                            "source": sources.get(anchor_id, sc_data.get("source", "")),
                            "score": score,
                            "content": content,
                        }
                    )

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:max_results]


# Singleton instance
ssot_registry = SSOTReferenceRegistry()


def get_step_reference(scope: str, step: str) -> str:
    """Convenience getter for active Tier 1 step reference."""
    return ssot_registry.get_step_reference(scope, step)


def get_method_reference(topic_or_anchor: str) -> str:
    """Convenience getter for Tier 2 Technical Method Spec reference."""
    return ssot_registry.get_method_reference(topic_or_anchor)


def get_reference_by_anchor(anchor: str) -> Optional[Dict[str, Any]]:
    """Convenience getter resolving any Tier 1 or Tier 2 anchor with provenance."""
    return ssot_registry.get_reference_by_anchor(anchor)


def query_workflow_reference(
    query: str,
    scope: Optional[str] = None,
    max_results: int = 3,
    include_methods: bool = True,
) -> List[Dict[str, Any]]:
    """Convenience query function across Tier 1 workflows and Tier 2 method specs."""
    return ssot_registry.query_reference(
        query, scope=scope, max_results=max_results, include_methods=include_methods
    )


# ---------------------------------------------------------------------------
# Lightweight Read-Only API Router for In-App Method Guide Popovers
# ---------------------------------------------------------------------------

router = APIRouter(prefix="/reference", tags=["SSOT Reference"])


@router.get("")
def list_ssot_references(
    scope: Optional[str] = Query(
        default=None,
        description="Optional scope filter: single-well, multi-well, overview, or methods",
    ),
) -> Dict[str, Any]:
    """List available Tier 1 workflow and Tier 2 technical method anchors."""
    items = ssot_registry.list_anchors(scope=scope)
    return {"count": len(items), "anchors": items}


@router.get("/search")
def search_ssot_references(
    q: str = Query(..., min_length=2, description="Search query"),
    scope: Optional[str] = Query(default=None),
    include_methods: bool = Query(default=True),
    limit: int = Query(default=3, ge=1, le=10),
) -> Dict[str, Any]:
    """Search across Tier 1 workflow SSOT and Tier 2 method specifications."""
    matches = query_workflow_reference(
        q, scope=scope, max_results=limit, include_methods=include_methods
    )
    return {"query": q, "count": len(matches), "matches": matches}


@router.get("/{anchor}")
def get_ssot_reference_anchor(anchor: str) -> Dict[str, Any]:
    """Return markdown content and provenance for a single Tier 1 or Tier 2 anchor."""
    item = get_reference_by_anchor(anchor)
    if not item:
        raise HTTPException(
            status_code=404,
            detail=f"SSOT reference anchor '{anchor}' not found.",
        )
    return item
