"""Audit and optimize quick_pp tutorial notebooks for Read the Docs and Git hygiene.

Since ``mkdocs.yml`` configures ``mkdocs-jupyter`` with ``execute: false``, tutorial
notebooks under ``notebooks/0[1-5]_*.ipynb`` must be committed with executed outputs
so plots and tables render on Read the Docs and GitHub. This helper keeps those
notebooks compact, clean, and free of leaked local paths or error tracebacks.

Usage:
    python scripts/tutorial_notebooks.py --check
    python scripts/tutorial_notebooks.py --optimize
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"

# Matches docs/hooks.py TUTORIAL_PATTERNS
TUTORIAL_PATTERNS = (
    "01_[0-9]_*.ipynb",
    "02_[0-9]_*.ipynb",
    "03_*.ipynb",
    "04_*.ipynb",
    "05_[0-9]_*.ipynb",
)

# Soft/hard file size guardrails (in KB)
DEFAULT_MAX_SIZE_KB = 1024

LEAKED_PATH_PATTERNS = (
    re.compile(r"/mnt/mydata/"),
    re.compile(r"/home/[A-Za-z0-9_.-]+/"),
    re.compile(r"[A-Za-z]:\\\\Users\\\\"),
)

BANNED_CITATION_DOMAINS = (
    "petroshine.com",
    "petrosync.com",
)

RAW_SUPERSCRIPT_URL_RE = re.compile(r"[¹²³⁴⁵⁶⁷⁸⁹]\(https?://")

NOISY_STDERR_SUBSTRINGS = (
    "pkg_resources is deprecated as an API",
    "Matplotlib created a temporary cache directory",
    "from pkg_resources import get_distribution",
    "Plotly CPI export disabled: Chrome/Chromium is not installed",
    "Generating well-based features:",
)


def iter_tutorial_notebooks() -> list[Path]:
    paths: list[Path] = []
    for pattern in TUTORIAL_PATTERNS:
        paths.extend(sorted(NOTEBOOKS_DIR.glob(pattern)))
    # Preserve deterministic order and deduplicate
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def _optimize_png_bytes(png_bytes: bytes, *, max_width: int = 1100, colors: int = 128) -> bytes:
    """Losslessly compress and optionally palette-quantize Matplotlib PNG outputs."""
    from PIL import Image

    im = Image.open(io.BytesIO(png_bytes))
    if im.width > max_width:
        ratio = max_width / float(im.width)
        im = im.resize((max_width, max(1, int(im.height * ratio))), Image.Resampling.LANCZOS)

    buf_rgb = io.BytesIO()
    im.save(buf_rgb, format="PNG", optimize=True, compress_level=9)
    best = buf_rgb.getvalue()

    try:
        q = im.convert("RGBA").quantize(
            colors=colors,
            method=Image.Quantize.FASTOCTREE,
            dither=Image.Dither.NONE,
        )
        buf_q = io.BytesIO()
        q.save(buf_q, format="PNG", optimize=True, compress_level=9)
        q_bytes = buf_q.getvalue()
        if len(q_bytes) < len(best):
            best = q_bytes
    except Exception:
        pass

    return best if len(best) < len(png_bytes) else png_bytes


def _is_noisy_stderr(output: dict[str, Any]) -> bool:
    if output.get("output_type") != "stream" or output.get("name") != "stderr":
        return False
    text = "".join(output.get("text", []))
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return True
    return all(any(sub in line for sub in NOISY_STDERR_SUBSTRINGS) for line in lines)


def optimize_notebook(nb_path: Path, *, max_width: int = 1100, colors: int = 128) -> tuple[float, float]:
    """Optimize embedded PNGs and strip noisy stderr warnings in-place.

    Returns ``(before_kb, after_kb)``.
    """
    before_bytes = nb_path.read_bytes()
    nb = json.loads(before_bytes.decode("utf-8"))
    changed = False

    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        outputs = cell.get("outputs", [])
        if not outputs:
            continue

        cleaned_outputs: list[dict[str, Any]] = []
        for out in outputs:
            if _is_noisy_stderr(out):
                changed = True
                continue
            data = out.get("data")
            if isinstance(data, dict) and "image/png" in data:
                raw_b64 = data["image/png"]
                b64_str = "".join(raw_b64) if isinstance(raw_b64, list) else raw_b64
                try:
                    orig_png = base64.b64decode(b64_str)
                    opt_png = _optimize_png_bytes(orig_png, max_width=max_width, colors=colors)
                    if len(opt_png) < len(orig_png):
                        data["image/png"] = base64.b64encode(opt_png).decode("ascii")
                        changed = True
                except Exception:
                    pass
            cleaned_outputs.append(out)
        cell["outputs"] = cleaned_outputs

    if changed:
        serialized = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
        after_bytes = serialized.encode("utf-8")
        if len(after_bytes) < len(before_bytes):
            nb_path.write_bytes(after_bytes)
            return len(before_bytes) / 1024.0, len(after_bytes) / 1024.0

    size_kb = len(before_bytes) / 1024.0
    return size_kb, size_kb


def audit_notebook(nb_path: Path, *, max_size_kb: float = DEFAULT_MAX_SIZE_KB) -> dict[str, Any]:
    raw_text = nb_path.read_text(encoding="utf-8")
    nb = json.loads(raw_text)
    size_kb = nb_path.stat().st_size / 1024.0

    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    md_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "markdown"]
    code_text = "\n".join("".join(c.get("source", [])) for c in code_cells)
    md_text = "\n".join("".join(c.get("source", [])) for c in md_cells)

    executed_cells = sum(1 for c in code_cells if c.get("outputs"))
    counts = [c.get("execution_count") for c in code_cells if "".join(c.get("source", [])).strip()]
    has_errors = any(
        o.get("output_type") == "error"
        for c in code_cells
        for o in c.get("outputs", [])
    )
    stderr_text = "\n".join(
        "".join(o.get("text", []))
        for c in code_cells
        for o in c.get("outputs", [])
        if o.get("output_type") == "stream" and o.get("name") == "stderr"
    )
    leaked_paths = [pat.pattern for pat in LEAKED_PATH_PATTERNS if pat.search(raw_text)]

    non_null_counts = [c for c in counts if c is not None]
    sequential = (
        not non_null_counts
        or non_null_counts == list(range(1, len(non_null_counts) + 1))
    )

    h1_headings = re.findall(r"(?m)^#\s+\S", md_text)
    has_references = bool(re.search(r"(?im)^##\s+References\b", md_text))
    banned_domains = [d for d in BANNED_CITATION_DOMAINS if d in md_text.lower()]

    issues: list[str] = []
    if size_kb > max_size_kb:
        issues.append(f"size {size_kb:.1f}KB > {max_size_kb:.0f}KB")
    if has_errors:
        issues.append("contains error output")
    if leaked_paths:
        issues.append(f"leaked local path ({', '.join(leaked_paths)})")
    if executed_cells > 0 and not sequential:
        issues.append("non-sequential execution counts")
    if "Interactive Plotly Figure" in raw_text:
        issues.append("contains non-rendering Plotly placeholder")
    if '<div style="height:100%; width:100%;">' in raw_text and "plotly-graph-div" in raw_text:
        issues.append("contains collapsed height:100% Plotly embed")
    has_plotly_json_only = any(
        "application/vnd.plotly.v1+json" in o.get("data", {})
        and "text/html" not in o.get("data", {})
        for c in code_cells
        for o in c.get("outputs", [])
    )
    if has_plotly_json_only:
        issues.append("contains Plotly JSON output without text/html (won't render in MkDocs)")
    if not has_references:
        issues.append("missing '## References' section")
    if banned_domains:
        issues.append(f"low-authority citation domain ({', '.join(banned_domains)})")
    if RAW_SUPERSCRIPT_URL_RE.search(md_text):
        issues.append("contains raw non-Markdown superscript URL")
    if len(h1_headings) > 1:
        issues.append(f"multiple H1 headings ({len(h1_headings)})")
    if "%load_ext autoreload" in code_text:
        issues.append("contains %load_ext autoreload dev magic")
    if "DBConnector" in code_text or ".qppm" in code_text or "pickle.load" in code_text:
        issues.append("depends on untracked local DB or pickle artifact")
    if "DeprecationWarning" in stderr_text or "RuntimeWarning" in stderr_text:
        issues.append("contains DeprecationWarning/RuntimeWarning in stderr")

    return {
        "name": nb_path.name,
        "size_kb": size_kb,
        "code_cells": len(code_cells),
        "executed_cells": executed_cells,
        "issues": issues,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit and optimize quick_pp tutorial notebooks.")
    parser.add_argument("--optimize", action="store_true", help="Optimize embedded PNGs and strip noisy stderr.")
    parser.add_argument("--check", action="store_true", help="Audit all tutorial notebooks against guardrails.")
    parser.add_argument("--max-size-kb", type=float, default=DEFAULT_MAX_SIZE_KB, help="Max allowed notebook size in KB.")
    parser.add_argument("--max-width", type=int, default=1100, help="Max image width in pixels during optimization.")
    parser.add_argument("--colors", type=int, default=128, help="PNG palette colors during optimization.")
    args = parser.parse_args(argv)

    if not args.optimize and not args.check:
        args.check = True

    notebooks = iter_tutorial_notebooks()
    if args.optimize:
        total_before = 0.0
        total_after = 0.0
        for p in notebooks:
            b, a = optimize_notebook(p, max_width=args.max_width, colors=args.colors)
            total_before += b
            total_after += a
            if a < b:
                print(f"OPT  {p.name:52s} {b:7.1f}KB -> {a:7.1f}KB (-{(1 - a / b) * 100:.0f}%)")
        print(f"Total tutorial size: {total_before / 1024:.2f} MB -> {total_after / 1024:.2f} MB")

    failures = 0
    if args.check:
        print(f"\n{'Notebook':52s} {'Size':>8s}  {'Outputs':>8s}  Status")
        print("-" * 88)
        total_kb = 0.0
        for p in notebooks:
            res = audit_notebook(p, max_size_kb=args.max_size_kb)
            total_kb += res["size_kb"]
            status = "OK" if not res["issues"] else "FAIL: " + "; ".join(res["issues"])
            if res["executed_cells"] == 0 and not res["issues"]:
                status = "EMPTY (unexecuted)"
            if res["issues"]:
                failures += 1
            print(
                f"{res['name']:52s} {res['size_kb']:6.1f}KB  "
                f"{res['executed_cells']:2d}/{res['code_cells']:2d}     {status}"
            )
        print("-" * 88)
        print(f"Total across {len(notebooks)} tutorials: {total_kb / 1024:.2f} MB")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
