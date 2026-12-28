"""Report service submodule: rendering."""

import html
import json
import os
import re
import textwrap
import threading
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
)

import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from quick_pp import logger
from quick_pp.app.backend.schemas.report import ReportSectionConfig

from ._common import (
    _REPORTS_STORE,
    _REPORTS_STORE_LOCK,
    BACKEND_DIR,
    REPORTS_STATIC_ROOT,
    REPORTS_TEMPLATE_DIR,
    SECTION_TEMPLATE_MAP,
    _jinja_env,
    _reports_cache_put,
)


def _render_sections_and_base_markdown(
    title: str,
    author: str,
    report_type: str,
    generation_date: str,
    context: Dict[str, Any],
    sections_cfg: List[ReportSectionConfig],
    ai_commentary: Dict[str, str],
    assets: Dict[str, Any],
    existing_section_overrides: Optional[Dict[str, str]] = None,
) -> Tuple[str, Dict[str, str]]:
    """Render each enabled section template and assemble the full Markdown document."""
    section_contents: Dict[str, str] = {}
    rendered_sections: List[Dict[str, str]] = []
    overrides = existing_section_overrides or {}

    base_vars = {k: v for k, v in context.items() if not k.startswith("_")}
    base_vars.update(
        {
            "title": title,
            "author": author,
            "report_type": report_type,
            "generation_date": generation_date,
            "ai_commentary": ai_commentary,
            "assets": assets,
        }
    )

    for sec in sections_cfg:
        if not sec.enabled:
            continue
        sid = sec.section_id
        if sid in overrides and overrides[sid].strip():
            sec_md = overrides[sid].strip()
        else:
            tpl_name = SECTION_TEMPLATE_MAP.get(sid)
            if not tpl_name:
                continue
            tpl = _jinja_env.get_template(tpl_name)
            sec_md = tpl.render(
                **base_vars,
                include_ai_commentary=sec.include_ai_commentary,
                custom_notes=sec.custom_notes,
            ).strip()

        section_contents[sid] = sec_md
        rendered_sections.append(
            {"section_id": sid, "title": sec.title, "content": sec_md}
        )

    base_tpl = _jinja_env.get_template("base_fdp_report.md.j2")
    full_md = base_tpl.render(
        **base_vars,
        rendered_sections=rendered_sections,
    ).strip()

    return full_md, section_contents


def _extract_braced(s: str, pos: int) -> Tuple[Optional[str], int]:
    """Extract balanced `{...}` content starting at or after `pos` (skipping leading whitespace)."""
    n = len(s)
    i = pos
    while i < n and s[i] in (" ", "\t"):
        i += 1
    if i >= n or s[i] != "{":
        return None, pos
    depth = 0
    start = i + 1
    while i < n:
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return s[start:], n


_LATEX_SYMBOLS: Dict[str, str] = {
    "phi": "&phi;",
    "varphi": "&phi;",
    "rho": "&rho;",
    "sigma": "&sigma;",
    "theta": "&theta;",
    "mu": "&mu;",
    "omega": "&omega;",
    "alpha": "&alpha;",
    "beta": "&beta;",
    "gamma": "&gamma;",
    "Delta": "&Delta;",
    "Omega": "&Omega;",
    "Sigma": "&sum;",
    "sum": "&sum;",
    "cdot": "&middot;",
    "times": "&times;",
    "pm": "&plusmn;",
    "le": "&le;",
    "leq": "&le;",
    "ge": "&ge;",
    "geq": "&ge;",
    "ne": "&ne;",
    "neq": "&ne;",
    "approx": "&approx;",
    "to": "&rarr;",
    "rightarrow": "&rarr;",
    "circ": "&deg;",
    "quad": '<span class="math-quad"></span>',
    "qquad": '<span class="math-qquad"></span>',
    "ln": '<span class="math-fn">ln</span>',
    "log": '<span class="math-fn">log</span>',
    "exp": '<span class="math-fn">exp</span>',
    "cos": '<span class="math-fn">cos</span>',
    "sin": '<span class="math-fn">sin</span>',
    "tan": '<span class="math-fn">tan</span>',
}


def _latex_to_html(tex: str) -> str:
    """Brace-balanced recursive converter from LaTeX math to publication-grade semantic HTML."""
    if not tex:
        return ""
    s = (
        tex.replace(r"\left(", "(")
        .replace(r"\right)", ")")
        .replace(r"\left[", "[")
        .replace(r"\right]", "]")
        .replace(r"\%", "%")
    )
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\":
            m = re.match(r"\\([a-zA-Z]+)", s[i:])
            if m:
                cmd = m.group(1)
                next_i = i + len(m.group(0))
                if cmd == "frac":
                    num_str, p1 = _extract_braced(s, next_i)
                    if num_str is not None:
                        den_str, p2 = _extract_braced(s, p1)
                        if den_str is not None:
                            out.append(
                                f'<span class="math-frac"><span class="math-num">{_latex_to_html(num_str)}</span>'
                                f'<span class="math-den">{_latex_to_html(den_str)}</span></span>'
                            )
                            i = p2
                            continue
                elif cmd == "sqrt":
                    rad_str, p1 = _extract_braced(s, next_i)
                    if rad_str is not None:
                        out.append(
                            f'<span class="math-sqrt">&radic;<span class="math-radicand">{_latex_to_html(rad_str)}</span></span>'
                        )
                        i = p1
                        continue
                elif cmd in ("bar", "overline"):
                    arg_str, p1 = _extract_braced(s, next_i)
                    if arg_str is not None:
                        out.append(
                            f'<span class="math-bar">{_latex_to_html(arg_str)}</span>'
                        )
                        i = p1
                        continue
                elif cmd == "text":
                    txt_str, p1 = _extract_braced(s, next_i)
                    if txt_str is not None:
                        out.append(
                            f'<span class="math-text">{html.escape(txt_str)}</span>'
                        )
                        i = p1
                        continue
                elif cmd in _LATEX_SYMBOLS:
                    out.append(_LATEX_SYMBOLS[cmd])
                    i = next_i
                    continue
                else:
                    out.append(html.escape(cmd))
                    i = next_i
                    continue
            # Escaped single character
            if i + 1 < n:
                out.append(html.escape(s[i + 1]))
                i += 2
                continue
            i += 1
        elif ch in ("_", "^"):
            tag = "sub" if ch == "_" else "sup"
            arg_str, p1 = _extract_braced(s, i + 1)
            if arg_str is not None:
                out.append(f"<{tag}>{_latex_to_html(arg_str)}</{tag}>")
                i = p1
                continue
            if ch == "^" and s[i + 1 :].startswith(r"\circ"):
                out.append("&deg;")
                i += 1 + len(r"\circ")
                continue
            m_cmd = re.match(r"\\([a-zA-Z]+)", s[i + 1 :])
            if m_cmd:
                sym = _LATEX_SYMBOLS.get(m_cmd.group(1), html.escape(m_cmd.group(1)))
                out.append(f"<{tag}>{sym}</{tag}>")
                i += 1 + len(m_cmd.group(0))
                continue
            m_tok = re.match(r"([a-zA-Z0-9+\-]+)", s[i + 1 :])
            if m_tok:
                out.append(f"<{tag}>{html.escape(m_tok.group(1))}</{tag}>")
                i += 1 + len(m_tok.group(0))
                continue
            out.append(ch)
            i += 1
        elif ch == "{":
            inner, p1 = _extract_braced(s, i)
            if inner is not None:
                out.append(_latex_to_html(inner))
                i = p1
                continue
            i += 1
        elif ch == "}":
            i += 1
        else:
            out.append(html.escape(ch))
            i += 1
    return "".join(out)


def _render_markdown_body_to_html(md_text: str) -> str:
    body_md = re.sub(
        r"^---\s*\r?\n.*?\r?\n---\s*\r?\n?", "", md_text or "", count=1, flags=re.DOTALL
    )
    # Strip any legacy code-style `~np.isnan(...)` callouts or stray `\text{ in}` tokens
    body_md = re.sub(
        r"\s*\(`~?np\.isnan\([^`]+`\)",
        "",
        body_md,
    )
    body_md = re.sub(r"\\text\{\s*in\s*\}", " in (inches)", body_md)
    # Protect display ($$...$$) and inline ($...$) math before CommonMark parsing
    # so underscores and backslashes inside equations are never mangled into <em> tags
    display_math_store: List[str] = []
    inline_math_store: List[str] = []

    def _stash_display(match: re.Match) -> str:
        idx = len(display_math_store)
        display_math_store.append(match.group(1).strip())
        return f"\n\n@@QPPDISPLAYMATH{idx}@@\n\n"

    def _stash_inline(match: re.Match) -> str:
        idx = len(inline_math_store)
        inline_math_store.append(match.group(1).strip())
        return f"@@QPPINLINEMATH{idx}@@"

    protected_md = re.sub(r"\$\$([\s\S]+?)\$\$", _stash_display, body_md)
    protected_md = re.sub(r"\$([^$\n]+?)\$", _stash_inline, protected_md)

    try:
        from markdown_it import MarkdownIt

        md_parser = MarkdownIt("commonmark", {"html": True}).enable("table")
        rendered_html = md_parser.render(protected_md)
    except Exception:
        rendered_html = f"<pre>{html.escape(protected_md)}</pre>"

    for idx, eq in enumerate(display_math_store):
        token = f"@@QPPDISPLAYMATH{idx}@@"
        block_html = f'<div class="report-math-block">{_latex_to_html(eq)}</div>'
        rendered_html = rendered_html.replace(f"<p>{token}</p>", block_html).replace(
            token, block_html
        )

    for idx, eq in enumerate(inline_math_store):
        token = f"@@QPPINLINEMATH{idx}@@"
        span_html = f'<span class="report-math-inline">{_latex_to_html(eq)}</span>'
        rendered_html = rendered_html.replace(token, span_html)

    return rendered_html


def _persist_report_state(report_data: Dict[str, Any]) -> None:
    import time

    from quick_pp.app.backend.services.demo_guard import (
        enforce_report_storage_limits,
        get_current_demo_session_id,
        mark_demo_state_dirty,
    )
    from quick_pp.app.backend.utils.auth import is_demo_mode

    report_id = report_data["report_id"]
    report_data.setdefault("_created_ts", time.time())
    sid = get_current_demo_session_id()
    if sid and not report_data.get("_demo_session_id"):
        report_data["_demo_session_id"] = sid
    report_data["html_content"] = _render_markdown_body_to_html(
        report_data.get("markdown_content", "")
    )
    _reports_cache_put(report_id, report_data)
    out_dir = REPORTS_STATIC_ROOT / report_id
    out_dir.mkdir(parents=True, exist_ok=True)
    serializable = {k: v for k, v in report_data.items() if not k.startswith("_")}
    tmp_json = out_dir / f".report.{os.getpid()}.{threading.get_ident()}.json.tmp"
    tmp_json.write_text(
        json.dumps(serializable, default=str, indent=2), encoding="utf-8"
    )
    os.replace(tmp_json, out_dir / "report.json")
    tmp_md = out_dir / f".report.{os.getpid()}.{threading.get_ident()}.md.tmp"
    tmp_md.write_text(report_data.get("markdown_content", ""), encoding="utf-8")
    os.replace(tmp_md, out_dir / "report.md")
    if is_demo_mode():
        mark_demo_state_dirty()
        enforce_report_storage_limits()


def _load_report_state(report_id: str) -> Dict[str, Any]:
    with _REPORTS_STORE_LOCK:
        if report_id in _REPORTS_STORE:
            _REPORTS_STORE.move_to_end(report_id)
            return _REPORTS_STORE[report_id]
    json_path = REPORTS_STATIC_ROOT / report_id / "report.json"
    if json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        _reports_cache_put(report_id, data)
        return data
    raise ValueError(f"Report '{report_id}' not found.")


def render_report_print_html(report_id: str, auto_print: bool = False) -> str:
    """Render the report Markdown into a standalone A4 corporate HTML page with KaTeX math and print CSS."""
    state = _load_report_state(report_id)
    md_text = state.get("markdown_content", "")

    rendered_body = _render_markdown_body_to_html(md_text)

    css_path = REPORTS_TEMPLATE_DIR / "report_print.css"
    css_content = css_path.read_text(encoding="utf-8") if css_path.exists() else ""

    auto_print_script = (
        "<script>window.addEventListener('load', () => { setTimeout(() => window.print(), 650); });</script>"
        if auto_print
        else ""
    )

    is_single_well = state.get("report_type") == "SINGLE_WELL_CPI"
    well_label_hdr = "Target Well:" if is_single_well else "Evaluated Wells:"
    default_doc_title = (
        "Single-Well Petrophysical CPI & Evaluation Dossier"
        if is_single_well
        else "Field Development Plan: Petrophysical Evaluation Report"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>{html.escape(state.get("title", default_doc_title))}</title>
    <style>{css_content}</style>
</head>
<body class="qpp-report-print">
    <div class="no-print" style="position:sticky;top:0;z-index:50;display:flex;justify-content:space-between;align-items:center;background:#0f172a;color:#fff;padding:8px 18px;font-size:12px;">
        <div><strong>{html.escape(state.get("title", default_doc_title))}</strong> — {html.escape(state.get("project_name", ""))}</div>
        <div style="display:flex;gap:8px;">
            <button onclick="window.print()" style="background:#2563eb;color:#fff;border:none;padding:5px 12px;border-radius:4px;cursor:pointer;font-weight:600;">Print / Save as A4 PDF</button>
            <a href="{html.escape(state.get("pdf_download_url", "#"))}" style="background:#334155;color:#fff;text-decoration:none;padding:5px 12px;border-radius:4px;font-weight:600;">Download Direct PDF</a>
        </div>
    </div>
    <div class="qpp-report-container" style="max-width:210mm;margin:0 auto;padding:12mm;">
        <div class="qpp-report-header-banner">
            <div class="qpp-report-brand-tagline">Prepared with <code>quick_pp</code> &mdash; Quantitative Petrophysics &amp; Reservoir Evaluation Suite</div>
            <h1>{html.escape(state.get("title", default_doc_title))}</h1>
            <div class="qpp-report-meta-grid">
                <div><strong>Project / Field:</strong> {html.escape(state.get("project_name", ""))}</div>
                <div><strong>{well_label_hdr}</strong> {html.escape(", ".join(state.get("well_names", [])))}</div>
                <div><strong>Author:</strong> {html.escape(state.get("author", ""))}</div>
                <div><strong>Generated:</strong> {html.escape(state.get("updated_at") or state.get("created_at", ""))}</div>
            </div>
        </div>
        <div class="qpp-report-body">
            {rendered_body}
        </div>
    </div>
    {auto_print_script}
</body>
</html>"""


def _strip_latex_for_pdf_text(text: str) -> str:
    """Clean Markdown / LaTeX tokens into readable technical Unicode for matplotlib PdfPages text blocks."""
    out = text
    # Strip display/inline math delimiters first
    out = re.sub(
        r"\$\$\s*([\s\S]*?)\s*\$\$",
        lambda m: "Equation: " + " ".join(m.group(1).strip().split()),
        out,
    )
    out = re.sub(r"\$([^$\n]+)\$", lambda m: m.group(1).strip(), out)

    symbol_replacements = [
        (r"\\qquad", "    "),
        (r"\\quad", "  "),
        (r"\\left\(", "("),
        (r"\\right\)", ")"),
        (r"\\phi_e", "Φe"),
        (r"\\phi_t", "Φt"),
        (r"\\phi_D", "ΦD"),
        (r"\\phi_z", "Φz"),
        (r"\\phi", "Φ"),
        (r"\\rho", "ρ"),
        (r"\\Delta", "Δ"),
        (r"\\Sigma", "Σ"),
        (r"\\sigma", "σ"),
        (r"\\theta", "θ"),
        (r"\\mu", "μ"),
        (r"\\omega", "ω"),
        (r"\\Omega", "Ω"),
        (r"\\alpha", "α"),
        (r"\\le", "≤"),
        (r"\\ge", "≥"),
        (r"\\pm", "±"),
        (r"\\to", "→"),
        (r"\\approx", "≈"),
        (r"\^\\circ", "°"),
        (r"\\circ", "°"),
        (r"\\cdot", "·"),
        (r"\\times", "×"),
        (r"\\sum", "Σ"),
        (r"\\ln", "ln"),
        (r"\\log", "log"),
        (r"\\exp", "exp"),
        (r"\\cos", "cos"),
        (r"\\min", "min"),
        (r"\\max", "max"),
    ]
    for pat, rep in symbol_replacements:
        out = re.sub(pat, lambda _, r=rep: r, out)

    # Iteratively simplify nested _{...}, ^{...}, \text{x}, \bar{x}, \sqrt{x}, \frac{a}{b}
    for _ in range(5):
        out = re.sub(r"\\text\{([^{}]*)\}", lambda m: m.group(1), out)
        out = re.sub(
            r"\\(?:bar|overline)\{([^{}]*)\}",
            lambda m: f"{m.group(1)}\u0304",
            out,
        )
        out = re.sub(r"_\{([^{}]*)\}", lambda m: f"_{m.group(1)}", out)
        out = re.sub(r"\^\{([^{}]*)\}", lambda m: f"^{m.group(1)}", out)
        out = re.sub(r"\\sqrt\{([^{}]*)\}", lambda m: f"√({m.group(1)})", out)
        out = re.sub(
            r"\\frac\{([^{}]*)\}\{([^{}]*)\}",
            lambda m: f"({m.group(1)})/({m.group(2)})",
            out,
        )

    out = re.sub(r"\*\*([^*]+)\*\*", lambda m: m.group(1), out)
    out = re.sub(r"`([^`]+)`", lambda m: m.group(1), out)
    return out


def _localize_static_urls(html_str: str) -> str:
    """Point `/static/...` asset URLs at local files so offline renderers can load them."""
    static_uri = (BACKEND_DIR / "static").as_uri()
    return html_str.replace('src="/static/', f'src="{static_uri}/')


def _find_browser_executable() -> Optional[str]:
    """Locate a Chromium-family browser (env override, PATH, then common install paths)."""
    import shutil

    candidates: List[str] = []
    for env_key in ("BROWSER_PATH", "CHROME_PATH"):
        if os.environ.get(env_key):
            candidates.append(os.environ[env_key])
    for name in (
        "chromium",
        "chromium-browser",
        "google-chrome",
        "google-chrome-stable",
        "chrome",
        "msedge",
    ):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    for base in (
        os.environ.get("PROGRAMFILES"),
        os.environ.get("PROGRAMFILES(X86)"),
        os.environ.get("LOCALAPPDATA"),
    ):
        if base:
            candidates.append(str(Path(base) / "Google/Chrome/Application/chrome.exe"))
            candidates.append(str(Path(base) / "Microsoft/Edge/Application/msedge.exe"))
    candidates += [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/usr/bin/chromium",
        "/usr/bin/google-chrome",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    return None


_PDF_RENDER_SEMAPHORE_LOCK = threading.Lock()


_PDF_RENDER_SEMAPHORE: Optional[threading.BoundedSemaphore] = None


def _get_pdf_render_semaphore() -> threading.BoundedSemaphore:
    """Limit concurrent headless Chromium PDF compilations per process to prevent OOM."""
    global _PDF_RENDER_SEMAPHORE
    if _PDF_RENDER_SEMAPHORE is None:
        with _PDF_RENDER_SEMAPHORE_LOCK:
            if _PDF_RENDER_SEMAPHORE is None:
                raw = os.environ.get("QPP_PDF_MAX_CONCURRENT", "").strip()
                cap = max(1, min(4, int(raw))) if raw.isdigit() else 2
                _PDF_RENDER_SEMAPHORE = threading.BoundedSemaphore(cap)
    return _PDF_RENDER_SEMAPHORE


def _render_pdf_with_browser(html_str: str, out_dir: Path, pdf_path: Path) -> bool:
    """Print the report HTML to PDF with headless Chromium/Edge. Returns True on success."""
    import secrets
    import shutil
    import subprocess
    import tempfile

    browser = _find_browser_executable()
    if not browser:
        return False

    tok = secrets.token_hex(6)
    src_html = out_dir / f"_pdf_source_{tok}.html"
    profile_dir = Path(tempfile.mkdtemp(prefix="qpp_pdf_"))
    tmp_pdf = out_dir / f"_pdf_tmp_{tok}.pdf"
    sem = _get_pdf_render_semaphore()
    acquired = sem.acquire(timeout=120)
    if not acquired:
        logger.warning(
            "Timed out waiting for a headless Chromium PDF render slot (%s)", browser
        )
        return False
    try:
        src_html.write_text(_localize_static_urls(html_str), encoding="utf-8")
        tmp_pdf.unlink(missing_ok=True)
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--no-sandbox",
            "--allow-file-access-from-files",
            "--hide-scrollbars",
            "--no-pdf-header-footer",
            "--print-to-pdf-no-header",
            f"--user-data-dir={profile_dir}",
            "--virtual-time-budget=15000",
            f"--print-to-pdf={tmp_pdf}",
            src_html.as_uri(),
        ]
        subprocess.run(cmd, capture_output=True, timeout=180, check=False)
        if tmp_pdf.exists() and tmp_pdf.stat().st_size > 1024:
            tmp_pdf.replace(pdf_path)
            return True
        logger.warning(f"Headless browser produced no PDF using {browser}")
    except Exception as exc:
        logger.warning(f"Headless browser PDF export failed ({browser}): {exc}")
    finally:
        sem.release()
        shutil.rmtree(profile_dir, ignore_errors=True)
        src_html.unlink(missing_ok=True)
        tmp_pdf.unlink(missing_ok=True)
    return False


def compile_report_to_pdf(report_id: str) -> Path:
    """Compile the report Markdown and high-DPI plot assets into a downloadable multi-page PDF file."""
    state = _load_report_state(report_id)
    out_dir = REPORTS_STATIC_ROOT / report_id
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{report_id}.pdf"
    state_json_path = out_dir / "report.json"

    # Reuse an already-compiled fresh PDF if the report state has not changed since compilation.
    try:
        if (
            pdf_path.exists()
            and pdf_path.stat().st_size > 1024
            and (
                not state_json_path.exists()
                or pdf_path.stat().st_mtime >= state_json_path.stat().st_mtime
            )
        ):
            return pdf_path
    except OSError as exc:
        logger.debug("Skipping PDF cache freshness check for %s: %s", report_id, exc)

    # Save print HTML alongside PDF
    html_str = render_report_print_html(report_id, auto_print=False)
    (out_dir / "report_print.html").write_text(html_str, encoding="utf-8")

    # Option 1: headless Chromium/Edge renders the same HTML as the print view,
    # so tables, equations and figures paginate like the browser print preview.
    if _render_pdf_with_browser(html_str, out_dir, pdf_path):
        return pdf_path

    # Option 2: WeasyPrint if installed
    try:
        import weasyprint  # type: ignore

        weasyprint.HTML(
            string=_localize_static_urls(html_str), base_url=str(BACKEND_DIR)
        ).write_pdf(str(pdf_path))
        if pdf_path.exists() and pdf_path.stat().st_size > 0:
            return pdf_path
    except Exception as exc:
        logger.debug(f"WeasyPrint PDF export unavailable: {exc}")

    logger.warning(
        "PDF export fell back to the basic matplotlib renderer (no Chromium/Edge or "
        "WeasyPrint found). Tables and equations are simplified. Install Chromium or "
        "set BROWSER_PATH for full-fidelity PDFs."
    )

    # Option 2: Built-in Multi-Page Publication PDF Compiler via matplotlib PdfPages
    md_content = state.get("markdown_content", "")
    body_md = re.sub(
        r"^---\s*\r?\n.*?\r?\n---\s*\r?\n?", "", md_content, count=1, flags=re.DOTALL
    )
    raw_pages = [
        p.strip()
        for p in re.split(r"<div\s+class=[\"']page-break[\"']\s*>\s*</div>", body_md)
        if p.strip()
    ]
    if not raw_pages:
        raw_pages = [body_md]

    with PdfPages(str(pdf_path)) as pdf:
        for page_idx, page_md in enumerate(raw_pages):
            fig = Figure(figsize=(8.27, 11.69))  # Standard A4 Portrait (inches)
            ax = fig.add_axes([0.07, 0.05, 0.86, 0.90])
            ax.axis("off")

            y_cursor = 0.98
            if page_idx == 0:
                # Executive Header Banner on Page 1
                ax.text(
                    0.0,
                    y_cursor,
                    "PREPARED WITH quick_pp — QUANTITATIVE PETROPHYSICS & RESERVOIR EVALUATION SUITE",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#1e40af",
                    va="top",
                )
                y_cursor -= 0.018
                ax.text(
                    0.0,
                    y_cursor,
                    state.get("title", "FDP Petrophysical Evaluation Report"),
                    fontsize=13.5,
                    fontweight="bold",
                    color="#0f172a",
                    va="top",
                )
                y_cursor -= 0.032
                meta_line = (
                    f"Project: {state.get('project_name', '')}   |   "
                    f"Wells: {', '.join(state.get('well_names', []))}   |   "
                    f"Author: {state.get('author', '')}   |   "
                    f"Date: {state.get('updated_at') or state.get('created_at', '')}"
                )
                ax.text(
                    0.0, y_cursor, meta_line, fontsize=8.0, color="#475569", va="top"
                )
                y_cursor -= 0.018
                ax.plot(
                    [0.0, 1.0],
                    [y_cursor, y_cursor],
                    color="#1e3a8a",
                    lw=1.5,
                    transform=ax.transAxes,
                )
                y_cursor -= 0.025

            page_md_norm = re.sub(
                r"\$\$\s*([\s\S]*?)\s*\$\$",
                lambda m: f"$$ {' '.join(m.group(1).strip().split())} $$",
                page_md,
            )
            lines = page_md_norm.splitlines()
            img_paths_on_page: List[Tuple[str, Path]] = []

            i = 0
            while i < len(lines):
                line = lines[i].strip()
                if not line:
                    y_cursor -= 0.010
                    i += 1
                    continue

                # Image reference `![Caption](url)`
                img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)", line)
                if img_m:
                    caption = img_m.group(1)
                    img_url = img_m.group(2)
                    img_name = Path(img_url).name
                    local_img = out_dir / img_name
                    if local_img.exists():
                        img_paths_on_page.append((caption, local_img))
                    i += 1
                    continue

                # Heading
                if line.startswith("# "):
                    ax.text(
                        0.0,
                        y_cursor,
                        _strip_latex_for_pdf_text(line[2:].strip()),
                        fontsize=11.5,
                        fontweight="bold",
                        color="#1e3a8a",
                        va="top",
                    )
                    y_cursor -= 0.028
                    i += 1
                    continue
                if line.startswith("## ") or line.startswith("### "):
                    clean_h = re.sub(r"^#+\s*", "", line)
                    ax.text(
                        0.0,
                        y_cursor,
                        _strip_latex_for_pdf_text(clean_h),
                        fontsize=9.5,
                        fontweight="bold",
                        color="#1e293b",
                        va="top",
                    )
                    y_cursor -= 0.022
                    i += 1
                    continue

                # Markdown Table
                if line.startswith("|") and line.endswith("|"):
                    tbl_lines = []
                    while (
                        i < len(lines)
                        and lines[i].strip().startswith("|")
                        and lines[i].strip().endswith("|")
                    ):
                        tbl_lines.append(lines[i].strip())
                        i += 1
                    parsed_rows = []
                    for tl in tbl_lines:
                        if re.match(r"^\|[\s:|-]+\|$", tl):
                            continue
                        parsed_rows.append(
                            [
                                _strip_latex_for_pdf_text(c.strip())
                                for c in tl.strip("|").split("|")
                            ]
                        )
                    if parsed_rows:
                        n_cols = max(len(r) for r in parsed_rows)
                        col_widths = [0] * n_cols
                        for r in parsed_rows[:22]:
                            for c_idx, val in enumerate(r):
                                col_widths[c_idx] = min(
                                    max(col_widths[c_idx], len(val)), 24
                                )
                        for r_idx, r in enumerate(parsed_rows[:22]):
                            if y_cursor < 0.08:
                                break
                            padded_cells = [
                                (r[c_idx] if c_idx < len(r) else "")[
                                    : col_widths[c_idx]
                                ].ljust(col_widths[c_idx])
                                for c_idx in range(n_cols)
                            ]
                            row_str = " | ".join(padded_cells)
                            is_hdr = r_idx == 0
                            ax.text(
                                0.01,
                                y_cursor,
                                row_str[:135],
                                fontsize=6.6
                                if n_cols > 8
                                else (7.3 if is_hdr else 7.0),
                                fontweight="bold" if is_hdr else "normal",
                                color="#0f172a" if is_hdr else "#334155",
                                family="monospace",
                                va="top",
                            )
                            y_cursor -= 0.0155
                        y_cursor -= 0.008
                    continue

                # Regular text or bullet or equation
                clean_p = _strip_latex_for_pdf_text(line)
                wrapped = textwrap.wrap(clean_p, width=102) or [clean_p]
                for w_line in wrapped:
                    if y_cursor < 0.08:
                        break
                    ax.text(
                        0.0,
                        y_cursor,
                        w_line,
                        fontsize=8.3,
                        color="#1e293b",
                        va="top",
                    )
                    y_cursor -= 0.0165
                i += 1

            # Embed section figures in remaining lower portion of the page
            for caption, img_file in img_paths_on_page[:2]:
                try:
                    img_arr = mpimg.imread(str(img_file))
                    img_h = min(max(y_cursor - 0.06, 0.24), 0.38)
                    img_bottom = max(0.05, y_cursor - img_h)
                    img_ax = fig.add_axes([0.08, img_bottom, 0.84, img_h - 0.02])
                    img_ax.imshow(img_arr)
                    img_ax.axis("off")
                    img_ax.set_title(caption, fontsize=7.5, color="#475569", pad=2)
                    y_cursor = img_bottom - 0.02
                except Exception as exc:
                    logger.debug(f"PDF image embed skipped for {img_file}: {exc}")

            # Footer
            is_single_well_pdf = state.get("report_type") == "SINGLE_WELL_CPI"
            footer_doc_label = (
                f"quick_pp Single-Well CPI Dossier ({', '.join(state.get('well_names', []))})"
                if is_single_well_pdf
                else "quick_pp FDP Petrophysical Evaluation Report"
            )
            fig.text(
                0.5,
                0.02,
                f"{footer_doc_label} — {state.get('project_name', '')} — Page {page_idx + 1} of {len(raw_pages)}",
                ha="center",
                fontsize=7.5,
                color="#64748b",
            )
            pdf.savefig(fig, dpi=160)

    return pdf_path
