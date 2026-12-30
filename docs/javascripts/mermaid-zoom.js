/* Interactive fullscreen pan/zoom lightbox & contrast tuning for MkDocs Material Mermaid SVGs */
(function () {
  "use strict";

  const CONTRAST_STYLE_ID = "qpp-mermaid-contrast";
  const MIN_SCALE = 0.25;
  const MAX_SCALE = 5.0;

  let modalEl = null;
  let stageEl = null;
  let canvasEl = null;
  let canvasShadow = null;
  let scaleLabelEl = null;
  let lastTriggerEl = null;

  let state = {
    scale: 1,
    tx: 0,
    ty: 0,
    svgW: 800,
    svgH: 600,
    dragging: false,
    startX: 0,
    startY: 0,
    origTx: 0,
    origTy: 0,
  };

  function isDarkScheme() {
    return document.body?.getAttribute("data-md-color-scheme") === "slate";
  }

  /* Inject high-contrast defaults inside Mermaid's Shadow DOM without clobbering inline style=... */
  function applyContrastStyle(mermaidHost) {
    const root = mermaidHost.shadowRoot || mermaidHost;
    if (!root || !root.querySelector("svg")) return;

    let styleEl = root.querySelector(`#${CONTRAST_STYLE_ID}`);
    if (!styleEl) {
      styleEl = document.createElement("style");
      styleEl.id = CONTRAST_STYLE_ID;
      root.appendChild(styleEl);
    }

    const dark = isDarkScheme();
    styleEl.textContent = dark
      ? `
        svg { max-width: 100%; height: auto; font-family: var(--md-text-font-family, system-ui, sans-serif); }
        .node rect:not([style*="fill:"]), .node polygon:not([style*="fill:"]), .node circle:not([style*="fill:"]) {
          fill: #1f2937 !important;
          stroke: #2dd4bf !important;
          stroke-width: 1.6px !important;
        }
        .node .nodeLabel, .node text { font-weight: 500; }
        .edgeLabel { background-color: #1e2129 !important; color: #e2e8f0 !important; }
        .edgeLabel rect { fill: #1e2129 !important; opacity: 0.92 !important; }
        .flowchart-link, .edgePath .path { stroke: #94a3b8 !important; stroke-width: 1.5px !important; }
        .cluster rect:not([style*="fill:"]) { fill: rgba(45, 212, 191, 0.06) !important; stroke: #475569 !important; }
        .actor { fill: #1f2937 !important; stroke: #2dd4bf !important; stroke-width: 1.5px !important; }
        text.actor > tspan { fill: #f1f5f9 !important; font-weight: 600; }
        .messageText { fill: #e2e8f0 !important; }
        .messageLine0, .messageLine1 { stroke: #94a3b8 !important; }
      `
      : `
        svg { max-width: 100%; height: auto; font-family: var(--md-text-font-family, system-ui, sans-serif); }
        .node rect:not([style*="fill:"]), .node polygon:not([style*="fill:"]), .node circle:not([style*="fill:"]) {
          fill: #f0fdfa !important;
          stroke: #0f766e !important;
          stroke-width: 1.6px !important;
        }
        .node .nodeLabel, .node text { color: #0f172a; fill: #0f172a; font-weight: 500; }
        .edgeLabel { background-color: #ffffff !important; color: #0f172a !important; }
        .edgeLabel rect { fill: #ffffff !important; opacity: 0.94 !important; }
        .flowchart-link, .edgePath .path { stroke: #475569 !important; stroke-width: 1.5px !important; }
        .cluster rect:not([style*="fill:"]) { fill: #f8fafc !important; stroke: #94a3b8 !important; stroke-width: 1.3px !important; }
        .cluster-label .nodeLabel, .cluster-label text { color: #0f172a !important; fill: #0f172a !important; font-weight: 700; }
        .actor { fill: #f0fdfa !important; stroke: #0f766e !important; stroke-width: 1.5px !important; }
        text.actor > tspan { fill: #0f172a !important; font-weight: 600; }
        .messageText { fill: #0f172a !important; }
        .messageLine0, .messageLine1 { stroke: #475569 !important; }
      `;
  }

  function ensureModal() {
    if (modalEl) return;

    modalEl = document.createElement("div");
    modalEl.className = "qpp-mermaid-modal";
    modalEl.setAttribute("role", "dialog");
    modalEl.setAttribute("aria-modal", "true");
    modalEl.setAttribute("aria-label", "Expanded diagram and screenshot viewer");
    modalEl.hidden = true;

    modalEl.innerHTML = `
      <div class="qpp-mermaid-modal-bar">
        <span class="qpp-mermaid-modal-hint">Scroll to zoom &middot; Drag to pan &middot; Double-click to reset &middot; Esc to close</span>
        <div class="qpp-mermaid-modal-controls">
          <button type="button" class="qpp-mermaid-btn" data-action="zoom-out" aria-label="Zoom out">&minus;</button>
          <span class="qpp-mermaid-modal-scale" aria-live="polite">100%</span>
          <button type="button" class="qpp-mermaid-btn" data-action="zoom-in" aria-label="Zoom in">+</button>
          <button type="button" class="qpp-mermaid-btn" data-action="reset" aria-label="Fit diagram to view">Fit</button>
          <button type="button" class="qpp-mermaid-btn" data-action="close" aria-label="Close expanded diagram">Close &times;</button>
        </div>
      </div>
      <div class="qpp-mermaid-stage">
        <div class="qpp-mermaid-canvas"></div>
      </div>
    `;

    document.body.appendChild(modalEl);

    stageEl = modalEl.querySelector(".qpp-mermaid-stage");
    canvasEl = modalEl.querySelector(".qpp-mermaid-canvas");
    canvasShadow = canvasEl.attachShadow({ mode: "open" });
    scaleLabelEl = modalEl.querySelector(".qpp-mermaid-modal-scale");

    modalEl.addEventListener("click", (e) => {
      if (e.target === modalEl) {
        closeModal();
        return;
      }
      const btn = e.target.closest("[data-action]");
      if (!btn) return;
      const action = btn.getAttribute("data-action");
      if (action === "close") closeModal();
      else if (action === "zoom-in") zoomBy(1.25);
      else if (action === "zoom-out") zoomBy(0.8);
      else if (action === "reset") fitToStage();
    });

    stageEl.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const rect = stageEl.getBoundingClientRect();
        const cx = e.clientX - rect.left;
        const cy = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        zoomAt(factor, cx, cy);
      },
      { passive: false }
    );

    stageEl.addEventListener("dblclick", () => fitToStage());

    stageEl.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      state.dragging = true;
      state.startX = e.clientX;
      state.startY = e.clientY;
      state.origTx = state.tx;
      state.origTy = state.ty;
      stageEl.classList.add("is-dragging");
      stageEl.setPointerCapture(e.pointerId);
    });

    stageEl.addEventListener("pointermove", (e) => {
      if (!state.dragging) return;
      state.tx = state.origTx + (e.clientX - state.startX);
      state.ty = state.origTy + (e.clientY - state.startY);
      renderTransform();
    });

    const endDrag = () => {
      state.dragging = false;
      stageEl.classList.remove("is-dragging");
    };
    stageEl.addEventListener("pointerup", endDrag);
    stageEl.addEventListener("pointercancel", endDrag);

    document.addEventListener("keydown", (e) => {
      if (modalEl.hidden) return;
      if (e.key === "Escape") {
        e.preventDefault();
        closeModal();
      } else if (e.key === "+" || e.key === "=") {
        e.preventDefault();
        zoomBy(1.2);
      } else if (e.key === "-") {
        e.preventDefault();
        zoomBy(0.85);
      } else if (e.key === "0") {
        e.preventDefault();
        fitToStage();
      }
    });
  }

  function renderTransform() {
    canvasEl.style.transform = `translate(${state.tx}px, ${state.ty}px) scale(${state.scale})`;
    scaleLabelEl.textContent = `${Math.round(state.scale * 100)}%`;
  }

  function fitToStage() {
    const rect = stageEl.getBoundingClientRect();
    const pad = 32;
    const availW = Math.max(200, rect.width - pad * 2);
    const availH = Math.max(200, rect.height - pad * 2);
    const fitScale = Math.min(availW / state.svgW, availH / state.svgH, 2.0);
    state.scale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, fitScale));
    state.tx = (rect.width - state.svgW * state.scale) / 2;
    state.ty = (rect.height - state.svgH * state.scale) / 2;
    renderTransform();
  }

  function zoomAt(factor, cx, cy) {
    const next = Math.max(MIN_SCALE, Math.min(MAX_SCALE, state.scale * factor));
    const ratio = next / state.scale;
    state.tx = cx - (cx - state.tx) * ratio;
    state.ty = cy - (cy - state.ty) * ratio;
    state.scale = next;
    renderTransform();
  }

  function zoomBy(factor) {
    const rect = stageEl.getBoundingClientRect();
    zoomAt(factor, rect.width / 2, rect.height / 2);
  }

  function openModal(mermaidHost, triggerEl) {
    const root = mermaidHost.shadowRoot || mermaidHost;
    const svg = root?.querySelector("svg");
    if (!svg) return;

    ensureModal();
    lastTriggerEl = triggerEl || mermaidHost;
    canvasShadow.innerHTML = "";

    // Copy styles from the Mermaid root so the modal matches the exact rendered theme
    root.querySelectorAll("style").forEach((s) => {
      canvasShadow.appendChild(s.cloneNode(true));
    });

    const clone = svg.cloneNode(true);
    const vb = svg.viewBox?.baseVal;
    let w = vb && vb.width > 0 ? vb.width : svg.getBoundingClientRect().width;
    let h = vb && vb.height > 0 ? vb.height : svg.getBoundingClientRect().height;
    if (!w || w < 10) w = 900;
    if (!h || h < 10) h = 600;

    state.svgW = w;
    state.svgH = h;
    clone.removeAttribute("style");
    clone.setAttribute("width", String(w));
    clone.setAttribute("height", String(h));
    clone.style.maxWidth = "none";
    clone.style.display = "block";
    canvasShadow.appendChild(clone);

    modalEl.hidden = false;
    document.body.style.overflow = "hidden";
    requestAnimationFrame(() => {
      fitToStage();
      modalEl.querySelector('[data-action="close"]')?.focus();
    });
  }

  function closeModal() {
    if (!modalEl || modalEl.hidden) return;
    modalEl.hidden = true;
    document.body.style.overflow = "";
    if (lastTriggerEl && typeof lastTriggerEl.focus === "function") {
      lastTriggerEl.focus();
    }
  }

  function enhanceMermaidHost(host) {
    if (!host) return;
    if (host.dataset.qppEnhanced === "1") {
      applyContrastStyle(host);
      return;
    }

    const root = host.shadowRoot || host;
    const svg = root?.querySelector("svg");
    if (!svg) {
      // Material populates host.shadowRoot asynchronously; observe it until <svg> lands
      if (host.shadowRoot && host.dataset.qppShadowWatched !== "1") {
        host.dataset.qppShadowWatched = "1";
        const shadowObs = new MutationObserver(() => {
          if (host.shadowRoot.querySelector("svg")) {
            shadowObs.disconnect();
            enhanceMermaidHost(host);
          }
        });
        shadowObs.observe(host.shadowRoot, { childList: true, subtree: true });
      }
      return;
    }

    host.dataset.qppEnhanced = "1";
    applyContrastStyle(host);

    // Wrap the Mermaid element in a framed card with an accessible Expand button
    let frame = host.closest(".qpp-mermaid-frame");
    if (!frame && host.parentNode) {
      frame = document.createElement("div");
      frame.className = "qpp-mermaid-frame";
      host.parentNode.insertBefore(frame, host);

      const toolbar = document.createElement("div");
      toolbar.className = "qpp-mermaid-toolbar";

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "qpp-mermaid-btn";
      btn.setAttribute("aria-label", "Expand and zoom diagram");
      btn.innerHTML = "&#x2922; Expand / Zoom";
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        openModal(host, btn);
      });

      toolbar.appendChild(btn);
      frame.appendChild(toolbar);
      frame.appendChild(host);
    }

    host.addEventListener("click", () => openModal(host, frame?.querySelector(".qpp-mermaid-btn")));
  }

  function openImageModal(imgEl) {
    if (!imgEl || !imgEl.src) return;
    ensureModal();
    lastTriggerEl = imgEl;
    canvasShadow.innerHTML = "";

    const clone = document.createElement("img");
    clone.src = imgEl.currentSrc || imgEl.src;
    clone.alt = imgEl.alt || "Expanded screenshot";
    const w = imgEl.naturalWidth || imgEl.getBoundingClientRect().width || 1600;
    const h = imgEl.naturalHeight || imgEl.getBoundingClientRect().height || 900;
    state.svgW = w;
    state.svgH = h;
    clone.width = w;
    clone.height = h;
    clone.draggable = false;
    clone.style.display = "block";
    clone.style.maxWidth = "none";
    clone.style.borderRadius = "6px";
    canvasShadow.appendChild(clone);

    modalEl.hidden = false;
    document.body.style.overflow = "hidden";
    requestAnimationFrame(() => {
      fitToStage();
      modalEl.querySelector('[data-action="close"]')?.focus();
    });
  }

  function enhanceScreenshot(img) {
    if (!img || img.dataset.qppZoomBound === "1") return;
    img.dataset.qppZoomBound = "1";
    if (!img.hasAttribute("tabindex")) img.setAttribute("tabindex", "0");
    if (!img.hasAttribute("role")) img.setAttribute("role", "button");
    img.setAttribute("title", "Click to expand and zoom");
    img.addEventListener("click", () => openImageModal(img));
    img.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openImageModal(img);
      }
    });
  }

  function scanMermaid() {
    document.querySelectorAll("div.mermaid").forEach(enhanceMermaidHost);
    document.querySelectorAll("img.qpp-screenshot").forEach(enhanceScreenshot);
  }

  let bodyObserver = null;
  function watchPage() {
    scanMermaid();

    if (bodyObserver) return;
    // Observe async Mermaid renders (including tabbed diagrams) and theme toggles
    bodyObserver = new MutationObserver(() => {
      scanMermaid();
    });
    bodyObserver.observe(document.body, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["data-md-color-scheme"],
    });
  }

  if (typeof document$ !== "undefined" && document$?.subscribe) {
    document$.subscribe(watchPage);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", watchPage);
  } else {
    watchPage();
  }
})();
