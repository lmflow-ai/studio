import {
  PIPELINES,
  AI_MODELS,
  getPipelineBySlug,
  isControlVisible,
  hydrateYaml,
  getBasePath,
  getPipelineHref,
  buildShareUrl,
  parseParamsFromSearch,
} from "./pipelines.js";
import { SAMPLE_DEFS, renderSampleCanvas } from "./samples.js";
import { renderDagSvg } from "./dag-view.js";
import { runPreviewPipeline } from "./preview-engine.js";

const $ = (id) => document.getElementById(id);

const state = {
  // Routing
  activeSlug: null,
  // Gallery filters
  galleryCategory: "all",
  galleryQuery: "",
  // Runtime preferences
  runtimeMode: localStorage.getItem("lmflow_studio_runtime") || "wasm",
  backendUrl: localStorage.getItem("lmflow_studio_backend") || "http://127.0.0.1:8787",
  // Active PPL workbench state
  ppl: null,
  params: {},
  sampleId: "portrait",
  sourceCanvas: null,
  sourceLabel: "内置样例",
  resultCanvas: null,
  maskCanvas: null,
  viewMode: "compare", // compare | result | alpha
  splitRatio: 0.48,
  timings: {},
  doneNodeIds: new Set(),
  activeNodeId: null,
  inspectorTab: "dag",
  inspectorCollapsed: false,
  running: false,
  runToken: 0,
};

let toastTimer = null;
function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 2300);
}

async function copyText(text, okMsg) {
  try {
    await navigator.clipboard.writeText(text);
    showToast(okMsg || "已复制到剪贴板");
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
    showToast(okMsg || "已复制到剪贴板");
  }
}

/* ==========================================================
   ROUTE DETECTION (/studio/ vs /studio/<slug>)
   ========================================================== */
function detectRouteSlug() {
  const base = getBasePath();
  const pathname = window.location.pathname;
  let rel = pathname;
  if (base !== "/" && pathname.startsWith(base)) {
    rel = pathname.slice(base.length);
  } else if (pathname.startsWith("/studio/")) {
    rel = pathname.slice("/studio/".length);
  }
  const seg = rel.replace(/^\/|\/$/g, "").split("/")[0];
  if (seg && getPipelineBySlug(seg)) return seg;

  // Fallback: static HTML meta tag emitted for dist/<slug>/index.html
  const meta = document.querySelector('meta[name="lmflow-studio-slug"]');
  if (meta && meta.content && getPipelineBySlug(meta.content)) {
    return meta.content;
  }

  // Legacy query fallback: ?tool=silhouette
  const qsTool = new URLSearchParams(window.location.search).get("tool");
  if (qsTool && getPipelineBySlug(qsTool)) return qsTool;

  return null;
}

function navigateTo(slug, searchStr = "") {
  const href = getPipelineHref(slug) + (searchStr ? "?" + searchStr.replace(/^\?/, "") : "");
  window.history.pushState({ slug }, "", href);
  syncRouteView(slug, searchStr);
}

function syncRouteView(slug, searchOverride = null) {
  state.activeSlug = slug;
  const ppl = slug ? getPipelineBySlug(slug) : null;

  if (!ppl) {
    document.title = "LMFlow Studio — 预制算子管线广场";
    $("pplView").classList.add("hidden");
    $("galleryView").classList.remove("hidden");
    renderGallery();
    return;
  }

  document.title = `${ppl.name} — LMFlow Studio`;
  $("galleryView").classList.add("hidden");
  $("pplView").classList.remove("hidden");
  openPipeline(ppl, searchOverride !== null ? searchOverride : window.location.search);
}

/* ==========================================================
   GALLERY VIEW & LIVE SPLIT THUMBNAILS
   ========================================================== */
const thumbCache = new Map();

async function renderCardThumbnail(canvas, ppl) {
  const w = 420;
  const h = 190;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");

  if (ppl.category === "video") {
    ctx.fillStyle = "#0f1522";
    ctx.fillRect(0, 0, w, h);
    const sample = renderSampleCanvas("portrait", 140, 140);
    const fw = Math.floor((w - 32) / 3);
    for (let i = 0; i < 3; i++) {
      const fx = 8 + i * (fw + 8);
      const grad = ctx.createLinearGradient(fx, 18, fx, h - 18);
      grad.addColorStop(0, "#fb923c");
      grad.addColorStop(1, "#f43f5e");
      ctx.fillStyle = grad;
      ctx.fillRect(fx, 18, fw, h - 36);
      ctx.save();
      ctx.globalAlpha = 0.25;
      ctx.drawImage(sample, fx, 18, fw, h - 36);
      ctx.restore();
      // Stylized dark silhouette bust
      ctx.fillStyle = "#0a0d14";
      ctx.beginPath();
      ctx.arc(fx + fw * 0.5, h * 0.44, fw * 0.19, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.ellipse(fx + fw * 0.5, h * 0.85, fw * 0.34, h * 0.26, 0, Math.PI, 0);
      ctx.fill();
      ctx.strokeStyle = "rgba(255,255,255,0.22)";
      ctx.strokeRect(fx, 18, fw, h - 36);
    }
    // Play badge
    ctx.fillStyle = "rgba(15,23,42,0.88)";
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(w / 2, h / 2, 24, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#fbbf24";
    ctx.beginPath();
    ctx.moveTo(w / 2 - 7, h / 2 - 11);
    ctx.lineTo(w / 2 - 7, h / 2 + 11);
    ctx.lineTo(w / 2 + 12, h / 2);
    ctx.closePath();
    ctx.fill();
    return;
  }

  if (thumbCache.has(ppl.slug)) {
    ctx.drawImage(thumbCache.get(ppl.slug), 0, 0);
    return;
  }

  const src = renderSampleCanvas(ppl.defaultSample || "portrait", w, h);
  ctx.drawImage(src, 0, 0);

  try {
    const out = await runPreviewPipeline(ppl, src, ppl.defaults || {}, () => {});
    const sx = Math.floor(w * 0.46);
    // Checkerboard on right side for transparent matting preview
    if (ppl.slug === "matting") {
      const cs = 12;
      for (let yy = 0; yy < h; yy += cs) {
        for (let xx = sx; xx < w; xx += cs) {
          ctx.fillStyle = (Math.floor(xx / cs) + Math.floor(yy / cs)) % 2 === 0 ? "#334155" : "#1e293b";
          ctx.fillRect(xx, yy, cs, cs);
        }
      }
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(sx, 0, w - sx, h);
    ctx.clip();
    ctx.drawImage(out.resultCanvas, 0, 0, w, h);
    ctx.restore();
    ctx.fillStyle = "rgba(255,255,255,0.9)";
    ctx.fillRect(sx - 1, 0, 2, h);

    const cacheC = document.createElement("canvas");
    cacheC.width = w;
    cacheC.height = h;
    cacheC.getContext("2d").drawImage(canvas, 0, 0);
    thumbCache.set(ppl.slug, cacheC);
  } catch {
    // Fallback to raw sample
  }
}

function renderGallery() {
  const imageCount = PIPELINES.filter((p) => p.category === "image").length;
  const videoCount = PIPELINES.filter((p) => p.category === "video").length;
  const wasmCount = PIPELINES.filter((p) => (p.runtimes || []).includes("wasm")).length;
  const backendOnly = PIPELINES.filter((p) => !(p.runtimes || []).includes("wasm")).length;

  $("countAll").textContent = `(${PIPELINES.length})`;
  $("countImage").textContent = `(${imageCount})`;
  $("countVideo").textContent = `(${videoCount})`;
  $("statWasm").textContent = String(wasmCount);
  $("statBackend").textContent = String(backendOnly);

  document.querySelectorAll("#galleryTabs .cat-pill").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.cat === state.galleryCategory);
  });

  const q = state.galleryQuery.trim().toLowerCase();
  const filtered = PIPELINES.filter((p) => {
    if (state.galleryCategory !== "all" && p.category !== state.galleryCategory) return false;
    if (!q) return true;
    const hay = [
      p.slug,
      p.name,
      p.shortName,
      p.summary,
      p.runtimeBadge,
      ...(p.dag?.nodes || []).map((n) => n.kernel + " " + n.title),
    ]
      .join(" ")
      .toLowerCase();
    return hay.includes(q);
  });

  const grid = $("pplGrid");
  grid.innerHTML = "";

  for (const ppl of filtered) {
    const href = getPipelineHref(ppl.slug);
    const displayPath = `/studio/${ppl.slug}`;
    const card = document.createElement("article");
    card.className = "ppl-card" + (ppl.featured ? " featured" : "");
    card.innerHTML = `
      <div class="card-thumb-wrap" data-open="${ppl.slug}">
        <canvas></canvas>
        <span class="card-runtime-badge tone-${ppl.runtimeTone || "emerald"}">${ppl.runtimeBadge}</span>
      </div>
      <div class="card-body">
        <div class="card-title-row">
          <h3>${ppl.name}</h3>
          <span class="card-meta">${ppl.nodeCountLabel || ""}</span>
        </div>
        <p class="card-desc">${ppl.summary}</p>
      </div>
      <div class="card-foot">
        <button class="card-url-pill" type="button" data-copy-slug="${ppl.slug}" title="点击复制此 PPL 直达链接">
          <span>${displayPath}</span>
          <em class="copy-hint">复制</em>
        </button>
        <a class="card-open-btn" href="${href}" data-open="${ppl.slug}">${ppl.category === "video" ? "连接后端 →" : "打开 PPL →"}</a>
      </div>
    `;
    grid.appendChild(card);

    const thumbCanvas = card.querySelector("canvas");
    renderCardThumbnail(thumbCanvas, ppl);
  }

  // Always show the clean "+ 扩展新的预制 PPL" developer guide card when showing all
  if (!q) {
    const addCard = document.createElement("article");
    addCard.className = "ppl-card ppl-card-add";
    addCard.innerHTML = `
      <div class="add-plus">+</div>
      <h3>扩展新的预制 PPL</h3>
      <p>
        在仓库新增一个 <code>pipelines/&lt;slug&gt;/</code> 目录<br />
        构建自动生成 <code>/studio/&lt;slug&gt;</code> 独立分享链接
      </p>
      <div class="add-pills">
        <span class="file-chip indigo">manifest.json</span>
        <span class="file-chip cyan">graph.yaml</span>
      </div>
    `;
    grid.appendChild(addCard);
  }
}

/* ==========================================================
   DIRECT PPL PAGE (/studio/<slug>)
   ========================================================== */
function openPipeline(ppl, searchStr) {
  state.ppl = ppl;
  state.params = parseParamsFromSearch(ppl, searchStr);
  state.timings = {};
  state.doneNodeIds = new Set();
  state.activeNodeId = null;

  $("pplTitle").textContent = ppl.shortName || ppl.name;
  $("pplRouteBadge").textContent = `/studio/${ppl.slug}`;
  $("sidebarBadge").textContent = ppl.nodeCountLabel || `${(ppl.dag?.nodes || []).length} 节点`;
  $("sidebarDesc").textContent = ppl.heroDesc || ppl.summary;
  $("inspectorYamlPath").textContent = `${ppl.yamlPath}  (read-only preset)`;
  $("staticRouteNote").textContent = `dist/${ppl.slug}/index.html · HTTP 200`;

  // Runtime pill reflect capability
  const effectiveRuntime =
    (ppl.runtimes || []).includes(state.runtimeMode) ? state.runtimeMode : (ppl.defaultRuntime || "wasm");
  updateRuntimeBadgeUi(effectiveRuntime);

  const isVideo = ppl.category === "video";
  $("imageStage").classList.toggle("hidden", isVideo);
  $("videoStage").classList.toggle("hidden", !isVideo);
  $("exportBtn").classList.toggle("hidden", isVideo);
  $("generateBtn").textContent = isVideo
    ? "提交到 lmflow 后端运行"
    : `生成${ppl.shortName || "效果"}`;

  if (!isVideo) {
    $("alphaViewBtn").classList.toggle("hidden", !ppl.supportsMaskView);
    if (!ppl.supportsMaskView && state.viewMode === "alpha") {
      state.viewMode = "compare";
      syncViewTabs();
    }
    renderSamplePills();
    loadSampleImage(ppl.defaultSample || "portrait", false);
  } else {
    $("videoCliCode").textContent = "$ " + (ppl.cliExample || `lmflow run ${ppl.yamlPath}`);
  }

  renderControls();
  refreshInspector();

  if (!isVideo) {
    runCurrentImagePipeline();
  }
}

function updateRuntimeBadgeUi(mode) {
  const isBackend = mode === "backend";
  const label = isBackend ? "lmflow bin 后端" : "Browser WASM";
  for (const [btnId, lblId] of [
    ["pplRuntimeBtn", "pplRuntimeLabel"],
    ["galleryRuntimeBtn", null],
  ]) {
    const btn = $(btnId);
    if (!btn) continue;
    btn.classList.toggle("mode-backend", isBackend);
    const lEl = lblId ? $(lblId) : btn.querySelector(".runtime-label");
    if (lEl) lEl.textContent = label;
  }
}

function renderSamplePills() {
  const wrap = $("samplePills");
  wrap.innerHTML = "";
  for (const s of SAMPLE_DEFS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-pill" + (s.id === state.sampleId ? " active" : "");
    btn.textContent = s.title.replace(/^.+?([人猫赛植].*)$/, "$1").slice(0, 4);
    btn.title = s.title + " · " + s.subtitle;
    btn.addEventListener("click", () => {
      loadSampleImage(s.id, true);
    });
    wrap.appendChild(btn);
  }
}

function loadSampleImage(sampleId, shouldRun = true) {
  state.sampleId = sampleId;
  const def = SAMPLE_DEFS.find((s) => s.id === sampleId) || SAMPLE_DEFS[0];
  state.sourceCanvas = renderSampleCanvas(def.id, 900, 600);
  state.sourceLabel = def.title;
  document.querySelectorAll("#samplePills .sample-pill").forEach((el, idx) => {
    el.classList.toggle("active", SAMPLE_DEFS[idx]?.id === sampleId);
  });
  drawBeforeCanvas(state.sourceCanvas);
  if (shouldRun) runCurrentImagePipeline();
}

function loadUserImageFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showToast("请拖入 PNG / JPG / WebP 图片文件");
    return;
  }
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    URL.revokeObjectURL(url);
    const maxEdge = 1280;
    let w = img.naturalWidth;
    let h = img.naturalHeight;
    if (Math.max(w, h) > maxEdge) {
      const s = maxEdge / Math.max(w, h);
      w = Math.round(w * s);
      h = Math.round(h * s);
    }
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    c.getContext("2d").drawImage(img, 0, 0, w, h);
    state.sampleId = null;
    state.sourceCanvas = c;
    state.sourceLabel = file.name;
    document.querySelectorAll("#samplePills .sample-pill").forEach((el) => el.classList.remove("active"));
    drawBeforeCanvas(c);
    runCurrentImagePipeline();
  };
  img.src = url;
}

function drawBeforeCanvas(src) {
  const c = $("beforeCanvas");
  c.width = src.width;
  c.height = src.height;
  c.getContext("2d").drawImage(src, 0, 0);
  $("beforeTag").textContent = `原图 · ${src.width}×${src.height}`;
  $("stageMeta").textContent = `${state.sourceLabel} · ${src.width}×${src.height}`;
}

function drawAfterCanvas() {
  const target = state.viewMode === "alpha" && state.maskCanvas ? state.maskCanvas : state.resultCanvas;
  if (!target) return;
  const c = $("afterCanvas");
  c.width = target.width;
  c.height = target.height;
  c.getContext("2d").drawImage(target, 0, 0);
  syncCompareClip();
}

function syncCompareClip() {
  const clip = $("afterClip");
  const line = $("splitLine");
  const beforeTag = $("beforeTag");
  if (state.viewMode === "compare") {
    const pct = (state.splitRatio * 100).toFixed(2) + "%";
    clip.style.clipPath = `inset(0 0 0 ${pct})`;
    line.style.left = pct;
    line.classList.remove("hidden");
    beforeTag.classList.remove("hidden");
  } else {
    clip.style.clipPath = "inset(0 0 0 0)";
    line.classList.add("hidden");
    beforeTag.classList.add("hidden");
  }
}

function syncViewTabs() {
  document.querySelectorAll("#viewSegmented .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === state.viewMode);
  });
}

/* ==========================================================
   DYNAMIC PARAMETER CONTROLS FROM manifest.json
   ========================================================== */
function renderControls() {
  const container = $("controlsContainer");
  container.innerHTML = "";
  const ppl = state.ppl;
  if (!ppl) return;

  for (const ctrl of ppl.controls || []) {
    if (!isControlVisible(ctrl, state.params)) continue;
    const val = state.params[ctrl.key];
    const group = document.createElement("div");
    group.className = "ctrl-group";

    if (ctrl.type === "range") {
      group.innerHTML = `
        <div class="ctrl-label-row">
          <span>${ctrl.label}</span>
          <span class="ctrl-val" data-val-for="${ctrl.key}">${val}${ctrl.unit ? " " + ctrl.unit : ""}</span>
        </div>
        <input class="ctrl-range" type="range" min="${ctrl.min}" max="${ctrl.max}" step="${ctrl.step}" value="${val}" />
      `;
      const input = group.querySelector("input");
      input.addEventListener("input", () => {
        const num = Number(input.value);
        state.params[ctrl.key] = num;
        group.querySelector(`[data-val-for="${ctrl.key}"]`).textContent = `${num}${ctrl.unit ? " " + ctrl.unit : ""}`;
        refreshInspectorYamlAndCli();
      });
      input.addEventListener("change", () => {
        if (ppl.category === "image") runCurrentImagePipeline();
      });
    } else if (ctrl.type === "chips") {
      group.innerHTML = `<div class="ctrl-label-row"><span>${ctrl.label}</span></div><div class="chip-grid"></div>`;
      const grid = group.querySelector(".chip-grid");
      for (const opt of ctrl.options || []) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "chip-btn" + (val === opt.value ? " active" : "");
        b.textContent = opt.label;
        b.addEventListener("click", () => {
          state.params[ctrl.key] = opt.value;
          renderControls();
          refreshInspectorYamlAndCli();
          if (ppl.category === "image") runCurrentImagePipeline();
        });
        grid.appendChild(b);
      }
    } else if (ctrl.type === "model") {
      group.innerHTML = `<div class="ctrl-label-row"><span>${ctrl.label}</span></div><div class="model-grid"></div>`;
      const grid = group.querySelector(".model-grid");
      for (const [mKey, m] of Object.entries(AI_MODELS)) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "model-card" + (val === mKey ? " active" : "");
        b.innerHTML = `<strong>${m.label}</strong><span>${m.size}</span>`;
        b.title = m.hint;
        b.addEventListener("click", () => {
          state.params[ctrl.key] = mKey;
          renderControls();
          refreshInspectorYamlAndCli();
          if (ppl.category === "image") runCurrentImagePipeline();
        });
        grid.appendChild(b);
      }
    } else if (ctrl.type === "swatches") {
      group.innerHTML = `
        <div class="ctrl-label-row">
          <span>${ctrl.label}</span>
          <span class="ctrl-val">${String(val || "").toUpperCase()}</span>
        </div>
        <div class="swatch-row"></div>
      `;
      const row = group.querySelector(".swatch-row");
      for (const hex of ctrl.swatches || []) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "swatch-btn" + (String(val).toLowerCase() === hex.toLowerCase() ? " active" : "");
        b.style.background = hex;
        b.title = hex;
        b.addEventListener("click", () => {
          state.params[ctrl.key] = hex;
          renderControls();
          refreshInspectorYamlAndCli();
          if (ppl.category === "image") runCurrentImagePipeline();
        });
        row.appendChild(b);
      }
    } else if (ctrl.type === "toggle") {
      group.innerHTML = `
        <label class="toggle-row">
          <div class="toggle-meta">
            <strong>${ctrl.label}</strong>
            <span>${ctrl.hint || ""}</span>
          </div>
          <input type="checkbox" ${val ? "checked" : ""} />
        </label>
      `;
      const cb = group.querySelector("input");
      cb.addEventListener("change", () => {
        state.params[ctrl.key] = cb.checked;
        refreshInspectorYamlAndCli();
        if (ppl.category === "image") runCurrentImagePipeline();
      });
    }

    container.appendChild(group);
  }
}

/* ==========================================================
   RUN IMAGE PIPELINE
   ========================================================== */
async function runCurrentImagePipeline() {
  if (!state.ppl || state.ppl.category !== "image" || !state.sourceCanvas) return;
  const token = ++state.runToken;
  state.running = true;
  state.timings = {};
  state.doneNodeIds = new Set(["in"]);
  state.activeNodeId = null;

  const banner = $("progressBanner");
  banner.classList.remove("hidden");
  $("progressText").textContent = `正在执行 ${state.ppl.name}…`;

  try {
    const out = await runPreviewPipeline(state.ppl, state.sourceCanvas, state.params, (evt) => {
      if (token !== state.runToken) return;
      if (evt.stage) $("progressText").textContent = evt.stage;
      if (evt.nodeId) {
        if (evt.done) {
          state.doneNodeIds.add(evt.nodeId);
          if (evt.ms !== undefined) state.timings[evt.nodeId] = evt.ms;
        } else {
          state.activeNodeId = evt.nodeId;
        }
        renderDagInspector();
      }
    });
    if (token !== state.runToken) return;

    state.resultCanvas = out.resultCanvas;
    state.maskCanvas = out.maskCanvas || null;
    state.timings = out.timings || state.timings;
    state.activeNodeId = null;
    for (const n of state.ppl.dag?.nodes || []) state.doneNodeIds.add(n.id);

    const totalMs = Object.values(state.timings).reduce((a, b) => a + Number(b || 0), 0);
    $("afterTag").textContent = `${state.ppl.shortName} · ${totalMs.toFixed(1)} ms`;

    drawAfterCanvas();
    refreshInspector();
  } catch (err) {
    console.error(err);
    showToast("管线执行出错：" + (err?.message || err));
  } finally {
    if (token === state.runToken) {
      state.running = false;
      banner.classList.add("hidden");
    }
  }
}

/* ==========================================================
   READ-ONLY PIPELINE INSPECTOR (DAG / YAML / TIMING)
   ========================================================== */
function renderDagInspector() {
  if (!state.ppl?.dag) return;
  renderDagSvg($("dagSvgContainer"), state.ppl.dag, {
    activeNodeId: state.activeNodeId,
    doneIds: state.doneNodeIds,
    timings: state.timings,
  });
}

function refreshInspectorYamlAndCli() {
  if (!state.ppl) return;
  $("yamlSummaryText").textContent = state.ppl.dag?.summary || state.ppl.yamlPath;
  $("yamlCode").textContent = hydrateYaml(state.ppl, state.params);

  const overrides = Object.entries(state.params)
    .slice(0, 4)
    .map(([k, v]) => `${k}=${v}`)
    .join(" ");
  const cli = `$ lmflow run ${state.ppl.yamlPath} \\\n    -- input=${state.ppl.category === "video" ? "clip.mp4" : "photo.png"} ${overrides}`;
  $("inspectorCliCode").textContent = cli;
  if (state.ppl.category === "video") {
    $("videoCliCode").textContent = cli;
  }
}

function renderTimingInspector() {
  const list = $("timingList");
  list.innerHTML = "";
  const nodes = (state.ppl?.dag?.nodes || []).filter((n) => n.kind !== "io");
  for (const n of nodes) {
    const ms = state.timings[n.id];
    const card = document.createElement("div");
    card.className = "timing-card";
    card.innerHTML = `<span>${n.title} <em class="mono-dim">(${n.kernel})</em></span><strong>${ms !== undefined ? Number(ms).toFixed(1) + " ms" : "--"}</strong>`;
    list.appendChild(card);
  }
}

function refreshInspector() {
  renderDagInspector();
  refreshInspectorYamlAndCli();
  renderTimingInspector();
}

/* ==========================================================
   EVENT WIRING
   ========================================================== */
function wireEvents() {
  // Brand link & back button use pushState
  $("galleryBrandLink").addEventListener("click", (e) => {
    e.preventDefault();
    navigateTo(null);
  });
  $("backToGalleryBtn").addEventListener("click", (e) => {
    e.preventDefault();
    navigateTo(null);
  });

  // Gallery filter tabs & search
  $("galleryTabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".cat-pill");
    if (!btn) return;
    state.galleryCategory = btn.dataset.cat;
    renderGallery();
  });
  $("gallerySearch").addEventListener("input", (e) => {
    state.galleryQuery = e.target.value;
    renderGallery();
  });

  // Gallery card clicks & URL copy
  $("pplGrid").addEventListener("click", (e) => {
    const copyBtn = e.target.closest("[data-copy-slug]");
    if (copyBtn) {
      e.preventDefault();
      const slug = copyBtn.dataset.copySlug;
      copyText(buildShareUrl(slug), `已复制直达链接：/studio/${slug}`);
      return;
    }
    const openEl = e.target.closest("[data-open]");
    if (openEl) {
      if (e.metaKey || e.ctrlKey || e.shiftKey) return; // allow open in new tab
      e.preventDefault();
      navigateTo(openEl.dataset.open);
    }
  });

  // Share buttons on direct PPL page
  $("copyCleanShareBtn").addEventListener("click", () => {
    if (!state.ppl) return;
    copyText(buildShareUrl(state.ppl.slug), `已复制分享链接：/studio/${state.ppl.slug}`);
  });
  $("copyParamShareBtn").addEventListener("click", () => {
    if (!state.ppl) return;
    const shareUrl = buildShareUrl(state.ppl.slug, state.params, state.ppl.defaults);
    window.history.replaceState({ slug: state.ppl.slug }, "", shareUrl);
    copyText(shareUrl, "已复制带当前参数的直达分享链接");
  });

  // Image upload & drag-drop
  $("uploadTriggerBtn").addEventListener("click", () => $("fileInput").click());
  $("fileInput").addEventListener("change", (e) => {
    if (e.target.files?.[0]) loadUserImageFile(e.target.files[0]);
    e.target.value = "";
  });

  const stage = $("canvasStage");
  ["dragenter", "dragover"].forEach((ev) => {
    stage.addEventListener(ev, (e) => {
      e.preventDefault();
      $("dropOverlay").classList.remove("hidden");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    stage.addEventListener(ev, (e) => {
      e.preventDefault();
      $("dropOverlay").classList.add("hidden");
    });
  });
  stage.addEventListener("drop", (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (f) loadUserImageFile(f);
  });

  // Split slider dragging
  let dragging = false;
  const updateSlider = (clientX) => {
    const rect = $("compareFrame").getBoundingClientRect();
    if (!rect.width) return;
    state.splitRatio = Math.min(0.96, Math.max(0.04, (clientX - rect.left) / rect.width));
    syncCompareClip();
  };
  $("splitLine").addEventListener("pointerdown", (e) => {
    dragging = true;
    $("splitLine").setPointerCapture(e.pointerId);
    updateSlider(e.clientX);
  });
  window.addEventListener("pointermove", (e) => {
    if (dragging) updateSlider(e.clientX);
  });
  window.addEventListener("pointerup", () => {
    dragging = false;
  });

  // View segmented toggle
  $("viewSegmented").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.viewMode = btn.dataset.view;
    syncViewTabs();
    drawAfterCanvas();
  });

  // Primary CTA & Export PNG
  $("generateBtn").addEventListener("click", () => {
    if (!state.ppl) return;
    if (state.ppl.category === "video") {
      openBackendModal();
      showToast("请先配置并连通本地或服务端 lmflow bin 后端网关");
      return;
    }
    runCurrentImagePipeline();
  });

  $("exportBtn").addEventListener("click", () => {
    const target = state.viewMode === "alpha" && state.maskCanvas ? state.maskCanvas : state.resultCanvas;
    if (!target || !state.ppl) return;
    const a = document.createElement("a");
    a.href = target.toDataURL("image/png");
    a.download = `lmflow-${state.ppl.slug}.png`;
    a.click();
    showToast(`已导出 lmflow-${state.ppl.slug}.png`);
  });

  // Video file drop & selection
  const openVideoFile = (file) => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    $("videoPlayer").src = url;
    $("videoFileName").textContent = `${file.name} (${(file.size / 1048576).toFixed(1)} MB)`;
    $("videoPlaceholder").classList.add("hidden");
    $("videoPreviewWrap").classList.remove("hidden");
  };
  $("chooseVideoBtn").addEventListener("click", () => $("videoFileInput").click());
  $("changeVideoBtn").addEventListener("click", () => $("videoFileInput").click());
  $("videoFileInput").addEventListener("change", (e) => {
    if (e.target.files?.[0]) openVideoFile(e.target.files[0]);
  });
  $("videoDropzone").addEventListener("dragover", (e) => e.preventDefault());
  $("videoDropzone").addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer?.files?.[0]) openVideoFile(e.dataTransfer.files[0]);
  });
  $("configBackendInlineBtn").addEventListener("click", openBackendModal);
  $("copyVideoCliBtn").addEventListener("click", () => {
    copyText($("videoCliCode").textContent.replace(/^\$\s*/, ""), "已复制 lmflow CLI 命令");
  });

  // Inspector drawer tabs & collapse
  document.querySelectorAll(".insp-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.inspectorTab = btn.dataset.tab;
      document.querySelectorAll(".insp-tab").forEach((b) => b.classList.toggle("active", b === btn));
      $("tabDag").classList.toggle("hidden", state.inspectorTab !== "dag");
      $("tabYaml").classList.toggle("hidden", state.inspectorTab !== "yaml");
      $("tabTiming").classList.toggle("hidden", state.inspectorTab !== "timing");
    });
  });
  $("toggleInspectorBtn").addEventListener("click", () => {
    state.inspectorCollapsed = !state.inspectorCollapsed;
    $("inspectorDrawer").classList.toggle("collapsed", state.inspectorCollapsed);
    $("toggleInspectorText").textContent = state.inspectorCollapsed ? "展开面板" : "收起面板";
    $("toggleInspectorArrow").textContent = state.inspectorCollapsed ? "▴" : "▾";
  });
  $("copyYamlBtn").addEventListener("click", () => {
    copyText($("yamlCode").textContent, "已复制 Graph YAML");
  });
  $("copyCliBtn").addEventListener("click", () => {
    copyText($("inspectorCliCode").textContent.replace(/^\$\s*/, ""), "已复制 CLI 运行命令");
  });

  // Runtime / Backend modal
  $("galleryRuntimeBtn").addEventListener("click", openBackendModal);
  $("pplRuntimeBtn").addEventListener("click", openBackendModal);
  $("closeBackendModalBtn").addEventListener("click", closeBackendModal);
  $("backendModal").addEventListener("click", (e) => {
    if (e.target === $("backendModal")) closeBackendModal();
  });
  document.querySelectorAll(".engine-opt").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.runtimeMode = btn.dataset.engine;
      document.querySelectorAll(".engine-opt").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });
  $("pingBackendBtn").addEventListener("click", async () => {
    const url = $("backendUrlInput").value.trim().replace(/\/$/, "");
    $("backendStatusText").textContent = "正在检测 " + url + "/health …";
    try {
      const resp = await fetch(url + "/health", { signal: AbortSignal.timeout(3000) });
      if (resp.ok) {
        $("backendStatusText").textContent = "已连通 lmflow 后端网关！";
      } else {
        $("backendStatusText").textContent = `网关返回 HTTP ${resp.status}`;
      }
    } catch {
      $("backendStatusText").textContent = "未检测到运行中的后端服务（图像 PPL 可继续使用 Browser WASM 本地执行）。";
    }
  });
  $("saveBackendBtn").addEventListener("click", () => {
    state.backendUrl = $("backendUrlInput").value.trim() || "http://127.0.0.1:8787";
    localStorage.setItem("lmflow_studio_runtime", state.runtimeMode);
    localStorage.setItem("lmflow_studio_backend", state.backendUrl);
    updateRuntimeBadgeUi(state.runtimeMode);
    closeBackendModal();
    showToast(`运行引擎已切换为 ${state.runtimeMode === "backend" ? "lmflow bin 后端" : "Browser WASM"}`);
  });

  window.addEventListener("popstate", () => {
    syncRouteView(detectRouteSlug());
  });
}

function openBackendModal() {
  $("backendUrlInput").value = state.backendUrl;
  document.querySelectorAll(".engine-opt").forEach((b) => {
    b.classList.toggle("active", b.dataset.engine === state.runtimeMode);
  });
  $("backendModal").classList.remove("hidden");
}

function closeBackendModal() {
  $("backendModal").classList.add("hidden");
}

// Boot!
$("galleryBrandLink").href = getBasePath();
$("backToGalleryBtn").href = getBasePath();
wireEvents();
updateRuntimeBadgeUi(state.runtimeMode);
syncRouteView(detectRouteSlug());
