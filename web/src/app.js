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
import {
  initStudioEngine,
  getStudioRuntimeInfo,
  clearStudioModelCache,
  runStudioPipeline,
} from "./studio-engine.js";
import {
  DEFAULT_REMOTE_ENDPOINT,
  getRemoteEngineState,
  subscribeRemoteEngine,
  connectRemoteEngine,
  disconnectRemoteEngine,
  bootstrapRemoteEngineFromHash,
  uploadFileToRemoteEngine,
  submitRemoteJob,
  cancelRemoteJob,
  watchRemoteJob,
  buildRemoteOutputUrl,
} from "./remote-engine.js";

const $ = (id) => document.getElementById(id);

const state = {
  // Routing
  activeSlug: null,
  // Gallery filters
  galleryCategory: "all",
  galleryQuery: "",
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
  lastRunMeta: null,
  doneNodeIds: new Set(),
  activeNodeId: null,
  inspectorTab: "dag",
  inspectorCollapsed: typeof window !== "undefined" && window.matchMedia("(max-width: 768px)").matches,
  running: false,
  runToken: 0,
  awaitingModelDownload: false,
  lastRunError: null,
  // Local/remote lmflow studio video execution state
  videoFile: null,
  videoLocalUrl: null,
  videoResultUrl: null,
  videoResultDownloadUrl: null,
  videoViewMode: "source", // source | result
  videoJobId: null,
  videoJobRunning: false,
  videoJobWatcher: null,
  videoJobLogs: [],
};

let toastTimer = null;
function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 2500);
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

function isAiMattingPpl(ppl) {
  return Boolean(ppl && (ppl.slug === "matting" || ppl.slug === "silhouette"));
}

function isModelCached(modelId) {
  const info = getStudioRuntimeInfo();
  return Array.isArray(info.cachedModels) && info.cachedModels.includes(modelId);
}

/* ==========================================================
   RUNTIME STATUS UI
   ========================================================== */
function updateRuntimeBadgeUi() {
  const info = getStudioRuntimeInfo();
  const remote = getRemoteEngineState();
  const remoteConnected = remote.status === "connected";
  let label = "正在准备引擎…";
  let shortLabel = "准备中…";
  if (remoteConnected && state.ppl?.category === "video") {
    label = `LMFlow-AI · 本机引擎 v${remote.capabilities?.version || ""}`.trim();
    shortLabel = "已连引擎";
  } else if (remoteConnected) {
    label = "LMFlow-AI · 已连本机引擎";
    shortLabel = "已连引擎";
  } else if (info.ready) {
    if (state.lastRunMeta?.engineLabel && state.activeSlug) {
      label = state.lastRunMeta.engineLabel;
      shortLabel = state.lastRunMeta.ep === "硬件加速" ? "硬件加速" : "已就绪";
    } else if (info.webgpuAvailable) {
      label = "LMFlow-AI · 硬件加速";
      shortLabel = "硬件加速";
    } else {
      label = "LMFlow-AI · 本地就绪";
      shortLabel = "已就绪";
    }
  }
  for (const [btnId, lblId] of [
    ["pplRuntimeBtn", "pplRuntimeLabel"],
    ["galleryRuntimeBtn", null],
  ]) {
    const btn = $(btnId);
    if (!btn) continue;
    btn.classList.toggle("remote-connected", remoteConnected);
    const lEl = lblId ? $(lblId) : btn.querySelector(".runtime-label");
    if (lEl) lEl.textContent = label;
    const sEl = btn.querySelector(".runtime-label-short");
    if (sEl) sEl.textContent = shortLabel;
  }
  if ($("statKernels") && info.kernels?.length) {
    const total = info.kernels.length + (remoteConnected ? remote.kernels.length : 0);
    $("statKernels").textContent = String(total);
  }
  syncVideoStageUi();
}

function renderRemoteEngineSection() {
  const remote = getRemoteEngineState();
  const pill = $("rtRemoteStatusPill");
  const epInput = $("remoteEndpointInput");
  const tokInput = $("remoteTokenInput");
  const connectBtn = $("connectRemoteBtn");
  const disconnectBtn = $("disconnectRemoteBtn");
  const feedback = $("rtRemoteFeedback");
  const infoBox = $("rtRemoteInfoBox");
  if (!pill) return;

  if (document.activeElement !== epInput) {
    epInput.value = remote.endpoint || DEFAULT_REMOTE_ENDPOINT;
  }
  if (document.activeElement !== tokInput) {
    tokInput.value = remote.token || "";
  }

  if (remote.status === "connected") {
    pill.textContent = "已连接";
    pill.className = "cache-pill cached";
    connectBtn.textContent = "重新检测";
    connectBtn.disabled = false;
    disconnectBtn.classList.remove("hidden");
    feedback.textContent = `已连接到 ${remote.endpoint}`;
    feedback.className = "remote-feedback ok";
    infoBox.classList.remove("hidden");

    const caps = remote.capabilities || {};
    const metaRow = $("rtRemoteMetaRow");
    metaRow.innerHTML = "";
    const metas = [
      `lmflow v${caps.version || "?"}`,
      `${caps.os || ""}/${caps.arch || ""}`,
      `原生算子 ${remote.kernels.length} 个`,
      caps.tools?.ffmpeg ? "FFmpeg 可用" : "未检测到 FFmpeg",
    ];
    for (const m of metas) {
      const span = document.createElement("span");
      span.className = "remote-meta-pill";
      span.textContent = m;
      metaRow.appendChild(span);
    }
    const kWrap = $("rtRemoteKernelChips");
    kWrap.innerHTML = "";
    for (const k of remote.kernels) {
      const span = document.createElement("span");
      span.className = "kernel-chip";
      span.textContent = typeof k === "string" ? k : `${k.name} (${k.language})`;
      kWrap.appendChild(span);
    }
  } else if (remote.status === "connecting") {
    pill.textContent = "连接中…";
    pill.className = "cache-pill remote";
    connectBtn.textContent = "连接中…";
    connectBtn.disabled = true;
    disconnectBtn.classList.add("hidden");
    feedback.textContent = "正在握手检测引擎能力…";
    feedback.className = "remote-feedback";
    infoBox.classList.add("hidden");
  } else {
    pill.textContent = remote.status === "error" ? "连接失败" : "未连接";
    pill.className = "cache-pill remote";
    connectBtn.textContent = "测试并连接";
    connectBtn.disabled = false;
    disconnectBtn.classList.add("hidden");
    feedback.textContent = remote.error || "支持本机 127.0.0.1 或远程 GPU 服务器";
    feedback.className = "remote-feedback" + (remote.error ? " err" : "");
    infoBox.classList.add("hidden");
  }
}

function renderRuntimeModal() {
  const info = getStudioRuntimeInfo();
  $("rtCoreVersion").textContent = info.ready
    ? "LMFlow-AI 引擎已就绪"
    : "正在准备本地引擎…";
  $("rtOrtBackend").textContent = info.webgpuAvailable
    ? "硬件加速可用（AI 与图像算子）"
    : "本地高速模式";

  renderRemoteEngineSection();

  const kernels = info.kernels || [];
  $("rtKernelCount").textContent = `${kernels.length} 个`;
  const chipWrap = $("rtKernelChips");
  chipWrap.innerHTML = "";
  for (const k of kernels) {
    const span = document.createElement("span");
    span.className = "kernel-chip";
    span.textContent = k;
    chipWrap.appendChild(span);
  }

  const list = $("rtModelCacheList");
  list.innerHTML = "";
  for (const [id, m] of Object.entries(AI_MODELS)) {
    const cached = isModelCached(id);
    const row = document.createElement("div");
    row.className = "model-cache-row";
    row.innerHTML = `
      <div>
        <strong>${m.label} (${m.size})</strong>
        <small>${m.hint}</small>
      </div>
      <span class="cache-pill ${cached ? "cached" : "remote"}">${cached ? "已缓存" : "按需下载"}</span>
    `;
    list.appendChild(row);
  }
}

function openRuntimeModal() {
  renderRuntimeModal();
  $("runtimeModal").classList.remove("hidden");
}

function closeRuntimeModal() {
  $("runtimeModal").classList.add("hidden");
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

  const meta = document.querySelector('meta[name="lmflow-studio-slug"]');
  if (meta && meta.content && getPipelineBySlug(meta.content)) {
    return meta.content;
  }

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
  state.lastRunMeta = null;
  const ppl = slug ? getPipelineBySlug(slug) : null;

  window.scrollTo(0, 0);

  if (!ppl) {
    document.title = "LMFlow Studio — LMFlow-AI";
    $("pplView").classList.add("hidden");
    $("galleryView").classList.remove("hidden");
    updateRuntimeBadgeUi();
    renderGallery();
    return;
  }

  document.title = `${ppl.name} — LMFlow Studio · LMFlow-AI`;
  $("galleryView").classList.add("hidden");
  $("pplView").classList.remove("hidden");
  openPipeline(ppl, searchOverride !== null ? searchOverride : window.location.search);
}

/* ==========================================================
   GALLERY VIEW & LIVE SPLIT THUMBNAILS
   ========================================================== */
const thumbCache = new Map();

function drawStaticAiThumbnail(ctx, ppl, src, w, h) {
  ctx.drawImage(src, 0, 0, w, h);
  const sx = Math.floor(w * 0.46);
  ctx.save();
  ctx.beginPath();
  ctx.rect(sx, 0, w - sx, h);
  ctx.clip();

  if (ppl.slug === "matting") {
    const cs = 12;
    for (let yy = 0; yy < h; yy += cs) {
      for (let xx = sx; xx < w; xx += cs) {
        ctx.fillStyle = (Math.floor(xx / cs) + Math.floor(yy / cs)) % 2 === 0 ? "#334155" : "#1e293b";
        ctx.fillRect(xx, yy, cs, cs);
      }
    }
    // Crisp cutout hint of portrait subject
    ctx.beginPath();
    ctx.ellipse(w * 0.52, h * 0.42, w * 0.14, h * 0.25, 0, 0, Math.PI * 2);
    ctx.ellipse(w * 0.52, h * 0.88, w * 0.26, h * 0.34, 0, Math.PI, 0);
    ctx.clip();
    ctx.drawImage(src, 0, 0, w, h);
  } else {
    // Sunset silhouette split preview
    const grad = ctx.createLinearGradient(sx, 0, w, h);
    grad.addColorStop(0, "#fb923c");
    grad.addColorStop(0.55, "#f43f5e");
    grad.addColorStop(1, "#4c1d95");
    ctx.fillStyle = grad;
    ctx.fillRect(sx, 0, w - sx, h);
    ctx.fillStyle = "#0b0e16";
    ctx.beginPath();
    ctx.ellipse(w * 0.52, h * 0.41, w * 0.125, h * 0.24, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.ellipse(w * 0.52, h * 0.9, w * 0.25, h * 0.35, 0, Math.PI, 0);
    ctx.fill();
  }
  ctx.restore();
  ctx.fillStyle = "rgba(255,255,255,0.9)";
  ctx.fillRect(sx - 1, 0, 2, h);
}

async function renderCardThumbnail(canvas, ppl) {
  const w = 420;
  const h = 190;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");

  if (ppl.category === "video") {
    ctx.fillStyle = "#0f1522";
    ctx.fillRect(0, 0, w, h);
    if (ppl.slug === "video-transcode") {
      // Sleek codec transcoding filmstrip visual
      const bg = ctx.createLinearGradient(0, 0, w, h);
      bg.addColorStop(0, "#0b1220");
      bg.addColorStop(1, "#172554");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);
      // Sprocket tracks top & bottom
      ctx.fillStyle = "rgba(148,163,184,0.16)";
      for (let x = 14; x < w - 14; x += 26) {
        ctx.fillRect(x, 8, 14, 7);
        ctx.fillRect(x, h - 15, 14, 7);
      }
      const leftGrad = ctx.createLinearGradient(18, 28, 178, h - 28);
      leftGrad.addColorStop(0, "#1d4ed8");
      leftGrad.addColorStop(1, "#0891b2");
      ctx.fillStyle = leftGrad;
      ctx.fillRect(18, 28, 156, h - 56);
      const rightGrad = ctx.createLinearGradient(w - 174, 28, w - 18, h - 28);
      rightGrad.addColorStop(0, "#7c3aed");
      rightGrad.addColorStop(1, "#0ea5e9");
      ctx.fillStyle = rightGrad;
      ctx.fillRect(w - 174, 28, 156, h - 56);

      ctx.strokeStyle = "rgba(255,255,255,0.22)";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(18, 28, 156, h - 56);
      ctx.strokeRect(w - 174, 28, 156, h - 56);

      ctx.fillStyle = "rgba(255,255,255,0.92)";
      ctx.font = "700 16px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.fillText("H.264", 96, h / 2 - 4);
      ctx.font = "500 11px system-ui, sans-serif";
      ctx.fillStyle = "rgba(226,232,240,0.8)";
      ctx.fillText("VideoDecode", 96, h / 2 + 16);

      ctx.fillStyle = "rgba(255,255,255,0.95)";
      ctx.font = "700 16px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText("MP4 / HEVC", w - 96, h / 2 - 4);
      ctx.font = "500 11px system-ui, sans-serif";
      ctx.fillStyle = "rgba(226,232,240,0.85)";
      ctx.fillText("VideoEncode", w - 96, h / 2 + 16);
      ctx.textAlign = "start";

      // Center play/convert badge
      ctx.fillStyle = "rgba(15,23,42,0.92)";
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(w / 2, h / 2, 24, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath();
      ctx.moveTo(w / 2 - 7, h / 2 - 11);
      ctx.lineTo(w / 2 - 7, h / 2 + 11);
      ctx.lineTo(w / 2 + 12, h / 2);
      ctx.closePath();
      ctx.fill();
      return;
    }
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

  // For AI matting cards, avoid triggering a multi-MB model download on Gallery overview
  // unless the model is already cached in Cache API.
  const defaultModel = ppl.defaults?.model || "modnet_q8";
  if (isAiMattingPpl(ppl) && !isModelCached(defaultModel)) {
    drawStaticAiThumbnail(ctx, ppl, src, w, h);
    return;
  }

  try {
    const out = await runStudioPipeline(ppl, src, ppl.defaults || {}, () => {});
    const sx = Math.floor(w * 0.46);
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
  } catch (err) {
    console.warn("[studio] thumbnail fallback for", ppl.slug, err);
    if (isAiMattingPpl(ppl)) {
      drawStaticAiThumbnail(ctx, ppl, src, w, h);
    }
  }
}

function renderGallery() {
  const imageCount = PIPELINES.filter((p) => p.category === "image").length;
  const videoCount = PIPELINES.filter((p) => p.category === "video").length;
  const wasmCount = PIPELINES.filter((p) => (p.runtimes || []).includes("wasm")).length;

  $("countAll").textContent = `(${PIPELINES.length})`;
  $("countImage").textContent = `(${imageCount})`;
  $("countVideo").textContent = `(${videoCount})`;
  $("statOnline").textContent = String(wasmCount);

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
        <a class="card-open-btn" href="${href}" data-open="${ppl.slug}">打开 PPL →</a>
      </div>
    `;
    grid.appendChild(card);

    const thumbCanvas = card.querySelector("canvas");
    renderCardThumbnail(thumbCanvas, ppl);
  }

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
function syncSidebarCtaUi() {
  const genBtn = $("generateBtn");
  const expBtn = $("exportBtn");
  const ppl = state.ppl;
  if (!genBtn || !expBtn || !ppl) return;

  if (ppl.category === "video") {
    const connected = getRemoteEngineState().status === "connected";
    genBtn.dataset.ctaAction = "video-run";
    if (state.videoJobRunning) {
      genBtn.textContent = "正在运行视频管线…";
      genBtn.disabled = true;
    } else if (connected) {
      genBtn.textContent = state.videoFile ? "运行视频管线" : "选择视频并运行";
      genBtn.disabled = false;
    } else {
      genBtn.textContent = "连接本机引擎运行";
      genBtn.disabled = false;
    }
    expBtn.textContent = "下载成品视频";
    expBtn.classList.toggle("hidden", !state.videoResultDownloadUrl);
    return;
  }

  // Image PPL: controls auto-apply on change, so the primary CTA is "导出 PNG"
  // except when awaiting first AI model download, running, or retrying after an error.
  if (state.running) {
    genBtn.dataset.ctaAction = "noop";
    genBtn.textContent = "正在处理…";
    genBtn.disabled = true;
    expBtn.classList.add("hidden");
  } else if (state.awaitingModelDownload) {
    const modelId = state.params.model || ppl.defaults?.model || "modnet_q8";
    const spec = AI_MODELS[modelId] || AI_MODELS.modnet_q8;
    genBtn.dataset.ctaAction = "image-run";
    genBtn.textContent = `下载 ${spec.label} 并生成`;
    genBtn.disabled = false;
    expBtn.classList.add("hidden");
  } else if (state.lastRunError) {
    genBtn.dataset.ctaAction = "image-run";
    genBtn.textContent = "重试生成";
    genBtn.disabled = false;
    expBtn.textContent = "导出 PNG";
    expBtn.classList.toggle("hidden", !state.resultCanvas);
  } else {
    genBtn.dataset.ctaAction = "image-export";
    genBtn.textContent =
      state.viewMode === "alpha" && state.maskCanvas ? "导出透明蒙版 PNG" : "导出 PNG";
    genBtn.disabled = !state.resultCanvas;
    expBtn.classList.add("hidden");
  }
}

function updateModelPromptOverlay() {
  const overlay = $("modelPromptOverlay");
  if (!state.ppl || !isAiMattingPpl(state.ppl) || state.resultCanvas || state.running) {
    overlay.classList.add("hidden");
    state.awaitingModelDownload = false;
    syncSidebarCtaUi();
    return;
  }
  const modelId = state.params.model || state.ppl.defaults?.model || "modnet_q8";
  const spec = AI_MODELS[modelId] || AI_MODELS.modnet_q8;
  if (isModelCached(modelId)) {
    overlay.classList.add("hidden");
    state.awaitingModelDownload = false;
    syncSidebarCtaUi();
    return;
  }
  state.awaitingModelDownload = true;
  $("modelPromptText").textContent = `首次使用需按需下载 ${spec.label} (${spec.size}) 至本地缓存，完成后可离线复用，或直接拖入你的图片开始生成。`;
  $("modelPromptRunBtn").textContent = `下载 ${spec.label} (${spec.size}) 并生成`;
  overlay.classList.remove("hidden");
  syncSidebarCtaUi();
}

function openPipeline(ppl, searchStr) {
  state.ppl = ppl;
  state.params = parseParamsFromSearch(ppl, searchStr);
  state.timings = {};
  state.lastRunMeta = null;
  state.lastRunError = null;
  state.resultCanvas = null;
  state.maskCanvas = null;
  state.doneNodeIds = new Set();
  state.activeNodeId = null;

  $("pplTitle").textContent = ppl.shortName || ppl.name;
  $("pplRouteBadge").textContent = `/studio/${ppl.slug}`;
  $("sidebarBadge").textContent = ppl.nodeCountLabel || `${(ppl.dag?.nodes || []).length} 节点`;
  $("sidebarDesc").textContent = ppl.heroDesc || ppl.summary;
  $("inspectorYamlPath").textContent = `${ppl.yamlPath}  (read-only preset)`;
  $("staticRouteNote").textContent = `dist/${ppl.slug}/index.html · HTTP 200`;

  updateRuntimeBadgeUi();

  const isVideo = ppl.category === "video";
  $("imageStage").classList.toggle("hidden", isVideo);
  $("videoStage").classList.toggle("hidden", !isVideo);
  if (isVideo) {
    syncVideoStageUi();
  } else {
    syncSidebarCtaUi();
  }

  if (!isVideo) {
    $("alphaViewBtn").classList.toggle("hidden", !ppl.supportsMaskView);
    if (!ppl.supportsMaskView && state.viewMode === "alpha") {
      state.viewMode = "compare";
      syncViewTabs();
    }
    renderSamplePills();
    loadSampleImage(ppl.defaultSample || "portrait", false);
    // Reset afterCanvas to source until first run completes
    const ac = $("afterCanvas");
    ac.width = state.sourceCanvas.width;
    ac.height = state.sourceCanvas.height;
    ac.getContext("2d").drawImage(state.sourceCanvas, 0, 0);
    $("afterTag").textContent = ppl.shortName || "结果";
    syncCompareClip();
  } else {
    $("videoCliCode").textContent = "$ " + (ppl.cliExample || `lmflow run ${ppl.yamlPath}`);
  }

  renderControls();
  refreshInspector();

  if (!isVideo) {
    const modelId = state.params.model || ppl.defaults?.model || "modnet_q8";
    if (!isAiMattingPpl(ppl) || isModelCached(modelId)) {
      $("modelPromptOverlay").classList.add("hidden");
      runCurrentImagePipeline();
    } else {
      updateModelPromptOverlay();
    }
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
  refreshInspectorYamlAndCli();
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
    refreshInspectorYamlAndCli();
    runCurrentImagePipeline();
  };
  img.src = url;
}

function drawBeforeCanvas(src) {
  const c = $("beforeCanvas");
  c.width = src.width;
  c.height = src.height;
  c.getContext("2d").drawImage(src, 0, 0);
  if (src.width > 0 && src.height > 0) {
    $("compareFrame").style.setProperty("--img-ratio", String(src.width / src.height));
  }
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
  syncSidebarCtaUi();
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
        if (ppl.category === "image" && !state.awaitingModelDownload) runCurrentImagePipeline();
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
          if (ppl.category === "image" && !state.awaitingModelDownload) runCurrentImagePipeline();
        });
        grid.appendChild(b);
      }
    } else if (ctrl.type === "model") {
      group.innerHTML = `<div class="ctrl-label-row"><span>${ctrl.label}</span></div><div class="model-grid"></div>`;
      const grid = group.querySelector(".model-grid");
      for (const [mKey, m] of Object.entries(AI_MODELS)) {
        const cached = isModelCached(mKey);
        const b = document.createElement("button");
        b.type = "button";
        b.dataset.model = mKey;
        b.className = "model-card" + (val === mKey ? " active" : "");
        b.innerHTML = `
          <div class="model-card-head">
            <strong>${m.label}</strong>
            <em class="model-mini-tag ${cached ? "cached" : "remote"}">${cached ? "已缓存" : "按需"}</em>
          </div>
          <span>${m.size}</span>
        `;
        b.title = m.hint;
        b.addEventListener("click", () => {
          state.params[ctrl.key] = mKey;
          renderControls();
          refreshInspectorYamlAndCli();
          if (ppl.category === "image") {
            if (!state.awaitingModelDownload || isModelCached(mKey)) {
              runCurrentImagePipeline();
            } else {
              updateModelPromptOverlay();
            }
          }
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
          if (ppl.category === "image" && !state.awaitingModelDownload) runCurrentImagePipeline();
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
        if (ppl.category === "image" && !state.awaitingModelDownload) runCurrentImagePipeline();
      });
    }

    container.appendChild(group);
  }
}

/* ==========================================================
   RUN REAL LMFLOW WASM + ONNX IMAGE PIPELINE
   ========================================================== */
async function runCurrentImagePipeline() {
  if (!state.ppl || state.ppl.category !== "image" || !state.sourceCanvas) return;
  const token = ++state.runToken;
  state.running = true;
  state.awaitingModelDownload = false;
  state.lastRunError = null;
  state.timings = {};
  state.doneNodeIds = new Set(["in"]);
  state.activeNodeId = null;
  syncSidebarCtaUi();

  $("modelPromptOverlay").classList.add("hidden");
  const banner = $("progressBanner");
  const barTrack = $("progressBarTrack");
  const barFill = $("progressBarFill");
  banner.classList.remove("hidden");
  barTrack.classList.add("hidden");
  barFill.style.width = "0%";
  $("progressText").textContent = `正在运行 ${state.ppl.name}…`;

  try {
    const out = await runStudioPipeline(state.ppl, state.sourceCanvas, state.params, (evt) => {
      if (token !== state.runToken) return;
      if (evt.stage) $("progressText").textContent = evt.stage;
      if (evt.download && typeof evt.download.percent === "number") {
        barTrack.classList.remove("hidden");
        barFill.style.width = `${Math.min(100, Math.max(2, evt.download.percent))}%`;
      } else if (evt.nodeId && evt.nodeId !== "onnx") {
        barTrack.classList.add("hidden");
      }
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
    state.lastRunMeta = {
      engineLabel: out.engineLabel,
      ep: out.ep,
      steps: out.steps,
      cacheHit: out.cacheHit,
      abiVersion: out.abiVersion,
    };
    state.activeNodeId = null;
    for (const n of state.ppl.dag?.nodes || []) state.doneNodeIds.add(n.id);

    const totalMs = Object.values(state.timings).reduce((a, b) => a + Number(b || 0), 0);
    const cacheTag = out.cacheHit ? " · 蒙版缓存" : "";
    $("afterTag").textContent = `${state.ppl.shortName} · ${totalMs.toFixed(1)} ms${cacheTag}`;

    updateRuntimeBadgeUi();
    renderControls();
    drawAfterCanvas();
    refreshInspector();
  } catch (err) {
    console.error(err);
    if (token === state.runToken) {
      state.running = false;
      state.lastRunError = err?.message || String(err);
      updateModelPromptOverlay();
    }
    showToast("管线执行出错：" + (err?.message || err));
  } finally {
    if (token === state.runToken) {
      state.running = false;
      banner.classList.add("hidden");
      barTrack.classList.add("hidden");
      syncSidebarCtaUi();
    }
  }
}

/* ==========================================================
   LOCAL / REMOTE LMFLOW ENGINE VIDEO EXECUTION
   ========================================================== */
function syncVideoStageUi() {
  const remote = getRemoteEngineState();
  const connected = remote.status === "connected";
  const banner = $("videoEngineBanner");
  if (banner) {
    banner.classList.toggle("connected", connected);
    if (connected) {
      const caps = remote.capabilities || {};
      const ffTag = caps.tools?.ffmpeg ? "FFmpeg 可用" : "未检测到 FFmpeg";
      $("videoEngineTitle").textContent = `已连接 LMFlow 引擎 v${caps.version || ""}（${remote.kernels.length} 个原生算子 · ${ffTag}）`;
      $("videoEngineSub").textContent = `引擎地址：${remote.endpoint} · 选择本地视频后点击右侧“运行视频管线”即可直接处理。`;
      $("openVideoEngineModalBtn").textContent = "管理连接";
    } else {
      $("videoEngineTitle").textContent = "未连接本机 / 远程 LMFlow 引擎";
      $("videoEngineSub").innerHTML = "在终端运行 <code>lmflow studio --open</code> 即可自动配对，直接上传视频并实时查看进度与成品。";
      $("openVideoEngineModalBtn").textContent = "连接引擎";
    }
  }

  const toggle = $("videoViewToggle");
  if (toggle) {
    toggle.classList.toggle("hidden", !state.videoResultUrl);
    toggle.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.videoView === state.videoViewMode);
    });
  }

  if (state.ppl?.category === "video") {
    syncSidebarCtaUi();
  }
}

function setVideoPlayerMode(mode) {
  state.videoViewMode = mode;
  const player = $("videoPlayer");
  if (mode === "result" && state.videoResultUrl) {
    player.src = state.videoResultUrl;
    player.load();
  } else if (state.videoLocalUrl) {
    player.src = state.videoLocalUrl;
    player.load();
  }
  syncVideoStageUi();
}

function updateVideoJobPanel({ statusText, meta = "", percent = null, stateClass = "", running = false, logLine = null }) {
  const panel = $("videoJobPanel");
  panel.classList.remove("hidden", "error", "done");
  if (stateClass) panel.classList.add(stateClass);
  $("videoJobSpinner").classList.toggle("hidden", !running);
  $("cancelVideoJobBtn").classList.toggle("hidden", !running || !state.videoJobId);
  if (statusText !== undefined) $("videoJobStatusText").textContent = statusText;
  if (meta !== undefined) $("videoJobMeta").textContent = meta;
  if (typeof percent === "number") {
    $("videoJobBarFill").style.width = `${Math.min(100, Math.max(2, percent))}%`;
  }
  if (logLine) {
    state.videoJobLogs.push(logLine);
    if (state.videoJobLogs.length > 200) state.videoJobLogs.shift();
    const logsEl = $("videoJobLogs");
    logsEl.classList.remove("hidden");
    logsEl.textContent = state.videoJobLogs.join("\n");
    logsEl.scrollTop = logsEl.scrollHeight;
  }
}

async function runCurrentVideoPipeline() {
  if (!state.ppl || state.ppl.category !== "video") return;
  const remote = getRemoteEngineState();
  if (remote.status !== "connected") {
    openRuntimeModal();
    showToast("请先连接本机或远程 lmflow studio 引擎");
    return;
  }
  if (!state.videoFile) {
    $("videoFileInput").click();
    showToast("请先选择要处理的本地视频");
    return;
  }
  if (state.videoJobRunning) return;

  if (state.videoJobWatcher) {
    state.videoJobWatcher.close();
    state.videoJobWatcher = null;
  }
  state.videoJobRunning = true;
  state.videoJobId = null;
  state.videoJobLogs = [];
  state.videoResultUrl = null;
  state.videoResultDownloadUrl = null;
  $("videoJobLogs").classList.add("hidden");
  $("videoJobLogs").textContent = "";
  state.doneNodeIds = new Set();
  state.activeNodeId = "decode";
  renderDagInspector();
  syncVideoStageUi();

  try {
    updateVideoJobPanel({
      statusText: `正在上传视频：${state.videoFile.name}…`,
      meta: "0%",
      percent: 4,
      running: true,
    });
    const uploaded = await uploadFileToRemoteEngine(state.videoFile, (p) => {
      updateVideoJobPanel({
        statusText: `正在上传视频至引擎：${p.percent}%`,
        meta: `${(p.loaded / 1048576).toFixed(1)} / ${(p.total / 1048576).toFixed(1)} MB`,
        percent: Math.round(p.percent * 0.3),
        running: true,
      });
    });

    const yaml = hydrateYaml(state.ppl, state.params, { width: 1280, height: 720 });
    updateVideoJobPanel({
      statusText: "已上传完成，正在提交 LMFlow 管线任务…",
      meta: uploaded.upload_id,
      percent: 34,
      running: true,
    });

    const created = await submitRemoteJob({
      pipeline: state.ppl.slug,
      yaml,
      params: {},
      uploadId: uploaded.upload_id,
      outputName: `lmflow-${state.ppl.slug}.mp4`,
    });
    state.videoJobId = created.job_id;
    updateVideoJobPanel({
      statusText: "LMFlow 引擎正在执行管线…",
      meta: created.job_id,
      percent: 40,
      running: true,
    });

    state.videoJobWatcher = watchRemoteJob(created.job_id, {
      onStatus: (ev) => {
        updateVideoJobPanel({
          statusText: ev.message || "正在执行…",
          meta: created.job_id,
          percent: typeof ev.progress === "number" ? 35 + ev.progress * 0.65 : undefined,
          running: true,
        });
      },
      onProgress: (ev) => {
        const pct = typeof ev.progress === "number" ? 35 + ev.progress * 0.65 : 55;
        updateVideoJobPanel({
          statusText: ev.message || `处理进度 ${Math.round(ev.progress || 0)}%`,
          meta: `${Math.round(ev.progress || 0)}%`,
          percent: pct,
          running: true,
        });
      },
      onLog: (ev) => {
        if (ev.line) updateVideoJobPanel({ running: true, logLine: ev.line });
      },
      onDone: (snap) => {
        state.videoJobRunning = false;
        state.videoJobWatcher = null;
        state.activeNodeId = null;
        for (const n of state.ppl?.dag?.nodes || []) state.doneNodeIds.add(n.id);
        const elapsed = snap.elapsed_ms ? `${snap.elapsed_ms} ms` : "";
        if (snap.output?.available) {
          state.videoResultUrl = buildRemoteOutputUrl(snap.job_id);
          state.videoResultDownloadUrl = buildRemoteOutputUrl(snap.job_id, { download: true });
          setVideoPlayerMode("result");
          updateVideoJobPanel({
            statusText: "视频管线执行完成，已切换为成品流式回放",
            meta: elapsed,
            percent: 100,
            stateClass: "done",
            running: false,
          });
          showToast("视频处理完成，可直接播放或下载成品");
        } else {
          updateVideoJobPanel({
            statusText: "管线执行完成（未检测到视频输出文件）",
            meta: elapsed,
            percent: 100,
            stateClass: "done",
            running: false,
          });
        }
        renderDagInspector();
        syncVideoStageUi();
      },
      onCancelled: (snap) => {
        state.videoJobRunning = false;
        state.videoJobWatcher = null;
        state.activeNodeId = null;
        updateVideoJobPanel({
          statusText: snap?.message || "任务已取消",
          meta: created.job_id,
          stateClass: "error",
          running: false,
        });
        renderDagInspector();
        syncVideoStageUi();
      },
      onError: (snap) => {
        state.videoJobRunning = false;
        state.videoJobWatcher = null;
        state.activeNodeId = null;
        const errMsg = snap?.message || snap?.diagnostics?.[0]?.message || "视频管线执行失败";
        updateVideoJobPanel({
          statusText: "执行失败：" + errMsg,
          meta: snap?.elapsed_ms ? `${snap.elapsed_ms} ms` : "",
          stateClass: "error",
          running: false,
          logLine: errMsg,
        });
        showToast("视频任务失败：" + errMsg);
        renderDagInspector();
        syncVideoStageUi();
      },
    });
  } catch (err) {
    state.videoJobRunning = false;
    state.activeNodeId = null;
    const msg = err?.message || String(err);
    updateVideoJobPanel({
      statusText: "提交失败：" + msg,
      stateClass: "error",
      running: false,
      logLine: msg,
    });
    showToast(msg);
    renderDagInspector();
    syncVideoStageUi();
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
  const w = state.sourceCanvas?.width || 900;
  const h = state.sourceCanvas?.height || 600;
  $("yamlSummaryText").textContent = state.ppl.dag?.summary || state.ppl.yamlPath;
  $("yamlCode").textContent = hydrateYaml(state.ppl, state.params, { width: w, height: h });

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
  const summary = $("timingSummaryBar");
  summary.innerHTML = "";
  if (state.lastRunMeta) {
    const totalMs = Object.values(state.timings).reduce((a, b) => a + Number(b || 0), 0);
    const pills = [
      { text: `引擎: ${state.lastRunMeta.engineLabel}`, hi: true },
      { text: `总耗时: ${totalMs.toFixed(1)} ms`, hi: false },
      { text: `调度步数: ${state.lastRunMeta.steps} 步`, hi: false },
    ];
    if (state.lastRunMeta.cacheHit) {
      pills.push({ text: "蒙版缓存命中 (0 ms)", hi: true });
    }
    for (const p of pills) {
      const span = document.createElement("span");
      span.className = "timing-pill" + (p.hi ? " highlight" : "");
      span.textContent = p.text;
      summary.appendChild(span);
    }
  }

  const list = $("timingList");
  list.innerHTML = "";
  const nodes = (state.ppl?.dag?.nodes || []).filter((n) => n.kind !== "io");
  for (const n of nodes) {
    const ms = state.timings[n.id];
    const card = document.createElement("div");
    card.className = "timing-card";
    const valStr =
      ms === 0 && state.lastRunMeta?.cacheHit && (n.id === "pre" || n.id === "onnx")
        ? "cached"
        : ms !== undefined
        ? Number(ms).toFixed(2) + " ms"
        : "--";
    card.innerHTML = `<span>${n.title} <em class="mono-dim">(${n.kernel})</em></span><strong>${valStr}</strong>`;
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
  $("galleryBrandLink").addEventListener("click", (e) => {
    e.preventDefault();
    navigateTo(null);
  });
  $("backToGalleryBtn").addEventListener("click", (e) => {
    e.preventDefault();
    navigateTo(null);
  });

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
      if (e.metaKey || e.ctrlKey || e.shiftKey) return;
      e.preventDefault();
      navigateTo(openEl.dataset.open);
    }
  });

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

  let dragging = false;
  let touchTapStart = null;
  const updateSlider = (clientX) => {
    const rect = $("compareFrame").getBoundingClientRect();
    if (!rect.width) return;
    state.splitRatio = Math.min(0.96, Math.max(0.04, (clientX - rect.left) / rect.width));
    syncCompareClip();
  };
  $("splitLine").addEventListener("pointerdown", (e) => {
    e.preventDefault();
    dragging = true;
    touchTapStart = null;
    try {
      $("splitLine").setPointerCapture(e.pointerId);
    } catch {
      // ignore synthetic pointer capture errors
    }
    updateSlider(e.clientX);
  });
  $("compareFrame").addEventListener("pointerdown", (e) => {
    if (state.viewMode !== "compare" || e.target.closest("#splitLine")) return;
    if (e.pointerType === "mouse") {
      e.preventDefault();
      dragging = true;
      updateSlider(e.clientX);
    } else {
      touchTapStart = { x: e.clientX, y: e.clientY };
    }
  });
  window.addEventListener("pointermove", (e) => {
    if (dragging) updateSlider(e.clientX);
  });
  const endSliderDrag = (e) => {
    if (!dragging && touchTapStart && state.viewMode === "compare" && e.type === "pointerup") {
      const dist = Math.hypot(e.clientX - touchTapStart.x, e.clientY - touchTapStart.y);
      if (dist < 10) updateSlider(e.clientX);
    }
    dragging = false;
    touchTapStart = null;
  };
  window.addEventListener("pointerup", endSliderDrag);
  window.addEventListener("pointercancel", endSliderDrag);

  $("viewSegmented").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.viewMode = btn.dataset.view;
    syncViewTabs();
    drawAfterCanvas();
  });

  $("modelPromptRunBtn").addEventListener("click", () => {
    runCurrentImagePipeline();
  });

  const exportCurrentImagePng = () => {
    const target = state.viewMode === "alpha" && state.maskCanvas ? state.maskCanvas : state.resultCanvas;
    if (!target || !state.ppl) {
      showToast("结果尚未生成，请稍候或先加载模型");
      return;
    }
    const isMask = state.viewMode === "alpha" && state.maskCanvas;
    const filename = isMask ? `lmflow-${state.ppl.slug}-alpha.png` : `lmflow-${state.ppl.slug}.png`;
    const a = document.createElement("a");
    a.href = target.toDataURL("image/png");
    a.download = filename;
    a.click();
    showToast(`已导出 ${filename}`);
  };

  $("generateBtn").addEventListener("click", () => {
    if (!state.ppl) return;
    const action = $("generateBtn").dataset.ctaAction;
    if (state.ppl.category === "video" || action === "video-run") {
      runCurrentVideoPipeline();
      return;
    }
    if (action === "image-export") {
      exportCurrentImagePng();
      return;
    }
    if (action === "image-run") {
      runCurrentImagePipeline();
    }
  });

  $("exportBtn").addEventListener("click", () => {
    if (state.ppl?.category === "video") {
      if (!state.videoResultDownloadUrl) {
        showToast("请先运行视频管线后再下载成品");
        return;
      }
      const a = document.createElement("a");
      a.href = state.videoResultDownloadUrl;
      a.download = `lmflow-${state.ppl.slug}.mp4`;
      a.click();
      showToast("开始下载成品视频");
      return;
    }
    exportCurrentImagePng();
  });

  // Video local preview, remote job control & CLI copy
  const openVideoFile = (file) => {
    if (!file) return;
    if (state.videoLocalUrl) URL.revokeObjectURL(state.videoLocalUrl);
    state.videoFile = file;
    state.videoLocalUrl = URL.createObjectURL(file);
    state.videoResultUrl = null;
    state.videoResultDownloadUrl = null;
    state.videoViewMode = "source";
    $("videoPlayer").src = state.videoLocalUrl;
    $("videoFileName").textContent = `${file.name} (${(file.size / 1048576).toFixed(1)} MB)`;
    $("videoPlaceholder").classList.add("hidden");
    $("videoPreviewWrap").classList.remove("hidden");
    syncVideoStageUi();
  };
  $("openVideoEngineModalBtn").addEventListener("click", () => {
    openRuntimeModal();
    setTimeout(() => $("remoteEndpointInput")?.focus(), 50);
  });
  $("copyStudioStartBtn").addEventListener("click", () => {
    copyText("lmflow studio --open", "已复制启动命令：lmflow studio --open");
  });
  $("videoViewToggle").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-video-view]");
    if (!btn) return;
    setVideoPlayerMode(btn.dataset.videoView);
  });
  $("cancelVideoJobBtn").addEventListener("click", async () => {
    if (!state.videoJobId) return;
    try {
      await cancelRemoteJob(state.videoJobId);
      showToast("已请求取消视频任务");
    } catch (err) {
      showToast("取消失败：" + (err?.message || err));
    }
  });
  $("clearVideoJobBtn").addEventListener("click", () => {
    if (!state.videoJobRunning) $("videoJobPanel").classList.add("hidden");
  });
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
  $("copyVideoCliTopBtn").addEventListener("click", () => {
    copyText($("videoCliCode").textContent.replace(/^\$\s*/, ""), "已复制原生 lmflow CLI 命令");
  });
  $("copyVideoCliBtn").addEventListener("click", () => {
    copyText($("videoCliCode").textContent.replace(/^\$\s*/, ""), "已复制原生 lmflow CLI 命令");
  });

  // Inspector drawer tabs & collapse
  const syncInspectorCollapsedUi = () => {
    $("inspectorDrawer").classList.toggle("collapsed", state.inspectorCollapsed);
    $("toggleInspectorText").textContent = state.inspectorCollapsed ? "展开面板" : "收起面板";
    $("toggleInspectorArrow").textContent = state.inspectorCollapsed ? "▴" : "▾";
  };
  document.querySelectorAll(".insp-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.inspectorTab = btn.dataset.tab;
      document.querySelectorAll(".insp-tab").forEach((b) => b.classList.toggle("active", b === btn));
      $("tabDag").classList.toggle("hidden", state.inspectorTab !== "dag");
      $("tabYaml").classList.toggle("hidden", state.inspectorTab !== "yaml");
      $("tabTiming").classList.toggle("hidden", state.inspectorTab !== "timing");
      if (state.inspectorCollapsed) {
        state.inspectorCollapsed = false;
        syncInspectorCollapsedUi();
      }
    });
  });
  syncInspectorCollapsedUi();
  $("toggleInspectorBtn").addEventListener("click", () => {
    state.inspectorCollapsed = !state.inspectorCollapsed;
    syncInspectorCollapsedUi();
  });
  $("copyYamlBtn").addEventListener("click", () => {
    copyText($("yamlCode").textContent, "已复制 Graph YAML");
  });
  $("copyCliBtn").addEventListener("click", () => {
    copyText($("inspectorCliCode").textContent.replace(/^\$\s*/, ""), "已复制 CLI 运行命令");
  });

  // Runtime & Model Cache modal
  $("galleryRuntimeBtn").addEventListener("click", openRuntimeModal);
  $("pplRuntimeBtn").addEventListener("click", openRuntimeModal);
  $("closeRuntimeModalBtn").addEventListener("click", closeRuntimeModal);
  $("okRuntimeModalBtn").addEventListener("click", closeRuntimeModal);
  $("runtimeModal").addEventListener("click", (e) => {
    if (e.target === $("runtimeModal")) closeRuntimeModal();
  });
  $("clearModelCacheBtn").addEventListener("click", async () => {
    try {
      await clearStudioModelCache();
      renderRuntimeModal();
      renderControls();
      showToast("已清空本地模型缓存");
    } catch (err) {
      showToast("清空缓存失败：" + (err?.message || err));
    }
  });
  $("copyStudioCmdBtn").addEventListener("click", () => {
    copyText($("rtStudioCmdText").textContent, "已复制启动命令：lmflow studio --open");
  });
  const submitRemoteConnect = async () => {
    try {
      const caps = await connectRemoteEngine(
        $("remoteEndpointInput").value,
        $("remoteTokenInput").value
      );
      showToast(`已连接 LMFlow 引擎 v${caps.version}（${(caps.kernels || []).length} 个算子）`);
    } catch (err) {
      showToast(err?.message || "连接引擎失败");
    }
  };
  $("connectRemoteBtn").addEventListener("click", submitRemoteConnect);
  $("remoteTokenInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") submitRemoteConnect();
  });
  $("disconnectRemoteBtn").addEventListener("click", () => {
    disconnectRemoteEngine();
    showToast("已断开本机/远程引擎连接");
  });

  subscribeRemoteEngine(() => {
    updateRuntimeBadgeUi();
    if (!$("runtimeModal").classList.contains("hidden")) {
      renderRemoteEngineSection();
    }
  });

  window.addEventListener("hashchange", async () => {
    const res = await bootstrapRemoteEngineFromHash();
    if (res.paired && res.connected) {
      showToast("已通过配对链接自动连接本机 LMFlow 引擎");
    } else if (res.paired && res.error) {
      showToast("自动连接失败：" + res.error);
    }
  });

  window.addEventListener("popstate", () => {
    syncRouteView(detectRouteSlug());
  });
}

// Boot!
$("galleryBrandLink").href = getBasePath();
$("backToGalleryBtn").href = getBasePath();
wireEvents();
syncRouteView(detectRouteSlug());

// Auto-pair if opened via `lmflow studio --open` (#engine=...&token=...) or restore session
bootstrapRemoteEngineFromHash().then((res) => {
  if (res.paired && res.connected) {
    showToast("已自动连接本机 LMFlow 引擎");
  } else if (res.paired && res.error) {
    showToast("自动连接失败：" + res.error);
  }
});

// Initialize Rust LMFlow WASM engine in background worker immediately
initStudioEngine()
  .then(() => {
    updateRuntimeBadgeUi();
    if (state.ppl && isAiMattingPpl(state.ppl)) {
      renderControls();
      const modelId = state.params.model || state.ppl.defaults?.model || "modnet_q8";
      if (state.awaitingModelDownload && isModelCached(modelId)) {
        runCurrentImagePipeline();
      }
    }
  })
  .catch((err) => {
    console.error("[studio] WASM engine init failed:", err);
    showToast("LMFlow-AI 引擎初始化失败：" + (err?.message || err));
  });
