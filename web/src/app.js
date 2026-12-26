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
  getModelEffectiveBackend,
  pickRecommendedModelForTask,
} from "./pipelines.js";
import { SAMPLE_DEFS, renderSampleCanvas } from "./samples.js";
import { renderDagSvg } from "./dag-view.js";
import { renderTimelineView } from "./timeline-view.js";
import { WebcamController, hasWebcamSupport, hasRecordingSupport } from "./webcam-controller.js";
import {
  EXPORT_FORMATS,
  formatByteSize,
  buildExportCanvas,
  encodeExportCanvas,
  triggerBlobDownload,
  copyCanvasToClipboard,
} from "./export-utils.js";
import { getLang, toggleLang, onLangChange, t, pick, applyStaticI18n } from "./i18n.js";
import {
  initStudioEngine,
  getStudioRuntimeInfo,
  clearStudioModelCache,
  runStudioPipeline,
  runCustomYamlGraph,
  releaseStudioResources,
  releaseCanvas,
} from "./studio-engine.js";
import {
  PLAYGROUND_KERNEL_CATALOG,
  PLAYGROUND_PRESETS,
  buildDagFromYaml,
  encodeYamlForHash,
  decodeYamlFromHash,
  buildIframeSnippet,
  buildCliRunSnippet,
} from "./yaml-playground.js";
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
  fetchRemoteJobTrace,
} from "./remote-engine.js";

const $ = (id) => document.getElementById(id);
const webcam = new WebcamController();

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
  sourceOwnedByUser: false,
  sourceLabel: "",
  resultCanvas: null,
  maskCanvas: null,
  lastDepthBytes: null,
  lastDepthDims: null,
  viewMode: "compare", // compare | result | alpha
  splitRatio: 0.48,
  timings: {},
  lastTimeline: null,
  lastRemoteTrace: null,
  lastRunMeta: null,
  doneNodeIds: new Set(),
  skippedNodeIds: new Set(),
  lastOutputMeta: null,
  activeNodeId: null,
  // Interactive YAML Playground & Embed mode state
  yamlEditMode: false,
  customYamlActive: false,
  customYamlText: "",
  customYamlDag: null,
  yamlError: "",
  embedMode: false,
  embedNoControls: false,
  embedTab: "iframe",
  embedHeight: 640,
  embedHideControls: false,
  inspectorTab: "dag",
  inspectorCollapsed: typeof window !== "undefined" && window.matchMedia("(max-width: 768px)").matches,
  running: false,
  runToken: 0,
  awaitingModelDownload: false,
  userLockedModel: false,
  lastRunError: null,
  // Custom backdrop for dual-image AI matting fusion
  customBgCanvas: null,
  customBgLabel: "",
  // Multi-format export & collage modal state
  exportLayout: "result",
  exportFormat: "png",
  exportQuality: 92,
  exportWatermark: false,
  exportPreviewToken: 0,
  exportLastBlob: null,
  // Live webcam state
  webcamActive: false,
  webcamPaused: false,
  webcamRecording: false,
  webcamRecordElapsedMs: 0,
  lastWebcamInspectorRefresh: 0,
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
  if (!el) return;
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 2600);
}

async function copyText(text, okMsg) {
  try {
    await navigator.clipboard.writeText(text);
    showToast(okMsg || t("toastCopied"));
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
    showToast(okMsg || t("toastCopied"));
  }
}

function getAiTaskForPpl(ppl) {
  if (!ppl) return null;
  if (ppl.slug === "matting" || ppl.slug === "silhouette") return "matting";
  if (ppl.slug === "depth-bokeh") return "depth";
  if (ppl.slug === "super-res") return "superres";
  return null;
}

function isAiPpl(ppl) {
  return Boolean(getAiTaskForPpl(ppl));
}

function getSelectedModelId(ppl = state.ppl, params = state.params) {
  if (!ppl) return null;
  return params?.model || ppl.defaults?.model || null;
}

function isModelCached(modelId) {
  if (!modelId) return false;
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
  let label = t("enginePreparing");
  let shortLabel = t("enginePreparingShort");

  if (remoteConnected && state.ppl?.category === "video") {
    label = t("engineRemoteVersion", { version: remote.capabilities?.version || "" }).trim();
    shortLabel = t("engineRemoteShort");
  } else if (remoteConnected) {
    label = t("engineRemoteConnected");
    shortLabel = t("engineRemoteShort");
  } else if (info.ready) {
    if (state.lastRunMeta?.engineLabel && state.activeSlug) {
      label = state.lastRunMeta.engineLabel;
      const isGpu =
        state.lastRunMeta.ep === "硬件加速" ||
        state.lastRunMeta.ep === "GPU" ||
        state.lastRunMeta.ep === "GPU Accelerated" ||
        state.lastRunMeta.backend === "webgpu" ||
        state.lastRunMeta.backend === "gpu";
      shortLabel = isGpu ? t("engineGpuShort") : t("engineReadyShort");
    } else if (info.webgpuAvailable) {
      label = t("engineGpuReady");
      shortLabel = t("engineGpuShort");
    } else {
      label = t("engineLocalReady");
      shortLabel = t("engineReadyShort");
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
    pill.textContent = t("modalStatusConnected");
    pill.className = "cache-pill cached";
    connectBtn.textContent = t("modalReconnectBtn");
    connectBtn.disabled = false;
    disconnectBtn.classList.remove("hidden");
    feedback.textContent = t("modalConnectedHint", { endpoint: remote.endpoint });
    feedback.className = "remote-feedback ok";
    infoBox.classList.remove("hidden");

    const caps = remote.capabilities || {};
    const metaRow = $("rtRemoteMetaRow");
    metaRow.innerHTML = "";
    const metas = [
      `lmflow v${caps.version || "?"}`,
      `${caps.os || ""}/${caps.arch || ""}`,
      t("nativeKernelsMeta", { count: remote.kernels.length }),
      caps.tools?.ffmpeg ? t("ffmpegReady") : t("ffmpegMissing"),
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
    pill.textContent = t("modalStatusConnecting");
    pill.className = "cache-pill remote";
    connectBtn.textContent = t("modalStatusConnecting");
    connectBtn.disabled = true;
    disconnectBtn.classList.add("hidden");
    feedback.textContent = t("modalConnectingHint");
    feedback.className = "remote-feedback";
    infoBox.classList.add("hidden");
  } else {
    pill.textContent = remote.status === "error" ? t("modalStatusFailed") : t("modalStatusDisconnected");
    pill.className = "cache-pill remote";
    connectBtn.textContent = t("modalConnectBtn");
    connectBtn.disabled = false;
    disconnectBtn.classList.add("hidden");
    feedback.textContent = remote.error || t("modalRemoteHint");
    feedback.className = "remote-feedback" + (remote.error ? " err" : "");
    infoBox.classList.add("hidden");
  }
}

function formatAdapterLabel(gpuInfo) {
  if (!gpuInfo) return "";
  const parts = [gpuInfo.description, gpuInfo.device, gpuInfo.vendor, gpuInfo.architecture]
    .map((s) => String(s || "").trim())
    .filter(Boolean);
  const uniq = [];
  for (const p of parts) {
    if (!uniq.some((u) => u.toLowerCase().includes(p.toLowerCase()))) uniq.push(p);
  }
  return uniq.slice(0, 2).join(" · ");
}

function buildAccelDiagnostic(info) {
  if (!info?.ready) return null;
  const g = info.webgpuInfo || {};
  if (info.webgpuAvailable) {
    const adapter = formatAdapterLabel(g) || t("diagGpuDefaultAdapter");
    const f16 = g.hasF16 ? t("diagGpuF16Yes") : t("diagGpuF16No");
    return { tone: "gpu", text: t("diagGpuActive", { adapter, f16 }) };
  }
  const reason = g.reason || "no-adapter";
  if (reason === "no-navigator-gpu") {
    return { tone: "cpu", text: t("diagNoNavigatorGpu") };
  }
  if (reason === "no-adapter") {
    return { tone: "cpu", text: t("diagNoAdapter") };
  }
  if (reason === "software-adapter") {
    const adapter = formatAdapterLabel(g) || "Software Renderer";
    return { tone: "cpu", text: t("diagSoftwareAdapter", { adapter }) };
  }
  if (reason === "disabled") {
    return { tone: "cpu", text: t("diagDisabled") };
  }
  return { tone: "cpu", text: t("diagFallbackGeneric", { reason }) };
}

function describeModelExecTip(exec) {
  if (!exec) return "";
  if (exec.isGpu) return t("modelExecGpuTip");
  if (exec.reason === "no-webgpu") return t("modelExecNoGpuTip");
  if (exec.reason === "no-shader-f16") return t("modelExecNoF16Tip");
  return t("modelExecCpuOptTip");
}

function applyAutoRecommendedModel(ppl) {
  if (!ppl || !isAiPpl(ppl) || state.userLockedModel) return false;
  const info = getStudioRuntimeInfo();
  if (!info?.ready) return false;
  const task = getAiTaskForPpl(ppl);
  const rec = pickRecommendedModelForTask(task, info);
  if (rec && AI_MODELS[rec] && state.params.model !== rec) {
    state.params.model = rec;
    return true;
  }
  return false;
}

function renderRuntimeModal() {
  const info = getStudioRuntimeInfo();
  $("rtCoreVersion").textContent = info.ready ? t("modalEngineReady") : t("modalEnginePreparing");
  $("rtOrtBackend").textContent = info.webgpuAvailable ? t("modalAccelGpu") : t("modalAccelCpu");

  const diagEl = $("rtAccelDiag");
  if (diagEl) {
    const diag = buildAccelDiagnostic(info);
    if (diag) {
      diagEl.textContent = diag.text;
      diagEl.className = `rt-accel-diag ${diag.tone}`;
    } else {
      diagEl.className = "rt-accel-diag hidden";
    }
  }

  renderRemoteEngineSection();

  const kernels = info.kernels || [];
  $("rtKernelCount").textContent = t("modalKernelUnit", { count: kernels.length });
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
    const exec = getModelEffectiveBackend(m, info);
    const row = document.createElement("div");
    row.className = "model-cache-row";
    row.innerHTML = `
      <div>
        <div class="model-cache-title-row">
          <strong>${pick(m, "label")} (${m.size})</strong>
          <span class="model-exec-badge ${exec.isGpu ? "gpu" : "cpu"}" title="${describeModelExecTip(exec)}">${exec.isGpu ? "GPU" : "CPU"}</span>
        </div>
        <small>${pick(m, "hint")}</small>
      </div>
      <span class="cache-pill ${cached ? "cached" : "remote"}">${cached ? t("modelCached") : t("modelOnDemand")}</span>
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
  stopWebcam(true);
  const href = getPipelineHref(slug) + (searchStr ? "?" + searchStr.replace(/^\?/, "") : "");
  window.history.pushState({ slug }, "", href);
  syncRouteView(slug, searchStr);
}

function releaseTransientImageCanvases({ keepSource = false } = {}) {
  if (state.resultCanvas) {
    releaseCanvas(state.resultCanvas);
    state.resultCanvas = null;
  }
  if (state.maskCanvas) {
    releaseCanvas(state.maskCanvas);
    state.maskCanvas = null;
  }
  if (!keepSource) {
    if (state.sourceCanvas && state.sourceOwnedByUser) {
      releaseCanvas(state.sourceCanvas);
    }
    state.sourceCanvas = null;
    state.sourceOwnedByUser = false;
  }
}

function sharesAiModelFamily(a, b) {
  if (!a || !b) return false;
  if (a === b) return true;
  const mattingPair = new Set(["matting", "silhouette"]);
  return mattingPair.has(a) && mattingPair.has(b);
}

function syncRouteView(slug, searchOverride = null) {
  const prevSlug = state.activeSlug;
  stopWebcam(true);

  if (prevSlug !== slug) {
    state.runToken += 1;
    releaseTransientImageCanvases({ keepSource: false });
    const recycleIfAi = !sharesAiModelFamily(prevSlug, slug);
    releaseStudioResources({ recycleIfAi, force: true });
  }

  state.activeSlug = slug;
  state.lastRunMeta = null;
  state.lastTimeline = null;
  state.lastRemoteTrace = null;
  const ppl = slug ? getPipelineBySlug(slug) : null;

  window.scrollTo(0, 0);

  if (!ppl) {
    releaseCanvas($("beforeCanvas"));
    releaseCanvas($("afterCanvas"));
    document.title = t("siteTitle");
    $("pplView").classList.add("hidden");
    $("galleryView").classList.remove("hidden");
    updateRuntimeBadgeUi();
    renderGallery();
    return;
  }

  document.title = `${pick(ppl, "name")} — LMFlow Studio · LMFlow-AI`;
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
    ctx.beginPath();
    ctx.ellipse(w * 0.52, h * 0.42, w * 0.14, h * 0.25, 0, 0, Math.PI * 2);
    ctx.ellipse(w * 0.52, h * 0.88, w * 0.26, h * 0.34, 0, Math.PI, 0);
    ctx.clip();
    ctx.drawImage(src, 0, 0, w, h);
  } else if (ppl.slug === "depth-bokeh") {
    // Cinematic shallow-DOF bokeh preview: creamy blurred background + golden orbs + crisp subject
    ctx.filter = "blur(9px) brightness(0.92)";
    ctx.drawImage(src, 0, 0, w, h);
    ctx.filter = "none";
    const orbs = [
      [w * 0.72, h * 0.26, 22, "rgba(251,191,36,0.34)"],
      [w * 0.86, h * 0.44, 16, "rgba(56,189,248,0.34)"],
      [w * 0.65, h * 0.68, 20, "rgba(244,114,182,0.28)"],
      [w * 0.88, h * 0.78, 14, "rgba(52,211,153,0.30)"],
    ];
    for (const [ox, oy, or, col] of orbs) {
      const g = ctx.createRadialGradient(ox, oy, 2, ox, oy, or);
      g.addColorStop(0, col);
      g.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(ox, oy, or, 0, Math.PI * 2);
      ctx.fill();
    }
    // Keep foreground subject razor sharp
    ctx.beginPath();
    ctx.ellipse(w * 0.50, h * 0.41, w * 0.14, h * 0.24, 0, 0, Math.PI * 2);
    ctx.ellipse(w * 0.50, h * 0.88, w * 0.24, h * 0.34, 0, Math.PI, 0);
    ctx.clip();
    ctx.drawImage(src, 0, 0, w, h);
  } else if (ppl.slug === "super-res") {
    // Left half visibly low-res blocky, right half crisp 4x enhanced
    ctx.restore();
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, sx, h);
    ctx.clip();
    const tiny = document.createElement("canvas");
    tiny.width = Math.max(24, Math.round(w / 6));
    tiny.height = Math.max(16, Math.round(h / 6));
    tiny.getContext("2d").drawImage(src, 0, 0, tiny.width, tiny.height);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tiny, 0, 0, w, h);
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.rect(sx, 0, w - sx, h);
    ctx.clip();
    ctx.filter = "contrast(1.08) saturate(1.1)";
    ctx.drawImage(src, 0, 0, w, h);
    ctx.filter = "none";
    ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
    ctx.fillRect(w - 78, h - 32, 68, 22);
    ctx.strokeStyle = "rgba(34, 211, 238, 0.7)";
    ctx.lineWidth = 1;
    ctx.strokeRect(w - 78, h - 32, 68, 22);
    ctx.fillStyle = "#67e8f9";
    ctx.font = "700 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText("4× HD", w - 63, h - 17);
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
      const bg = ctx.createLinearGradient(0, 0, w, h);
      bg.addColorStop(0, "#0b1220");
      bg.addColorStop(1, "#172554");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);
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

  // Never load heavy ONNX models just to render small Gallery preview cards
  // (avoids loading multiple AI models in parallel on the Gallery overview).
  if (isAiPpl(ppl)) {
    drawStaticAiThumbnail(ctx, ppl, src, w, h);
    const cacheC = document.createElement("canvas");
    cacheC.width = w;
    cacheC.height = h;
    cacheC.getContext("2d").drawImage(canvas, 0, 0);
    thumbCache.set(ppl.slug, cacheC);
    return;
  }

  try {
    const out = await runStudioPipeline(ppl, src, ppl.defaults || {}, () => {}, { lang: getLang() });
    const sx = Math.floor(w * 0.46);
    ctx.save();
    ctx.beginPath();
    ctx.rect(sx, 0, w - sx, h);
    ctx.clip();
    ctx.drawImage(out.resultCanvas, 0, 0, w, h);
    ctx.restore();
    releaseCanvas(out.resultCanvas);
    ctx.fillStyle = "rgba(255,255,255,0.9)";
    ctx.fillRect(sx - 1, 0, 2, h);

    const cacheC = document.createElement("canvas");
    cacheC.width = w;
    cacheC.height = h;
    cacheC.getContext("2d").drawImage(canvas, 0, 0);
    thumbCache.set(ppl.slug, cacheC);
  } catch (err) {
    console.warn("[studio] thumbnail fallback for", ppl.slug, err);
    if (isAiPpl(ppl)) {
      drawStaticAiThumbnail(ctx, ppl, src, w, h);
    }
  }
}

function renderGallery() {
  const imageCount = PIPELINES.filter((p) => p.category === "image").length;
  const videoCount = PIPELINES.filter((p) => p.category === "video").length;
  const onlineCount = PIPELINES.filter((p) => (p.runtimes || []).includes("wasm")).length;

  $("countAll").textContent = `(${PIPELINES.length})`;
  $("countImage").textContent = `(${imageCount})`;
  $("countVideo").textContent = `(${videoCount})`;
  $("statOnline").textContent = String(onlineCount);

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
      p.nameEn,
      p.shortName,
      p.shortNameEn,
      p.summary,
      p.summaryEn,
      p.runtimeBadge,
      p.runtimeBadgeEn,
      ...(p.dag?.nodes || []).map((n) => `${n.kernel} ${n.title} ${n.titleEn || ""}`),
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
        <span class="card-runtime-badge tone-${ppl.runtimeTone || "emerald"}">${pick(ppl, "runtimeBadge")}</span>
      </div>
      <div class="card-body">
        <div class="card-title-row">
          <h3>${pick(ppl, "name")}</h3>
          <span class="card-meta">${pick(ppl, "nodeCountLabel")}</span>
        </div>
        <p class="card-desc">${pick(ppl, "summary")}</p>
        ${ppl.author?.name ? `<div class="card-author">${ppl.author.github ? `<a href="https://github.com/${encodeURIComponent(ppl.author.github)}" target="_blank" rel="noopener">${t("authorBy", { name: ppl.author.name })}</a>` : `<span>${t("authorBy", { name: ppl.author.name })}</span>`}</div>` : ""}
      </div>
      <div class="card-foot">
        <button class="card-url-pill" type="button" data-copy-slug="${ppl.slug}" title="${t("copyCardTitle")}">
          <span>${displayPath}</span>
          <em class="copy-hint">${t("copyShort")}</em>
        </button>
        <a class="card-open-btn" href="${href}" data-open="${ppl.slug}">${t("openPplBtn")}</a>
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
      <h3>${t("addCardTitle")}</h3>
      <p>${t("addCardDescHtml")}</p>
      <div class="add-pills">
        <span class="file-chip indigo">manifest.json</span>
        <span class="file-chip cyan">graph.yaml</span>
      </div>
      <a class="add-contribute-link" href="https://github.com/lmflow-ai/studio/blob/main/CONTRIBUTING.md" target="_blank" rel="noopener">${t("contributeCardAction")}</a>
    `;
    grid.appendChild(addCard);
  }
}

/* ==========================================================
   LIVE WEBCAM STREAMING CONTROLLER
   ========================================================== */
function formatRecTimer(ms) {
  const sec = Math.max(0, Math.floor(ms / 1000));
  const m = String(Math.floor(sec / 60)).padStart(2, "0");
  const s = String(sec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function renderProceduralBackdrop(preset, w = 960, h = 640) {
  if (preset === "cyberpunk" || preset === "botanical") {
    return renderSampleCanvas(preset, w, h);
  }
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  if (preset === "sunset") {
    const g = ctx.createLinearGradient(0, 0, w * 0.85, h);
    g.addColorStop(0, "#1e1b4b");
    g.addColorStop(0.45, "#be185d");
    g.addColorStop(0.78, "#f97316");
    g.addColorStop(1, "#fde68a");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
    const sun = ctx.createRadialGradient(w * 0.72, h * 0.34, 10, w * 0.72, h * 0.34, w * 0.42);
    sun.addColorStop(0, "rgba(255, 247, 214, 0.75)");
    sun.addColorStop(0.4, "rgba(251, 146, 60, 0.25)");
    sun.addColorStop(1, "rgba(251, 146, 60, 0)");
    ctx.fillStyle = sun;
    ctx.fillRect(0, 0, w, h);
  } else {
    // Soft luminous studio backdrop
    const g = ctx.createRadialGradient(w * 0.5, h * 0.38, w * 0.05, w * 0.5, h * 0.5, w * 0.75);
    g.addColorStop(0, "#334155");
    g.addColorStop(0.55, "#1e293b");
    g.addColorStop(1, "#090d16");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
    const rim = ctx.createRadialGradient(w * 0.22, h * 0.2, 8, w * 0.22, h * 0.2, w * 0.48);
    rim.addColorStop(0, "rgba(99, 102, 241, 0.32)");
    rim.addColorStop(1, "rgba(99, 102, 241, 0)");
    ctx.fillStyle = rim;
    ctx.fillRect(0, 0, w, h);
    const rim2 = ctx.createRadialGradient(w * 0.82, h * 0.78, 8, w * 0.82, h * 0.78, w * 0.45);
    rim2.addColorStop(0, "rgba(34, 211, 238, 0.22)");
    rim2.addColorStop(1, "rgba(34, 211, 238, 0)");
    ctx.fillStyle = rim2;
    ctx.fillRect(0, 0, w, h);
  }
  return c;
}

const bgPresetCache = new Map();
function getCustomBackdropCanvas() {
  if (state.params.bg_preset === "upload" && state.customBgCanvas) {
    return state.customBgCanvas;
  }
  const preset = state.params.bg_preset && state.params.bg_preset !== "upload" ? state.params.bg_preset : "cyberpunk";
  if (!bgPresetCache.has(preset)) {
    bgPresetCache.set(preset, renderProceduralBackdrop(preset, 960, 640));
  }
  return bgPresetCache.get(preset);
}

function loadCustomBackdropFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showToast(t("toastInvalidImage"));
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
    c.getContext("2d", { willReadFrequently: true }).drawImage(img, 0, 0, w, h);
    if (state.customBgCanvas) releaseCanvas(state.customBgCanvas);
    state.customBgCanvas = c;
    state.customBgLabel = file.name;
    state.params.bg_mode = "custom";
    state.params.bg_preset = "upload";
    renderControls();
    refreshInspector();
    showToast(t("toastBgLoaded"));
    if (state.ppl?.slug === "matting" && !state.awaitingModelDownload && !state.webcamActive) {
      runCurrentImagePipeline();
    }
  };
  img.onerror = () => {
    URL.revokeObjectURL(url);
    showToast(t("toastInvalidImage"));
  };
  img.src = url;
}

function syncWebcamUi() {
  const ppl = state.ppl;
  const toggleBtn = $("webcamToggleBtn");
  const hud = $("webcamHud");
  if (!toggleBtn || !hud) return;

  const showBtn = Boolean(ppl && ppl.category === "image" && ppl.supportsWebcam);
  toggleBtn.classList.toggle("hidden", !showBtn);
  toggleBtn.classList.toggle("active", state.webcamActive);
  $("webcamBtnLabel").textContent = state.webcamActive ? t("webcamStopBtn") : t("webcamBtn");

  hud.classList.toggle("hidden", !state.webcamActive);
  if (state.webcamActive) {
    $("webcamLiveBadge").classList.toggle("paused", state.webcamPaused);
    $("webcamLiveText").textContent = state.webcamPaused ? t("webcamPausedBadge") : t("webcamLiveBadge");
    $("webcamPauseBtn").textContent = state.webcamPaused ? t("webcamResumeBtn") : t("webcamPauseBtn");
    const recBtn = $("webcamRecordBtn");
    if (recBtn) {
      recBtn.classList.toggle("hidden", !hasRecordingSupport());
      recBtn.classList.toggle("recording", state.webcamRecording);
      $("webcamRecordText").textContent = state.webcamRecording
        ? t("webcamRecStop", { time: formatRecTimer(state.webcamRecordElapsedMs) })
        : t("webcamRecStart");
    }
  }
  syncDepthRefocusHintUi();
  syncSidebarCtaUi();
}

function toggleWebcamRecording() {
  if (!state.webcamActive) return;
  if (!hasRecordingSupport()) {
    showToast(t("toastRecUnsupported"));
    return;
  }
  if (webcam.isRecording()) {
    webcam.stopRecording({ discard: false });
    state.webcamRecording = false;
    state.webcamRecordElapsedMs = 0;
    syncWebcamUi();
    return;
  }
  try {
    const targetCanvas = $("afterCanvas");
    webcam.startRecording(targetCanvas, {
      fps: 30,
      maxDurationMs: 60000,
      onTick: ({ elapsedMs }) => {
        state.webcamRecording = true;
        state.webcamRecordElapsedMs = elapsedMs;
        const txt = $("webcamRecordText");
        if (txt) {
          txt.textContent = t("webcamRecStop", { time: formatRecTimer(elapsedMs) });
        }
      },
      onDone: (res) => {
        state.webcamRecording = false;
        state.webcamRecordElapsedMs = 0;
        syncWebcamUi();
        if (res?.blob && res.blob.size > 0) {
          const slug = state.ppl?.slug || "live";
          const filename = `lmflow-${slug}-live.${res.ext}`;
          triggerBlobDownload(res.blob, filename);
          showToast(t("toastRecSaved", { name: filename, size: formatByteSize(res.blob.size) }));
        }
      },
    });
    state.webcamRecording = true;
    state.webcamRecordElapsedMs = 0;
    syncWebcamUi();
    showToast(t("toastRecStarted"));
  } catch (err) {
    state.webcamRecording = false;
    syncWebcamUi();
    showToast(err?.message || t("toastRecUnsupported"));
  }
}

function stopWebcam(silent = false) {
  if (!state.webcamActive) return;
  webcam.stop();
  state.webcamActive = false;
  state.webcamPaused = false;
  state.webcamRecording = false;
  state.webcamRecordElapsedMs = 0;
  syncWebcamUi();
  if (!silent) showToast(t("webcamStopped"));
}

async function startWebcam() {
  if (!state.ppl || !state.ppl.supportsWebcam) return;
  if (!hasWebcamSupport()) {
    showToast(t("webcamUnsupported"));
    return;
  }

  // If AI pipeline model isn't cached yet, hide prompt so user sees download progress
  $("modelPromptOverlay").classList.add("hidden");
  state.awaitingModelDownload = false;

  try {
    await webcam.start({
      facingMode: webcam.facingMode || "user",
      maxWidth: 640,
      onFrame: async (captureCanvas) => {
        if (!state.webcamActive || !state.ppl) return null;
        if (state.sourceCanvas && state.sourceOwnedByUser) {
          releaseCanvas(state.sourceCanvas);
        }
        state.sourceCanvas = captureCanvas;
        state.sourceOwnedByUser = false;
        state.sourceLabel = t("liveCameraSource");
        drawBeforeCanvas(captureCanvas);

        const out = await runStudioPipeline(
          state.ppl,
          captureCanvas,
          state.params,
          (evt) => {
            if (evt.download && typeof evt.download.percent === "number") {
              $("progressBanner").classList.remove("hidden");
              $("progressText").textContent = evt.stage || "";
              $("progressBarTrack").classList.remove("hidden");
              $("progressBarFill").style.width = `${Math.min(100, Math.max(2, evt.download.percent))}%`;
            }
          },
          {
            liveMode: true,
            lang: getLang(),
            reuseResultCanvas: state.resultCanvas,
            reuseMaskCanvas: state.maskCanvas,
            bgCanvas: state.ppl?.slug === "matting" && state.params.bg_mode === "custom" ? getCustomBackdropCanvas() : null,
          }
        );
        if (!state.webcamActive) return null;
        $("progressBanner").classList.add("hidden");
        $("progressBarTrack").classList.add("hidden");

        state.resultCanvas = out.resultCanvas;
        if (!out.maskCanvas && state.maskCanvas) {
          releaseCanvas(state.maskCanvas);
        }
        state.maskCanvas = out.maskCanvas || null;
        state.lastDepthBytes = out.depthBytes || null;
        state.lastDepthDims = out.depthWidth && out.depthHeight ? { w: out.depthWidth, h: out.depthHeight } : null;
        state.timings = out.timings || {};
        state.lastTimeline = out.timeline || null;
        state.lastRunMeta = {
          engineLabel: out.engineLabel,
          ep: out.ep,
          backend: out.backend,
          steps: out.steps,
          cacheHit: out.cacheHit,
          abiVersion: out.abiVersion,
        };
        for (const n of state.ppl.dag?.nodes || []) state.doneNodeIds.add(n.id);

        const totalMs = Object.values(state.timings).reduce((a, b) => a + Number(b || 0), 0);
        $("afterTag").textContent = `${pick(state.ppl, "shortName")} · ${totalMs.toFixed(1)} ms`;
        drawAfterCanvas();

        const now = performance.now();
        if (now - state.lastWebcamInspectorRefresh > 550) {
          state.lastWebcamInspectorRefresh = now;
          updateRuntimeBadgeUi();
          refreshInspector();
        }
        return out;
      },
      onMetrics: (m) => {
        if (!state.webcamActive) return;
        $("webcamFpsStat").textContent = `${m.fps.toFixed(1)} FPS`;
        $("webcamMsStat").textContent = `${m.lastMs.toFixed(0)} ms`;
        $("webcamDropStat").textContent = `${m.dropped} ${t("webcamDropLabel")}`;
      },
    });

    state.webcamActive = true;
    state.webcamPaused = false;
    state.sampleId = null;
    document.querySelectorAll("#samplePills .sample-pill").forEach((el) => el.classList.remove("active"));
    syncWebcamUi();
    showToast(t("webcamStarted"));
  } catch (err) {
    state.webcamActive = false;
    syncWebcamUi();
    showToast(t("webcamDenied", { msg: err?.message || err }));
  }
}

/* ==========================================================
   DIRECT PPL PAGE (/studio/<slug>)
   ========================================================== */
function syncDepthRefocusHintUi() {
  const hint = $("depthRefocusHint");
  if (!hint) return;
  const show =
    state.ppl?.slug === "depth-bokeh" &&
    Boolean(state.lastDepthBytes) &&
    !state.awaitingModelDownload &&
    !state.webcamActive;
  hint.classList.toggle("hidden", !show);
}

function syncSidebarCtaUi() {
  const genBtn = $("generateBtn");
  const expBtn = $("exportBtn");
  const copyImgBtn = $("copyImageBtn");
  const ppl = state.ppl;
  if (!genBtn || !expBtn || !ppl) return;

  if (ppl.category === "video") {
    copyImgBtn?.classList.add("hidden");
    const connected = getRemoteEngineState().status === "connected";
    genBtn.dataset.ctaAction = "video-run";
    if (state.videoJobRunning) {
      genBtn.textContent = t("ctaVideoRunning");
      genBtn.disabled = true;
    } else if (connected) {
      genBtn.textContent = state.videoFile ? t("ctaVideoRun") : t("ctaVideoPick");
      genBtn.disabled = false;
    } else {
      genBtn.textContent = t("ctaVideoConnect");
      genBtn.disabled = false;
    }
    expBtn.textContent = t("ctaVideoDownload");
    expBtn.classList.toggle("hidden", !state.videoResultDownloadUrl);
    return;
  }

  if (copyImgBtn) {
    copyImgBtn.classList.remove("hidden");
    copyImgBtn.disabled = !state.resultCanvas;
  }

  if (state.webcamActive) {
    genBtn.dataset.ctaAction = "image-export";
    genBtn.textContent = t("ctaExportLiveFrame");
    genBtn.disabled = !state.resultCanvas;
    expBtn.classList.add("hidden");
    return;
  }

  if (state.running) {
    genBtn.dataset.ctaAction = "noop";
    genBtn.textContent = t("ctaProcessing");
    genBtn.disabled = true;
    expBtn.classList.add("hidden");
  } else if (state.awaitingModelDownload) {
    const modelId = getSelectedModelId(ppl, state.params);
    const spec = AI_MODELS[modelId] || AI_MODELS.modnet_q8;
    genBtn.dataset.ctaAction = "image-run";
    genBtn.textContent = t("ctaDownloadAndRun", { label: pick(spec, "label") });
    genBtn.disabled = false;
    expBtn.classList.add("hidden");
  } else if (state.lastRunError) {
    genBtn.dataset.ctaAction = "image-run";
    genBtn.textContent = t("ctaRetry");
    genBtn.disabled = false;
    expBtn.textContent = t("ctaExportOpen");
    expBtn.classList.toggle("hidden", !state.resultCanvas);
  } else {
    genBtn.dataset.ctaAction = "image-export";
    if (state.viewMode === "alpha" && state.maskCanvas) {
      const maskLbl = pick(ppl, "maskViewLabel") || t("viewAlpha");
      genBtn.textContent = t("ctaExportMask", { label: maskLbl });
    } else {
      genBtn.textContent = t("ctaExportOpen");
    }
    genBtn.disabled = !state.resultCanvas;
    expBtn.classList.add("hidden");
  }
}

function updateModelPromptOverlay() {
  const overlay = $("modelPromptOverlay");
  if (!state.ppl || !isAiPpl(state.ppl) || state.resultCanvas || state.running || state.webcamActive) {
    overlay.classList.add("hidden");
    state.awaitingModelDownload = false;
    syncSidebarCtaUi();
    return;
  }
  const modelId = getSelectedModelId(state.ppl, state.params);
  const spec = AI_MODELS[modelId];
  if (!spec || isModelCached(modelId)) {
    overlay.classList.add("hidden");
    state.awaitingModelDownload = false;
    syncSidebarCtaUi();
    return;
  }
  state.awaitingModelDownload = true;
  const exec = getModelEffectiveBackend(spec, getStudioRuntimeInfo());
  const baseLabel = pick(spec, "label");
  const label = `${baseLabel} (${exec.isGpu ? "GPU" : "CPU"})`;
  $("modelPromptText").textContent = t("modelPromptDesc", { label, size: spec.size });
  $("modelPromptRunBtn").textContent = t("modelPromptBtn", { label: baseLabel, size: spec.size });
  overlay.classList.remove("hidden");
  syncSidebarCtaUi();
}

function applyPipelineHeaderCopy() {
  const ppl = state.ppl;
  if (!ppl) return;
  document.title = `${pick(ppl, "name")} — LMFlow Studio · LMFlow-AI`;
  $("pplTitle").textContent = pick(ppl, "shortName") || pick(ppl, "name");
  $("pplRouteBadge").textContent = `/studio/${ppl.slug}`;
  $("sidebarBadge").textContent = pick(ppl, "nodeCountLabel") || `${(ppl.dag?.nodes || []).length}`;
  $("sidebarDesc").textContent = pick(ppl, "heroDesc") || pick(ppl, "summary");
  $("inspectorYamlPath").textContent = ppl.yamlPath;

  const alphaBtn = $("alphaViewBtn");
  if (alphaBtn) {
    alphaBtn.classList.toggle("hidden", !ppl.supportsMaskView);
    alphaBtn.textContent = pick(ppl, "maskViewLabel") || t("viewAlpha");
  }
}

function openPipeline(ppl, searchStr) {
  state.ppl = ppl;
  state.params = parseParamsFromSearch(ppl, searchStr);
  state.userLockedModel = new URLSearchParams(searchStr || "").has("model");
  applyAutoRecommendedModel(ppl);
  state.timings = {};
  state.lastTimeline = null;
  state.lastRemoteTrace = null;
  state.lastRunMeta = null;
  state.lastRunError = null;
  releaseTransientImageCanvases({ keepSource: false });
  state.lastDepthBytes = null;
  state.lastDepthDims = null;
  state.doneNodeIds = new Set();
  state.skippedNodeIds = new Set();
  state.lastOutputMeta = null;
  state.activeNodeId = null;
  state.yamlEditMode = false;
  state.customYamlActive = false;
  state.customYamlText = "";
  state.customYamlDag = null;
  state.yamlError = "";

  $("focusCrosshair")?.classList.add("hidden");
  $("telemetryPillBar")?.classList.add("hidden");
  applyPipelineHeaderCopy();
  updateRuntimeBadgeUi();
  syncWebcamUi();

  const isVideo = ppl.category === "video";
  $("imageStage").classList.toggle("hidden", isVideo);
  $("videoStage").classList.toggle("hidden", !isVideo);
  if (isVideo) {
    syncVideoStageUi();
  } else {
    syncSidebarCtaUi();
  }

  if (!isVideo) {
    if (!ppl.supportsMaskView && state.viewMode === "alpha") {
      state.viewMode = "compare";
      syncViewTabs();
    }
    renderSamplePills();
    const qsSample = new URLSearchParams(searchStr || "").get("sample");
    const initialSample = SAMPLE_DEFS.some((s) => s.id === qsSample)
      ? qsSample
      : ppl.defaultSample || "portrait";
    loadSampleImage(initialSample, false);
    const ac = $("afterCanvas");
    ac.width = state.sourceCanvas.width;
    ac.height = state.sourceCanvas.height;
    ac.getContext("2d").drawImage(state.sourceCanvas, 0, 0);
    $("afterTag").textContent = pick(ppl, "shortName") || t("viewResult");
    syncCompareClip();
  } else {
    $("videoCliCode").textContent = "$ " + (ppl.cliExample || `lmflow run ${ppl.yamlPath}`);
  }

  renderControls();
  refreshInspector();

  if (!isVideo) {
    const hasHashYaml = (window.location.hash || "").includes("yaml=");
    const modelId = getSelectedModelId(ppl, state.params);
    if (hasHashYaml) {
      $("modelPromptOverlay").classList.add("hidden");
    } else if (!isAiPpl(ppl) || isModelCached(modelId)) {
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
    btn.textContent = pick(s, "shortLabel") || pick(s, "title").slice(0, 8);
    btn.title = `${pick(s, "title")} · ${pick(s, "subtitle")}`;
    btn.addEventListener("click", () => {
      stopWebcam(true);
      loadSampleImage(s.id, true);
    });
    wrap.appendChild(btn);
  }
}

function loadSampleImage(sampleId, shouldRun = true) {
  state.sampleId = sampleId;
  const def = SAMPLE_DEFS.find((s) => s.id === sampleId) || SAMPLE_DEFS[0];
  // Use a compact crisp resolution for Super-Res sample so 4x upscale shines immediately
  const sampleW = state.ppl?.slug === "super-res" ? 360 : 900;
  const sampleH = state.ppl?.slug === "super-res" ? 240 : 600;
  if (state.sourceCanvas && state.sourceOwnedByUser) {
    releaseCanvas(state.sourceCanvas);
  }
  state.sourceCanvas = renderSampleCanvas(def.id, sampleW, sampleH);
  state.sourceOwnedByUser = false;
  state.sourceLabel = pick(def, "title");
  state.lastDepthBytes = null;
  state.lastDepthDims = null;
  document.querySelectorAll("#samplePills .sample-pill").forEach((el, idx) => {
    el.classList.toggle("active", SAMPLE_DEFS[idx]?.id === sampleId);
  });
  drawBeforeCanvas(state.sourceCanvas);
  refreshInspectorYamlAndCli();
  if (shouldRun) runCurrentImagePipeline();
}

function loadUserImageFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showToast(t("toastInvalidImage"));
    return;
  }
  stopWebcam(true);
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    URL.revokeObjectURL(url);
    const maxEdge = state.ppl?.slug === "super-res" ? 768 : 1280;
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
    c.getContext("2d", { willReadFrequently: true }).drawImage(img, 0, 0, w, h);
    if (state.sourceCanvas && state.sourceOwnedByUser) {
      releaseCanvas(state.sourceCanvas);
    }
    state.sampleId = null;
    state.sourceCanvas = c;
    state.sourceOwnedByUser = true;
    state.sourceLabel = file.name;
    state.lastDepthBytes = null;
    state.lastDepthDims = null;
    document.querySelectorAll("#samplePills .sample-pill").forEach((el) => el.classList.remove("active"));
    drawBeforeCanvas(c);
    refreshInspectorYamlAndCli();
    runCurrentImagePipeline();
  };
  img.onerror = () => {
    URL.revokeObjectURL(url);
    showToast(t("toastInvalidImage"));
  };
  img.src = url;
}

function drawBeforeCanvas(src) {
  const c = $("beforeCanvas");
  if (c.width !== src.width || c.height !== src.height) {
    c.width = src.width;
    c.height = src.height;
  }
  c.getContext("2d").drawImage(src, 0, 0);
  if (src.width > 0 && src.height > 0) {
    $("compareFrame").style.setProperty("--img-ratio", String(src.width / src.height));
  }
  $("beforeTag").textContent = t("beforeTag", { w: src.width, h: src.height });
  $("stageMeta").textContent = `${state.sourceLabel} · ${src.width}×${src.height}`;
}

function drawAfterCanvas() {
  const target = state.viewMode === "alpha" && state.maskCanvas ? state.maskCanvas : state.resultCanvas;
  if (!target) return;
  const c = $("afterCanvas");
  if (c.width !== target.width || c.height !== target.height) {
    c.width = target.width;
    c.height = target.height;
  }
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
  const prevScrollTop = container.scrollTop;
  container.innerHTML = "";
  const ppl = state.ppl;
  if (!ppl) return;

  for (const ctrl of ppl.controls || []) {
    if (!isControlVisible(ctrl, state.params)) continue;
    const val = state.params[ctrl.key];
    const group = document.createElement("div");
    group.className = "ctrl-group";
    const ctrlLabel = pick(ctrl, "label");
    const unitStr = pick(ctrl, "unit");

    if (ctrl.type === "range") {
      group.innerHTML = `
        <div class="ctrl-label-row">
          <span>${ctrlLabel}</span>
          <span class="ctrl-val" data-val-for="${ctrl.key}">${val}${unitStr ? " " + unitStr : ""}</span>
        </div>
        <input class="ctrl-range" type="range" min="${ctrl.min}" max="${ctrl.max}" step="${ctrl.step}" value="${val}" />
      `;
      const input = group.querySelector("input");
      input.addEventListener("input", () => {
        const num = Number(input.value);
        state.params[ctrl.key] = num;
        group.querySelector(`[data-val-for="${ctrl.key}"]`).textContent = `${num}${unitStr ? " " + unitStr : ""}`;
        refreshInspectorYamlAndCli();
      });
      input.addEventListener("change", () => {
        state.customYamlActive = false;
        state.customYamlDag = null;
        if (ppl.category === "image" && !state.awaitingModelDownload && !state.webcamActive) {
          runCurrentImagePipeline();
        }
      });
    } else if (ctrl.type === "chips") {
      group.innerHTML = `<div class="ctrl-label-row"><span>${ctrlLabel}</span></div><div class="chip-grid"></div>`;
      const grid = group.querySelector(".chip-grid");
      for (const opt of ctrl.options || []) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "chip-btn" + (String(val) === String(opt.value) ? " active" : "");
        b.textContent = pick(opt, "label");
        b.addEventListener("click", () => {
          state.params[ctrl.key] = opt.value;
          renderControls();
          refreshInspector();
          if (ppl.category === "image" && !state.awaitingModelDownload && !state.webcamActive) {
            runCurrentImagePipeline();
          }
        });
        grid.appendChild(b);
      }
    } else if (ctrl.type === "model") {
      group.innerHTML = `<div class="ctrl-label-row"><span>${ctrlLabel}</span></div><div class="model-grid"></div>`;
      const grid = group.querySelector(".model-grid");
      const filterTask = ctrl.task || ctrl.modelFilter || getAiTaskForPpl(ppl);
      const rtInfo = getStudioRuntimeInfo();
      for (const [mKey, m] of Object.entries(AI_MODELS)) {
        if (filterTask && m.task !== filterTask) continue;
        const cached = isModelCached(mKey);
        const exec = getModelEffectiveBackend(m, rtInfo);
        const b = document.createElement("button");
        b.type = "button";
        b.dataset.model = mKey;
        b.className = "model-card" + (val === mKey ? " active" : "");
        b.innerHTML = `
          <div class="model-card-head">
            <strong>${pick(m, "label")}</strong>
            <em class="model-mini-tag ${cached ? "cached" : "remote"}">${cached ? t("modelCached") : t("modelOnDemandShort")}</em>
          </div>
          <div class="model-card-foot">
            <span>${m.size}</span>
            <span class="model-exec-badge ${exec.isGpu ? "gpu" : "cpu"}">${exec.isGpu ? "GPU" : "CPU"}</span>
          </div>
        `;
        b.title = `${pick(m, "hint")} · ${describeModelExecTip(exec)}`;
        b.addEventListener("click", () => {
          state.userLockedModel = true;
          state.params[ctrl.key] = mKey;
          renderControls();
          refreshInspectorYamlAndCli();
          if (ppl.category === "image" && !state.webcamActive) {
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
          <span>${ctrlLabel}</span>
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
          if (ppl.category === "image" && !state.awaitingModelDownload && !state.webcamActive) {
            runCurrentImagePipeline();
          }
        });
        row.appendChild(b);
      }
    } else if (ctrl.type === "bg_image") {
      const presets = [
        { id: "cyberpunk", label: t("bgImagePresetCyber") },
        { id: "botanical", label: t("bgImagePresetBotanical") },
        { id: "studio", label: t("bgImagePresetStudio") },
        { id: "sunset", label: t("bgImagePresetSunset") },
      ];
      group.innerHTML = `
        <div class="ctrl-label-row">
          <span>${ctrlLabel}</span>
          <span class="ctrl-val">${val === "upload" && state.customBgLabel ? state.customBgLabel.slice(0, 14) : ""}</span>
        </div>
        <div class="chip-grid bg-preset-grid"></div>
        <div class="bg-upload-row">
          <button type="button" class="btn-outline-sm bg-upload-btn">${t("bgImageUploadBtn")}</button>
          <canvas class="bg-thumb-preview" width="52" height="34"></canvas>
        </div>
      `;
      const grid = group.querySelector(".bg-preset-grid");
      for (const p of presets) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "chip-btn" + (val === p.id ? " active" : "");
        b.textContent = p.label;
        b.addEventListener("click", () => {
          state.params[ctrl.key] = p.id;
          renderControls();
          refreshInspector();
          if (ppl.category === "image" && !state.awaitingModelDownload && !state.webcamActive) {
            runCurrentImagePipeline();
          }
        });
        grid.appendChild(b);
      }
      group.querySelector(".bg-upload-btn").addEventListener("click", () => {
        $("bgFileInput")?.click();
      });
      const thumb = group.querySelector(".bg-thumb-preview");
      const bgSrc = getCustomBackdropCanvas();
      if (thumb && bgSrc) {
        thumb.getContext("2d").drawImage(bgSrc, 0, 0, thumb.width, thumb.height);
      }
    } else if (ctrl.type === "toggle") {
      group.innerHTML = `
        <label class="toggle-row">
          <div class="toggle-meta">
            <strong>${ctrlLabel}</strong>
            <span>${pick(ctrl, "hint")}</span>
          </div>
          <input type="checkbox" ${val ? "checked" : ""} />
        </label>
      `;
      const cb = group.querySelector("input");
      cb.addEventListener("change", () => {
        state.params[ctrl.key] = cb.checked;
        refreshInspectorYamlAndCli();
        if (ppl.category === "image" && !state.awaitingModelDownload && !state.webcamActive) {
          runCurrentImagePipeline();
        }
      });
    }

    container.appendChild(group);
  }
  container.scrollTop = prevScrollTop;
}

/* ==========================================================
   RUN REAL LMFLOW ENGINE IMAGE PIPELINE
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
  $("progressText").textContent = t("progressDefault", { name: pick(state.ppl, "name") });

  try {
    const out = await runStudioPipeline(
      state.ppl,
      state.sourceCanvas,
      state.params,
      (evt) => {
        if (token !== state.runToken) return;
        if (evt.stage) $("progressText").textContent = evt.stage;
        if (evt.download && typeof evt.download.percent === "number") {
          barTrack.classList.remove("hidden");
          barFill.style.width = `${Math.min(100, Math.max(2, evt.download.percent))}%`;
        } else if (evt.nodeId && evt.nodeId !== "onnx" && evt.nodeId !== "sr_ai") {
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
      },
      {
        lang: getLang(),
        reuseResultCanvas: state.resultCanvas,
        reuseMaskCanvas: state.maskCanvas,
        bgCanvas: state.ppl?.slug === "matting" && state.params.bg_mode === "custom" ? getCustomBackdropCanvas() : null,
      }
    );
    if (token !== state.runToken) {
      if (out.resultCanvas && out.resultCanvas !== state.resultCanvas) {
        releaseCanvas(out.resultCanvas);
      }
      if (out.maskCanvas && out.maskCanvas !== state.maskCanvas) {
        releaseCanvas(out.maskCanvas);
      }
      return;
    }

    state.resultCanvas = out.resultCanvas;
    if (!out.maskCanvas && state.maskCanvas) {
      releaseCanvas(state.maskCanvas);
    }
    state.maskCanvas = out.maskCanvas || null;
    state.lastDepthBytes = out.depthBytes || null;
    state.lastDepthDims =
      out.depthWidth && out.depthHeight ? { w: out.depthWidth, h: out.depthHeight } : null;
    state.timings = out.timings || state.timings;
    state.lastTimeline = out.timeline || null;
    state.skippedNodeIds = new Set(out.skippedNodes || []);
    state.lastOutputMeta = out.outputMeta || null;
    state.lastRunMeta = {
      engineLabel: out.engineLabel,
      ep: out.ep,
      backend: out.backend,
      steps: out.steps,
      cacheHit: out.cacheHit,
      abiVersion: out.abiVersion,
    };
    state.activeNodeId = null;
    const effNodes = getEffectiveDag(state.ppl)?.nodes || [];
    for (const n of effNodes) {
      if (!state.skippedNodeIds.has(n.id)) state.doneNodeIds.add(n.id);
    }

    const totalMs = Object.values(state.timings).reduce((a, b) => a + Number(b || 0), 0);
    const cacheTag = out.cacheHit
      ? state.ppl.slug === "depth-bokeh"
        ? t("cacheHitDepth")
        : state.ppl.slug === "super-res"
        ? t("cacheHitSr")
        : t("cacheHitMatte")
      : "";
    const outResTag =
      state.ppl.slug === "super-res" && out.width && out.height
        ? ` · ${out.width}×${out.height}`
        : "";
    $("afterTag").textContent = `${pick(state.ppl, "shortName")}${outResTag} · ${totalMs.toFixed(1)} ms${cacheTag}`;

    updateRuntimeBadgeUi();
    renderControls();
    drawAfterCanvas();
    syncDepthRefocusHintUi();
    syncTelemetryPillUi();
    refreshInspector();
  } catch (err) {
    if (err?.code === "WORKER_RECYCLED" || token !== state.runToken) {
      return;
    }
    console.error(err);
    state.running = false;
    state.lastRunError = err?.message || String(err);
    updateModelPromptOverlay();
    showToast(t("toastRunErr", { msg: err?.message || err }));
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
   DEPTH CLICK-TO-REFOCUS
   ========================================================== */
function handleDepthClickRefocus(clientX, clientY) {
  if (state.ppl?.slug !== "depth-bokeh" || !state.lastDepthBytes || !state.lastDepthDims) return false;
  const frame = $("compareFrame");
  const rect = frame.getBoundingClientRect();
  if (!rect.width || !rect.height) return false;

  const u = Math.min(0.999, Math.max(0, (clientX - rect.left) / rect.width));
  const v = Math.min(0.999, Math.max(0, (clientY - rect.top) / rect.height));
  const ix = Math.floor(u * state.lastDepthDims.w);
  const iy = Math.floor(v * state.lastDepthDims.h);
  const sampled = state.lastDepthBytes[iy * state.lastDepthDims.w + ix] / 255;
  const focusDepth = Math.round(sampled * 100) / 100;

  state.params.focus_depth = focusDepth;
  const cross = $("focusCrosshair");
  if (cross) {
    cross.style.left = `${(u * 100).toFixed(2)}%`;
    cross.style.top = `${(v * 100).toFixed(2)}%`;
    cross.classList.remove("hidden", "pulse");
    void cross.offsetWidth;
    cross.classList.add("pulse");
  }
  renderControls();
  refreshInspectorYamlAndCli();
  showToast(
    t("depthRefocusToast", {
      depth: focusDepth.toFixed(2),
      x: Math.round(u * 100),
      y: Math.round(v * 100),
    })
  );
  if (!state.webcamActive) {
    runCurrentImagePipeline();
  }
  return true;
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
      const ffTag = caps.tools?.ffmpeg ? t("ffmpegReady") : t("ffmpegMissing");
      $("videoEngineTitle").textContent = t("videoEngineConnectedTitle", {
        version: caps.version || "",
        count: remote.kernels.length,
        ffTag,
      });
      $("videoEngineSub").textContent = t("videoEngineConnectedSub", { endpoint: remote.endpoint });
      $("openVideoEngineModalBtn").textContent = t("videoEngineManageBtn");
    } else {
      $("videoEngineTitle").textContent = t("videoEngineDisconnectedTitle");
      $("videoEngineSub").innerHTML = t("videoEngineDisconnectedSubHtml");
      $("openVideoEngineModalBtn").textContent = t("videoEngineConnectBtn");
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
    showToast(t("toastConnectFirst"));
    return;
  }
  if (!state.videoFile) {
    $("videoFileInput").click();
    showToast(t("toastPickVideoFirst"));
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
  state.lastRemoteTrace = null;
  $("videoJobLogs").classList.add("hidden");
  $("videoJobLogs").textContent = "";
  state.doneNodeIds = new Set();
  state.activeNodeId = state.ppl.dag?.nodes?.[0]?.id || "read";
  renderDagInspector();
  syncVideoStageUi();

  try {
    updateVideoJobPanel({
      statusText: t("videoUploading", { name: state.videoFile.name }),
      meta: "0%",
      percent: 4,
      running: true,
    });
    const uploaded = await uploadFileToRemoteEngine(state.videoFile, (p) => {
      updateVideoJobPanel({
        statusText: t("videoUploadPct", { pct: p.percent }),
        meta: `${(p.loaded / 1048576).toFixed(1)} / ${(p.total / 1048576).toFixed(1)} MB`,
        percent: Math.round(p.percent * 0.3),
        running: true,
      });
    });

    const yaml = hydrateYaml(state.ppl, state.params, { width: 1280, height: 720 });
    updateVideoJobPanel({
      statusText: t("videoSubmitted"),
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
      statusText: t("videoRunning"),
      meta: created.job_id,
      percent: 40,
      running: true,
    });

    state.videoJobWatcher = watchRemoteJob(created.job_id, {
      onStatus: (ev) => {
        updateVideoJobPanel({
          statusText: ev.message || t("videoRunning"),
          meta: created.job_id,
          percent: typeof ev.progress === "number" ? 35 + ev.progress * 0.65 : undefined,
          running: true,
        });
      },
      onProgress: (ev) => {
        const pct = typeof ev.progress === "number" ? 35 + ev.progress * 0.65 : 55;
        updateVideoJobPanel({
          statusText: ev.message || t("videoProgressPct", { pct: Math.round(ev.progress || 0) }),
          meta: `${Math.round(ev.progress || 0)}%`,
          percent: pct,
          running: true,
        });
      },
      onLog: (ev) => {
        if (ev.line) updateVideoJobPanel({ running: true, logLine: ev.line });
      },
      onDone: async (snap) => {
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
            statusText: t("videoDonePlay"),
            meta: elapsed,
            percent: 100,
            stateClass: "done",
            running: false,
          });
          showToast(t("toastVideoDone"));
        } else {
          updateVideoJobPanel({
            statusText: t("videoDoneNoFile"),
            meta: elapsed,
            percent: 100,
            stateClass: "done",
            running: false,
          });
        }

        // Fetch real native lmflow Chrome Trace Event JSON for Waterfall Timeline Profiler!
        try {
          const traceJson = await fetchRemoteJobTrace(snap.job_id);
          state.lastRemoteTrace = traceJson;
        } catch {
          // Trace file may be absent if native CLI was started without trace
        }

        refreshInspector();
        syncVideoStageUi();
      },
      onCancelled: (snap) => {
        state.videoJobRunning = false;
        state.videoJobWatcher = null;
        state.activeNodeId = null;
        updateVideoJobPanel({
          statusText: snap?.message || t("videoCancelled"),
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
        const errMsg = snap?.message || snap?.diagnostics?.[0]?.message || t("videoCancelled");
        updateVideoJobPanel({
          statusText: t("videoFailedPrefix", { msg: errMsg }),
          meta: snap?.elapsed_ms ? `${snap.elapsed_ms} ms` : "",
          stateClass: "error",
          running: false,
          logLine: errMsg,
        });
        showToast(t("toastVideoFail", { msg: errMsg }));
        renderDagInspector();
        syncVideoStageUi();
      },
    });
  } catch (err) {
    state.videoJobRunning = false;
    state.activeNodeId = null;
    const msg = err?.message || String(err);
    updateVideoJobPanel({
      statusText: t("videoSubmitFailedPrefix", { msg }),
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
   ROUTE TELEMETRY, YAML PLAYGROUND & EMBED MODE HELPERS
   ========================================================== */
function syncTelemetryPillUi() {
  const bar = $("telemetryPillBar");
  if (!bar) return;
  if (state.webcamActive || !state.ppl || state.ppl.category !== "image") {
    bar.classList.add("hidden");
    return;
  }
  const meta = state.lastOutputMeta || {};
  const parts = [];
  if (state.customYamlActive) {
    parts.push(`<span class="tele-badge custom">${t("yamlCustomActive")}</span>`);
  }
  if (meta.route_branch) {
    const branchLabel =
      meta.route_branch === "night_boost"
        ? t("routeBranchNight")
        : meta.route_branch === "tone_stretch"
        ? t("routeBranchTone")
        : meta.route_branch === "film_grade"
        ? t("routeBranchFilm")
        : String(meta.route_branch);
    parts.push(`<span class="tele-badge route">${t("routeTelemetryPrefix")}: <strong>${branchLabel}</strong></span>`);
  }
  if (meta.mean_luma !== undefined && meta.contrast !== undefined) {
    parts.push(`<span class="tele-metric">luma ${Number(meta.mean_luma).toFixed(2)} · contrast ${Number(meta.contrast).toFixed(2)}</span>`);
  }
  if (state.skippedNodeIds && state.skippedNodeIds.size > 0) {
    parts.push(`<span class="tele-metric dim">${t("routeSkippedCount", { count: state.skippedNodeIds.size })}</span>`);
  }
  if (meta.feedback_ticks !== undefined) {
    parts.push(`<span class="tele-badge cyan">back_edges · ${meta.feedback_ticks} ticks</span>`);
  }
  if (parts.length > 0) {
    bar.innerHTML = parts.join("");
    bar.classList.remove("hidden");
  } else {
    bar.classList.add("hidden");
  }
}

function getCurrentYamlText() {
  if (state.customYamlActive && state.customYamlText) {
    return state.customYamlText;
  }
  if (state.yamlEditMode && $("yamlEditor")?.value) {
    return $("yamlEditor").value;
  }
  return $("yamlCode")?.textContent || "";
}

function syncYamlPlaygroundUi() {
  const isImage = state.ppl?.category === "image";
  const editing = Boolean(state.yamlEditMode && isImage);
  const toggleBtn = $("toggleYamlEditBtn");
  if (toggleBtn) {
    toggleBtn.classList.toggle("hidden", !isImage);
    toggleBtn.textContent = editing ? t("yamlViewBtn") : t("yamlEditBtn");
    toggleBtn.classList.toggle("active", editing);
  }
  $("runCustomYamlBtn")?.classList.toggle("hidden", !editing);
  $("shareCustomYamlBtn")?.classList.toggle("hidden", !editing && !state.customYamlActive);
  $("toggleKernelCatalogBtn")?.classList.toggle("hidden", !editing);
  $("resetCustomYamlBtn")?.classList.toggle("hidden", !state.customYamlActive && !editing);
  $("yamlPlaygroundBar")?.classList.toggle("hidden", !editing);
  $("yamlCustomBadge")?.classList.toggle("hidden", !state.customYamlActive);
  $("yamlCode")?.classList.toggle("hidden", editing);
  $("yamlEditor")?.classList.toggle("hidden", !editing);

  const errEl = $("yamlErrorBanner");
  if (errEl) {
    if (state.yamlError) {
      errEl.textContent = state.yamlError;
      errEl.classList.remove("hidden");
    } else {
      errEl.textContent = "";
      errEl.classList.add("hidden");
    }
  }
}

function renderYamlPlaygroundPalettes() {
  const presetsWrap = $("yamlPresetChips");
  if (presetsWrap) {
    const en = getLang() === "en";
    presetsWrap.innerHTML = "";
    for (const preset of PLAYGROUND_PRESETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "yaml-preset-chip";
      btn.textContent = en ? preset.labelEn : preset.labelZh;
      btn.addEventListener("click", () => {
        if ($("yamlEditor")) $("yamlEditor").value = preset.yaml;
        state.customYamlText = preset.yaml;
        state.yamlError = "";
        syncYamlPlaygroundUi();
        runCustomYamlPlayground(preset.yaml);
      });
      presetsWrap.appendChild(btn);
    }
  }

  const catalogWrap = $("yamlKernelCatalog");
  if (catalogWrap) {
    const en = getLang() === "en";
    catalogWrap.innerHTML = "";
    for (const k of PLAYGROUND_KERNEL_CATALOG) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "yaml-kernel-chip";
      btn.innerHTML = `<strong>${k.name}</strong><span>${en ? k.descEn : k.descZh}</span>`;
      btn.addEventListener("click", () => {
        const ed = $("yamlEditor");
        if (!ed) return;
        const pos = ed.selectionStart ?? ed.value.length;
        const before = ed.value.slice(0, pos);
        const after = ed.value.slice(ed.selectionEnd ?? pos);
        const sep = before.length && !before.endsWith("\n") ? "\n" : "";
        ed.value = before + sep + k.snippet + "\n" + after;
        ed.focus();
        state.customYamlText = ed.value;
        showToast(t("toastKernelInserted", { name: k.name }));
      });
      catalogWrap.appendChild(btn);
    }
  }
}

async function runCustomYamlPlayground(yamlOverride = null) {
  if (!state.sourceCanvas || !state.ppl || state.ppl.category !== "image") return;
  const yaml = String(yamlOverride ?? $("yamlEditor")?.value ?? "").trim();
  if (!yaml) return;

  const token = ++state.runToken;
  state.running = true;
  state.yamlError = "";
  state.customYamlText = yaml;
  state.customYamlActive = true;
  state.customYamlDag = buildDagFromYaml(yaml);
  syncYamlPlaygroundUi();

  const banner = $("progressBanner");
  banner.classList.remove("hidden");
  $("progressText").textContent = t("progressDefault", { name: "Custom YAML" });

  try {
    const out = await runCustomYamlGraph(
      yaml,
      state.sourceCanvas,
      (evt) => {
        if (token !== state.runToken) return;
        if (evt.stage) $("progressText").textContent = evt.stage;
      },
      {
        lang: getLang(),
        reuseResultCanvas: state.resultCanvas,
      }
    );
    if (token !== state.runToken) return;

    state.resultCanvas = out.resultCanvas;
    if (state.maskCanvas) {
      releaseCanvas(state.maskCanvas);
      state.maskCanvas = null;
    }
    state.timings = out.timings || {};
    state.lastTimeline = out.timeline || null;
    state.skippedNodeIds = new Set(out.skippedNodes || []);
    state.lastOutputMeta = out.outputMeta || null;
    state.lastRunMeta = {
      engineLabel: out.engineLabel,
      ep: out.ep,
      backend: out.backend,
      steps: out.steps,
      cacheHit: false,
      abiVersion: out.abiVersion,
    };
    state.doneNodeIds = new Set();
    for (const n of state.customYamlDag?.nodes || []) {
      if (!state.skippedNodeIds.has(n.id)) state.doneNodeIds.add(n.id);
    }
    const totalMs = Object.values(state.timings).reduce((a, b) => a + Number(b || 0), 0);
    $("afterTag").textContent = `Custom YAML · ${totalMs.toFixed(1)} ms`;

    drawAfterCanvas();
    syncTelemetryPillUi();
    refreshInspector();
    showToast(t("toastYamlRunOk", { ms: totalMs.toFixed(1) }));
  } catch (err) {
    if (token !== state.runToken) return;
    state.yamlError = err?.message || String(err);
    syncYamlPlaygroundUi();
    showToast(t("toastRunErr", { msg: state.yamlError }));
  } finally {
    if (token === state.runToken) {
      state.running = false;
      banner.classList.add("hidden");
      syncSidebarCtaUi();
    }
  }
}

async function maybeHydrateCustomYamlFromHash() {
  const rawHash = window.location.hash || "";
  if (!rawHash.includes("yaml=")) return false;
  const params = new URLSearchParams(rawHash.replace(/^#/, ""));
  const token = params.get("yaml");
  if (!token) return false;
  const decoded = await decodeYamlFromHash(token);
  if (!decoded || !state.ppl || state.ppl.category !== "image") return false;

  state.yamlEditMode = true;
  state.customYamlActive = true;
  state.customYamlText = decoded;
  state.customYamlDag = buildDagFromYaml(decoded);
  if ($("yamlEditor")) $("yamlEditor").value = decoded;
  state.inspectorCollapsed = false;
  state.inspectorTab = "yaml";
  document.querySelectorAll(".insp-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === "yaml"));
  $("tabDag").classList.add("hidden");
  $("tabTimeline").classList.add("hidden");
  $("tabYaml").classList.remove("hidden");
  $("tabTiming").classList.add("hidden");
  syncInspectorCollapsedUi();
  syncYamlPlaygroundUi();
  showToast(t("toastYamlLoadedFromUrl"));
  await runCustomYamlPlayground(decoded);
  return true;
}

function applyEmbedModeFromQuery() {
  const qs = new URLSearchParams(window.location.search);
  const isEmbed = qs.get("embed") === "1" || qs.get("embed") === "true";
  const noControls = qs.get("controls") === "0" || qs.get("controls") === "false";
  state.embedMode = isEmbed;
  state.embedNoControls = isEmbed && noControls;
  document.body.classList.toggle("embed-mode", state.embedMode);
  document.body.classList.toggle("embed-no-controls", state.embedNoControls);

  const footerBar = $("embedFooterBar");
  if (footerBar) {
    footerBar.classList.toggle("hidden", !state.embedMode);
  }
  const openFull = $("embedOpenFullBtn");
  if (openFull && state.embedMode) {
    const fullUrl = new URL(window.location.href);
    fullUrl.searchParams.delete("embed");
    fullUrl.searchParams.delete("controls");
    openFull.href = fullUrl.toString();
  }
}

/* ==========================================================
   PIPELINE INSPECTOR (DAG / TIMELINE / YAML PLAYGROUND / TIMING)
   ========================================================== */
function getEffectiveDag(ppl) {
  if (state.customYamlActive && state.customYamlDag) {
    return state.customYamlDag;
  }
  if (!ppl?.dag) return null;
  if (ppl.slug === "matting" && state.params?.bg_mode === "custom") {
    const nodes = ppl.dag.nodes.map((n) =>
      n.id === "compose"
        ? { ...n, title: "双图背景融合", titleEn: "Bg Image Fusion", kernel: "StudioBgImageCompose" }
        : n
    );
    nodes.push({
      id: "bg_in",
      title: "自定义背景图",
      titleEn: "Custom Backdrop",
      kernel: "bg_rgba",
      kind: "io",
      x: 548,
      y: 118,
    });
    const edges = [
      ...ppl.dag.edges,
      { from: "bg_in", to: "compose", port: "bg_rgba" },
    ];
    return { ...ppl.dag, nodes, edges };
  }
  return ppl.dag;
}

function renderDagInspector() {
  const dag = getEffectiveDag(state.ppl);
  if (!dag) return;
  const doneIds = new Set(state.doneNodeIds);
  if (state.ppl?.slug === "matting" && state.params?.bg_mode === "custom" && doneIds.has("compose")) {
    doneIds.add("bg_in");
  }
  renderDagSvg($("dagSvgContainer"), dag, {
    activeNodeId: state.activeNodeId,
    doneIds,
    skippedIds: state.skippedNodeIds,
    timings: state.timings,
    lang: getLang(),
    cacheHit: Boolean(state.lastRunMeta?.cacheHit),
  });
}

function renderTimelineInspector() {
  const container = $("timelineContainer");
  if (!container) return;
  renderTimelineView(container, {
    localTimeline: state.lastTimeline,
    remoteTrace: state.lastRemoteTrace,
    lang: getLang(),
    onExportTrace: (rawTrace) => {
      const slug = state.ppl?.slug || "pipeline";
      const blob = new Blob([JSON.stringify(rawTrace, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `lmflow-${slug}-trace.json`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      showToast(t("timelineExported"));
    },
  });
}

function refreshInspectorYamlAndCli() {
  if (!state.ppl) return;
  const w = state.sourceCanvas?.width || 900;
  const h = state.sourceCanvas?.height || 600;
  $("yamlSummaryText").textContent = pick(state.ppl.dag, "summary") || state.ppl.yamlPath;
  let yamlText = hydrateYaml(state.ppl, state.params, { width: w, height: h });
  if (state.ppl.slug === "matting" && state.params?.bg_mode === "custom") {
    const modelSpec = AI_MODELS[state.params?.model || state.ppl.defaults?.model];
    yamlText = [
      `# LMFlow Studio — Dual-Image Matting Fusion (/studio/matting)`,
      `# Model: ${state.params?.model || "modnet_q8"}`,
      `stats: full`,
      `executors:`,
      `  - { name: web, type: DelegatingExecutor }`,
      `input_ports: [rgba, matte, bg_rgba]`,
      `output_ports: [out, refined_alpha]`,
      `nodes:`,
      `  - name: upsample`,
      `    kernel: StudioMatteUpsample`,
      `    executor: web`,
      `    input_ports: [matte, rgba]`,
      `    output_ports: [soft_alpha]`,
      `    options:`,
      `      auto_normalize: ${Boolean(modelSpec?.autoNormalize)}`,
      `  - name: refine`,
      `    kernel: StudioGuidedRefine`,
      `    executor: web`,
      `    input_ports: [rgba, soft_alpha]`,
      `    output_ports: [refined_alpha]`,
      `    options:`,
      `      radius: ${state.params?.refine_radius ?? 4}`,
      `      eps: 0.001`,
      `      feather: ${state.params?.feather ?? 1}`,
      `  - name: compose`,
      `    kernel: StudioBgImageCompose`,
      `    executor: web`,
      `    input_ports: [rgba, refined_alpha, bg_rgba]`,
      `    output_ports: [out]`,
      `    options:`,
      `      blur_radius: ${Math.round(Number(state.params?.bg_blur ?? 0))}`,
      `      decontaminate: true`,
    ].join("\n");
  }
  const displayYaml = state.customYamlActive && state.customYamlText ? state.customYamlText : yamlText;
  $("yamlCode").textContent = displayYaml;
  if ($("yamlEditor") && !state.yamlEditMode) {
    $("yamlEditor").value = displayYaml;
  }
  syncYamlPlaygroundUi();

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
      { text: t("timingEngine", { label: state.lastRunMeta.engineLabel }), hi: true },
      { text: t("timingTotal", { ms: totalMs.toFixed(1) }), hi: false },
      { text: t("timingSteps", { steps: state.lastRunMeta.steps }), hi: false },
    ];
    if (state.lastRunMeta.cacheHit) {
      pills.push({ text: t("timingCacheHit"), hi: true });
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
  const nodes = (getEffectiveDag(state.ppl)?.nodes || []).filter((n) => n.kind !== "io");
  for (const n of nodes) {
    const ms = state.timings[n.id];
    const card = document.createElement("div");
    card.className = "timing-card";
    const valStr =
      ms === 0 && state.lastRunMeta?.cacheHit && (n.id === "pre" || n.id === "onnx")
        ? t("timingCached")
        : ms !== undefined
        ? Number(ms).toFixed(2) + " ms"
        : "--";
    card.innerHTML = `<span>${pick(n, "title")} <em class="mono-dim">(${n.kernel})</em></span><strong>${valStr}</strong>`;
    list.appendChild(card);
  }
}

function refreshInspector() {
  renderDagInspector();
  renderTimelineInspector();
  refreshInspectorYamlAndCli();
  renderTimingInspector();
}

function syncInspectorCollapsedUi() {
  $("inspectorDrawer").classList.toggle("collapsed", state.inspectorCollapsed);
  $("toggleInspectorText").textContent = state.inspectorCollapsed ? t("inspectorExpand") : t("inspectorCollapse");
  $("toggleInspectorArrow").textContent = state.inspectorCollapsed ? "▴" : "▾";
}

function refreshAllLocalizedUi() {
  applyStaticI18n();
  updateRuntimeBadgeUi();
  if (!state.activeSlug) {
    document.title = t("siteTitle");
    renderGallery();
  } else if (state.ppl) {
    applyPipelineHeaderCopy();
    if (state.ppl.category === "image") {
      renderSamplePills();
      if (state.sampleId) {
        const def = SAMPLE_DEFS.find((s) => s.id === state.sampleId);
        if (def) state.sourceLabel = pick(def, "title");
      } else if (state.webcamActive) {
        state.sourceLabel = t("liveCameraSource");
      }
      if (state.sourceCanvas) drawBeforeCanvas(state.sourceCanvas);
      updateModelPromptOverlay();
    } else {
      syncVideoStageUi();
    }
    renderControls();
    syncWebcamUi();
    syncSidebarCtaUi();
    renderYamlPlaygroundPalettes();
    syncTelemetryPillUi();
    syncInspectorCollapsedUi();
    refreshInspector();
  }
  if (!$("runtimeModal").classList.contains("hidden")) {
    renderRuntimeModal();
  }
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

  $("galleryLangBtn")?.addEventListener("click", () => toggleLang());
  $("pplLangBtn")?.addEventListener("click", () => toggleLang());
  onLangChange(() => refreshAllLocalizedUi());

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
      copyText(buildShareUrl(slug), t("toastCopyLink", { slug }));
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
    copyText(buildShareUrl(state.ppl.slug), t("toastCopyShareLink", { slug: state.ppl.slug }));
  });
  $("copyParamShareBtn").addEventListener("click", () => {
    if (!state.ppl) return;
    const shareUrl = buildShareUrl(state.ppl.slug, state.params, state.ppl.defaults);
    window.history.replaceState({ slug: state.ppl.slug }, "", shareUrl);
    copyText(shareUrl, t("toastCopyParamLink"));
  });

  // Live Webcam controls
  $("webcamToggleBtn")?.addEventListener("click", () => {
    if (state.webcamActive) stopWebcam();
    else startWebcam();
  });
  $("webcamStopBtn")?.addEventListener("click", () => stopWebcam());
  $("webcamPauseBtn")?.addEventListener("click", () => {
    if (!state.webcamActive) return;
    state.webcamPaused = webcam.togglePause();
    syncWebcamUi();
    if (state.webcamPaused) showToast(t("webcamFrozen"));
  });
  $("webcamRecordBtn")?.addEventListener("click", () => toggleWebcamRecording());
  $("webcamFlipBtn")?.addEventListener("click", async () => {
    if (!state.webcamActive) return;
    try {
      await webcam.flipCamera();
    } catch (err) {
      showToast(t("webcamDenied", { msg: err?.message || err }));
    }
  });

  $("uploadTriggerBtn").addEventListener("click", () => $("fileInput").click());
  $("fileInput").addEventListener("change", (e) => {
    if (e.target.files?.[0]) loadUserImageFile(e.target.files[0]);
    e.target.value = "";
  });
  $("bgFileInput")?.addEventListener("change", (e) => {
    if (e.target.files?.[0]) loadCustomBackdropFile(e.target.files[0]);
    e.target.value = "";
  });

  // Clipboard paste button + global Ctrl+V / Cmd+V listener
  $("pasteTriggerBtn")?.addEventListener("click", async () => {
    if (!state.ppl || state.ppl.category !== "image") return;
    if (navigator.clipboard && typeof navigator.clipboard.read === "function") {
      try {
        const items = await navigator.clipboard.read();
        for (const item of items) {
          const imgType = item.types.find((tp) => tp.startsWith("image/"));
          if (imgType) {
            const blob = await item.getType(imgType);
            const file = new File([blob], "clipboard-image.png", { type: imgType });
            loadUserImageFile(file);
            showToast(t("toastPastedImage"));
            return;
          }
        }
        showToast(t("toastPasteNoImage"));
        return;
      } catch {
        // Fall through to keyboard shortcut hint
      }
    }
    showToast(t("toastPasteHint"));
  });
  document.addEventListener("paste", (e) => {
    if (!state.activeSlug || !state.ppl || state.ppl.category !== "image") return;
    const active = document.activeElement;
    if (
      active &&
      (active.tagName === "INPUT" || active.tagName === "TEXTAREA" || active.isContentEditable)
    ) {
      return;
    }
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          e.preventDefault();
          loadUserImageFile(file);
          showToast(t("toastPastedImage"));
          return;
        }
      }
    }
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

  // Compare slider + Depth Bokeh Click-to-Refocus
  let dragging = false;
  let frameTapStart = null;
  const updateSlider = (clientX) => {
    const rect = $("compareFrame").getBoundingClientRect();
    if (!rect.width) return;
    state.splitRatio = Math.min(0.96, Math.max(0.04, (clientX - rect.left) / rect.width));
    syncCompareClip();
  };
  $("splitLine").addEventListener("pointerdown", (e) => {
    e.preventDefault();
    dragging = true;
    frameTapStart = null;
    try {
      $("splitLine").setPointerCapture(e.pointerId);
    } catch {
      // ignore synthetic pointer capture errors
    }
    updateSlider(e.clientX);
  });
  $("compareFrame").addEventListener("pointerdown", (e) => {
    if (e.target.closest("#splitLine")) return;
    const isDepthTap = state.ppl?.slug === "depth-bokeh" && Boolean(state.lastDepthBytes);
    if (isDepthTap) {
      frameTapStart = { x: e.clientX, y: e.clientY, mode: "depth" };
      return;
    }
    if (state.viewMode !== "compare") return;
    if (e.pointerType === "mouse") {
      e.preventDefault();
      dragging = true;
      updateSlider(e.clientX);
    } else {
      frameTapStart = { x: e.clientX, y: e.clientY, mode: "split" };
    }
  });
  window.addEventListener("pointermove", (e) => {
    if (dragging) updateSlider(e.clientX);
  });
  const endSliderDrag = (e) => {
    if (!dragging && frameTapStart && e.type === "pointerup") {
      const dist = Math.hypot(e.clientX - frameTapStart.x, e.clientY - frameTapStart.y);
      if (dist < 10) {
        if (frameTapStart.mode === "depth") {
          handleDepthClickRefocus(e.clientX, e.clientY);
        } else if (state.viewMode === "compare") {
          updateSlider(e.clientX);
        }
      }
    }
    dragging = false;
    frameTapStart = null;
  };
  window.addEventListener("pointerup", endSliderDrag);
  window.addEventListener("pointercancel", endSliderDrag);
  window.addEventListener("pagehide", () => {
    stopWebcam(true);
    releaseStudioResources({ recycleIfAi: true, force: true });
  });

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

  const getActiveExportTarget = () =>
    state.viewMode === "alpha" && state.maskCanvas ? state.maskCanvas : state.resultCanvas;

  const getExportOptions = () => {
    const target = getActiveExportTarget();
    const pplName = state.ppl ? pick(state.ppl, "shortName") || pick(state.ppl, "name") : "Studio";
    return {
      beforeCanvas: state.sourceCanvas,
      afterCanvas: target,
      layout: state.exportLayout,
      format: state.exportFormat,
      quality: state.exportQuality / 100,
      splitRatio: state.splitRatio,
      watermark: state.exportWatermark,
      watermarkText: `LMFlow-AI · ${pplName}`,
      beforeLabel: t("exportBeforeTag"),
      afterLabel: state.viewMode === "alpha" && state.maskCanvas ? (pick(state.ppl, "maskViewLabel") || t("viewAlpha")) : pplName,
    };
  };

  const syncExportModalControls = () => {
    document.querySelectorAll("#exportLayoutChips .chip-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.exportLayout === state.exportLayout);
    });
    document.querySelectorAll("#exportFormatChips .chip-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.exportFormat === state.exportFormat);
    });
    const fmt = EXPORT_FORMATS[state.exportFormat] || EXPORT_FORMATS.png;
    $("exportQualityGroup")?.classList.toggle("hidden", fmt.lossless);
    if ($("exportQualityRange")) $("exportQualityRange").value = String(state.exportQuality);
    if ($("exportQualityVal")) $("exportQualityVal").textContent = `${state.exportQuality}%`;
    if ($("exportWatermarkToggle")) $("exportWatermarkToggle").checked = Boolean(state.exportWatermark);
  };

  const refreshExportPreview = async () => {
    const modal = $("exportModal");
    if (!modal || modal.classList.contains("hidden")) return;
    const opts = getExportOptions();
    if (!opts.afterCanvas) return;
    const tok = ++state.exportPreviewToken;
    const fmt = EXPORT_FORMATS[opts.format] || EXPORT_FORMATS.png;
    const previewSrc = buildExportCanvas({ ...opts, opaqueBackground: !fmt.supportsAlpha ? "#0d1119" : null });
    if (!previewSrc) return;
    const pCanvas = $("exportPreviewCanvas");
    const maxW = 720;
    const maxH = 380;
    const scale = Math.min(1, maxW / previewSrc.width, maxH / previewSrc.height);
    pCanvas.width = Math.max(1, Math.round(previewSrc.width * scale));
    pCanvas.height = Math.max(1, Math.round(previewSrc.height * scale));
    pCanvas.getContext("2d").drawImage(previewSrc, 0, 0, pCanvas.width, pCanvas.height);
    $("exportDimMeta").textContent = `${previewSrc.width} × ${previewSrc.height} · ${fmt.label}`;
    $("exportSizeMeta").textContent = "…";
    releaseCanvas(previewSrc);
    try {
      const encoded = await encodeExportCanvas(opts);
      if (tok !== state.exportPreviewToken) return;
      state.exportLastBlob = encoded.blob;
      $("exportSizeMeta").textContent = formatByteSize(encoded.blob.size);
    } catch {
      if (tok === state.exportPreviewToken) {
        $("exportSizeMeta").textContent = "--";
      }
    }
  };

  const openExportModal = () => {
    const target = getActiveExportTarget();
    if (!target || !state.ppl) {
      showToast(t("toastNoResult"));
      return;
    }
    state.exportLastBlob = null;
    syncExportModalControls();
    $("exportModal").classList.remove("hidden");
    refreshExportPreview();
  };

  const closeExportModal = () => {
    $("exportModal")?.classList.add("hidden");
    state.exportPreviewToken += 1;
    state.exportLastBlob = null;
    const pCanvas = $("exportPreviewCanvas");
    if (pCanvas) releaseCanvas(pCanvas);
  };

  const copyCurrentResultImage = async (canvasOverride = null) => {
    const target = canvasOverride || getActiveExportTarget();
    if (!target) {
      showToast(t("toastNoResult"));
      return;
    }
    try {
      const bytes = await copyCanvasToClipboard(target);
      showToast(t("toastCopiedImage", { size: formatByteSize(bytes) }));
    } catch {
      showToast(t("toastCopyImageUnsupported"));
    }
  };

  $("copyImageBtn")?.addEventListener("click", () => copyCurrentResultImage());
  $("closeExportModalBtn")?.addEventListener("click", closeExportModal);
  $("exportModal")?.addEventListener("click", (e) => {
    if (e.target === $("exportModal")) closeExportModal();
  });
  $("exportLayoutChips")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-export-layout]");
    if (!btn) return;
    state.exportLayout = btn.dataset.exportLayout;
    syncExportModalControls();
    refreshExportPreview();
  });
  $("exportFormatChips")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-export-format]");
    if (!btn) return;
    state.exportFormat = btn.dataset.exportFormat;
    syncExportModalControls();
    refreshExportPreview();
  });
  $("exportQualityRange")?.addEventListener("input", (e) => {
    state.exportQuality = Number(e.target.value);
    $("exportQualityVal").textContent = `${state.exportQuality}%`;
  });
  $("exportQualityRange")?.addEventListener("change", () => refreshExportPreview());
  $("exportWatermarkToggle")?.addEventListener("change", (e) => {
    state.exportWatermark = Boolean(e.target.checked);
    refreshExportPreview();
  });
  $("exportDownloadBtn")?.addEventListener("click", async () => {
    if (!state.ppl) return;
    try {
      const opts = getExportOptions();
      const fmt = EXPORT_FORMATS[opts.format] || EXPORT_FORMATS.png;
      const blob = state.exportLastBlob || (await encodeExportCanvas(opts)).blob;
      const isMask = state.viewMode === "alpha" && state.maskCanvas;
      const layoutSuffix = opts.layout !== "result" ? `-${opts.layout}` : "";
      const maskSuffix = isMask ? (state.ppl.slug === "depth-bokeh" ? "-depth" : "-alpha") : "";
      const filename = `lmflow-${state.ppl.slug}${maskSuffix}${layoutSuffix}.${fmt.ext}`;
      triggerBlobDownload(blob, filename);
      showToast(t("toastExported", { name: filename }));
      closeExportModal();
    } catch (err) {
      showToast(err?.message || t("toastNoResult"));
    }
  });
  $("exportCopyBtn")?.addEventListener("click", async () => {
    const opts = getExportOptions();
    const tmp = buildExportCanvas({ ...opts, opaqueBackground: null });
    if (!tmp) {
      showToast(t("toastNoResult"));
      return;
    }
    try {
      await copyCurrentResultImage(tmp);
    } finally {
      releaseCanvas(tmp);
    }
  });

  $("generateBtn").addEventListener("click", () => {
    if (!state.ppl) return;
    const action = $("generateBtn").dataset.ctaAction;
    if (state.ppl.category === "video" || action === "video-run") {
      runCurrentVideoPipeline();
      return;
    }
    if (action === "image-export") {
      openExportModal();
      return;
    }
    if (action === "image-run") {
      runCurrentImagePipeline();
    }
  });

  $("exportBtn").addEventListener("click", () => {
    if (state.ppl?.category === "video") {
      if (!state.videoResultDownloadUrl) {
        showToast(t("toastNeedVideoResult"));
        return;
      }
      const a = document.createElement("a");
      a.href = state.videoResultDownloadUrl;
      a.download = `lmflow-${state.ppl.slug}.mp4`;
      a.click();
      showToast(t("toastStartVideoDownload"));
      return;
    }
    openExportModal();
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
    copyText("lmflow studio --open", t("toastCopyStudioCmd"));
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
      showToast(t("toastCancelSent"));
    } catch (err) {
      showToast(t("toastCancelErr", { msg: err?.message || err }));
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
    copyText($("videoCliCode").textContent.replace(/^\$\s*/, ""), t("toastCopyCli"));
  });
  $("copyVideoCliBtn").addEventListener("click", () => {
    copyText($("videoCliCode").textContent.replace(/^\$\s*/, ""), t("toastCopyCli"));
  });

  // Inspector drawer tabs & collapse
  document.querySelectorAll(".insp-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.inspectorTab = btn.dataset.tab;
      document.querySelectorAll(".insp-tab").forEach((b) => b.classList.toggle("active", b === btn));
      $("tabDag").classList.toggle("hidden", state.inspectorTab !== "dag");
      $("tabTimeline").classList.toggle("hidden", state.inspectorTab !== "timeline");
      $("tabYaml").classList.toggle("hidden", state.inspectorTab !== "yaml");
      $("tabTiming").classList.toggle("hidden", state.inspectorTab !== "timing");
      if (state.inspectorCollapsed) {
        state.inspectorCollapsed = false;
        syncInspectorCollapsedUi();
      }
      if (state.inspectorTab === "timeline") {
        renderTimelineInspector();
      }
    });
  });
  syncInspectorCollapsedUi();
  $("toggleInspectorBtn").addEventListener("click", () => {
    state.inspectorCollapsed = !state.inspectorCollapsed;
    syncInspectorCollapsedUi();
  });
  $("copyYamlBtn").addEventListener("click", () => {
    copyText(getCurrentYamlText(), t("toastCopyYaml"));
  });

  // Interactive YAML Playground wiring
  renderYamlPlaygroundPalettes();
  $("toggleYamlEditBtn")?.addEventListener("click", () => {
    if (!state.ppl || state.ppl.category !== "image") return;
    state.yamlEditMode = !state.yamlEditMode;
    if (state.yamlEditMode && $("yamlEditor")) {
      $("yamlEditor").value = state.customYamlActive && state.customYamlText ? state.customYamlText : $("yamlCode").textContent;
      setTimeout(() => $("yamlEditor")?.focus(), 20);
    }
    syncYamlPlaygroundUi();
  });
  $("runCustomYamlBtn")?.addEventListener("click", () => runCustomYamlPlayground());
  $("yamlEditor")?.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runCustomYamlPlayground();
    }
  });
  $("toggleKernelCatalogBtn")?.addEventListener("click", () => {
    $("yamlKernelCatalog")?.classList.toggle("hidden");
  });
  $("resetCustomYamlBtn")?.addEventListener("click", () => {
    state.customYamlActive = false;
    state.customYamlText = "";
    state.customYamlDag = null;
    state.yamlError = "";
    state.yamlEditMode = false;
    if (window.location.hash.includes("yaml=")) {
      window.history.replaceState({}, "", window.location.pathname + window.location.search);
    }
    refreshInspector();
    if (state.ppl?.category === "image") runCurrentImagePipeline();
  });
  $("shareCustomYamlBtn")?.addEventListener("click", async () => {
    if (!state.ppl) return;
    const yaml = getCurrentYamlText().trim();
    if (!yaml) return;
    const encoded = await encodeYamlForHash(yaml);
    const url = new URL(getPipelineHref(state.ppl.slug), window.location.origin);
    if (state.sampleId) url.searchParams.set("sample", state.sampleId);
    url.hash = "yaml=" + encoded;
    await copyText(url.toString(), t("toastYamlShareCopied"));
  });

  // Embed iframe & CLI snippet modal wiring
  const refreshEmbedModalContent = () => {
    if (!state.ppl) return;
    const basePageUrl = buildShareUrl(state.ppl.slug, state.params, state.ppl.defaults);
    const iframeSnippet = buildIframeSnippet(basePageUrl, {
      height: state.embedHeight,
      hideControls: state.embedHideControls,
      sample: state.sampleId || "",
    });
    if ($("embedIframeCode")) $("embedIframeCode").textContent = iframeSnippet;
    const previewU = new URL(basePageUrl);
    previewU.searchParams.set("embed", "1");
    if (state.embedHideControls) previewU.searchParams.set("controls", "0");
    if (state.sampleId) previewU.searchParams.set("sample", state.sampleId);
    if ($("embedPreviewLink")) $("embedPreviewLink").href = previewU.toString();

    const cliSnippet = buildCliRunSnippet(state.ppl.slug, getCurrentYamlText(), state.ppl.category);
    if ($("embedCliCode")) $("embedCliCode").textContent = cliSnippet;

    document.querySelectorAll("#embedModal .embed-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.embedTab === state.embedTab);
    });
    $("embedPanelIframe")?.classList.toggle("hidden", state.embedTab !== "iframe");
    $("embedPanelCli")?.classList.toggle("hidden", state.embedTab !== "cli");
    document.querySelectorAll("#embedHeightChips [data-embed-h]").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.embedH) === state.embedHeight);
    });
    if ($("embedHideControlsToggle")) $("embedHideControlsToggle").checked = state.embedHideControls;
  };
  const openEmbedModal = () => {
    if (!state.ppl) return;
    refreshEmbedModalContent();
    $("embedModal")?.classList.remove("hidden");
  };
  const closeEmbedModal = () => {
    $("embedModal")?.classList.add("hidden");
  };
  $("openEmbedModalBtn")?.addEventListener("click", openEmbedModal);
  $("closeEmbedModalBtn")?.addEventListener("click", closeEmbedModal);
  $("embedModal")?.addEventListener("click", (e) => {
    if (e.target === $("embedModal")) closeEmbedModal();
  });
  document.querySelectorAll("#embedModal .embed-tab").forEach((b) => {
    b.addEventListener("click", () => {
      state.embedTab = b.dataset.embedTab;
      refreshEmbedModalContent();
    });
  });
  $("embedHeightChips")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-embed-h]");
    if (!btn) return;
    state.embedHeight = Number(btn.dataset.embedH);
    refreshEmbedModalContent();
  });
  $("embedHideControlsToggle")?.addEventListener("change", (e) => {
    state.embedHideControls = Boolean(e.target.checked);
    refreshEmbedModalContent();
  });
  $("copyEmbedIframeBtn")?.addEventListener("click", () => {
    copyText($("embedIframeCode").textContent, t("toastCopiedEmbed"));
  });
  $("copyEmbedCliBtn")?.addEventListener("click", () => {
    copyText($("embedCliCode").textContent, t("toastCopyCli"));
  });
  $("copyCliBtn").addEventListener("click", () => {
    copyText($("inspectorCliCode").textContent.replace(/^\$\s*/, ""), t("toastCopyCli"));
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
      showToast(t("toastCacheCleared"));
    } catch (err) {
      showToast(t("toastCacheClearErr", { msg: err?.message || err }));
    }
  });
  $("copyStudioCmdBtn").addEventListener("click", () => {
    copyText($("rtStudioCmdText").textContent, t("toastCopyStudioCmd"));
  });
  const submitRemoteConnect = async () => {
    try {
      const caps = await connectRemoteEngine(
        $("remoteEndpointInput").value,
        $("remoteTokenInput").value
      );
      showToast(t("toastConnected", { version: caps.version, count: (caps.kernels || []).length }));
    } catch (err) {
      showToast(err?.message || t("toastConnectErr"));
    }
  };
  $("connectRemoteBtn").addEventListener("click", submitRemoteConnect);
  $("remoteTokenInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") submitRemoteConnect();
  });
  $("disconnectRemoteBtn").addEventListener("click", () => {
    disconnectRemoteEngine();
    showToast(t("toastDisconnected"));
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
      showToast(t("toastAutoPaired"));
    } else if (res.paired && res.error) {
      showToast(t("toastAutoPairErr", { msg: res.error }));
    }
  });

  window.addEventListener("popstate", () => {
    syncRouteView(detectRouteSlug());
  });
  window.addEventListener("beforeunload", () => stopWebcam(true));
}

// Boot!
$("galleryBrandLink").href = getBasePath();
$("backToGalleryBtn").href = getBasePath();
applyStaticI18n();
applyEmbedModeFromQuery();
wireEvents();
syncRouteView(detectRouteSlug());

// Auto-pair if opened via `lmflow studio --open` (#engine=...&token=...) or restore session
bootstrapRemoteEngineFromHash().then((res) => {
  if (res.paired && res.connected) {
    showToast(t("toastAutoPaired"));
  } else if (res.paired && res.error) {
    showToast(t("toastAutoPairErr", { msg: res.error }));
  }
});

// Initialize LMFlow engine in background worker immediately
initStudioEngine()
  .then(async () => {
    updateRuntimeBadgeUi();
    const hydratedCustom = await maybeHydrateCustomYamlFromHash();
    if (hydratedCustom) return;
    if (state.ppl && state.ppl.category === "image" && (window.location.hash || "").includes("yaml=")) {
      runCurrentImagePipeline();
      return;
    }
    if (state.ppl && isAiPpl(state.ppl)) {
      applyAutoRecommendedModel(state.ppl);
      renderControls();
      refreshInspectorYamlAndCli();
      const modelId = getSelectedModelId(state.ppl, state.params);
      if (state.awaitingModelDownload && isModelCached(modelId)) {
        runCurrentImagePipeline();
      } else {
        updateModelPromptOverlay();
      }
    }
  })
  .catch((err) => {
    console.error("[studio] engine init failed:", err);
    showToast(t("toastEngineInitErr", { msg: err?.message || err }));
  });
