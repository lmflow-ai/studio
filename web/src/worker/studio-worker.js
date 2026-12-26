/**
 * LMFlow Studio Web Worker Runtime
 *
 * Runs genuine Rust `lmflow::Kernel` graphs compiled to WASM alongside
 * WebGPU compute shaders and local AI inference (WebGPU / SIMD fallback,
 * zero COOP/COEP headers) with Cache API model persistence and timeline profiling.
 */

import initWasm, {
  init_studio,
  run_rgba_graph,
  run_feedback_graph,
  FeedbackGraphSession,
  run_preprocess_graph,
  run_postprocess_graph,
  run_postprocess_with_bg_graph,
  run_dual_rgba_graph,
} from "../wasm-pkg/lmflow_studio_wasm.js";
import wasmUrl from "../wasm-pkg/lmflow_studio_wasm_bg.wasm?url";
import { AI_MODELS, computeModelInputDims, getModelEffectiveBackend } from "../models.js";
import { WebGpuStudioEngine } from "./webgpu-kernels.js";

const MODEL_CACHE_NAME = "lmflow-studio-models-v1";
const MAX_CACHE_ENTRIES = 1;

let wasmReadyPromise = null;
let studioMeta = null;
let ortModulePromise = null;
let webgpuMode = "auto";
const webgpuEngine = new WebGpuStudioEngine();

const sessionCache = new Map();
const sessionLoading = new Map();
const matteCache = new Map();
const depthCache = new Map();
const srCache = new Map();
let feedbackSession = null;
let feedbackSessionKey = "";

function closeFeedbackSession() {
  if (feedbackSession) {
    try {
      feedbackSession.close?.();
    } catch {
      // ignore
    }
    try {
      feedbackSession.free?.();
    } catch {
      // ignore
    }
    feedbackSession = null;
    feedbackSessionKey = "";
  }
}

function safeParseJsonObj(raw) {
  if (!raw || typeof raw !== "string") return {};
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function isEn(lang) {
  return String(lang || "").toLowerCase().startsWith("en");
}

function modelLabel(spec, lang) {
  return isEn(lang) ? spec.labelEn || spec.label : spec.label;
}

function epText(isGpu, lang) {
  if (isEn(lang)) return isGpu ? "GPU Accelerated" : "Local CPU";
  return isGpu ? "硬件加速" : "本地 CPU";
}

function modelCacheKey(modelId) {
  return `https://lmflow-studio.local/models/${encodeURIComponent(modelId)}.onnx`;
}

async function listCachedModelIds() {
  if (typeof caches === "undefined") return [];
  try {
    const cache = await caches.open(MODEL_CACHE_NAME);
    const out = [];
    for (const id of Object.keys(AI_MODELS)) {
      const hit = await cache.match(modelCacheKey(id));
      if (hit) out.push(id);
    }
    return out;
  } catch {
    return [];
  }
}

async function ensureWasm() {
  if (!wasmReadyPromise) {
    wasmReadyPromise = (async () => {
      await initWasm({ module_or_path: wasmUrl });
      studioMeta = JSON.parse(init_studio());
      return studioMeta;
    })();
  }
  return wasmReadyPromise;
}

async function ensureOrt() {
  if (!ortModulePromise) {
    ortModulePromise = (async () => {
      const ort = await import("onnxruntime-web/webgpu");
      ort.env.logLevel = "error";
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      return ort;
    })();
  }
  return ortModulePromise;
}

function getMirrorUrls(repoPath, lang) {
  const hf = `https://huggingface.co/${repoPath}`;
  const mirror = `https://hf-mirror.com/${repoPath}`;
  const navLang = (lang || self.navigator?.language || "").toLowerCase();
  if (navLang.startsWith("zh")) {
    return [
      { label: "hf-mirror", url: mirror },
      { label: "huggingface", url: hf },
    ];
  }
  return [
    { label: "huggingface", url: hf },
    { label: "hf-mirror", url: mirror },
  ];
}

async function fetchModelWithProgress(modelSpec, onProgress, lang = "zh") {
  const en = isEn(lang);
  const lbl = modelLabel(modelSpec, lang);

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(modelCacheKey(modelSpec.id));
      if (cached) {
        onProgress({
          stage: en ? `Loading ${lbl} from browser cache…` : `从浏览器本地缓存载入 ${lbl}…`,
          download: { percent: 100, loadedBytes: modelSpec.bytes, totalBytes: modelSpec.bytes, cached: true },
        });
        return new Uint8Array(await cached.arrayBuffer());
      }
    } catch {
      // ignore private-mode cache errors
    }
  }

  const mirrors = getMirrorUrls(modelSpec.repoPath, lang);
  const errors = [];

  for (const m of mirrors) {
    const controller = new AbortController();
    const connectTimeout = setTimeout(() => controller.abort(new Error("connect timeout")), 15000);
    try {
      onProgress({
        stage: en
          ? `Connecting to ${m.label} for ${lbl} (${modelSpec.size})…`
          : `正在连接 ${m.label} 下载 ${lbl} (${modelSpec.size})…`,
        download: { percent: 0, loadedBytes: 0, totalBytes: modelSpec.bytes, mirror: m.label },
      });

      const resp = await fetch(m.url, { mode: "cors", signal: controller.signal });
      clearTimeout(connectTimeout);
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }

      const contentLen = Number(resp.headers.get("content-length")) || modelSpec.bytes || 0;
      let bytes;

      if (resp.body && typeof resp.body.getReader === "function") {
        const reader = resp.body.getReader();
        const chunks = [];
        let loaded = 0;
        let lastEmit = 0;

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          chunks.push(value);
          loaded += value.byteLength;

          const now = performance.now();
          if (now - lastEmit > 120 || (contentLen > 0 && loaded >= contentLen)) {
            lastEmit = now;
            const pct = contentLen > 0 ? Math.min(99, Math.round((loaded / contentLen) * 100)) : 50;
            const loadedMB = (loaded / 1048576).toFixed(1);
            const totalMB = (Math.max(contentLen, loaded) / 1048576).toFixed(1);
            onProgress({
              stage: en
                ? `Downloading ${lbl} · ${pct}% (${loadedMB} / ${totalMB} MB · ${m.label})`
                : `正在下载 ${lbl} · ${pct}% (${loadedMB} / ${totalMB} MB · ${m.label})`,
              download: { percent: pct, loadedBytes: loaded, totalBytes: contentLen || loaded, mirror: m.label },
            });
          }
        }

        bytes = new Uint8Array(loaded);
        let offset = 0;
        for (const chunk of chunks) {
          bytes.set(chunk, offset);
          offset += chunk.byteLength;
        }
      } else {
        bytes = new Uint8Array(await resp.arrayBuffer());
      }

      if (bytes.byteLength < 100_000) {
        throw new Error(`unexpected small model payload (${bytes.byteLength} bytes)`);
      }

      if (typeof caches !== "undefined") {
        try {
          const cache = await caches.open(MODEL_CACHE_NAME);
          await cache.put(
            modelCacheKey(modelSpec.id),
            new Response(bytes, {
              headers: {
                "Content-Type": "application/octet-stream",
                "Content-Length": String(bytes.byteLength),
              },
            })
          );
        } catch {
          // ignore quota error
        }
      }

      onProgress({
        stage: en ? `${lbl} ready, compiling inference session…` : `${lbl} 下载完成，正在准备推理会话…`,
        download: { percent: 100, loadedBytes: bytes.byteLength, totalBytes: bytes.byteLength, mirror: m.label },
      });
      return bytes;
    } catch (err) {
      clearTimeout(connectTimeout);
      errors.push(`${m.label}: ${err?.message || err}`);
    }
  }

  throw new Error(
    en
      ? `Failed to download ${lbl} (${errors.join("; ")})`
      : `无法下载模型 ${lbl}（${errors.join("；")}）`
  );
}

async function canUseWebGpu() {
  try {
    const res = await webgpuEngine.init(webgpuMode);
    return Boolean(res?.available);
  } catch {
    return false;
  }
}

async function releaseAllSessions(exceptModelId = null) {
  const toRelease = [];
  for (const [id, entry] of sessionCache.entries()) {
    if (id === exceptModelId) continue;
    sessionCache.delete(id);
    toRelease.push(entry);
  }
  for (const entry of toRelease) {
    try {
      await entry?.session?.release?.();
    } catch {
      // ignore
    }
  }
}

async function getOrCreateSession(modelId, onProgress, lang = "zh") {
  if (sessionCache.has(modelId)) {
    return sessionCache.get(modelId);
  }
  if (sessionLoading.has(modelId)) {
    return sessionLoading.get(modelId);
  }

  const en = isEn(lang);
  const modelSpec = AI_MODELS[modelId] || AI_MODELS.modnet_q8;
  const lbl = modelLabel(modelSpec, lang);
  const task = (async () => {
    // Enforce single-session residency to prevent multi-model memory stacking.
    await releaseAllSessions(modelId);

    const [ort, modelBytes] = await Promise.all([
      ensureOrt(),
      fetchModelWithProgress(modelSpec, onProgress, lang),
    ]);

    const gpuReady = await canUseWebGpu();
    const tryGpu =
      Boolean(modelSpec.preferWebGpu) && gpuReady && (!modelSpec.requiresShaderF16 || webgpuEngine.hasF16);
    let session = null;
    let isGpu = false;

    if (tryGpu) {
      try {
        onProgress({
          stage: en ? `Preparing GPU session (${lbl})…` : `正在准备硬件加速模型 (${lbl})…`,
        });
        session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "all",
        });
        isGpu = true;
      } catch (gpuErr) {
        console.warn("[studio-worker] WebGPU session init failed, falling back to CPU:", gpuErr);
      }
    }

    if (!session) {
      onProgress({
        stage: en ? `Preparing local session (${lbl})…` : `正在准备本地模型 (${lbl})…`,
      });
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      isGpu = false;
    }

    const entry = {
      session,
      isGpu,
      inputName: session.inputNames[0],
      outputName: session.outputNames[0],
    };
    sessionCache.set(modelId, entry);
    return entry;
  })();

  sessionLoading.set(modelId, task);
  try {
    return await task;
  } finally {
    sessionLoading.delete(modelId);
  }
}

async function runSessionWithFallback(modelId, modelSpec, sessEntry, inputTensorData, inputShape, lang) {
  const ort = await ensureOrt();
  let t0 = performance.now();
  let inputTensor = new ort.Tensor("float32", inputTensorData, inputShape);
  let outputs = null;
  try {
    try {
      outputs = await sessEntry.session.run({ [sessEntry.inputName]: inputTensor });
    } catch (runErr) {
      if (sessEntry.isGpu) {
        console.warn("[studio-worker] WebGPU model run failed, falling back to CPU:", runErr);
        inputTensor.dispose?.();
        inputTensor = null;
        sessionCache.delete(modelId);
        try {
          await sessEntry.session.release?.();
        } catch {
          // ignore
        }
        const modelBytes = await fetchModelWithProgress(modelSpec, () => {}, lang);
        const cpuSession = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });
        sessEntry = {
          session: cpuSession,
          isGpu: false,
          inputName: cpuSession.inputNames[0],
          outputName: cpuSession.outputNames[0],
        };
        sessionCache.set(modelId, sessEntry);
        t0 = performance.now();
        inputTensor = new ort.Tensor("float32", inputTensorData, inputShape);
        outputs = await sessEntry.session.run({ [sessEntry.inputName]: inputTensor });
      } else {
        throw runErr;
      }
    }
    const outTensor = outputs[sessEntry.outputName];
    const rawData =
      typeof outTensor.getData === "function" ? await outTensor.getData() : outTensor.data;
    const copied = new Float32Array(rawData.length);
    copied.set(rawData);
    const outDims = Array.from(outTensor.dims || []);
    const ms = Math.max(0.1, Number((performance.now() - t0).toFixed(2)));
    return { data: copied, dims: outDims, ms, sessEntry };
  } finally {
    inputTensor?.dispose?.();
    if (outputs) {
      for (const tensor of Object.values(outputs)) {
        tensor?.dispose?.();
      }
    }
  }
}

function parseNodeStats(statsJson) {
  try {
    const arr = JSON.parse(statsJson || "[]");
    const timings = {};
    for (const s of arr) {
      const ms = Number(s.totalProcessUs || 0) / 1000;
      timings[s.nodeName] = Math.max(0.05, Number(ms.toFixed(2)));
    }
    return { stats: arr, timings };
  } catch {
    return { stats: [], timings: {} };
  }
}

function buildLinearTimeline(entries) {
  const timeline = [];
  let cursor = 0;
  for (const e of entries) {
    const dur = Math.max(0, Number(e.durationMs || 0));
    timeline.push({
      id: e.id,
      label: e.label || e.id,
      kernel: e.kernel || e.id,
      lane: e.lane ?? 0,
      backend: e.backend || "cpu",
      cached: Boolean(e.cached),
      startMs: Number(cursor.toFixed(2)),
      endMs: Number((cursor + dur).toFixed(2)),
      durationMs: Number(dur.toFixed(2)),
    });
    cursor += dur;
  }
  return timeline;
}

function buildCartoonTimeline(timings, backend) {
  const smoothMs = Number(timings.smooth || 0.1);
  const celMs = Number(timings.cel || 0.1);
  const grayMs = Number(timings.gray || 0.05);
  const inkMs = Number(timings.ink || 0.1);
  const mergeMs = Number(timings.merge || 0.1);
  // Show branch-and-merge topology: color branch (lane 0) & ink branch (lane 1)
  const branchEnd = Math.max(smoothMs + celMs, grayMs + inkMs);
  return [
    { id: "smooth", label: "StudioEdgeSmooth", kernel: "StudioEdgeSmooth", lane: 0, backend, startMs: 0, endMs: Number(smoothMs.toFixed(2)), durationMs: smoothMs },
    { id: "cel", label: "StudioCelPosterize", kernel: "StudioCelPosterize", lane: 0, backend, startMs: Number(smoothMs.toFixed(2)), endMs: Number((smoothMs + celMs).toFixed(2)), durationMs: celMs },
    { id: "gray", label: "StudioRgbaToGray", kernel: "StudioRgbaToGray", lane: 1, backend, startMs: 0, endMs: Number(grayMs.toFixed(2)), durationMs: grayMs },
    { id: "ink", label: "StudioEdgeInk", kernel: "StudioEdgeInk", lane: 1, backend, startMs: Number(grayMs.toFixed(2)), endMs: Number((grayMs + inkMs).toFixed(2)), durationMs: inkMs },
    { id: "merge", label: "StudioCartoonMerge", kernel: "StudioCartoonMerge", lane: 0, backend, startMs: Number(branchEnd.toFixed(2)), endMs: Number((branchEnd + mergeMs).toFixed(2)), durationMs: mergeMs },
  ];
}

function buildPreprocessYaml(modelSpec, targetW, targetH) {
  const [mr, mg, mb] = modelSpec.mean;
  const [sr, sg, sb] = modelSpec.std;
  return `stats: full
executors:
  - { name: web, type: DelegatingExecutor }
input_ports: [rgba]
output_ports: [tensor]
nodes:
  - name: pre
    kernel: StudioResizeNormalize
    executor: web
    input_ports: [rgba]
    output_ports: [tensor]
    options:
      target_width: ${targetW}
      target_height: ${targetH}
      mean_r: ${mr}
      mean_g: ${mg}
      mean_b: ${mb}
      std_r: ${sr}
      std_g: ${sg}
      std_b: ${sb}
`;
}

function buildSrTileYaml(tileX, tileY, tileW, tileH) {
  return `stats: full
executors:
  - { name: web, type: DelegatingExecutor }
input_ports: [rgba]
output_ports: [tensor]
nodes:
  - name: tile_pre
    kernel: StudioSrTilePreprocess
    executor: web
    input_ports: [rgba]
    output_ports: [tensor]
    options:
      tile_x: ${tileX}
      tile_y: ${tileY}
      tile_w: ${tileW}
      tile_h: ${tileH}
`;
}

function putLru(map, key, value) {
  if (map.has(key)) map.delete(key);
  map.set(key, value);
  while (map.size > MAX_CACHE_ENTRIES) {
    const oldest = map.keys().next().value;
    map.delete(oldest);
  }
}

function computePercentileMinMax(arr, len) {
  const step = Math.max(1, Math.floor(len / 4096));
  const samples = [];
  for (let i = 0; i < len; i += step) {
    const v = arr[i];
    if (Number.isFinite(v)) samples.push(v);
  }
  if (samples.length < 16) return { min: 0.0, invSpan: 1.0 };
  samples.sort((a, b) => a - b);
  const p1 = samples[Math.floor(samples.length * 0.01)];
  const p99 = samples[Math.floor((samples.length - 1) * 0.99)];
  if (Math.abs(p99 - p1) > 1e-6) {
    return { min: p1, invSpan: 1.0 / (p99 - p1) };
  }
  const lo = samples[0];
  const hi = samples[samples.length - 1];
  return { min: lo, invSpan: Math.abs(hi - lo) > 1e-6 ? 1.0 / (hi - lo) : 1.0 };
}

function buildFeatherAxis(size, leftOverlap, rightOverlap) {
  const w = new Float32Array(size);
  w.fill(1.0);
  if (leftOverlap > 0) {
    const n = Math.min(leftOverlap, size);
    for (let i = 0; i < n; i++) {
      const t = (i + 0.5) / n;
      w[i] = Math.min(w[i], 0.5 - 0.5 * Math.cos(Math.PI * t));
    }
  }
  if (rightOverlap > 0) {
    const n = Math.min(rightOverlap, size);
    for (let i = 0; i < n; i++) {
      const t = (i + 0.5) / n;
      const idx = size - 1 - i;
      w[idx] = Math.min(w[idx], 0.5 - 0.5 * Math.cos(Math.PI * t));
    }
  }
  return w;
}

function buildUniformTileStarts(totalLen, tileLen, stride) {
  if (totalLen <= tileLen) return [0];
  const starts = [];
  for (let pos = 0; pos < totalLen; pos += stride) {
    if (pos + tileLen >= totalLen) {
      const snapped = totalLen - tileLen;
      if (starts.length === 0 || starts[starts.length - 1] !== snapped) {
        starts.push(snapped);
      }
      break;
    }
    starts.push(pos);
  }
  return starts;
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  const { id, type } = msg;
  const lang = msg.lang || "zh";
  const en = isEn(lang);

  try {
    if (type === "init") {
      if (msg.webgpuMode === "force" || msg.webgpuMode === "off" || msg.webgpuMode === "auto") {
        webgpuMode = msg.webgpuMode;
      }
      const [meta, gpuInfo, cachedModels] = await Promise.all([
        ensureWasm(),
        webgpuEngine.init(webgpuMode),
        listCachedModelIds(),
      ]);
      self.postMessage({
        id,
        ok: true,
        result: {
          ...meta,
          webgpuAvailable: Boolean(gpuInfo?.available),
          webgpuInfo: gpuInfo || { available: false },
          cachedModels,
        },
      });
      return;
    }

    if (type === "release_resources") {
      closeFeedbackSession();
      matteCache.clear();
      depthCache.clear();
      srCache.clear();
      webgpuEngine.releaseBuffers();
      if (msg.releaseSessions) {
        await releaseAllSessions();
      }
      self.postMessage({ id, ok: true, result: { released: true } });
      return;
    }

    if (type === "clear_model_cache") {
      closeFeedbackSession();
      await releaseAllSessions();
      matteCache.clear();
      depthCache.clear();
      srCache.clear();
      webgpuEngine.releaseBuffers();
      if (typeof caches !== "undefined") {
        await caches.delete(MODEL_CACHE_NAME);
      }
      self.postMessage({ id, ok: true, result: { cachedModels: [] } });
      return;
    }

    if (type === "run_rgba") {
      const meta = await ensureWasm();
      const rgba = new Uint8Array(msg.rgbaBuffer);
      const tryGpuCartoon = msg.slug === "cartoon" && (await canUseWebGpu());

      if (!msg.liveMode) {
        self.postMessage({
          id,
          progress: true,
          stage: tryGpuCartoon
            ? en ? "Running LMFlow-AI GPU compute pipeline…" : "正在通过 LMFlow-AI 硬件加速处理图像…"
            : en ? "Running LMFlow-AI local graph…" : "正在通过 LMFlow-AI 引擎处理图像…",
        });
      }

      if (tryGpuCartoon) {
        try {
          const gpuRes = await webgpuEngine.runCartoon(
            rgba,
            msg.width,
            msg.height,
            msg.params || {},
            msg.liveMode ? null : msg.imageKey || null
          );
          const timeline = buildCartoonTimeline(gpuRes.timings, "webgpu");
          self.postMessage(
            {
              id,
              ok: true,
              result: {
                rgbaBuffer: gpuRes.rgba.buffer,
                width: gpuRes.width,
                height: gpuRes.height,
                timings: gpuRes.timings,
                nodeStats: gpuRes.nodeStats,
                timeline,
                dot: "",
                steps: gpuRes.steps,
                engineLabel: `LMFlow-AI · ${epText(true, lang)}`,
                ep: epText(true, lang),
                postBackend: "webgpu",
                abiVersion: meta.lmflowAbiVersion,
              },
            },
            [gpuRes.rgba.buffer]
          );
          return;
        } catch (gpuErr) {
          console.warn("[studio-worker] WebGPU cartoon compute failed, falling back to CPU:", gpuErr);
        }
      }

      let outRgba, outW, outH, outDot, outDiagDot, outSteps, stats, timings, outputMeta;
      const res = run_rgba_graph(msg.yaml, rgba, msg.width, msg.height);
      try {
        outRgba = new Uint8Array(res.rgba);
        outW = res.width;
        outH = res.height;
        outDot = res.dot;
        outDiagDot = res.diagDot || "";
        outSteps = res.steps;
        outputMeta = safeParseJsonObj(res.outputMetaJson);
        ({ stats, timings } = parseNodeStats(res.nodeStatsJson));
      } finally {
        res.free?.();
      }
      const skippedNodes = stats
        .filter((s) => Number(s.processed || 0) === 0 && s.nodeName !== "router")
        .map((s) => s.nodeName);
      const executedStats = stats.filter((s) => Number(s.processed || 0) > 0);
      const timeline =
        msg.slug === "cartoon"
          ? buildCartoonTimeline(timings, "cpu")
          : buildLinearTimeline(
              (executedStats.length ? executedStats : stats).map((s) => ({
                id: s.nodeName,
                label: s.nodeName,
                kernel: s.nodeName,
                durationMs: Number((Number(s.totalProcessUs || 0) / 1000).toFixed(2)),
                backend: "cpu",
              }))
            );

      self.postMessage(
        {
          id,
          ok: true,
          result: {
            rgbaBuffer: outRgba.buffer,
            width: outW,
            height: outH,
            timings,
            nodeStats: stats,
            skippedNodes,
            outputMeta,
            timeline,
            dot: outDot,
            diagDot: outDiagDot,
            steps: outSteps,
            engineLabel: `LMFlow-AI · ${epText(false, lang)}`,
            ep: epText(false, lang),
            postBackend: "cpu",
            abiVersion: meta.lmflowAbiVersion,
          },
        },
        [outRgba.buffer]
      );
      return;
    }

    if (type === "run_feedback") {
      const meta = await ensureWasm();
      const rgba = new Uint8Array(msg.rgbaBuffer);
      const iterations = Math.max(1, Math.min(20, Number(msg.iterations || 6)));

      let outRgba, outW, outH, outDot, outDiagDot, outSteps, stats, timings, outputMeta;
      if (msg.liveMode) {
        const key = msg.yaml + "::" + msg.width + "x" + msg.height;
        if (!feedbackSession || feedbackSessionKey !== key) {
          closeFeedbackSession();
          feedbackSession = new FeedbackGraphSession(msg.yaml);
          feedbackSessionKey = key;
        }
        const res = feedbackSession.step(rgba, msg.width, msg.height);
        try {
          outRgba = new Uint8Array(res.rgba);
          outW = res.width;
          outH = res.height;
          outDot = res.dot;
          outDiagDot = res.diagDot || "";
          outSteps = res.steps;
          outputMeta = safeParseJsonObj(res.outputMetaJson);
          ({ stats, timings } = parseNodeStats(res.nodeStatsJson));
        } finally {
          res.free?.();
        }
      } else {
        closeFeedbackSession();
        self.postMessage({
          id,
          progress: true,
          nodeId: "feedback_echo",
          done: false,
          stage: en
            ? "Running LMFlow cyclic feedback loop (" + iterations + " ticks)…"
            : "正在执行 LMFlow 反馈回路 (" + iterations + " 步迭代)…",
        });
        const res = run_feedback_graph(msg.yaml, rgba, msg.width, msg.height, iterations);
        try {
          outRgba = new Uint8Array(res.rgba);
          outW = res.width;
          outH = res.height;
          outDot = res.dot;
          outDiagDot = res.diagDot || "";
          outSteps = res.steps;
          outputMeta = safeParseJsonObj(res.outputMetaJson);
          ({ stats, timings } = parseNodeStats(res.nodeStatsJson));
        } finally {
          res.free?.();
        }
      }

      const timeline = buildLinearTimeline(
        stats.map((s) => ({
          id: s.nodeName,
          label: s.nodeName + (msg.liveMode ? "" : " (" + iterations + "×)"),
          kernel: s.nodeName,
          durationMs: Number((Number(s.totalProcessUs || 0) / 1000).toFixed(2)),
          backend: "cpu",
        }))
      );

      self.postMessage(
        {
          id,
          ok: true,
          result: {
            rgbaBuffer: outRgba.buffer,
            width: outW,
            height: outH,
            timings,
            nodeStats: stats,
            skippedNodes: [],
            outputMeta,
            timeline,
            dot: outDot,
            diagDot: outDiagDot,
            steps: outSteps,
            engineLabel: en ? "LMFlow-AI · Cyclic Loop" : "LMFlow-AI · 反馈回路",
            ep: epText(false, lang),
            postBackend: "cpu",
            abiVersion: meta.lmflowAbiVersion,
          },
        },
        [outRgba.buffer]
      );
      return;
    }

    if (type === "run_custom_yaml") {
      const meta = await ensureWasm();
      const rgba = new Uint8Array(msg.rgbaBuffer);
      const yaml = String(msg.yaml || "");
      const hasBackEdges = /(^|\n)\s*back_edges\s*:/m.test(yaml);
      const iterations = Math.max(2, Math.min(14, Number(msg.iterations || 5)));

      self.postMessage({
        id,
        progress: true,
        stage: en
          ? "Validating & running custom LMFlow YAML graph…"
          : "正在校验并执行自定义 LMFlow YAML 算子图…",
      });

      let outRgba, outW, outH, outDot, outDiagDot, outSteps, stats, timings, outputMeta;
      const res = hasBackEdges
        ? run_feedback_graph(yaml, rgba, msg.width, msg.height, iterations)
        : run_rgba_graph(yaml, rgba, msg.width, msg.height);
      try {
        outRgba = new Uint8Array(res.rgba);
        outW = res.width;
        outH = res.height;
        outDot = res.dot;
        outDiagDot = res.diagDot || "";
        outSteps = res.steps;
        outputMeta = safeParseJsonObj(res.outputMetaJson);
        ({ stats, timings } = parseNodeStats(res.nodeStatsJson));
      } finally {
        res.free?.();
      }
      const skippedNodes = stats
        .filter((s) => Number(s.processed || 0) === 0 && s.nodeName !== "router")
        .map((s) => s.nodeName);
      const executedStats = stats.filter((s) => Number(s.processed || 0) > 0);
      const timeline = buildLinearTimeline(
        (executedStats.length ? executedStats : stats).map((s) => ({
          id: s.nodeName,
          label: s.nodeName,
          kernel: s.nodeName,
          durationMs: Number((Number(s.totalProcessUs || 0) / 1000).toFixed(2)),
          backend: "cpu",
        }))
      );

      self.postMessage(
        {
          id,
          ok: true,
          result: {
            rgbaBuffer: outRgba.buffer,
            width: outW,
            height: outH,
            timings,
            nodeStats: stats,
            skippedNodes,
            outputMeta,
            timeline,
            dot: outDot,
            diagDot: outDiagDot,
            steps: outSteps,
            engineLabel: en ? "LMFlow-AI · Custom YAML" : "LMFlow-AI · 自定义管线",
            ep: epText(false, lang),
            postBackend: "cpu",
            abiVersion: meta.lmflowAbiVersion,
          },
        },
        [outRgba.buffer]
      );
      return;
    }

    if (type === "run_matting") {
      const meta = await ensureWasm();
      const rgba = new Uint8Array(msg.rgbaBuffer);
      const modelId = msg.modelId || "modnet_q8";
      const modelSpec = AI_MODELS[modelId] || AI_MODELS.modnet_q8;
      const lbl = modelLabel(modelSpec, lang);
      const cacheKey = msg.liveMode ? null : `${msg.imageKey}::${modelId}`;

      let cachedMatte = cacheKey ? matteCache.get(cacheKey) : null;
      const cacheHit = Boolean(cachedMatte);

      if (!cachedMatte) {
        const gpuReadyForPre = await canUseWebGpu();
        const plannedExec = getModelEffectiveBackend(modelSpec, {
          webgpuAvailable: gpuReadyForPre,
          webgpuInfo: { hasF16: webgpuEngine.hasF16 },
        });
        const dims = computeModelInputDims(
          modelSpec,
          msg.width,
          msg.height,
          msg.liveMode
            ? { shortestEdge: 256, maxEdge: 384 }
            : { useCpuCompact: !plannedExec.isGpu }
        );
        if (!msg.liveMode) {
          self.postMessage({
            id,
            progress: true,
            nodeId: "pre",
            done: false,
            stage: en
              ? `Stage 1/3 · Preprocessing image (${dims.width}×${dims.height})…`
              : `Stage 1/3 · LMFlow-AI 图像预处理 (${dims.width}×${dims.height})…`,
          });
        }

        const preYaml = buildPreprocessYaml(modelSpec, dims.width, dims.height);
        let preMs, inputTensorData, inputShape;
        const preRes = run_preprocess_graph(preYaml, rgba, msg.width, msg.height);
        try {
          const preParsed = parseNodeStats(preRes.nodeStatsJson);
          preMs = preParsed.timings.pre ?? 0.5;
          inputTensorData = new Float32Array(preRes.tensor);
          inputShape = Array.from(preRes.shape);
        } finally {
          preRes.free?.();
        }

        if (!msg.liveMode) {
          self.postMessage({
            id,
            progress: true,
            nodeId: "pre",
            done: true,
            ms: preMs,
            stage: en ? `Stage 2/3 · Loading ${lbl}…` : `Stage 2/3 · 加载 ${lbl}…`,
          });
        }

        let sessEntry = await getOrCreateSession(
          modelId,
          (evt) => {
            if (!msg.liveMode) {
              self.postMessage({ id, progress: true, nodeId: "onnx", done: false, ...evt });
            }
          },
          lang
        );

        if (!msg.liveMode) {
          self.postMessage({
            id,
            progress: true,
            nodeId: "onnx",
            done: false,
            stage: en
              ? `Stage 2/3 · Running ${lbl} inference (${epText(sessEntry.isGpu, lang)})…`
              : `Stage 2/3 · 正在运行 ${lbl} 抠像推理 (${epText(sessEntry.isGpu, lang)})…`,
          });
        }

        const runOut = await runSessionWithFallback(
          modelId,
          modelSpec,
          sessEntry,
          inputTensorData,
          inputShape,
          lang
        );
        sessEntry = runOut.sessEntry;

        let matteH = dims.height;
        let matteW = dims.width;
        if (runOut.dims.length === 4) {
          matteH = runOut.dims[2];
          matteW = runOut.dims[3];
        } else if (runOut.dims.length === 3) {
          matteH = runOut.dims[1];
          matteW = runOut.dims[2];
        } else if (runOut.dims.length === 2) {
          matteH = runOut.dims[0];
          matteW = runOut.dims[1];
        }

        let matteMinMax = null;
        if (modelSpec.autoNormalize) {
          let mn = Infinity;
          let mx = -Infinity;
          const plane = Math.min(runOut.data.length, matteW * matteH);
          for (let i = 0; i < plane; i++) {
            const v = runOut.data[i];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
          }
          const minV = Number.isFinite(mn) ? mn : 0.0;
          const maxV = Number.isFinite(mx) ? mx : 1.0;
          matteMinMax = { min: minV, invSpan: 1.0 / Math.max(maxV - minV, 1e-6) };
        }

        cachedMatte = {
          matte: runOut.data,
          matteW,
          matteH,
          matteMinMax,
          preMs,
          onnxMs: runOut.ms,
          isGpu: sessEntry.isGpu,
          inputDims: [dims.width, dims.height],
        };
        if (cacheKey) putLru(matteCache, cacheKey, cachedMatte);

        if (!msg.liveMode) {
          self.postMessage({
            id,
            progress: true,
            nodeId: "onnx",
            done: true,
            ms: runOut.ms,
            ep: epText(sessEntry.isGpu, lang),
            stage: en
              ? "Stage 3/3 · Hair-edge GuidedFilter refinement & compositing…"
              : "Stage 3/3 · LMFlow-AI 发丝边缘精修与合成…",
          });
        }
      } else if (!msg.liveMode) {
        self.postMessage({
          id,
          progress: true,
          nodeId: "refine",
          done: false,
          stage: en
            ? "Reusing cached AI matte · real-time compositing…"
            : "复用 AI 抠像蒙版缓存 · LMFlow-AI 实时精修合成…",
        });
      }

      let outRgba = null;
      let outAlpha = null;
      let postParsed = null;
      let postDot = "";
      let postSteps = 3;
      let postW = msg.width;
      let postH = msg.height;
      let postBackend = "cpu";

      const bgRgba = msg.bgRgbaBuffer ? new Uint8Array(msg.bgRgbaBuffer) : null;
      const bgW = msg.bgWidth || msg.width;
      const bgH = msg.bgHeight || msg.height;
      const isCustomBg = msg.slug === "matting" && msg.params?.bg_mode === "custom" && Boolean(bgRgba);

      if (await canUseWebGpu()) {
        try {
          const gpuPost = await webgpuEngine.runMattingPost(
            msg.slug,
            rgba,
            msg.width,
            msg.height,
            cachedMatte.matte,
            cachedMatte.matteW,
            cachedMatte.matteH,
            msg.params || {},
            {
              imageKey: msg.liveMode ? null : msg.imageKey,
              matteCacheKey: cacheKey,
              autoNormalize: Boolean(modelSpec.autoNormalize),
              matteMinMax: cachedMatte.matteMinMax,
              bgRgba: isCustomBg ? bgRgba : null,
            }
          );
          outRgba = gpuPost.rgba;
          outAlpha = gpuPost.alpha;
          postParsed = { timings: gpuPost.timings, stats: gpuPost.nodeStats };
          postSteps = gpuPost.steps;
          postW = gpuPost.width;
          postH = gpuPost.height;
          postBackend = "webgpu";
        } catch (gpuErr) {
          console.warn("[studio-worker] WebGPU postprocess failed, falling back to CPU:", gpuErr);
        }
      }

      if (!outRgba) {
        const postRes = isCustomBg
          ? run_postprocess_with_bg_graph(
              msg.postYaml,
              rgba,
              msg.width,
              msg.height,
              cachedMatte.matte,
              cachedMatte.matteW,
              cachedMatte.matteH,
              bgRgba,
              bgW,
              bgH
            )
          : run_postprocess_graph(
              msg.postYaml,
              rgba,
              msg.width,
              msg.height,
              cachedMatte.matte,
              cachedMatte.matteW,
              cachedMatte.matteH
            );
        try {
          outRgba = new Uint8Array(postRes.rgba);
          outAlpha = postRes.alpha ? new Uint8Array(postRes.alpha) : null;
          postParsed = parseNodeStats(postRes.nodeStatsJson);
          postDot = postRes.dot;
          postSteps = postRes.steps;
          postW = postRes.width;
          postH = postRes.height;
        } finally {
          postRes.free?.();
        }
      }

      const cachedModels = await listCachedModelIds();
      const timings = {
        pre: cacheHit ? 0 : cachedMatte.preMs,
        onnx: cacheHit ? 0 : cachedMatte.onnxMs,
        ...postParsed.timings,
      };
      const tailId = msg.slug === "silhouette" ? "silhouette" : "compose";
      const timeline = buildLinearTimeline([
        { id: "pre", label: "ResizeNormalize", kernel: "StudioResizeNormalize", durationMs: timings.pre, backend: "cpu", cached: cacheHit },
        { id: "onnx", label: lbl, kernel: "AI Matting", durationMs: timings.onnx, backend: cachedMatte.isGpu ? "webgpu" : "ai", cached: cacheHit },
        { id: "upsample", label: "MatteUpsample", kernel: "StudioMatteUpsample", durationMs: timings.upsample || 0.2, backend: postBackend },
        { id: "refine", label: "GuidedRefine", kernel: "StudioGuidedRefine", durationMs: timings.refine || 0.5, backend: postBackend },
        { id: tailId, label: tailId === "silhouette" ? "SilhouetteCompose" : isCustomBg ? "BgImageCompose" : "MatteCompose", kernel: tailId === "silhouette" ? "StudioSilhouetteCompose" : isCustomBg ? "StudioBgImageCompose" : "StudioMatteCompose", durationMs: timings[tailId] || 0.3, backend: postBackend },
      ]);
      const anyGpu = postBackend === "webgpu" || cachedMatte.isGpu;
      const effectiveEp = epText(anyGpu, lang);

      const transfers = [outRgba.buffer];
      if (outAlpha) transfers.push(outAlpha.buffer);

      self.postMessage(
        {
          id,
          ok: true,
          result: {
            rgbaBuffer: outRgba.buffer,
            alphaBuffer: outAlpha ? outAlpha.buffer : null,
            width: postW,
            height: postH,
            timings,
            nodeStats: postParsed.stats,
            timeline,
            dot: postDot,
            steps: postSteps,
            engineLabel: `LMFlow-AI · ${effectiveEp}`,
            ep: effectiveEp,
            postBackend,
            cacheHit,
            cachedModels,
            abiVersion: meta.lmflowAbiVersion,
          },
        },
        transfers
      );
      return;
    }

    if (type === "run_depth") {
      const meta = await ensureWasm();
      const rgba = new Uint8Array(msg.rgbaBuffer);
      const modelId = msg.modelId || "depth_v2_int8";
      const modelSpec = AI_MODELS[modelId] || AI_MODELS.depth_v2_int8;
      const lbl = modelLabel(modelSpec, lang);
      const cacheKey = msg.liveMode ? null : `${msg.imageKey}::${modelId}`;

      let cachedDepth = cacheKey ? depthCache.get(cacheKey) : null;
      const cacheHit = Boolean(cachedDepth);

      if (!cachedDepth) {
        const gpuReadyForPre = await canUseWebGpu();
        const plannedExec = getModelEffectiveBackend(modelSpec, {
          webgpuAvailable: gpuReadyForPre,
          webgpuInfo: { hasF16: webgpuEngine.hasF16 },
        });
        const dims = computeModelInputDims(
          modelSpec,
          msg.width,
          msg.height,
          msg.liveMode
            ? { shortestEdge: 224, maxEdge: 294 }
            : { useCpuCompact: !plannedExec.isGpu }
        );
        if (!msg.liveMode) {
          self.postMessage({
            id,
            progress: true,
            nodeId: "pre",
            done: false,
            stage: en
              ? `Stage 1/3 · Preparing depth input (${dims.width}×${dims.height})…`
              : `Stage 1/3 · LMFlow-AI 深度预处理 (${dims.width}×${dims.height})…`,
          });
        }
        const preYaml = buildPreprocessYaml(modelSpec, dims.width, dims.height);
        let preMs, inputTensorData, inputShape;
        const preRes = run_preprocess_graph(preYaml, rgba, msg.width, msg.height);
        try {
          const preParsed = parseNodeStats(preRes.nodeStatsJson);
          preMs = preParsed.timings.pre ?? 0.5;
          inputTensorData = new Float32Array(preRes.tensor);
          inputShape = Array.from(preRes.shape);
        } finally {
          preRes.free?.();
        }

        if (!msg.liveMode) {
          self.postMessage({
            id,
            progress: true,
            nodeId: "pre",
            done: true,
            ms: preMs,
            stage: en ? `Stage 2/3 · Loading ${lbl}…` : `Stage 2/3 · 加载 ${lbl}…`,
          });
        }

        let sessEntry = await getOrCreateSession(
          modelId,
          (evt) => {
            if (!msg.liveMode) {
              self.postMessage({ id, progress: true, nodeId: "onnx", done: false, ...evt });
            }
          },
          lang
        );

        if (!msg.liveMode) {
          self.postMessage({
            id,
            progress: true,
            nodeId: "onnx",
            done: false,
            stage: en
              ? `Stage 2/3 · Estimating monocular depth (${epText(sessEntry.isGpu, lang)})…`
              : `Stage 2/3 · 正在运行 ${lbl} 单目深度估计 (${epText(sessEntry.isGpu, lang)})…`,
          });
        }

        const runOut = await runSessionWithFallback(
          modelId,
          modelSpec,
          sessEntry,
          inputTensorData,
          inputShape,
          lang
        );
        sessEntry = runOut.sessEntry;

        let depthH = dims.height;
        let depthW = dims.width;
        if (runOut.dims.length === 4) {
          depthH = runOut.dims[2];
          depthW = runOut.dims[3];
        } else if (runOut.dims.length === 3) {
          depthH = runOut.dims[1];
          depthW = runOut.dims[2];
        } else if (runOut.dims.length === 2) {
          depthH = runOut.dims[0];
          depthW = runOut.dims[1];
        }

        const depthMinMax = computePercentileMinMax(runOut.data, Math.min(runOut.data.length, depthW * depthH));
        cachedDepth = {
          depth: runOut.data,
          depthW,
          depthH,
          depthMinMax,
          preMs,
          onnxMs: runOut.ms,
          isGpu: sessEntry.isGpu,
          inputDims: [dims.width, dims.height],
        };
        if (cacheKey) putLru(depthCache, cacheKey, cachedDepth);

        if (!msg.liveMode) {
          self.postMessage({
            id,
            progress: true,
            nodeId: "onnx",
            done: true,
            ms: runOut.ms,
            ep: epText(sessEntry.isGpu, lang),
            stage: en
              ? "Stage 3/3 · Edge-guided depth refine & optical bokeh…"
              : "Stage 3/3 · LMFlow-AI 深度边缘对齐与光学散景合成…",
          });
        }
      } else if (!msg.liveMode) {
        self.postMessage({
          id,
          progress: true,
          nodeId: "bokeh",
          done: false,
          stage: en
            ? "Reusing cached depth map · instant optical refocus…"
            : "复用 AI 深度图缓存 · 毫秒级实时光学重对焦…",
        });
      }

      let outRgba = null;
      let outDepthU8 = null;
      let postParsed = null;
      let postDot = "";
      let postSteps = 2;
      let postBackend = "cpu";

      if (await canUseWebGpu()) {
        try {
          const gpuPost = await webgpuEngine.runDepthBokehPost(
            rgba,
            msg.width,
            msg.height,
            cachedDepth.depth,
            cachedDepth.depthW,
            cachedDepth.depthH,
            msg.params || {},
            {
              imageKey: msg.liveMode ? null : msg.imageKey,
              depthCacheKey: cacheKey,
              depthMinMax: cachedDepth.depthMinMax,
            }
          );
          outRgba = gpuPost.rgba;
          outDepthU8 = gpuPost.alpha;
          postParsed = { timings: gpuPost.timings, stats: gpuPost.nodeStats };
          postSteps = gpuPost.steps;
          postBackend = "webgpu";
        } catch (gpuErr) {
          console.warn("[studio-worker] WebGPU depth bokeh failed, falling back to CPU:", gpuErr);
        }
      }

      if (!outRgba) {
        const postRes = run_postprocess_graph(
          msg.postYaml,
          rgba,
          msg.width,
          msg.height,
          cachedDepth.depth,
          cachedDepth.depthW,
          cachedDepth.depthH
        );
        try {
          outRgba = new Uint8Array(postRes.rgba);
          outDepthU8 = postRes.alpha ? new Uint8Array(postRes.alpha) : null;
          postParsed = parseNodeStats(postRes.nodeStatsJson);
          postDot = postRes.dot;
          postSteps = postRes.steps;
        } finally {
          postRes.free?.();
        }
      }

      const cachedModels = await listCachedModelIds();
      const timings = {
        pre: cacheHit ? 0 : cachedDepth.preMs,
        onnx: cacheHit ? 0 : cachedDepth.onnxMs,
        ...postParsed.timings,
      };
      const timeline = buildLinearTimeline([
        { id: "pre", label: "ResizeNormalize", kernel: "StudioResizeNormalize", durationMs: timings.pre, backend: "cpu", cached: cacheHit },
        { id: "onnx", label: lbl, kernel: "AI Depth", durationMs: timings.onnx, backend: cachedDepth.isGpu ? "webgpu" : "ai", cached: cacheHit },
        { id: "depth_norm", label: "DepthRefine", kernel: "StudioDepthNormalize", durationMs: timings.depth_norm || 0.5, backend: postBackend },
        { id: "bokeh", label: "OpticalBokeh", kernel: "StudioDepthBokeh", durationMs: timings.bokeh || 0.8, backend: postBackend },
      ]);
      const anyGpu = postBackend === "webgpu" || cachedDepth.isGpu;
      const effectiveEp = epText(anyGpu, lang);

      const transfers = [outRgba.buffer];
      if (outDepthU8) transfers.push(outDepthU8.buffer);

      self.postMessage(
        {
          id,
          ok: true,
          result: {
            rgbaBuffer: outRgba.buffer,
            alphaBuffer: outDepthU8 ? outDepthU8.buffer : null,
            width: msg.width,
            height: msg.height,
            timings,
            nodeStats: postParsed.stats,
            timeline,
            dot: postDot,
            steps: postSteps,
            engineLabel: `LMFlow-AI · ${effectiveEp}`,
            ep: effectiveEp,
            postBackend,
            cacheHit,
            cachedModels,
            abiVersion: meta.lmflowAbiVersion,
          },
        },
        transfers
      );
      return;
    }

    if (type === "run_superres") {
      const meta = await ensureWasm();
      const rgba = new Uint8Array(msg.rgbaBuffer);
      const srcW = msg.width;
      const srcH = msg.height;
      const modelId = msg.modelId || "clear_reality_x4";
      const modelSpec = AI_MODELS[modelId] || AI_MODELS.clear_reality_x4;
      const lbl = modelLabel(modelSpec, lang);
      const scaleFactor = modelSpec.scaleFactor || 4;
      const tileSize = Math.max(64, Math.min(256, Number(msg.params?.tile_size || 128)));
      const overlap = 12;
      const stride = Math.max(32, tileSize - overlap);
      const cacheKey = `${msg.imageKey}::${modelId}::t${tileSize}`;

      let cachedSr = srCache.get(cacheKey);
      const cacheHit = Boolean(cachedSr);

      if (!cachedSr) {
        self.postMessage({
          id,
          progress: true,
          nodeId: "onnx",
          done: false,
          stage: en ? `Stage 1/3 · Loading ${lbl}…` : `Stage 1/3 · 加载 ${lbl} 超分模型…`,
        });

        let sessEntry = await getOrCreateSession(
          modelId,
          (evt) => {
            self.postMessage({ id, progress: true, nodeId: "onnx", done: false, ...evt });
          },
          lang
        );

        // Compute uniform-dimension seamless overlapping tile grid (snaps edge tiles so
        // every tile has identical (tw, th), preventing ONNX Runtime buffer/shader proliferation).
        const tw = Math.min(tileSize, srcW);
        const th = Math.min(tileSize, srcH);
        const xs = buildUniformTileStarts(srcW, tw, stride);
        const ys = buildUniformTileStarts(srcH, th, stride);
        const totalTiles = xs.length * ys.length;

        const out4W = srcW * scaleFactor;
        const out4H = srcH * scaleFactor;
        const accRgb = new Float32Array(out4W * out4H * 3);
        const accW = new Float32Array(out4W * out4H);

        let totalPreMs = 0;
        let totalOnnxMs = 0;
        let tileIdx = 0;

        for (let yi = 0; yi < ys.length; yi++) {
          const ty = ys[yi];
          const topOv = yi > 0 ? Math.max(0, ys[yi - 1] + th - ty) : 0;
          const botOv = yi < ys.length - 1 ? Math.max(0, ty + th - ys[yi + 1]) : 0;
          const wyArr = buildFeatherAxis(th * scaleFactor, topOv * scaleFactor, botOv * scaleFactor);

          for (let xi = 0; xi < xs.length; xi++) {
            const tx = xs[xi];
            const leftOv = xi > 0 ? Math.max(0, xs[xi - 1] + tw - tx) : 0;
            const rightOv = xi < xs.length - 1 ? Math.max(0, tx + tw - xs[xi + 1]) : 0;
            const wxArr = buildFeatherAxis(tw * scaleFactor, leftOv * scaleFactor, rightOv * scaleFactor);
            tileIdx++;

            self.postMessage({
              id,
              progress: true,
              nodeId: "onnx",
              done: false,
              stage: en
                ? `Stage 2/3 · Upscaling tile ${tileIdx}/${totalTiles} (${lbl} · ${epText(sessEntry.isGpu, lang)})…`
                : `Stage 2/3 · AI 无缝分块超分 ${tileIdx}/${totalTiles} (${lbl} · ${epText(sessEntry.isGpu, lang)})…`,
            });

            // Stage 1 per tile: Rust LMFlow StudioSrTilePreprocess
            const tileYaml = buildSrTileYaml(tx, ty, tw, th);
            let inputTensorData, inputShape;
            const preRes = run_preprocess_graph(tileYaml, rgba, srcW, srcH);
            try {
              const preParsed = parseNodeStats(preRes.nodeStatsJson);
              totalPreMs += preParsed.timings.tile_pre ?? 0.2;
              inputTensorData = new Float32Array(preRes.tensor);
              inputShape = Array.from(preRes.shape);
            } finally {
              preRes.free?.();
            }

            // Stage 2 per tile: AI 4x model inference
            const runOut = await runSessionWithFallback(
              modelId,
              modelSpec,
              sessEntry,
              inputTensorData,
              inputShape,
              lang
            );
            sessEntry = runOut.sessEntry;
            totalOnnxMs += runOut.ms;

            // Raised-cosine feathered accumulation into 4x output canvas
            const srTw = tw * scaleFactor;
            const srTh = th * scaleFactor;
            const plane = srTw * srTh;
            const baseDstX = tx * scaleFactor;
            const baseDstY = ty * scaleFactor;
            const data = runOut.data;

            for (let py = 0; py < srTh; py++) {
              const dy = baseDstY + py;
              if (dy >= out4H) continue;
              const wy = wyArr[py];
              const sRow = py * srTw;
              const dRow = dy * out4W;
              for (let px = 0; px < srTw; px++) {
                const dx = baseDstX + px;
                if (dx >= out4W) continue;
                const wgt = wy * wxArr[px];
                const sIdx = sRow + px;
                const dIdx = dRow + dx;
                const d3 = dIdx * 3;
                const r = Math.min(1, Math.max(0, data[sIdx])) * 255.0;
                const g = Math.min(1, Math.max(0, data[plane + sIdx])) * 255.0;
                const b = Math.min(1, Math.max(0, data[2 * plane + sIdx])) * 255.0;
                accRgb[d3] += r * wgt;
                accRgb[d3 + 1] += g * wgt;
                accRgb[d3 + 2] += b * wgt;
                accW[dIdx] += wgt;
              }
            }
          }
        }

        const srRgba4x = new Uint8Array(out4W * out4H * 4);
        for (let i = 0; i < out4W * out4H; i++) {
          const inv = accW[i] > 1e-6 ? 1.0 / accW[i] : 1.0;
          const p4 = i * 4;
          const p3 = i * 3;
          srRgba4x[p4] = Math.max(0, Math.min(255, Math.round(accRgb[p3] * inv)));
          srRgba4x[p4 + 1] = Math.max(0, Math.min(255, Math.round(accRgb[p3 + 1] * inv)));
          srRgba4x[p4 + 2] = Math.max(0, Math.min(255, Math.round(accRgb[p3 + 2] * inv)));
          srRgba4x[p4 + 3] = 255;
        }

        cachedSr = {
          srRgba4x,
          out4W,
          out4H,
          preMs: Number(totalPreMs.toFixed(2)),
          onnxMs: Number(totalOnnxMs.toFixed(2)),
          isGpu: sessEntry.isGpu,
          tiles: totalTiles,
        };
        putLru(srCache, cacheKey, cachedSr);

        self.postMessage({
          id,
          progress: true,
          nodeId: "onnx",
          done: true,
          ms: cachedSr.onnxMs,
          stage: en
            ? "Stage 3/3 · Scale finish & micro-contrast detail enhancement…"
            : "Stage 3/3 · LMFlow-AI 超采样定标与微对比度细节增强…",
        });
      } else {
        self.postMessage({
          id,
          progress: true,
          nodeId: "detail_enhance",
          done: false,
          stage: en
            ? "Reusing cached 4× AI output · instant detail tuning…"
            : "复用 4× 超分缓存 · 毫秒级实时定标与锐化…",
        });
      }

      // Stage 3: Rust LMFlow dual-RGBA postprocess graph (StudioSrScaleFinish -> StudioDetailEnhance)
      let outRgba, postParsed, postW, postH, postDot, postSteps;
      const postRes = run_dual_rgba_graph(
        msg.postYaml,
        rgba,
        srcW,
        srcH,
        cachedSr.srRgba4x,
        cachedSr.out4W,
        cachedSr.out4H
      );
      try {
        outRgba = new Uint8Array(postRes.rgba);
        postParsed = parseNodeStats(postRes.nodeStatsJson);
        postW = postRes.width;
        postH = postRes.height;
        postDot = postRes.dot;
        postSteps = postRes.steps;
      } finally {
        postRes.free?.();
      }
      const cachedModels = await listCachedModelIds();

      const timings = {
        tile_pre: cacheHit ? 0 : cachedSr.preMs,
        onnx: cacheHit ? 0 : cachedSr.onnxMs,
        ...postParsed.timings,
      };
      const timeline = buildLinearTimeline([
        { id: "tile_pre", label: `TilePreprocess (${cachedSr.tiles}×)`, kernel: "StudioSrTilePreprocess", durationMs: timings.tile_pre, backend: "cpu", cached: cacheHit },
        { id: "onnx", label: `${lbl} (${cachedSr.tiles} tiles)`, kernel: "AI Super-Res", durationMs: timings.onnx, backend: cachedSr.isGpu ? "webgpu" : "ai", cached: cacheHit },
        { id: "scale_finish", label: "ScaleFinish", kernel: "StudioSrScaleFinish", durationMs: timings.scale_finish || 0.5, backend: "cpu" },
        { id: "detail_enhance", label: "DetailEnhance", kernel: "StudioDetailEnhance", durationMs: timings.detail_enhance || 0.5, backend: "cpu" },
      ]);
      const effectiveEp = epText(cachedSr.isGpu, lang);

      self.postMessage(
        {
          id,
          ok: true,
          result: {
            rgbaBuffer: outRgba.buffer,
            width: postW,
            height: postH,
            timings,
            nodeStats: postParsed.stats,
            timeline,
            dot: postDot,
            steps: postSteps,
            tiles: cachedSr.tiles,
            engineLabel: `LMFlow-AI · ${effectiveEp}`,
            ep: effectiveEp,
            postBackend: cachedSr.isGpu ? "webgpu" : "cpu",
            cacheHit,
            cachedModels,
            abiVersion: meta.lmflowAbiVersion,
          },
        },
        [outRgba.buffer]
      );
      return;
    }

    throw new Error(`Unknown worker message type: ${type}`);
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: err?.message || String(err),
    });
  }
};
