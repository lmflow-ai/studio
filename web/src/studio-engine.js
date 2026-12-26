/**
 * Main-thread client for the LMFlow Studio Web Worker (LMFlow local engine + GPU compute + AI models).
 */

import { AI_MODELS, hydrateYaml } from "./pipelines.js";

let worker = null;
let initPromise = null;
let activeAiModelId = null;
let hasLoadedAiInWorker = false;
let runtimeInfo = {
  ready: false,
  studioVersion: "0.1.0",
  lmflowAbiVersion: null,
  kernels: [],
  webgpuAvailable: false,
  cachedModels: [],
};

let seq = 0;
const pending = new Map();

function isOomLikeError(err) {
  const msg = String(err?.message || err || "");
  return /out of memory|oom|cannot enlarge memory|allocation failed|memory access out of bounds|rangeerror|array buffer allocation/i.test(
    msg
  );
}

/**
 * Terminate the Web Worker so the browser/OS immediately reclaims its
 * WASM32 linear memory (ONNX Runtime + Rust heap) and WebGPU device memory.
 */
function recycleWorker(reason = "cleanup", { force = false } = {}) {
  if (!worker) {
    activeAiModelId = null;
    hasLoadedAiInWorker = false;
    initPromise = null;
    return false;
  }
  if (!force && pending.size > 0) return false;

  const oldWorker = worker;
  worker = null;
  initPromise = null;
  activeAiModelId = null;
  hasLoadedAiInWorker = false;

  if (pending.size > 0) {
    const cancelErr = new Error(`Studio worker recycled (${reason})`);
    cancelErr.code = "WORKER_RECYCLED";
    for (const [, entry] of pending) {
      entry.reject(cancelErr);
    }
    pending.clear();
  }

  try {
    oldWorker.terminate();
  } catch {
    // ignore
  }
  return true;
}

function ensureWorker() {
  if (!worker) {
    worker = new Worker(new URL("./worker/studio-worker.js", import.meta.url), {
      type: "module",
    });
    worker.onmessage = (event) => {
      const msg = event.data || {};
      const entry = pending.get(msg.id);
      if (!entry) return;

      if (msg.progress) {
        entry.onProgress?.(msg);
        return;
      }

      pending.delete(msg.id);
      if (msg.ok) {
        entry.resolve(msg.result);
      } else {
        const err = new Error(msg.error || "LMFlow Studio Worker execution failed");
        if (isOomLikeError(err)) {
          recycleWorker("oom-recovery", { force: true });
        }
        entry.reject(err);
      }
    };
    worker.onerror = (err) => {
      const e = new Error(err?.message || "Studio Worker crashed");
      const oldWorker = worker;
      worker = null;
      initPromise = null;
      activeAiModelId = null;
      hasLoadedAiInWorker = false;
      for (const [, entry] of pending) {
        entry.reject(e);
      }
      pending.clear();
      try {
        oldWorker?.terminate();
      } catch {
        // ignore
      }
    };
  }
  return worker;
}

function callWorker(payload, transfers = [], onProgress = null) {
  const w = ensureWorker();
  const id = ++seq;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, onProgress });
    w.postMessage({ id, ...payload }, transfers);
  });
}

function detectWebGpuMode() {
  try {
    const sp = new URLSearchParams(window.location.search);
    const v = (sp.get("webgpu") || "").toLowerCase();
    if (v === "force" || v === "off") return v;
  } catch {
    // ignore
  }
  return "auto";
}

export async function initStudioEngine() {
  if (!initPromise) {
    const webgpuMode = detectWebGpuMode();
    initPromise = callWorker({ type: "init", webgpuMode })
      .then((info) => {
        runtimeInfo = { ...runtimeInfo, ...info, ready: true };
        return runtimeInfo;
      })
      .catch((err) => {
        initPromise = null;
        throw err;
      });
  }
  return initPromise;
}

export function getStudioRuntimeInfo() {
  return runtimeInfo;
}

export function releaseCanvas(canvas) {
  if (!canvas) return;
  try {
    canvas.width = 0;
    canvas.height = 0;
  } catch {
    // ignore
  }
}

/**
 * Release worker-side GPU buffers / intermediate caches, and optionally terminate
 * the worker to return ONNX WASM linear memory back to the OS when leaving an AI PPL.
 */
export async function releaseStudioResources({ recycleIfAi = false, force = false } = {}) {
  if (!worker) return;
  if (recycleIfAi && hasLoadedAiInWorker) {
    recycleWorker("route-release", { force });
    return;
  }
  if (!force && pending.size > 0) return;
  try {
    await callWorker({ type: "release_resources", releaseSessions: false });
  } catch {
    // ignore transient cancellation
  }
}

export async function clearStudioModelCache() {
  await initStudioEngine();
  const res = await callWorker({ type: "clear_model_cache" });
  runtimeInfo = { ...runtimeInfo, cachedModels: res.cachedModels || [] };
  if (hasLoadedAiInWorker) {
    recycleWorker("clear-cache", { force: false });
  }
  return runtimeInfo;
}

function computeImageSignature(rgba, width, height) {
  let h = (width * 73856093) ^ (height * 19349663);
  const len = rgba.length;
  const stride = Math.max(4, Math.floor(len / 256) * 4);
  for (let i = 0; i < len; i += stride) {
    h = Math.imul(h ^ rgba[i], 2654435761) ^ rgba[i + 1] ^ (rgba[i + 2] << 8);
  }
  return `${width}x${height}:${(h >>> 0).toString(16)}`;
}

function extractTransferableRgba(ctx, width, height) {
  const imgData = ctx.getImageData(0, 0, width, height);
  const d = imgData.data;
  if (d.byteOffset === 0 && d.byteLength === d.buffer.byteLength) {
    return new Uint8Array(d.buffer);
  }
  return new Uint8Array(d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength));
}

function rgbaToCanvas(rgbaBytes, width, height, targetCanvas = null) {
  const c = targetCanvas || document.createElement("canvas");
  if (c.width !== width) c.width = width;
  if (c.height !== height) c.height = height;
  const ctx = c.getContext("2d");
  const clamped =
    rgbaBytes instanceof Uint8ClampedArray ? rgbaBytes : new Uint8ClampedArray(rgbaBytes);
  const imgData = new ImageData(clamped, width, height);
  ctx.putImageData(imgData, 0, 0);
  return c;
}

function alphaToMaskCanvas(alphaBytes, width, height, targetCanvas = null) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < alphaBytes.length; i++) {
    const v = alphaBytes[i];
    const p = i * 4;
    rgba[p] = v;
    rgba[p + 1] = v;
    rgba[p + 2] = v;
    rgba[p + 3] = 255;
  }
  return rgbaToCanvas(rgba, width, height, targetCanvas);
}

/**
 * Scientific perceptual depth colormap (deep indigo far -> teal mid -> warm gold/coral near).
 */
function depthToHeatmapCanvas(depthBytes, width, height, targetCanvas = null) {
  const stops = [
    [18, 22, 68],
    [32, 92, 168],
    [34, 184, 184],
    [164, 224, 102],
    [250, 178, 52],
    [239, 68, 68],
  ];
  const segs = stops.length - 1;
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < depthBytes.length; i++) {
    const t = (depthBytes[i] / 255) * segs;
    const idx = Math.min(segs - 1, Math.floor(t));
    const f = t - idx;
    const a = stops[idx];
    const b = stops[idx + 1];
    const p = i * 4;
    rgba[p] = Math.round(a[0] + (b[0] - a[0]) * f);
    rgba[p + 1] = Math.round(a[1] + (b[1] - a[1]) * f);
    rgba[p + 2] = Math.round(a[2] + (b[2] - a[2]) * f);
    rgba[p + 3] = 255;
  }
  return rgbaToCanvas(rgba, width, height, targetCanvas);
}

function getPipelineModelId(ppl, params) {
  if (ppl.slug === "depth-bokeh") {
    return params.model || ppl.defaults?.model || "depth_v2_int8";
  }
  if (ppl.slug === "super-res") {
    return params.model || ppl.defaults?.model || "clear_reality_x4";
  }
  if (ppl.slug === "matting" || ppl.slug === "silhouette") {
    return params.model || ppl.defaults?.model || "modnet_q8";
  }
  return null;
}

/**
 * Execute a real LMFlow Studio preset pipeline inside the Web Worker.
 * Supports: pixelate, cartoon, matting, silhouette, depth-bokeh, super-res
 */
export async function runStudioPipeline(ppl, srcCanvas, params, onProgress = () => {}, opts = {}) {
  const requestedModelId = getPipelineModelId(ppl, params);
  // When switching between two different AI models (e.g. MODNet -> RMBG-1.4 / Depth / Super-Res),
  // recycle the worker first so the previous model's WASM32 linear memory is returned to the OS.
  if (requestedModelId && activeAiModelId && activeAiModelId !== requestedModelId) {
    recycleWorker(`switch:${activeAiModelId}->${requestedModelId}`, { force: true });
  }

  await initStudioEngine();

  const lang = opts.lang || "zh";
  const liveMode = Boolean(opts.liveMode);
  const reuseResultCanvas = opts.reuseResultCanvas || null;
  const reuseMaskCanvas = opts.reuseMaskCanvas || null;
  const width = srcCanvas.width;
  const height = srcCanvas.height;

  if (ppl.slug === "super-res") {
    // Cap super-res input long side to 420px so 4x output stays crisp & responsive inside browser memory
    let srSrcCanvas = srcCanvas;
    let ownsSrCanvas = false;
    let sw = width;
    let sh = height;
    const maxInputSide = 420;
    if (Math.max(width, height) > maxInputSide) {
      const ratio = maxInputSide / Math.max(width, height);
      sw = Math.max(32, Math.round(width * ratio));
      sh = Math.max(32, Math.round(height * ratio));
      srSrcCanvas = document.createElement("canvas");
      srSrcCanvas.width = sw;
      srSrcCanvas.height = sh;
      srSrcCanvas.getContext("2d", { willReadFrequently: true }).drawImage(srcCanvas, 0, 0, sw, sh);
      ownsSrCanvas = true;
    }
    const srRgba = extractTransferableRgba(
      srSrcCanvas.getContext("2d", { willReadFrequently: true }),
      sw,
      sh
    );
    if (ownsSrCanvas) releaseCanvas(srSrcCanvas);
    const srImageKey = computeImageSignature(srRgba, sw, sh);

    const modelId = requestedModelId;
    const scale = Number(params.scale || 2);
    const targetW = sw * scale;
    const targetH = sh * scale;
    const postYaml = hydrateYaml(ppl, params, {
      width: sw,
      height: sh,
      target_width: targetW,
      target_height: targetH,
    });

    activeAiModelId = modelId;
    hasLoadedAiInWorker = true;
    const res = await callWorker(
      {
        type: "run_superres",
        slug: ppl.slug,
        modelId,
        imageKey: srImageKey,
        params,
        postYaml,
        rgbaBuffer: srRgba.buffer,
        width: sw,
        height: sh,
        lang,
      },
      [srRgba.buffer],
      onProgress
    );

    if (Array.isArray(res.cachedModels)) {
      runtimeInfo = { ...runtimeInfo, cachedModels: res.cachedModels };
    }

    const resultCanvas = rgbaToCanvas(res.rgbaBuffer, res.width, res.height, reuseResultCanvas);
    return {
      resultCanvas,
      maskCanvas: null,
      width: res.width,
      height: res.height,
      backend: res.postBackend || "cpu",
      timings: res.timings || {},
      nodeStats: res.nodeStats || [],
      timeline: res.timeline || [],
      dot: res.dot || "",
      steps: res.steps || 0,
      tiles: res.tiles || 1,
      inputDims: [sw, sh],
      outputDims: [res.width, res.height],
      engineLabel: res.engineLabel || "LMFlow-AI",
      ep: res.ep || "",
      postBackend: res.postBackend || "cpu",
      cacheHit: Boolean(res.cacheHit),
      cachedModels: res.cachedModels || runtimeInfo.cachedModels,
      abiVersion: res.abiVersion,
    };
  }

  const srcCtx = srcCanvas.getContext("2d", { willReadFrequently: true });
  const rgbaCopy = extractTransferableRgba(srcCtx, width, height);
  const imageKey = liveMode ? null : computeImageSignature(rgbaCopy, width, height);

  if (ppl.slug === "depth-bokeh") {
    const modelId = requestedModelId;
    const postYaml = hydrateYaml(ppl, params, { width, height });
    activeAiModelId = modelId;
    hasLoadedAiInWorker = true;
    const res = await callWorker(
      {
        type: "run_depth",
        slug: ppl.slug,
        modelId,
        imageKey,
        params,
        postYaml,
        rgbaBuffer: rgbaCopy.buffer,
        width,
        height,
        lang,
        liveMode,
      },
      [rgbaCopy.buffer],
      onProgress
    );

    if (Array.isArray(res.cachedModels)) {
      runtimeInfo = { ...runtimeInfo, cachedModels: res.cachedModels };
    }

    const resultCanvas = rgbaToCanvas(res.rgbaBuffer, res.width, res.height, reuseResultCanvas);
    const depthBytes = res.alphaBuffer ? new Uint8Array(res.alphaBuffer) : null;
    const maskCanvas = depthBytes
      ? depthToHeatmapCanvas(depthBytes, res.width, res.height, reuseMaskCanvas)
      : null;

    return {
      resultCanvas,
      maskCanvas,
      depthBytes,
      depthWidth: res.width,
      depthHeight: res.height,
      width: res.width,
      height: res.height,
      backend: res.postBackend || "cpu",
      timings: res.timings || {},
      nodeStats: res.nodeStats || [],
      timeline: res.timeline || [],
      dot: res.dot || "",
      steps: res.steps || 0,
      engineLabel: res.engineLabel || "LMFlow-AI",
      ep: res.ep || "",
      postBackend: res.postBackend || "cpu",
      cacheHit: Boolean(res.cacheHit),
      cachedModels: res.cachedModels || runtimeInfo.cachedModels,
      abiVersion: res.abiVersion,
    };
  }

  const isAiMatting = ppl.slug === "matting" || ppl.slug === "silhouette";

  if (!isAiMatting) {
    const yaml = hydrateYaml(ppl, params, { width, height });
    const res = await callWorker(
      {
        type: "run_rgba",
        slug: ppl.slug,
        yaml,
        params,
        imageKey,
        rgbaBuffer: rgbaCopy.buffer,
        width,
        height,
        lang,
        liveMode,
      },
      [rgbaCopy.buffer],
      onProgress
    );

    const resultCanvas = rgbaToCanvas(res.rgbaBuffer, res.width, res.height, reuseResultCanvas);
    return {
      resultCanvas,
      maskCanvas: null,
      timings: res.timings || {},
      nodeStats: res.nodeStats || [],
      timeline: res.timeline || [],
      dot: res.dot || "",
      steps: res.steps || 0,
      engineLabel: res.engineLabel || "LMFlow-AI",
      ep: res.ep || "",
      postBackend: res.postBackend || "cpu",
      cacheHit: false,
      abiVersion: res.abiVersion,
    };
  }

  const modelId = requestedModelId;
  const modelSpec = AI_MODELS[modelId] || AI_MODELS.modnet_q8;
  const postYaml = hydrateYaml(ppl, params, {
    width,
    height,
    auto_normalize: Boolean(modelSpec.autoNormalize),
  });

  activeAiModelId = modelId;
  hasLoadedAiInWorker = true;
  const res = await callWorker(
    {
      type: "run_matting",
      slug: ppl.slug,
      modelId,
      imageKey,
      params,
      postYaml,
      rgbaBuffer: rgbaCopy.buffer,
      width,
      height,
      lang,
      liveMode,
    },
    [rgbaCopy.buffer],
    onProgress
  );

  if (Array.isArray(res.cachedModels)) {
    runtimeInfo = { ...runtimeInfo, cachedModels: res.cachedModels };
  }

  const resultCanvas = rgbaToCanvas(res.rgbaBuffer, res.width, res.height, reuseResultCanvas);
  const maskCanvas = res.alphaBuffer
    ? alphaToMaskCanvas(new Uint8Array(res.alphaBuffer), res.width, res.height, reuseMaskCanvas)
    : null;

  return {
    resultCanvas,
    maskCanvas,
    timings: res.timings || {},
    nodeStats: res.nodeStats || [],
    timeline: res.timeline || [],
    dot: res.dot || "",
    steps: res.steps || 0,
    engineLabel: res.engineLabel || "LMFlow-AI",
    ep: res.ep || "",
    postBackend: res.postBackend || "cpu",
    cacheHit: Boolean(res.cacheHit),
    cachedModels: res.cachedModels || runtimeInfo.cachedModels,
    abiVersion: res.abiVersion,
  };
}
