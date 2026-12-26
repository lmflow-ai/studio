/**
 * Main-thread client for the LMFlow Studio Web Worker (LMFlow local engine + GPU compute + AI models).
 */

import { AI_MODELS, hydrateYaml } from "./pipelines.js";

let worker = null;
let initPromise = null;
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
        entry.reject(new Error(msg.error || "LMFlow Studio Worker execution failed"));
      }
    };
    worker.onerror = (err) => {
      const e = new Error(err?.message || "Studio Worker crashed");
      for (const [, entry] of pending) {
        entry.reject(e);
      }
      pending.clear();
      worker = null;
      initPromise = null;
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

export async function clearStudioModelCache() {
  await initStudioEngine();
  const res = await callWorker({ type: "clear_model_cache" });
  runtimeInfo = { ...runtimeInfo, cachedModels: res.cachedModels || [] };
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

function rgbaToCanvas(rgbaBytes, width, height) {
  const c = document.createElement("canvas");
  c.width = width;
  c.height = height;
  const ctx = c.getContext("2d");
  const imgData = new ImageData(new Uint8ClampedArray(rgbaBytes), width, height);
  ctx.putImageData(imgData, 0, 0);
  return c;
}

function alphaToMaskCanvas(alphaBytes, width, height) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < alphaBytes.length; i++) {
    const v = alphaBytes[i];
    const p = i * 4;
    rgba[p] = v;
    rgba[p + 1] = v;
    rgba[p + 2] = v;
    rgba[p + 3] = 255;
  }
  return rgbaToCanvas(rgba, width, height);
}

/**
 * Scientific perceptual depth colormap (deep indigo far -> teal mid -> warm gold/coral near).
 */
function depthToHeatmapCanvas(depthBytes, width, height) {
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
  return rgbaToCanvas(rgba, width, height);
}

/**
 * Execute a real LMFlow Studio preset pipeline inside the Web Worker.
 * Supports: pixelate, cartoon, matting, silhouette, depth-bokeh, super-res
 */
export async function runStudioPipeline(ppl, srcCanvas, params, onProgress = () => {}, opts = {}) {
  await initStudioEngine();

  const lang = opts.lang || "zh";
  const liveMode = Boolean(opts.liveMode);
  const width = srcCanvas.width;
  const height = srcCanvas.height;
  const srcCtx = srcCanvas.getContext("2d", { willReadFrequently: true });
  const srcData = srcCtx.getImageData(0, 0, width, height);
  const rgbaCopy = new Uint8Array(srcData.data.buffer.slice(0));
  const imageKey = liveMode ? null : computeImageSignature(rgbaCopy, width, height);

  if (ppl.slug === "depth-bokeh") {
    const modelId = params.model || ppl.defaults?.model || "depth_v2_int8";
    const postYaml = hydrateYaml(ppl, params, { width, height });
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

    const resultCanvas = rgbaToCanvas(res.rgbaBuffer, res.width, res.height);
    const depthBytes = res.alphaBuffer ? new Uint8Array(res.alphaBuffer) : null;
    const maskCanvas = depthBytes ? depthToHeatmapCanvas(depthBytes, res.width, res.height) : null;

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

  if (ppl.slug === "super-res") {
    // Cap super-res input long side to 420px so 4x output stays crisp & responsive inside browser memory
    let srSrcCanvas = srcCanvas;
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
      srSrcCanvas.getContext("2d").drawImage(srcCanvas, 0, 0, sw, sh);
    }
    const srData = srSrcCanvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, sw, sh);
    const srRgba = new Uint8Array(srData.data.buffer.slice(0));
    const srImageKey = computeImageSignature(srRgba, sw, sh);

    const modelId = params.model || ppl.defaults?.model || "clear_reality_x4";
    const scale = Number(params.scale || 2);
    const targetW = sw * scale;
    const targetH = sh * scale;
    const postYaml = hydrateYaml(ppl, params, {
      width: sw,
      height: sh,
      target_width: targetW,
      target_height: targetH,
    });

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

    const resultCanvas = rgbaToCanvas(res.rgbaBuffer, res.width, res.height);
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

    const resultCanvas = rgbaToCanvas(res.rgbaBuffer, res.width, res.height);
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

  const modelId = params.model || ppl.defaults?.model || "modnet_q8";
  const modelSpec = AI_MODELS[modelId] || AI_MODELS.modnet_q8;
  const postYaml = hydrateYaml(ppl, params, {
    width,
    height,
    auto_normalize: Boolean(modelSpec.autoNormalize),
  });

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

  const resultCanvas = rgbaToCanvas(res.rgbaBuffer, res.width, res.height);
  const maskCanvas = res.alphaBuffer
    ? alphaToMaskCanvas(new Uint8Array(res.alphaBuffer), res.width, res.height)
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
