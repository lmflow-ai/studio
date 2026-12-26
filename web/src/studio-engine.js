/**
 * Main-thread client for the LMFlow Studio Web Worker (Rust LMFlow WASM + ONNX Runtime Web).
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
 * Execute a real LMFlow Studio preset pipeline inside the Web Worker.
 * - pixelate / cartoon: 100% pure-Rust LMFlow YAML graph in WASM
 * - matting / silhouette: Rust preprocess -> ONNX Runtime Web -> Rust GuidedFilter postprocess
 */
export async function runStudioPipeline(ppl, srcCanvas, params, onProgress = () => {}) {
  await initStudioEngine();

  const width = srcCanvas.width;
  const height = srcCanvas.height;
  const srcCtx = srcCanvas.getContext("2d", { willReadFrequently: true });
  const srcData = srcCtx.getImageData(0, 0, width, height);
  const rgbaCopy = new Uint8Array(srcData.data.buffer.slice(0));

  const isAiMatting = ppl.slug === "matting" || ppl.slug === "silhouette";

  if (!isAiMatting) {
    const yaml = hydrateYaml(ppl, params, { width, height });
    const imageKey = computeImageSignature(rgbaCopy, width, height);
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
      dot: res.dot || "",
      steps: res.steps || 0,
      engineLabel: res.engineLabel || "LMFlow-AI 本地引擎",
      ep: res.ep || "本地加速",
      postBackend: res.postBackend || "cpu",
      cacheHit: false,
      abiVersion: res.abiVersion,
    };
  }

  const modelId = params.model || ppl.defaults?.model || "modnet_q8";
  const modelSpec = AI_MODELS[modelId] || AI_MODELS.modnet_q8;
  const imageKey = computeImageSignature(rgbaCopy, width, height);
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
    dot: res.dot || "",
    steps: res.steps || 0,
    engineLabel: res.engineLabel || "LMFlow-AI 本地引擎",
    ep: res.ep || "本地加速",
    postBackend: res.postBackend || "cpu",
    cacheHit: Boolean(res.cacheHit),
    cachedModels: res.cachedModels || runtimeInfo.cachedModels,
    abiVersion: res.abiVersion,
  };
}
