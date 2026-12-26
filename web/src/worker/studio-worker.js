/**
 * LMFlow Studio Web Worker Runtime
 *
 * Runs genuine Rust `lmflow::Kernel` graphs compiled to WASM alongside
 * `onnxruntime-web` (WebGPU first for FP32, WASM SIMD fallback, single-threaded
 * with zero COOP/COEP headers) and Browser Cache API model persistence.
 */

import initWasm, {
  init_studio,
  run_rgba_graph,
  run_preprocess_graph,
  run_postprocess_graph,
} from "../wasm-pkg/lmflow_studio_wasm.js";
import wasmUrl from "../wasm-pkg/lmflow_studio_wasm_bg.wasm?url";
import { AI_MODELS, computeModelInputDims } from "../models.js";
import { WebGpuStudioEngine } from "./webgpu-kernels.js";

const MODEL_CACHE_NAME = "lmflow-studio-models-v1";
const MAX_MATTE_CACHE_ENTRIES = 4;

let wasmReadyPromise = null;
let studioMeta = null;
let ortModulePromise = null;
let webgpuMode = "auto";
const webgpuEngine = new WebGpuStudioEngine();

/** @type {Map<string, { session: any, ep: string, inputName: string, outputName: string }>} */
const sessionCache = new Map();
/** @type {Map<string, Promise<{ session: any, ep: string, inputName: string, outputName: string }>>} */
const sessionLoading = new Map();
/** @type {Map<string, { matte: Float32Array, matteW: number, matteH: number, preMs: number, onnxMs: number, ep: string, inputDims: [number, number] }>} */
const matteCache = new Map();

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
      // Keep wasmPaths unset so ort.webgpu.bundle.min.mjs uses its inlined JS glue
      // and Vite's single hashed ort-wasm-simd-threaded.asyncify-*.wasm asset.
      ort.env.logLevel = "error";
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      return ort;
    })();
  }
  return ortModulePromise;
}

function getMirrorUrls(repoPath) {
  const hf = `https://huggingface.co/${repoPath}`;
  const mirror = `https://hf-mirror.com/${repoPath}`;
  const lang = (self.navigator?.language || "").toLowerCase();
  if (lang.startsWith("zh")) {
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

async function fetchModelWithProgress(modelSpec, onProgress) {
  // 1. Check Cache API first
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(modelCacheKey(modelSpec.id));
      if (cached) {
        onProgress({
          stage: `从浏览器本地缓存载入 ${modelSpec.label}…`,
          download: { percent: 100, loadedBytes: modelSpec.bytes, totalBytes: modelSpec.bytes, cached: true },
        });
        return new Uint8Array(await cached.arrayBuffer());
      }
    } catch {
      // Cache API might be unavailable in private contexts; continue to network
    }
  }

  // 2. Fetch from mirror list with automatic fallback + streaming progress
  const mirrors = getMirrorUrls(modelSpec.repoPath);
  const errors = [];

  for (const m of mirrors) {
    const controller = new AbortController();
    const connectTimeout = setTimeout(() => controller.abort(new Error("connect timeout")), 15000);
    try {
      onProgress({
        stage: `正在连接 ${m.label} 下载 ${modelSpec.label} (${modelSpec.size})…`,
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
              stage: `正在下载 ${modelSpec.label} · ${pct}% (${loadedMB} / ${totalMB} MB · ${m.label})`,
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

      // Persist in Cache API so future visits load offline in <50ms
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
          // Ignore quota errors; keep running in memory
        }
      }

      onProgress({
        stage: `${modelSpec.label} 下载完成，正在编译推理会话…`,
        download: { percent: 100, loadedBytes: bytes.byteLength, totalBytes: bytes.byteLength, mirror: m.label },
      });
      return bytes;
    } catch (err) {
      clearTimeout(connectTimeout);
      errors.push(`${m.label}: ${err?.message || err}`);
    }
  }

  throw new Error(`无法下载模型 ${modelSpec.label}（${errors.join("；")}）`);
}

async function canUseWebGpu() {
  try {
    const res = await webgpuEngine.init(webgpuMode);
    return Boolean(res?.available);
  } catch {
    return false;
  }
}

async function getOrCreateSession(modelId, onProgress) {
  if (sessionCache.has(modelId)) {
    return sessionCache.get(modelId);
  }
  if (sessionLoading.has(modelId)) {
    return sessionLoading.get(modelId);
  }

  const modelSpec = AI_MODELS[modelId] || AI_MODELS.modnet_q8;
  const task = (async () => {
    const [ort, modelBytes] = await Promise.all([
      ensureOrt(),
      fetchModelWithProgress(modelSpec, onProgress),
    ]);

    const gpuReady = await canUseWebGpu();
    const tryGpu = Boolean(modelSpec.preferWebGpu) && gpuReady && (!modelSpec.requiresShaderF16 || webgpuEngine.hasF16);
    let session = null;
    let ep = "本地加速";

    if (tryGpu) {
      try {
        onProgress({ stage: `正在准备硬件加速模型 (${modelSpec.label})…` });
        session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "all",
        });
        ep = "硬件加速";
      } catch (gpuErr) {
        console.warn("[studio-worker] WebGPU session init failed, falling back to CPU:", gpuErr);
      }
    }

    if (!session) {
      onProgress({ stage: `正在准备本地模型 (${modelSpec.label})…` });
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      ep = "本地加速";
    }

    const entry = {
      session,
      ep,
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

function setMatteCache(key, value) {
  if (matteCache.has(key)) {
    matteCache.delete(key);
  }
  matteCache.set(key, value);
  while (matteCache.size > MAX_MATTE_CACHE_ENTRIES) {
    const oldest = matteCache.keys().next().value;
    matteCache.delete(oldest);
  }
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  const { id, type } = msg;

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

    if (type === "clear_model_cache") {
      sessionCache.clear();
      matteCache.clear();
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

      self.postMessage({
        id,
        progress: true,
        stage: tryGpuCartoon
          ? "正在通过 LMFlow-AI 硬件加速处理图像…"
          : "正在通过 LMFlow-AI 引擎处理图像…",
      });

      if (tryGpuCartoon) {
        try {
          const gpuRes = await webgpuEngine.runCartoon(
            rgba,
            msg.width,
            msg.height,
            msg.params || {},
            msg.imageKey || null
          );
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
                dot: "",
                steps: gpuRes.steps,
                engineLabel: "LMFlow-AI · 硬件加速",
                ep: "硬件加速",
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

      const res = run_rgba_graph(msg.yaml, rgba, msg.width, msg.height);
      const outRgba = new Uint8Array(res.rgba);
      const { stats, timings } = parseNodeStats(res.nodeStatsJson);

      self.postMessage(
        {
          id,
          ok: true,
          result: {
            rgbaBuffer: outRgba.buffer,
            width: res.width,
            height: res.height,
            timings,
            nodeStats: stats,
            dot: res.dot,
            steps: res.steps,
            engineLabel: "LMFlow-AI · 本地就绪",
            ep: "本地加速",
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
      const cacheKey = `${msg.imageKey}::${modelId}`;

      let cachedMatte = matteCache.get(cacheKey);
      let cacheHit = Boolean(cachedMatte);

      if (!cachedMatte) {
        // Stage 1: LMFlow Rust WASM preprocess (StudioResizeNormalize)
        const dims = computeModelInputDims(modelSpec, msg.width, msg.height);
        self.postMessage({
          id,
          progress: true,
          nodeId: "pre",
          done: false,
          stage: `Stage 1/3 · LMFlow-AI 图像预处理 (${dims.width}×${dims.height})…`,
        });

        const preYaml = buildPreprocessYaml(modelSpec, dims.width, dims.height);
        const preRes = run_preprocess_graph(preYaml, rgba, msg.width, msg.height);
        const preParsed = parseNodeStats(preRes.nodeStatsJson);
        const preMs = preParsed.timings.pre ?? 0.5;
        const inputTensorData = new Float32Array(preRes.tensor);
        const inputShape = Array.from(preRes.shape);

        self.postMessage({
          id,
          progress: true,
          nodeId: "pre",
          done: true,
          ms: preMs,
          stage: `Stage 2/3 · 准备 ${modelSpec.label} 抠像模型…`,
        });

        // Stage 2: AI matting inference (WebGPU when supported, automatic CPU fallback)
        self.postMessage({
          id,
          progress: true,
          nodeId: "onnx",
          done: false,
          stage: `Stage 2/3 · 加载 ${modelSpec.label}…`,
        });

        let sessEntry = await getOrCreateSession(modelId, (evt) => {
          self.postMessage({
            id,
            progress: true,
            nodeId: "onnx",
            done: false,
            ...evt,
          });
        });

        self.postMessage({
          id,
          progress: true,
          nodeId: "onnx",
          done: false,
          stage: `Stage 2/3 · 正在运行 ${modelSpec.label} 抠像推理 (${sessEntry.ep})…`,
        });

        const ort = await ensureOrt();
        let t0 = performance.now();
        let inputTensor = new ort.Tensor("float32", inputTensorData, inputShape);
        let outputs;
        try {
          outputs = await sessEntry.session.run({ [sessEntry.inputName]: inputTensor });
        } catch (runErr) {
          if (sessEntry.ep === "硬件加速") {
            console.warn("[studio-worker] WebGPU model run failed, falling back to CPU:", runErr);
            inputTensor.dispose?.();
            sessionCache.delete(modelId);
            const modelBytes = await fetchModelWithProgress(modelSpec, () => {});
            const cpuSession = await ort.InferenceSession.create(modelBytes, {
              executionProviders: ["wasm"],
              graphOptimizationLevel: "all",
            });
            sessEntry = {
              session: cpuSession,
              ep: "本地加速",
              inputName: cpuSession.inputNames[0],
              outputName: cpuSession.outputNames[0],
            };
            sessionCache.set(modelId, sessEntry);
            t0 = performance.now();
            inputTensor = new ort.Tensor("float32", inputTensorData, inputShape);
            outputs = await sessEntry.session.run({ [sessEntry.inputName]: inputTensor });
          } else {
            inputTensor.dispose?.();
            throw runErr;
          }
        }
        const outTensor = outputs[sessEntry.outputName];
        const rawData =
          typeof outTensor.getData === "function" ? await outTensor.getData() : outTensor.data;
        const matte = new Float32Array(rawData.length);
        matte.set(rawData);

        const outDims = outTensor.dims || [];
        let matteH = dims.height;
        let matteW = dims.width;
        if (outDims.length === 4) {
          matteH = outDims[2];
          matteW = outDims[3];
        } else if (outDims.length === 3) {
          matteH = outDims[1];
          matteW = outDims[2];
        } else if (outDims.length === 2) {
          matteH = outDims[0];
          matteW = outDims[1];
        }

        inputTensor.dispose?.();
        outTensor.dispose?.();

        let matteMinMax = null;
        if (modelSpec.autoNormalize) {
          let mn = Infinity;
          let mx = -Infinity;
          const plane = Math.min(matte.length, matteW * matteH);
          for (let i = 0; i < plane; i++) {
            const v = matte[i];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
          }
          const minV = Number.isFinite(mn) ? mn : 0.0;
          const maxV = Number.isFinite(mx) ? mx : 1.0;
          matteMinMax = { min: minV, invSpan: 1.0 / Math.max(maxV - minV, 1e-6) };
        }

        const onnxMs = Math.max(0.1, Number((performance.now() - t0).toFixed(2)));
        cachedMatte = {
          matte,
          matteW,
          matteH,
          matteMinMax,
          preMs,
          onnxMs,
          ep: sessEntry.ep,
          inputDims: [dims.width, dims.height],
        };
        setMatteCache(cacheKey, cachedMatte);

        self.postMessage({
          id,
          progress: true,
          nodeId: "onnx",
          done: true,
          ms: onnxMs,
          ep: sessEntry.ep,
          stage: `Stage 3/3 · LMFlow-AI 发丝边缘精修与合成…`,
        });
      } else {
        self.postMessage({
          id,
          progress: true,
          nodeId: "refine",
          done: false,
          stage: `复用 AI 抠像蒙版缓存 · LMFlow-AI 实时精修合成…`,
        });
      }

      // Stage 3: Postprocess (WebGPU compute when available, automatic Rust WASM CPU fallback)
      let outRgba = null;
      let outAlpha = null;
      let postParsed = null;
      let postDot = "";
      let postSteps = 3;
      let postW = msg.width;
      let postH = msg.height;
      let postBackend = "cpu";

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
              imageKey: msg.imageKey,
              matteCacheKey: cacheKey,
              autoNormalize: Boolean(modelSpec.autoNormalize),
              matteMinMax: cachedMatte.matteMinMax,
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
        const postRes = run_postprocess_graph(
          msg.postYaml,
          rgba,
          msg.width,
          msg.height,
          cachedMatte.matte,
          cachedMatte.matteW,
          cachedMatte.matteH
        );
        outRgba = new Uint8Array(postRes.rgba);
        outAlpha = postRes.alpha ? new Uint8Array(postRes.alpha) : null;
        postParsed = parseNodeStats(postRes.nodeStatsJson);
        postDot = postRes.dot;
        postSteps = postRes.steps;
        postW = postRes.width;
        postH = postRes.height;
      }

      const cachedModels = await listCachedModelIds();
      const timings = {
        pre: cacheHit ? 0 : cachedMatte.preMs,
        onnx: cacheHit ? 0 : cachedMatte.onnxMs,
        ...postParsed.timings,
      };
      const effectiveEp =
        postBackend === "webgpu" || cachedMatte.ep === "硬件加速" ? "硬件加速" : cachedMatte.ep;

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

    throw new Error(`Unknown worker message type: ${type}`);
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: err?.message || String(err),
    });
  }
};
