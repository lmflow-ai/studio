<div align="center">

# LMFlow Studio

**Interactive, zero-server dataflow media studio powered by [LMFlow](https://github.com/lmflow-ai/lmflow) — run real Rust WASM + WebGPU compute + ONNX AI pipelines directly in your browser, or pair seamlessly with your native `lmflow studio` engine.**

[![Live Demo](https://img.shields.io/badge/Live%20Studio-GitHub%20Pages-6366f1?style=for-the-badge)](https://lmflow-ai.github.io/studio/)
[![LMFlow Core](https://img.shields.io/badge/Powered%20by-LMFlow%20v0.10+-22d3ee?style=for-the-badge)](https://github.com/lmflow-ai/lmflow)
[![License](https://img.shields.io/badge/License-Apache--2.0-10b981?style=for-the-badge)](./LICENSE)

**[Try Live Studio](https://lmflow-ai.github.io/studio/) · [中文说明](#中文说明)**

</div>

---

## Highlights

- **Zero Backend, 100% Local Privacy** — Every image pipeline executes directly inside your browser via a Web Worker running real **LMFlow Core (Rust WASM)** + **WebGPU Compute Shaders** + **ONNX Runtime Web**. Your images never leave your device.
- **8 Shareable Preset Pipelines (Direct HTTP 200 URLs)** — Each pipeline lives declaratively under `pipelines/<slug>/` (`manifest.json` + `graph.yaml`) and compiles to its own shareable route with URL-encoded parameter presets.
- **Live Webcam WebGPU Mode** — Stream your camera in real time through Pixelate, Cartoonize, AI Matting, Hair-Level Silhouette, or Depth Bokeh with drop-oldest backpressure and live FPS / latency / dropped-frame telemetry.
- **Click-to-Refocus Depth Bokeh** — Powered by **Depth Anything V2 Small**, click anywhere on the image to sample the monocular depth map and refocus shallow depth-of-field bokeh in **< 15 ms** on WebGPU.
- **4× AI Super-Resolution** — Overlap-feathered tiled **ClearReality 4×** (1.8 MB) and **Real-ESRGAN x4v3** (4.6 MB) paired with LMFlow Rust unsharp detail enhancement.
- **Waterfall Timeline Profiler & Chrome Trace Export** — Inspect per-node Gantt spans (GPU / AI / CPU / Cache) and bottleneck attribution in the bottom inspector, or pull real native Chrome Trace JSON directly from `lmflow studio` (`/v1/jobs/:id/trace`) and export `.json` for **Perfetto / `chrome://tracing`**.
- **Native Engine Bridge (`lmflow studio --open`)** — Pair the web Studio with your local or remote `lmflow` CLI over HTTP + SSE + HTTP 206 streaming to run full native C++ FFmpeg video pipelines.
- **Bilingual UI (English / 中文)** — Automatic browser language detection with instant top-bar switching.

---

## Live Preset Pipelines

| Pipeline | Direct Link | Highlights | Runtime |
| --- | --- | --- | --- |
| **Depth Bokeh** | [/studio/depth-bokeh](https://lmflow-ai.github.io/studio/depth-bokeh) | Depth Anything V2 + Click-to-Refocus + WebGPU 3-ring specular bokeh + Turbo Depth Map | Browser AI + WebGPU |
| **4× Super-Resolution** | [/studio/super-res](https://lmflow-ai.github.io/studio/super-res) | Tiled ClearReality 4× (1.8 MB) / Real-ESRGAN x4v3 (4.6 MB) + Rust detail sharpen | Browser AI + WASM |
| **Hair-Level Silhouette** | [/studio/silhouette](https://lmflow-ai.github.io/studio/silhouette) | MODNet / RMBG-1.4 + WebGPU Guided Filter hair alpha + gallery backdrops + Webcam | Browser AI + WebGPU |
| **AI Portrait Matting** | [/studio/matting](https://lmflow-ai.github.io/studio/matting) | MODNet INT8 / FP16 / FP32 / RMBG-1.4 + color decontamination + bokeh / transparent PNG | Browser AI + WebGPU |
| **Cartoonize DAG** | [/studio/cartoon](https://lmflow-ai.github.io/studio/cartoon) | 5-node branch-and-merge bilateral + cel shading + Sobel ink DAG (WebGPU accelerated) | Browser WebGPU / WASM |
| **Pixelate & Dither** | [/studio/pixelate](https://lmflow-ai.github.io/studio/pixelate) | Median-Cut + 6 retro palettes (GameBoy / PICO-8 / Cyberpunk / Warm) + Bayer 4×4 | Browser WASM |
| **Video Transcode** | [/studio/video-transcode](https://lmflow-ai.github.io/studio/video-transcode) | Native C++ FFmpeg `VideoFileRead → VideoDecode → VideoEncode → VideoFileWrite` | `lmflow studio` CLI |
| **Video Silhouette** | [/studio/video-silhouette](https://lmflow-ai.github.io/studio/video-silhouette) | Native multi-stage video matting & hair-level silhouette pipeline | `lmflow studio` CLI |

---

## Pair with Native `lmflow studio`

Unlock native C++ FFmpeg video pipelines, custom out-of-tree plugins, and full native Chrome Trace profiling directly from the browser UI:

```bash
# Requires lmflow >= v0.10 (with `lmflow studio` merged in PR #648)
lmflow studio --open
```

The CLI prints a one-click pairing URL (`https://lmflow-ai.github.io/studio/#engine=http://127.0.0.1:8787&token=...`), automatically scrubs the token from the address bar, and streams job logs (SSE), Chrome traces (`/v1/jobs/:id/trace`), and HTTP 206 MP4 playback directly into the Studio workbench.

---

## Runtime Architecture

- **Pure-Rust LMFlow Core in WASM** (`crates/studio-wasm`, ~424 KB gzipped): links upstream `lmflow` Core ABI v6 with **18 compiled `lmflow::Kernel` implementations** across pixelation, cartoonization, matting, hair silhouette, depth bokeh, and 4× super-resolution.
- **WebGPU Compute Shaders** (`web/src/worker/webgpu-kernels.js`): accelerates 5-node Cartoon DAG, Matting & Silhouette Guided Filter / Bokeh composition, and 3-ring specular Depth Bokeh on GPU with bit-accurate CPU fallback.
- **Web Worker Isolation** (`web/src/worker/studio-worker.js`): runs LMFlow graph scheduling, WebGPU shaders, and ONNX inference off the main thread with zero-copy `ArrayBuffer` transfers and cached intermediate AI mattes / depth maps for instant slider & click-to-refocus feedback.
- **Lazy On-Demand AI Model Cache** (Cache API `lmflow-studio-models-v1`): streams models on first click with automatic `huggingface.co` / `hf-mirror.com` mirror fallback and zero COOP/COEP header requirements on GitHub Pages.

---

## Add a New Preset Pipeline

Every preset pipeline is self-contained under `pipelines/<slug>/`:

```text
pipelines/
  <slug>/
    manifest.json   # Bilingual UI metadata, controls, DAG layout, webcam/mask flags
    graph.yaml      # Real LMFlow Graph YAML executed by WASM or native `lmflow` CLI
```

Running `npm run build` automatically discovers every `pipelines/<slug>/` directory and emits:
- `dist/index.html` — Studio Gallery (`/studio/`)
- `dist/<slug>/index.html` — Direct HTTP 200 entry (`/studio/<slug>`) with per-pipeline `<title>` & Open Graph tags
- `dist/404.html` — GitHub Pages fallback entry

---

## Local Development

Prerequisites: Rust (`wasm32-unknown-unknown`), `wasm-bindgen-cli` (`0.2.126`), Node.js 22+.

```bash
npm install
npm run build:wasm
npm run dev
```

Run tests and production build:

```bash
cargo test
npm run build:full
npm run preview
```

---

## 中文说明

**LMFlow Studio** 是基于 [LMFlow](https://github.com/lmflow-ai/lmflow) 构建的零后端在线数据流媒体工作台：

- **纯本地浏览器推理**：内置 18 个 Rust `lmflow::Kernel`、WebGPU Compute Shader 加速与按需缓存 AI 模型（支持 `hf-mirror.com` / `huggingface.co` 自动回退），图片与摄像头画面完全留在本地设备。
- **8 个可直链分享的预置 PPL**：包含 **AI 深度景深（点击对焦）**、**4× AI 超分辨率**、**发丝级剪影**、**AI 人像抠像**、**分支合流卡通化**、**像素画抖动**，以及对接本机 `lmflow studio` 引擎的 **视频转码 / 视频剪影**。
- **实时摄像头与瀑布流 Profiler**：支持实时摄像头预览（丢旧帧背压 + FPS/耗时监控），底部 Inspector 提供 DAG 拓扑、**Timeline 瀑布流性能分析（支持导出 Perfetto / Chrome Trace JSON）** 与实时 YAML 预览。
- **一键配对本机引擎**：终端执行 `lmflow studio --open` 即可从浏览器直连本机 C++ FFmpeg 插件跑视频管线并拉取真实原生 Trace。

## License

Apache-2.0 — see [LICENSE](./LICENSE).
