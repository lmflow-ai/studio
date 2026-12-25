# LMFlow Studio

Interactive preset dataflow pipeline studio powered by real [LMFlow](https://github.com/lmflow-ai/lmflow) Rust WASM kernels and ONNX Runtime Web, hosted on GitHub Pages.

- **Studio Gallery**: https://lmflow-ai.github.io/studio/
- **Direct shareable PPL routes** (HTTP 200 static entries with per-pipeline metadata):
  - Pixelate (3-node Rust LMFlow WASM DAG): https://lmflow-ai.github.io/studio/pixelate
  - Cartoonize (5-node branch-and-merge Rust LMFlow WASM DAG): https://lmflow-ai.github.io/studio/cartoon
  - AI Matting (LMFlow WASM + ONNX MODNet / RMBG-1.4 + GuidedFilter): https://lmflow-ai.github.io/studio/matting
  - Hair-Level Silhouette (shared AI matting + GuidedFilter + Silhouette): https://lmflow-ai.github.io/studio/silhouette
  - Video Silhouette (native `lmflow` CLI YAML preview): https://lmflow-ai.github.io/studio/video-silhouette

## Runtime Architecture

- **Pure-Rust LMFlow Core in WASM** (`crates/studio-wasm`, ~415 KB gzipped): links `lmflow` Core ABI v6 with 13 compiled `lmflow::Kernel` implementations (`StudioDownsample`, `StudioPaletteQuantize`, `StudioNearestUpscale`, `StudioEdgeSmooth`, `StudioCelPosterize`, `StudioRgbaToGray`, `StudioEdgeInk`, `StudioCartoonMerge`, `StudioResizeNormalize`, `StudioMatteUpsample`, `StudioGuidedRefine`, `StudioMatteCompose`, `StudioSilhouetteCompose`).
- **Web Worker Isolation** (`web/src/worker/studio-worker.js`): runs LMFlow graph scheduling + ONNX inference off the UI thread with zero-copy `ArrayBuffer` transfer.
- **Lazy ONNX Runtime Web** (`onnxruntime-web/webgpu`): loaded only when an AI pipeline runs; automatically prefers WebGPU and falls back to single-threaded WASM SIMD (no COOP/COEP headers required on GitHub Pages).
- **On-Demand Model Cache** (Cache API `lmflow-studio-models-v1`): streams MODNet INT8 (~6.6 MB), MODNet FP32 (~25.9 MB), or RMBG-1.4 INT8 (~44.4 MB) on first click with `hf-mirror.com` / `huggingface.co` fallback and persistent browser caching.
- **Instant Stage 3 Slider Editing**: the last 4 AI mattes stay cached in Worker memory so tweaking Guided Filter radius, feathering, backdrop, or silhouette tint re-runs only the Rust LMFlow postprocess DAG in milliseconds.

## Declarative Pipelines

Each preset pipeline lives under `pipelines/<slug>/`:

```text
pipelines/
  <slug>/
    manifest.json   # UI controls, category, runtime metadata, DAG layout
    graph.yaml      # Real LMFlow Graph YAML (executed directly in WASM)
```

During `npm run build`, Vite discovers every `pipelines/<slug>/` folder automatically and emits:

- `dist/index.html` — Studio Gallery (`/studio/`)
- `dist/<slug>/index.html` — Direct shareable PPL page (`/studio/<slug>`) with customized `<title>` and Open Graph tags
- `dist/404.html` — Fallback entry for GitHub Pages

## Local Development

Prerequisites: Rust (`wasm32-unknown-unknown` target), `wasm-bindgen-cli` (`0.2.126`), Node.js 22+.

```bash
npm install
npm run build:wasm
npm run dev
```

Then open:
- Gallery: http://localhost:5173/
- Direct PPL: http://localhost:5173/silhouette

## Production Build

```bash
cargo test
npm run build:full
npm run preview
```

## License

Apache-2.0 — see [LICENSE](./LICENSE).
