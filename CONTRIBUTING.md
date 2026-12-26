# Contributing a Pipeline to LMFlow Studio

Welcome! LMFlow Studio is designed so anyone can contribute a new shareable dataflow pipeline in **under 3 minutes** with just two declarative files under `pipelines/<slug>/`.

Once merged, GitHub Actions automatically builds and publishes your pipeline as a first-class route at:

```text
https://lmflow-ai.github.io/studio/<your-slug>
```

---

## Quick Start (3 Steps)

### 1. Scaffold a new pipeline

```bash
# Image pipeline (runs 100% locally in browser WASM / WebGPU)
npm run new:ppl -- cyberpunk-ink --author "Your Name" --github your-handle

# Or a native video pipeline (runs via `lmflow studio` CLI)
npm run new:ppl -- video-lut --category video --author "Your Name" --github your-handle
```

This creates:
- `pipelines/<slug>/manifest.json` — Bilingual title/description, author attribution, UI controls, defaults, and DAG layout
- `pipelines/<slug>/graph.yaml` — Real LMFlow Graph YAML with `{{param}}` bindings

### 2. Compose your LMFlow Graph YAML

You can iterate interactively right inside the live Studio **YAML Playground** (bottom inspector -> **YAML** tab -> **Edit YAML** -> `Ctrl+Enter`), then paste the working graph into `pipelines/<slug>/graph.yaml`.

Available built-in browser kernels in `crates/studio-wasm`:
- **Pixelate & Retro**: `StudioDownsample`, `StudioPaletteQuantize`, `StudioNearestUpscale`
- **Cartoonize & Stylize**: `StudioEdgeSmooth`, `StudioCelPosterize`, `StudioRgbaToGray`, `StudioEdgeInk`, `StudioCartoonMerge`
- **Color, Route & Feedback**: `StudioImageAnalyze`, `StudioLowLightBoost`, `StudioAutoTone`, `StudioFilmGrade`, `StudioRouteJoin`, `StudioFeedbackEcho`
- **Enhancement**: `StudioDetailEnhance`
- **Matting / Depth / SR**: `StudioGuidedRefine`, `StudioMatteCompose`, `StudioBgImageCompose`, `StudioSilhouetteCompose`, `StudioDepthBokeh`

Need a brand-new Rust `lmflow::Kernel`? Add it under `crates/studio-wasm/src/`, register it in `crates/studio-wasm/src/lib.rs`, add a unit test, and add its name to `KNOWN_BROWSER_KERNELS` in `scripts/validate-pipelines.mjs`.

### 3. Validate and preview locally

```bash
# Validate manifest schema, DAG references, placeholders, and kernel names
npm run validate:ppls

# Start Vite dev server and test at http://localhost:5173/<your-slug>
npm run dev

# Full production check (Rust tests + WASM + Vite multi-route build)
cargo test && npm run build:full
```

---

## Pull Request Checklist

Every PR automatically runs `.github/workflows/validate-pr.yml`, which verifies:
- [ ] `npm run validate:ppls` passes with zero errors (against `schemas/pipeline-manifest.schema.json`)
- [ ] Bilingual metadata provided (`name` + `nameEn`, `summary` + `summaryEn`, control `label` + `labelEn`)
- [ ] `author: { name, github }` set so attribution displays on the Gallery card
- [ ] `cargo test` passes and `npm run build` cleanly emits `dist/<slug>/index.html`

---

## 中文贡献指南

想给 LMFlow Studio 新增一个可直链分享的预置算子管线（PPL），只需 3 步：

1. **脚手架一键生成**：
   ```bash
   npm run new:ppl -- my-filter --author "你的名字" --github your-github-id
   ```
2. **编排 `graph.yaml` 与控件**：可直接在网页底部 **YAML 演练场** 里实时编辑调试，确认效果后写入 `pipelines/<slug>/graph.yaml` 和 `manifest.json`（填写中英双语标签与作者署名）。
3. **本地校验并提 PR**：
   ```bash
   npm run validate:ppls && npm run build
   ```
   PR 提交后 GitHub Actions 会自动运行 Schema 校验、DAG 引用检查、占位符绑定校验、Rust 单元测试与静态路由构建，合入 `main` 后即自动发布上线！
