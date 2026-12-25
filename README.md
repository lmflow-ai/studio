# LMFlow Studio

Interactive preset dataflow pipeline studio powered by [LMFlow](https://github.com/lmflow-ai/lmflow), hosted on GitHub Pages.

- **Studio Gallery**: https://lmflow-ai.github.io/studio/
- **Direct shareable PPL routes** (HTTP 200 static entries with per-pipeline metadata):
  - Pixelate: https://lmflow-ai.github.io/studio/pixelate
  - Cartoonize: https://lmflow-ai.github.io/studio/cartoon
  - AI Matting: https://lmflow-ai.github.io/studio/matting
  - Hair-Level Silhouette: https://lmflow-ai.github.io/studio/silhouette
  - Video Silhouette (`lmflow bin` backend): https://lmflow-ai.github.io/studio/video-silhouette

## Architecture

Each built-in pipeline lives declaratively under `pipelines/<slug>/`:

```text
pipelines/
  <slug>/
    manifest.json   # UI controls, category, runtime capability, DAG metadata
    graph.yaml      # LMFlow Graph YAML (display + WASM + native lmflow CLI)
```

During `npm run build`, Vite discovers every `pipelines/<slug>/` folder automatically and emits:

- `dist/index.html` — Studio Gallery (`/studio/`)
- `dist/<slug>/index.html` — Direct shareable PPL page (`/studio/<slug>`) with customized `<title>` and Open Graph tags
- `dist/404.html` — Fallback entry for GitHub Pages

## Local Development

```bash
npm install
npm run dev
```

Then open:
- Gallery: http://localhost:5173/
- Direct PPL: http://localhost:5173/silhouette

## Production Build

```bash
npm run build
npm run preview
```

## License

Apache-2.0 — see [LICENSE](./LICENSE).
