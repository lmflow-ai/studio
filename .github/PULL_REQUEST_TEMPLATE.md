## Summary

- Pipeline slug / change: `pipelines/<slug>/`
- Category: Image / Video / Studio UI / Runtime
- Author attribution (optional): `@your-github-handle`

## What does this pipeline / change do?

Describe the graph topology, kernels used, and expected visual or media output.

## Checklist

- [ ] `npm run validate:ppls` passes with 0 errors
- [ ] `STUDIO_BASE=/studio/ npm run build` succeeds cleanly
- [ ] (If touching Rust kernels) `cargo test --manifest-path crates/studio-wasm/Cargo.toml` passes
- [ ] Manifest includes both Chinese and English fields (`name`/`nameEn`, `summary`/`summaryEn`, control labels)
- [ ] No heavy ONNX weights or build artifacts committed to git

## Preview (optional)

Attach a Before/After collage exported from LMFlow Studio or a screenshot of the DAG / Timeline Profiler.
