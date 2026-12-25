import { cpSync, existsSync, mkdirSync, rmSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const srcDir = resolve(root, "node_modules/onnxruntime-web/dist");
const outDir = resolve(root, "web/public/ort");

if (!existsSync(srcDir)) {
  console.error("[sync-ort] onnxruntime-web not installed at", srcDir);
  process.exit(1);
}

rmSync(outDir, { recursive: true, force: true });
mkdirSync(outDir, { recursive: true });

// Keep only the JSEP (WebGPU + WASM SIMD) and plain WASM SIMD runtime pairs.
// Single-threaded mode (numThreads = 1) needs zero COOP/COEP headers on GitHub Pages.
const wanted = [
  "ort-wasm-simd-threaded.jsep.mjs",
  "ort-wasm-simd-threaded.jsep.wasm",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
];

let copied = 0;
for (const file of wanted) {
  const from = resolve(srcDir, file);
  if (existsSync(from)) {
    cpSync(from, resolve(outDir, file));
    copied++;
  }
}

console.log(`[sync-ort] synced ${copied} ORT Web runtime file(s) -> web/public/ort/`);
