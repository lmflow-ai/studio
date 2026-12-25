#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PATH="${HOME}/.cargo/bin:${PATH}"

WASM_TARGET="wasm32-unknown-unknown"
WASM_BIN="target/${WASM_TARGET}/release/lmflow_studio_wasm.wasm"
OUT_WEB="web/src/wasm-pkg"

find_tool() {
  local name="$1"
  if command -v "$name" >/dev/null 2>&1; then
    command -v "$name"
    return 0
  fi
  local found
  found="$(find "${HOME}/.cache/.wasm-pack" -type f -name "$name" 2>/dev/null | head -n 1 || true)"
  if [[ -n "$found" ]]; then
    echo "$found"
    return 0
  fi
  return 1
}

WASM_BINDGEN="$(find_tool wasm-bindgen || true)"
if [[ -z "$WASM_BINDGEN" ]]; then
  echo "error: wasm-bindgen CLI not found (install via 'cargo install wasm-bindgen-cli --version 0.2.126')" >&2
  exit 1
fi

WASM_OPT="$(find_tool wasm-opt || true)"

echo "[studio-wasm] Building release wasm32 binary..."
cargo build --manifest-path crates/studio-wasm/Cargo.toml --release --target "$WASM_TARGET"

mkdir -p "$OUT_WEB"
echo "[studio-wasm] Generating web ESM bindings -> $OUT_WEB"
"$WASM_BINDGEN" --target web --out-dir "$OUT_WEB" --out-name lmflow_studio_wasm "$WASM_BIN"

if [[ -n "$WASM_OPT" && "${STUDIO_SKIP_OPT:-0}" != "1" ]]; then
  echo "[studio-wasm] Running wasm-opt -Oz..."
  "$WASM_OPT" -Oz     --enable-bulk-memory     --enable-nontrapping-float-to-int     --enable-sign-ext     --enable-mutable-globals     "$OUT_WEB/lmflow_studio_wasm_bg.wasm"     -o "$OUT_WEB/lmflow_studio_wasm_bg.wasm"
fi

RAW_SIZE="$(wc -c < "$OUT_WEB/lmflow_studio_wasm_bg.wasm")"
GZIP_SIZE="$(gzip -c "$OUT_WEB/lmflow_studio_wasm_bg.wasm" | wc -c)"
echo "[studio-wasm] Built $OUT_WEB/lmflow_studio_wasm_bg.wasm: ${RAW_SIZE} bytes raw, ${GZIP_SIZE} bytes gzipped"
