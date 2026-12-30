#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PATH="${HOME}/.cargo/bin:${PATH}"

WASM_TARGET="wasm32-unknown-unknown"
WASM_BIN="target/${WASM_TARGET}/release/lamflow_studio_wasm.wasm"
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

WASM_SIMD_ENABLED=1
if [[ "${STUDIO_DISABLE_SIMD:-0}" == "1" ]]; then
  WASM_SIMD_ENABLED=0
fi

BUILD_RUSTFLAGS="${RUSTFLAGS:-}"
if [[ "$WASM_SIMD_ENABLED" == "1" ]]; then
  BUILD_RUSTFLAGS="${BUILD_RUSTFLAGS} -C target-feature=+simd128"
  echo "[studio-wasm] Building release wasm32 binary (opt-level=3 + simd128)..."
else
  echo "[studio-wasm] Building release wasm32 binary (scalar fallback)..."
fi
RUSTFLAGS="$BUILD_RUSTFLAGS" cargo build --manifest-path crates/studio-wasm/Cargo.toml --release --target "$WASM_TARGET"

mkdir -p "$OUT_WEB"
echo "[studio-wasm] Generating web ESM bindings -> $OUT_WEB"
"$WASM_BINDGEN" --target web --out-dir "$OUT_WEB" --out-name lamflow_studio_wasm "$WASM_BIN"

if [[ -n "$WASM_OPT" && "${STUDIO_SKIP_OPT:-0}" != "1" ]]; then
  OPT_ARGS=(
    -O3
    --enable-bulk-memory
    --enable-nontrapping-float-to-int
    --enable-sign-ext
    --enable-mutable-globals
  )
  if [[ "$WASM_SIMD_ENABLED" == "1" ]]; then
    OPT_ARGS+=(--enable-simd)
  fi
  echo "[studio-wasm] Running wasm-opt ${OPT_ARGS[0]} (simd=$WASM_SIMD_ENABLED)..."
  "$WASM_OPT" "${OPT_ARGS[@]}"     "$OUT_WEB/lamflow_studio_wasm_bg.wasm"     -o "$OUT_WEB/lamflow_studio_wasm_bg.wasm"
fi

RAW_SIZE="$(wc -c < "$OUT_WEB/lamflow_studio_wasm_bg.wasm")"
GZIP_SIZE="$(gzip -c "$OUT_WEB/lamflow_studio_wasm_bg.wasm" | wc -c)"
echo "[studio-wasm] Built $OUT_WEB/lamflow_studio_wasm_bg.wasm: ${RAW_SIZE} bytes raw, ${GZIP_SIZE} bytes gzipped"
