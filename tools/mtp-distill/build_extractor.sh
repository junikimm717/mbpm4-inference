#!/usr/bin/env bash
# Build teacher_extract against a built llama.cpp directory (macOS Metal or Linux CUDA).
# Usage:
#   ./build_extractor.sh [LLAMA_CPP_DIR] [OUT_BIN]
# Defaults:
#   LLAMA_CPP_DIR = <repo>/vendor/llama.cpp
#   OUT_BIN       = <this_dir>/teacher_extract
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
LLAMA_DIR="${1:-$REPO_ROOT/vendor/llama.cpp}"
OUT_BIN="${2:-$SCRIPT_DIR/teacher_extract}"

# Locate shared libraries (llama.cpp places them in build/bin on both macOS and Linux)
LIB_DIR=""
for cand in "$LLAMA_DIR/build/bin" "$LLAMA_DIR/build/src" "$LLAMA_DIR/build"; do
  if [ -f "$cand/libllama.dylib" ] || [ -f "$cand/libllama.so" ]; then
    LIB_DIR="$cand"
    break
  fi
done

if [ -z "$LIB_DIR" ]; then
  echo "ERROR: libllama.{dylib,so} not found under $LLAMA_DIR/build" >&2
  exit 1
fi

CXX="${CXX:-c++}"
EXTRA_FLAGS=()
if [ "$(uname -s)" = "Darwin" ]; then
  EXTRA_FLAGS+=(-Wl,-rpath,"$LIB_DIR")
else
  EXTRA_FLAGS+=(-Wl,-rpath,"$LIB_DIR" -lpthread)
fi

echo "[build_extractor] CXX=$CXX LLAMA_DIR=$LLAMA_DIR LIB_DIR=$LIB_DIR -> $OUT_BIN"
"$CXX" -std=c++17 -O3 -Wall -Wextra \
  -I"$LLAMA_DIR/include" \
  -I"$LLAMA_DIR/ggml/include" \
  "$SCRIPT_DIR/teacher_extract.cpp" \
  -L"$LIB_DIR" \
  -lllama -lggml -lggml-base \
  "${EXTRA_FLAGS[@]}" \
  -o "$OUT_BIN"

echo "[build_extractor] OK: $OUT_BIN"
