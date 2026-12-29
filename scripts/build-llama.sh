#!/usr/bin/env bash
# Build llama.cpp at the pinned commit with Metal for Apple Silicon.
set -euo pipefail
cd "$(dirname "$0")/.."
source config.env
SRC=vendor/llama.cpp
if [ ! -d "$SRC/.git" ]; then
  git init -q "$SRC"
  git -C "$SRC" remote add origin "$LLAMA_CPP_REPO"
fi
git -C "$SRC" fetch -q --depth 1 origin "$LLAMA_CPP_COMMIT"
git -C "$SRC" checkout -q --detach -f "$LLAMA_CPP_COMMIT"
git -C "$SRC" clean -qfd -e build
# Apply community performance patches (upstream PRs, see patches/README.md) in order.
shopt -s nullglob
for p in patches/series/*.patch; do
  git -C "$SRC" apply --whitespace=nowarn "$PWD/$p" || { echo "patch failed: $p"; exit 1; }
  echo "applied $(basename "$p")"
done
# shellcheck disable=SC2086
cmake -S "$SRC" -B "$SRC/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_BUILD_RPATH="@executable_path;@loader_path" \
  -DCMAKE_INSTALL_RPATH="@executable_path;@loader_path" \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
  -DGGML_NATIVE="${GGML_NATIVE:-ON}" -DGGML_ACCELERATE=ON -DGGML_BLAS=ON \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL="${LLAMA_OPENSSL:-OFF}" \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON \
  ${CMAKE_EXTRA_ARGS:-}
cmake --build "$SRC/build" -j "$(sysctl -n hw.ncpu)" --target llama-server llama-bench llama-cli
"$SRC/build/bin/llama-server" --version
