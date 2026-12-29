#!/usr/bin/env bash
# Package a self-contained, weight-free macOS Apple Silicon (arm64) Metal bundle:
#   - Patched llama.cpp binaries (llama-server, llama-bench, llama-cli + dylibs, relocatable rpath)
#   - Prebuilt chat-agent web UI (Node server + Vite dist, zero node_modules needed)
#   - scripts/ (serve.sh, gui.sh, download.sh, download-drafts.sh, bench_spec_fixed.py) + config.env
#   - NO model weights (.gguf excluded & asserted absent)
#
# Outputs under dist/ (or OUT_DIR):
#   mbpm4-inference-macos-arm64-<VERSION>.tar.gz
#   mbpm4-inference-macos-arm64-<VERSION>.dmg   (when hdiutil is available)
#   SHA256SUMS.txt
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

VERSION="${VERSION:-$(git rev-parse --short HEAD 2>/dev/null || echo dev)}"
OUT_DIR="${OUT_DIR:-$ROOT/dist}"
NAME="mbpm4-inference-macos-arm64-${VERSION}"
STAGE="$OUT_DIR/$NAME"
BIN_SRC="$ROOT/vendor/llama.cpp/build/bin"

if [[ ! -x "$BIN_SRC/llama-server" ]]; then
  echo "ERROR: $BIN_SRC/llama-server not found. Run ./scripts/build-llama.sh first." >&2
  exit 1
fi
if [[ ! -f "$ROOT/chat-agent/dist/index.html" ]]; then
  echo "ERROR: chat-agent/dist/index.html not found. Run npm --prefix chat-agent run build first." >&2
  exit 1
fi

rm -rf "$STAGE"
mkdir -p "$STAGE/vendor/llama.cpp/build/bin" \
         "$STAGE/chat-agent/sessions" \
         "$STAGE/scripts" \
         "$STAGE/models" \
         "$STAGE/patches"

# 1. Patched llama.cpp Metal binaries + shared dylibs
cp -a "$BIN_SRC/llama-server" \
      "$BIN_SRC/llama-bench" \
      "$BIN_SRC/llama-cli" \
      "$BIN_SRC"/lib*.dylib \
      "$STAGE/vendor/llama.cpp/build/bin/"

# Strip any absolute build-machine LC_RPATHs and ensure @executable_path / @loader_path
STAGE_BIN="$STAGE/vendor/llama.cpp/build/bin"
for f in "$STAGE_BIN/llama-server" "$STAGE_BIN/llama-bench" "$STAGE_BIN/llama-cli" "$STAGE_BIN"/lib*.dylib; do
  [[ -L "$f" ]] && continue
  # Remove any absolute rpaths pointing to the build directory
  while IFS= read -r rp; do
    if [[ "$rp" == /* ]]; then
      install_name_tool -delete_rpath "$rp" "$f" 2>/dev/null || true
    fi
  done < <(otool -l "$f" | awk '/cmd LC_RPATH/{getline; getline; print $2}')
  # Ensure relative rpaths exist
  if ! otool -l "$f" | grep -q '@executable_path'; then
    install_name_tool -add_rpath '@executable_path' "$f" 2>/dev/null || true
  fi
  if ! otool -l "$f" | grep -q '@loader_path'; then
    install_name_tool -add_rpath '@loader_path' "$f" 2>/dev/null || true
  fi
  # Re-sign ad-hoc on Apple Silicon after install_name_tool edits
  codesign --force --sign - "$f" >/dev/null 2>&1 || true
done

# Verify relocatable execution and zero third-party Homebrew dylib links when LLAMA_OPENSSL=OFF
"$STAGE_BIN/llama-server" --version
if otool -L "$STAGE_BIN/llama-server" | grep -q "/opt/homebrew/"; then
  echo "WARN: llama-server links against Homebrew dylibs (rebuild with LLAMA_OPENSSL=OFF for zero-dep portability):" >&2
  otool -L "$STAGE_BIN/llama-server" | grep "/opt/homebrew/" >&2
fi

# 2. Prebuilt chat-agent web UI (server uses Node built-ins only; no node_modules needed)
cp -a "$ROOT/chat-agent/package.json" "$STAGE/chat-agent/"
cp -a "$ROOT/chat-agent/server" "$STAGE/chat-agent/"
cp -a "$ROOT/chat-agent/public" "$STAGE/chat-agent/"
cp -a "$ROOT/chat-agent/dist" "$STAGE/chat-agent/"

# 3. Runtime scripts, config, and quick-start docs
cp -a "$ROOT/config.env" "$STAGE/"
cp -a "$ROOT/scripts/serve.sh" \
      "$ROOT/scripts/gui.sh" \
      "$ROOT/scripts/download.sh" \
      "$ROOT/scripts/download-drafts.sh" \
      "$ROOT/scripts/bench_spec_fixed.py" \
      "$STAGE/scripts/"
chmod +x "$STAGE/scripts/"*.sh
cp -a "$ROOT/README.md" "$STAGE/"
cp -a "$ROOT/patches/README.md" "$STAGE/patches/"

cat > "$STAGE/QUICKSTART.txt" <<'EOF'
mbpm4-inference (macOS Apple Silicon Metal bundle — no weights included)
========================================================================

1. Place or download model weights into ./models/ (see config.env):
     ./scripts/download-drafts.sh
     ./scripts/download.sh
   (or symlink an existing models/ folder: ln -s /path/to/models ./models)

2. Start the Metal inference server (:8080):
     ./scripts/serve.sh                  # Agent / thinking profile
     PROFILE=translate ./scripts/serve.sh # Low-latency translation profile

3. Start the web UI (:8180, requires Node.js >= 20):
     ./scripts/gui.sh
EOF

# Safety check: guarantee zero .gguf weight files slipped into the bundle
if find "$STAGE" -name '*.gguf' | grep -q .; then
  echo "ERROR: .gguf weights found inside staging directory!" >&2
  exit 1
fi

# 4. Archive (.tar.gz + optional .dmg) and SHA-256 checksums
TAR_PATH="$OUT_DIR/${NAME}.tar.gz"
DMG_PATH="$OUT_DIR/${NAME}.dmg"
rm -f "$TAR_PATH" "$DMG_PATH"

tar -C "$OUT_DIR" -czf "$TAR_PATH" "$NAME"
echo "Created $TAR_PATH ($(du -h "$TAR_PATH" | awk '{print $1}'))"

if [[ "${SKIP_DMG:-0}" != "1" ]] && command -v hdiutil >/dev/null 2>&1; then
  hdiutil create -volname "$NAME" -srcfolder "$STAGE" -ov -format UDZO "$DMG_PATH" >/dev/null
  echo "Created $DMG_PATH ($(du -h "$DMG_PATH" | awk '{print $1}'))"
fi

(
  cd "$OUT_DIR"
  FILES=("${NAME}.tar.gz")
  [[ -f "${NAME}.dmg" ]] && FILES+=("${NAME}.dmg")
  shasum -a 256 "${FILES[@]}" > SHA256SUMS.txt
)
cat "$OUT_DIR/SHA256SUMS.txt"
