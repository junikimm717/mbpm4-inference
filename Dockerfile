# syntax=docker/dockerfile:1.7
# Multi-stage Linux OCI inference image for the patched Qwen4-35B-A3B stack.
# Contains patched llama.cpp binaries (llama-server, llama-bench, llama-cli),
# built chat-agent web UI, scripts/, and config.env — NO model weights.
# Mount weights at runtime: -v /path/to/models:/app/models

# ── Stage 1: build patched llama.cpp ─────────────────────────────────────────
FROM ubuntu:24.04 AS llama-builder

ARG DEBIAN_FRONTEND=noninteractive
ARG CMAKE_EXTRA_ARGS=""

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      cmake \
      git \
      ninja-build \
      pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY config.env ./config.env
COPY patches/series ./patches/series

RUN set -eux; \
    . ./config.env; \
    mkdir -p /src/llama.cpp; \
    git init -q /src/llama.cpp; \
    git -C /src/llama.cpp remote add origin "$LLAMA_CPP_REPO"; \
    git -C /src/llama.cpp fetch -q --depth 1 origin "$LLAMA_CPP_COMMIT"; \
    git -C /src/llama.cpp checkout -q --detach -f "$LLAMA_CPP_COMMIT"; \
    for p in /src/patches/series/*.patch; do \
      git -C /src/llama.cpp apply --whitespace=nowarn "$p"; \
      echo "applied $(basename "$p")"; \
    done

RUN set -eux; \
    cmake -S /src/llama.cpp -B /src/llama.cpp/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_BUILD_RPATH='$ORIGIN' \
      -DCMAKE_INSTALL_RPATH='$ORIGIN' \
      -DGGML_NATIVE=OFF \
      -DLLAMA_CURL=OFF \
      -DLLAMA_OPENSSL=OFF \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_SERVER=ON \
      -DLLAMA_BUILD_TOOLS=ON \
      ${CMAKE_EXTRA_ARGS}; \
    cmake --build /src/llama.cpp/build -j "$(nproc)" \
      --target llama-server llama-bench llama-cli; \
    mkdir -p /out/bin; \
    cp -a /src/llama.cpp/build/bin/llama-server \
          /src/llama.cpp/build/bin/llama-bench \
          /src/llama.cpp/build/bin/llama-cli \
          /src/llama.cpp/build/bin/lib*.so* \
          /out/bin/; \
    /out/bin/llama-server --version

# ── Stage 2: build chat-agent frontend (server uses Node built-ins only) ─────
FROM node:22-slim AS ui-builder

WORKDIR /ui
COPY chat-agent/package.json chat-agent/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY chat-agent/index.html chat-agent/vite.config.js ./
COPY chat-agent/public ./public
COPY chat-agent/server ./server
COPY chat-agent/src ./src
RUN npm run build

# ── Stage 3: minimal runtime image ───────────────────────────────────────────
FROM ubuntu:24.04 AS runtime

ARG DEBIAN_FRONTEND=noninteractive
ARG VCS_REF=""
ARG BUILD_DATE=""

LABEL org.opencontainers.image.title="mbpm4-inference" \
      org.opencontainers.image.description="Patched llama.cpp (Qwen4-35B-A3B speculative stack) + chat-agent UI (no weights)" \
      org.opencontainers.image.source="https://github.com/junikimm717/mbpm4-inference" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.created="${BUILD_DATE}"

RUN apt-get update && apt-get install -y --no-install-recommends \
      bash \
      ca-certificates \
      curl \
      libgomp1 \
      libstdc++6 \
      python3 \
    && rm -rf /var/lib/apt/lists/*

# Copy Node 22 runtime binary from ui-builder (chat-agent server has zero npm runtime deps)
COPY --from=ui-builder /usr/local/bin/node /usr/local/bin/node

WORKDIR /app

COPY --from=llama-builder /out/bin /app/vendor/llama.cpp/build/bin
COPY config.env /app/config.env
COPY scripts/serve.sh scripts/gui.sh scripts/bench_spec_fixed.py scripts/docker-entrypoint.sh /app/scripts/
COPY chat-agent/package.json /app/chat-agent/package.json
COPY chat-agent/server /app/chat-agent/server
COPY chat-agent/public /app/chat-agent/public
COPY --from=ui-builder /ui/dist /app/chat-agent/dist

RUN chmod +x /app/scripts/*.sh && mkdir -p /app/models /app/chat-agent/sessions

ENV PATH="/app/vendor/llama.cpp/build/bin:${PATH}" \
    LD_LIBRARY_PATH="/app/vendor/llama.cpp/build/bin" \
    HOST="0.0.0.0" \
    PORT="8080" \
    GUI_PORT="8180" \
    PROFILE="fast" \
    START_GUI="1"

VOLUME ["/app/models"]
EXPOSE 8080 8180

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
  CMD curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null || exit 1

ENTRYPOINT ["/app/scripts/docker-entrypoint.sh"]
