# CPU build of llama.cpp's server, run behind llama-swap for on-demand
# multi-model hot-swapping. GPU build is llm/Dockerfile.cuda.
FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    clang \
    cmake \
    git \
    ca-certificates \
    curl \
    libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
RUN git clone --depth 1 https://github.com/ggml-org/llama.cpp .
# clang, not gcc: gcc has a known always_inline/fp16-NEON incompatibility on arm64
# that fails ggml-cpu's build (https://github.com/ggml-org/llama.cpp build reports).
RUN CC=clang CXX=clang++ cmake -B build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build --config Release -j "$(nproc)"

RUN mkdir -p /app && cp build/bin/llama-server /app/llama-server

# llama-swap: a proxy that spawns/kills the llama-server process above per
# model on demand, so multiple ggufs in /models can be selected without
# keeping them all resident at once. Detected via uname rather than the
# buildkit-provided TARGETARCH build arg, which isn't reliably populated by
# every builder/frontend (observed empty with the classic builder).
ARG LLAMA_SWAP_VERSION=247
RUN set -eu; \
    case "$(uname -m)" in \
        x86_64) arch=amd64 ;; \
        aarch64|arm64) arch=arm64 ;; \
        *) echo "unsupported arch: $(uname -m)" >&2; exit 1 ;; \
    esac; \
    curl -fsSL "https://github.com/mostlygeek/llama-swap/releases/download/v${LLAMA_SWAP_VERSION}/llama-swap_${LLAMA_SWAP_VERSION}_linux_${arch}.tar.gz" \
      | tar -xz -C /app llama-swap

WORKDIR /app
EXPOSE 8080

ENTRYPOINT ["/app/llama-swap"]
