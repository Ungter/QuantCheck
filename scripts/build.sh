#!/usr/bin/env bash
# Reproducible Linux/macOS build of the quant check tools.
#   - llama.cpp at the pinned commit (cloned into third_party/ if missing)
#   - our tools from the root CMakeLists.txt (qc_logits, llama_greedy)
#   - CUDA when nvcc is present on Linux (arch: $QUANTCHECK_CUDA_ARCH or native),
#     Metal on macOS, CPU otherwise; Release
# Idempotent: safe to re-run; incremental when build/ exists.
set -euo pipefail
cd "$(dirname "$0")/.."

LLAMA_COMMIT="e922afc6eaafefa3aafe1ef5a806643171b46841"
ARCH="${QUANTCHECK_CUDA_ARCH:-native}"

if [ ! -d third_party/llama.cpp/.git ]; then
    if [ -e third_party/llama.cpp ]; then
        echo "error: third_party/llama.cpp exists but is not a git checkout" >&2
        exit 1
    fi
    git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp
fi
HAVE_COMMIT="$(git -C third_party/llama.cpp rev-parse HEAD)"
if [ "$HAVE_COMMIT" != "$LLAMA_COMMIT" ]; then
    echo "third_party/llama.cpp at $HAVE_COMMIT, checking out pinned $LLAMA_COMMIT"
    git -C third_party/llama.cpp checkout --detach "$LLAMA_COMMIT"
fi

ARGS=(-S . -B build -DCMAKE_BUILD_TYPE=Release)
UNAME="$(uname -s)"
if [ "$UNAME" = "Darwin" ]; then
    ARGS+=(-DGGML_METAL=ON -DGGML_CUDA=OFF)
    KIND="Metal"
elif command -v nvcc >/dev/null 2>&1; then
    ARGS+=(-DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$ARCH")
    KIND="CUDA sm_$ARCH"
else
    ARGS+=(-DGGML_CUDA=OFF)
    KIND="CPU"
fi

# Bounded parallelism and only the targets quantcheck needs: an unbounded -j over all of
# llama.cpp's tools ran CI runners out of memory.
JOBS="${QUANTCHECK_BUILD_JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 2)}"
cmake "${ARGS[@]}"
cmake --build build --config Release --parallel "$JOBS" --target qc_logits llama_greedy llama-quantize

for bin in build/bin/qc_logits build/bin/llama_greedy; do
    if [ ! -x "$bin" ]; then
        echo "error: $bin missing after build" >&2
        exit 1
    fi
done
echo "Build OK: build/bin/qc_logits + build/bin/llama_greedy (llama.cpp $LLAMA_COMMIT, $KIND)"
