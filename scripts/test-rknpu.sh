#!/usr/bin/env bash
# Build and smoke-test the direct-DRM RK3588 NPU backend.
#
# Required:
#   MODEL=/path/to/model.gguf
#
# Optional:
#   BUILD=/path/to/build-rknpu
#   SAMPLE=/path/to/text   # also run llama-perplexity on this sample
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${MODEL:?set MODEL to a GGUF file}"
BUILD=${BUILD:-"$ROOT/build-rknpu"}

cmake -S "$ROOT" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_RKNPU2=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build "$BUILD" --target llama-bench -j"$(nproc)"

echo "== devices =="
LD_LIBRARY_PATH="$BUILD/bin" "$BUILD/bin/llama-bench" --list-devices

echo "== benchmark, pp128/tg64 =="
LD_LIBRARY_PATH="$BUILD/bin" taskset -c 4-7 "$BUILD/bin/llama-bench" \
  -m "$MODEL" \
  -p 128 -n 64 -r 3 -t 4

if [ -n "${SAMPLE:-}" ]; then
  cmake --build "$BUILD" --target llama-perplexity -j"$(nproc)"
  echo "== perplexity, 4 x 512 tokens =="
  LD_LIBRARY_PATH="$BUILD/bin" taskset -c 4-7 "$BUILD/bin/llama-perplexity" \
    -m "$MODEL" -f "$SAMPLE" \
    -c 512 -t 4 --chunks 4
fi
