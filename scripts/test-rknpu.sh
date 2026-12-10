#!/usr/bin/env bash
# Build and smoke-test the RK3588 NPU backend.
#
# Required:
#   RKNPU2_RUNTIME_ROOT=/path/to/rknn/runtime   # include/rknn_api.h + librknnrt.so
#   MODEL=/path/to/model.gguf
#
# Optional:
#   BUILD=/path/to/build-rknpu
#   SAMPLE=/path/to/text   # also run llama-perplexity on this sample
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${RKNPU2_RUNTIME_ROOT:?set RKNPU2_RUNTIME_ROOT to the Rockchip runtime SDK directory}"
: "${MODEL:?set MODEL to a GGUF file}"
BUILD=${BUILD:-"$ROOT/build-rknpu"}

cmake -S "$ROOT" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_RKNPU2=ON \
  -DRKNPU2_RUNTIME_ROOT="$RKNPU2_RUNTIME_ROOT" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build "$BUILD" --target llama-bench -j"$(nproc)"

echo "== devices =="
LD_LIBRARY_PATH="$BUILD/bin" "$BUILD/bin/llama-bench" --list-devices

echo "== qwen2.5-1.5B Q8_0, pp128/tg64 =="
LD_LIBRARY_PATH="$BUILD/bin" taskset -c 4-7 "$BUILD/bin/llama-bench" \
  -m "$MODEL" \
  -p 128 -n 64 -r 1 -t 4 \
  -dev RKNPU -ngl 99 -nkvo 1

if [ -n "${SAMPLE:-}" ]; then
  cmake --build "$BUILD" --target llama-perplexity -j"$(nproc)"
  echo "== perplexity, 4 x 512 tokens =="
  LD_LIBRARY_PATH="$BUILD/bin" taskset -c 4-7 "$BUILD/bin/llama-perplexity" \
    -m "$MODEL" -f "$SAMPLE" \
    -c 512 -ngl 99 -dev RKNPU -nkvo -fit off -t 4 --chunks 4
fi
