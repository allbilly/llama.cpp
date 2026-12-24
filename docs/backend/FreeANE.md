# FreeANE on Apple silicon

Install the FreeANE CMake package from `~/freeane` following its README, including
the hardware test. GGML links `libfreeane.a` directly. Rebuild the backend
after installing a new archive.

## macOS (experimental)

FreeANE calls the private AppleNeuralEngine framework directly. No third-party
ANE SDK is required. Use an arm64 shell with Apple Command Line Tools. Disable
Metal for this test to isolate ANE offload. Run the FreeANE hardware test first.

```sh
cd ~/llama.cpp
cmake -S . -B build-ane -DGGML_FREEANE=ON -DGGML_METAL=OFF -DCMAKE_PREFIX_PATH="$HOME/.local" -DCMAKE_BUILD_TYPE=Release
cmake --build build-ane -j4 --target llama-simple test-backend-ops
FREEANE_FORCE_MATMUL=1 build-ane/bin/test-backend-ops test -b FreeANE -o MUL_MAT
build-ane/bin/llama-simple -m ~/.cache/freeane/models/SmolLM2-135M-Instruct-F16.gguf -n 8 Hello
```

macOS additionally limits N to 4096 and N*K to 8388608. Private API compatibility
and hardware execution are unverified on macOS. All results below are from Linux.

## Asahi Linux (base M1)

The driver must expose `/dev/accel/accel0`.

```sh
cd ~/llama.cpp
cmake -S . -B build-ane -DGGML_FREEANE=ON -DCMAKE_PREFIX_PATH="$HOME/.local" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_SERVER=ON
cmake --build build-ane -j4 --target llama-simple llama-cli llama-bench test-backend-ops
FREEANE_FORCE_MATMUL=1 taskset -c 4-7 build-ane/bin/test-backend-ops test -b FreeANE -o MUL_MAT
taskset -c 4-7 build-ane/bin/llama-simple -m ~/.cache/ane-models/Qwen3.5-0.8B-Q8_0.gguf -n 8 \
  'The history of the printing press begins with movable type in East Asia. By the fifteenth century, metal type and oil-based ink made books cheap enough for ordinary'
```

The backend is off by default at build time. When enabled, GGML registers a shared-memory
accelerator if the runtime can open the device. Check for a positive `FreeANE: ... device submissions`
count on shutdown. Use a separate build with `GGML_FREEANE=OFF` for CPU comparisons.

FreeANE supports contiguous, 2D, unscaled default-precision `MUL_MAT` with F32
activations and output. Operations marked `GGML_HINT_SRC0_IS_HADAMARD` stay on CPU.
F16 weights and Q8_0 weights expanded to F16 are prepared
on first use. Model buffers cache plans. Keep read-only mapped files unchanged.
For `[M,K]` inputs and `[N,K]` weights, M is 1..512. FreeANE checks N and K
and handles edge padding. Other operations stay on CPU.
Plan preparation increases startup time and memory use. FP16 rounding can change generation.

When built with a runtime exposing `freeane_prefers_matmul`, GGML leaves
single-row operations on CPU by default. `FREEANE_FORCE_MATMUL=cpu` selects
that policy explicitly. Use `FREEANE_FORCE_MATMUL=1` to include single rows
in hardware tests and benchmarks. Earlier runtimes always offer supported
single rows to ANE. Set the environment before starting the process.

For a forced single-token SmolLM2-135M run, try `-t 1` with
`LLAMA_FREEANE_DECODE_QKV=1`. This optional graph ordering groups Q, K and V
before RoPE on 576-wide Llama decode. Leave the variable unset for baseline
ordering. Verify submissions using `llama-bench -v -p 0 -n 128` in a fresh
process; counts include warmup and can be repeated by multiple contexts.

## SmolLM2 smoke test

Use the same pinned F16 model as FreeRKNPU:

```sh
model="$HOME/.cache/freeane/models/SmolLM2-135M-Instruct-F16.gguf"
curl -fL --create-dirs -o "$model" https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/resolve/9e6855bc4be717fca1ef21360a1db4b29d5c559a/SmolLM2-135M-Instruct-F16.gguf
echo "5157ca60744d21631818364854ac8e4452e1b8022d2ab4c8a2f9cda2344afb30  $model" | sha256sum -c -
taskset -c 4-7 build-ane/bin/llama-cli -m "$model" -dev FreeANE -ngl 99 -p Hello -n 8 --no-display-prompt -st
taskset -c 4-7 build-ane/bin/llama-bench -m "$model" -dev FreeANE -ngl 99 -fa 1 -p 512 -n 128 -t 4 -r 3
```

With this model and the same 32-token `llama-simple` prompt above, the M1
submitted 1,680 batches and matched CPU tokens `701 288 1012 30 198 198 504 808`.

On Linux arm64 `LLAMA_FREEANE_SPLIT=auto` enables experimental concurrent
decode for single-token F16 projections with K=576 or 1536 and N≥512. Use
`FREEANE_FORCE_MATMUL=1 LLAMA_FREEANE_DECODE_QKV=1 OMP_WAIT_POLICY=PASSIVE`
and `-t 1` on four performance cores. The main thread and three CPU workers
compute the host share with FP32 accumulation while ANE computes the prefix.
Projections with N*K ≤ 1,000,000 (O, QKV and down on SmolLM2) run entirely on
the host NEON path. Gate+up splits 75% CPU / 25% ANE. Projections wider than
16,384 rows keep one 16,384-row ANE tile and compute the remaining rows on the
host, limiting the vocabulary head to one ANE tile. Check the `split
projections` and `device submissions` counters with `-v`. Unset
`LLAMA_FREEANE_SPLIT` to benchmark whole projections on ANE. Rounding can
differ from both CPU and ANE execution.

Observed `tg128` `llama-bench` results in tokens/s on this shared base M1 host
(Asahi Linux 7.3.8+, SmolLM2-135M-Instruct F16, `reuse_bars=N`,
`poll_sleep_us=1`). The rows use one host thread with QKV grouping; hybrid uses
`LLAMA_FREEANE_SPLIT=auto`.

| Workload | Mode | Before | After | Change |
| -------- | ---- | -----: | ----: | -----: |
| tg128    | Pure ANE 1T QKV (`LLAMA_FREEANE_DECODE_QKV=1`) | 85.98 | 90.87 (median, 4 rounds) | +5.7% |
| tg128    | Hybrid 1T QKV (`LLAMA_FREEANE_SPLIT=auto`) | 99.15 | 140.07 (median, 4 rounds) | +41.3% |
| tg128    | CPU-only 4T reference | 108.32 | 94.74–108.32 | Hybrid ~1.30–1.48× CPU |

Hybrid mode dropped device jobs from 15,738 to 3,999 on SmolLM2. Prefill is
unchanged by this decode-only path. All modes matched eight-token greedy
output; four-chunk WikiText-2 perplexity was 17.8725 on CPU and 17.8712 on
FreeANE.
