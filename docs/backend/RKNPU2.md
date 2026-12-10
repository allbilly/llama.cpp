# RKNPU2 backend for RK3588

Status: experimental, MUL_MAT only.

This backend accelerates `GGML_OP_MUL_MAT` on the RK3588 NPU through Rockchip's
`librknnrt`. Attention, norms, RoPE, softmax, sampling and the KV cache stay on the CPU.
That is the same division of labour as the tinygrad RK3588 linear-only path: the NPU is a
matmul engine, not a full transformer accelerator.

## Design reference

The kernel/packing code is ported from the `ggml-rknpu2` backend in
`alexinthesky/llama.cpp` (which descends from `invisiofficial/rk-llama.cpp`). The integration
is new: optional in-tree backend, external runtime, no vendored binary or header.

The reference for scope and validation is `~/pr/tinygrad`:

- linears on NPU, everything else CPU
- INT8 W8A8, per-row activation scales, per-channel weight scales
- `llama-bench` and CPU-vs-NPU token checks as the acceptance surface

The remaining performance gap is the submission architecture: tinygrad chains several CNA
tasks per DRM submit, while this backend uses one `rknn_matmul_run` per N segment. That is a
kernel-ABI limit of `librknnrt`, not a graph difference.

## Build

The Rockchip runtime is external. Point CMake at a directory containing
`include/rknn_api.h`, `include/rknn_matmul_api.h` and `librknnrt.so`:

```sh
cmake -S . -B build-rknpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_RKNPU2=ON \
  -DRKNPU2_RUNTIME_ROOT=/path/to/rknn/runtime
cmake --build build-rknpu --target llama-bench llama-cli -j8
```

`RKNPU2_INCLUDE_DIR` and `RKNPU2_LIBRARY` can be set directly instead. Nothing proprietary
is copied into the tree.

## Run

```sh
LD_LIBRARY_PATH=$PWD/build-rknpu/bin \
  ./build-rknpu/bin/llama-cli --list-devices
#   RKNPU: Rockchip NPU

LD_LIBRARY_PATH=$PWD/build-rknpu/bin \
  taskset -c 4-7 ./build-rknpu/bin/llama-bench \
    -m qwen2.5-1.5b-instruct-q8_0.gguf \
    -p 128 -n 64 -r 1 -t 4 \
    -dev RKNPU -ngl 99 -nkvo 1
```

`-nkvo` is required on current llama.cpp. The backend only supports `MUL_MAT`, and current
master allocates the KV cache on the selected device by default. The KV cache write is
`SET_ROWS`, which this backend does not implement, so the scheduler aborts on the
pre-allocated cache view. `-nkvo` keeps the cache on the host, where the CPU attention path
uses it. Pass `-nkvo 1` to `llama-bench` (or `-nkvo` to `llama-cli` / `llama-perplexity`).

`llama-perplexity` and `llama-cli` also need `-fit off` on current master. The automatic
memory-estimation path builds a probe graph before the unsupported ops are split out and
asserts; `-fit off` avoids that probe. This is a tool-side limitation of the current base,
not the matmul path. `llama-bench` does not use the probe and works without it.

## Supported operations

- `GGML_OP_MUL_MAT` with F32 activations and Q8_0/Q4_0/F16 weights
- K aligned to 32, N aligned to the pipeline's 16/32/64
- contiguous weights and activations
- metadata ops (`NONE`, views, reshape, permute, transpose) are accepted so the scheduler can
  place tensors

Everything else returns `false` from `supports_op` and stays on the CPU.

## Measured

Orange Pi 5 / RK3588, 2026-12-10, llama.cpp `7de1119f`, model
`qwen2.5-1.5b-instruct-q8_0.gguf` (sha256 `d7efb072...`), clocks CPU6 2256 MHz / NPU 1 GHz /
DDR 2112 MHz, 71 °C:

| test | prefill | decode |
|---|---:|---:|
| this backend, `-p 128 -n 64 -r 3`, median | 182.47 ± 0.25 tok/s | 13.69 ± 0.01 tok/s |
| alex's `ggml-rknpu2`, same `-nkvo 1` | 278.94 tok/s | 14.73 tok/s |
| tinygrad `regress-qwen25-15b` | 432.3 tok/s | 17.63 tok/s |

The published alex row is 283.86 / 14.96 without `-nkvo`; with the same `-nkvo 1` this
backend needs, it reads 278.94 / 14.73. This backend is therefore slower than both references:
0.65x alex prefill and 0.93x decode; 0.42x tinygrad prefill and 0.78x decode.

The NPU logs match alex shape for shape: 498 INT8 `128x1536`, 81 `128x8192`, 516 `1x1536`,
87 `1x768`, 87 `1x8192`. The NPU work is the same, so the gap is host-side on the newer
base: A preparation, C collection and CPU attention are slower, not missing matmuls. The gap
to tinygrad also includes its chained direct-DRM submits.

Numerical check on the same checkpoint and the same 4 x 512-token sample:

```text
llama-perplexity ... -ngl 99 -dev RKNPU -nkvo -fit off -t 4 --chunks 4
Final estimate: PPL = 13.6767 +/- 1.30883
```

Alex's `ggml-rknpu2` reads 13.8353 on the same sample. The small difference is the newer
base/graph, not a broken matmul path.

## Limitations

- KV cache must stay on the CPU (`-nkvo`); the backend does not implement `SET_ROWS`.
- No attention, flash-attention, norm or RoPE kernels; those remain CPU.
- One model per process at a time; the NPU is single-owner.
- The runtime is proprietary and supplied by the user; the backend intentionally does not
  vendor it.

## Where the time goes

`RKNPU_MM_TIME=1 llama-bench -p 128 -n 0` on this backend:

| stage | time |
|---|---:|
| A preparation | 116 ms |
| C preparation | 9 ms |
| NPU run | 461 ms |
| collect + per-call rest | 592 ms |
| total `graph_compute` | **1179 ms** |

Alex's backend under the same probe spends 1156 ms in `graph_compute`, a 2% difference.
The total prefill is 183 vs 279 tok/s, so the miss is outside the measured backend window.
It is not the CPU baseline: a clean CPU-only build at 58 °C reads 89.5 / 12.85 tok/s,
matching the 90.5 in the benchmark docs. An earlier 49 / 4 reading was a heat-soaked board
and is discarded. It is also not the NPU clock or the matmul shapes, which match alex.

The remaining candidate is the CPU/NPU scheduling interleaving on this base. The aggregate
timer includes warmup passes and does not isolate the measured pass, so treat the 2% as
indicative, not a per-pass decomposition.

Do not spend more time on A/C caching or core-mask knobs. The remaining levers are graph
fusion or a direct-DRM submission path.

## Speed levers tested

These were measured and rejected (the gap is outside the matmul wrapper):

- single context with `RKNN_NPU_CORE_0_1_2`: 117.15 / 6.51, worse than three contexts.
- `-mcpu=native` on the backend: 183.45 / 13.80, inside noise.
- original ACCEL + no host buffer integration: 182.22 / 12.90, same.
- A-quant cache for qkv/gate-up: 182.80 / 13.88, same; the scheduler splits per matmul, so the cache does not hit.

The remaining levers, in order:

1. Fuse qkv and gate/up at the ggml graph level. It reduces CPU/NPU interleaving and
   backend calls; this is the remaining in-tree lever.
2. Port tinygrad's direct-DRM CNA task chain. `librknnrt`'s per-segment `rknn_matmul_run` is
   the structural cap; alex's 279 is the practical ceiling on this base.
3. Profile the scheduler's NPU/CPU copies per measured pass; the aggregate timer is not
   enough to separate warmup from measured work.

`SET_ROWS`/`GET_ROWS` would remove the `-nkvo` requirement, but alex with the same `-nkvo`
still reads 279, so it is not the speed fix.

## Roadmap

1. Fuse qkv/gate-up at the graph level.
2. Port the direct-DRM chained-submit path.
3. Profile NPU/CPU copies per measured pass and remove redundant scheduler traffic.
4. Add `SET_ROWS`/`GET_ROWS` so `-nkvo` is not required.
5. Add an ops matrix (`docs/ops/RKNPU2.csv`) and CI build coverage.
