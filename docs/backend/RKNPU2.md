# RKNPU2 backend for RK3588

Status: optional, direct-DRM INT8 W8A8 accelerator for Rockchip RK3588.

This backend accelerates `GGML_OP_MUL_MAT` (with optional fused 1D bias `GGML_OP_ADD` and
fused `gate + up + SWIGLU -> down` FFN) directly through the Linux kernel's `rknpu` DRM
ioctl interface (`/dev/dri/card*`). Attention (including CPU Flash Attention), norms, RoPE,
softmax, sampling, and the KV cache stay on the CPU.

No proprietary Rockchip SDK, `librknnrt.so`, or `rknn_api.h` is required.

## Architecture

The implementation lives in a single self-contained file
(`ggml/src/ggml-rknpu2/ggml-rknpu2.cpp`, ~3150 lines) plus a 21-line `CMakeLists.txt`:

- **Direct-DRM chained INT8 submissions**: encodes the 108-word RK3588 CNA/CORE/DPU INT8
  register program and links tasks per core via PC-chain descriptors (`DRM_IOCTL_RKNPU_SUBMIT`),
  matching the submission architecture in `~/pr/tinygrad` (`ops_rockchip.py` / `npu_linear.py`).
- **Accelerator integration (`GGML_BACKEND_DEVICE_TYPE_ACCEL`)**: registers a host-accessible
  `RKNPU` buffer type (`is_host() = true`), so matmul weights land in `RKNPU` automatically
  with zero CPU<->NPU tensor copies, while KV cache and `FLASH_ATTN=AUTO` stay on the CPU.
- **Weight packing & caching**: supports `F32` and all `ggml` types with `to_float`
  (`Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`, `BF16`, etc.), packed on first use into
  `(N/32, K/32, 32, 32)` CNA tiles across 4096-deep K-tiles (plus natural depths
  `576, 768, 896, 1152, 1280, 2304`) with multi-domain IOMMU allocation (3 GiB/domain) and
  automatic cache eviction on buffer free / `set_tensor`.
- **Graph-level batching & fusion**: chains same-input projections (`K + V`, `gate + up`)
  into one 3-core submit, fuses 1D bias adds into NEON dequantization, and fuses
  `gate + up + SWIGLU -> down` in L1 cache to avoid writing large FP32 intermediates to DRAM.
- **EL0 cache maintenance**: uses ARM64 `dc cvac` / parallel `dc civac` + `dsb sy` for
  cacheable DMA scratch buffers, capping OpenMP threads to the 4 Cortex-A76 big cores.

## Build

No external runtime flags are needed:

```sh
cmake -S . -B build-rknpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_RKNPU2=ON
cmake --build build-rknpu --target llama-bench llama-completion llama-perplexity -j8
```

Both `-DGGML_RKNPU2=ON` and `-DGGML_RKNPU2=OFF` build `llama-bench`, `llama-completion`,
and `llama-perplexity` with zero compiler warnings (GCC 11.4). The only diagnostic is a
psABI `note` in unmodified `tools/perplexity/perplexity.cpp`.

## Run

Because `RKNPU` registers as an `ACCEL` device (like `AMX` / `BLAS`), it is active by default.
Do **not** pass `-dev RKNPU -ngl 99`, `-nkvo`, or `-fit off` (passing `-dev RKNPU -ngl 99`
makes the model treat `RKNPU` as the primary layer device, which disables `AUTO` CPU Flash
Attention).

```sh
LD_LIBRARY_PATH=$PWD/build-rknpu/bin \
  ./build-rknpu/bin/llama-bench --list-devices
#   RKNPU: Rockchip RK3588 NPU (direct DRM)

LD_LIBRARY_PATH=$PWD/build-rknpu/bin \
  taskset -c 4-7 ./build-rknpu/bin/llama-bench \
    -m qwen2.5-1.5b-instruct-q8_0.gguf \
    -p 128 -n 64 -r 3 -t 4

LD_LIBRARY_PATH=$PWD/build-rknpu/bin \
  taskset -c 4-7 ./build-rknpu/bin/llama-completion \
    -m qwen2.5-1.5b-instruct-q8_0.gguf \
    -p "The capital of France is" -n 32 --temp 0 -t 4 -no-cnv

LD_LIBRARY_PATH=$PWD/build-rknpu/bin \
  taskset -c 4-7 ./build-rknpu/bin/llama-perplexity \
    -m qwen2.5-1.5b-instruct-q8_0.gguf \
    -f sample.txt -c 512 -t 4 --chunks 4
```

If no accessible RKNPU DRM node is present, `get_device_count` returns `0` and `llama.cpp`
falls back cleanly to CPU.

## Supported operations

- `GGML_OP_MUL_MAT` with `F32` activations/outputs, contiguous 2D weights (`F32`, `F16`, `BF16`,
  and all quantized `ggml` types with `to_float`), `K >= 32`, `N >= 32`, and no extra `src[2]`/`src[3]`
- `GGML_OP_ADD` (1D `F32` bias directly following a supported `MUL_MAT`)
- `GGML_OP_GLU` (`GGML_GLU_OP_SWIGLU`, non-swapped, consuming two supported same-input `MUL_MAT`s)

Everything else returns `false` from `supports_op` and runs on the CPU.

## Measured

Orange Pi 5 / RK3588, 2026-12-10, model `qwen2.5-1.5b-instruct-q8_0.gguf`
(sha256 `d7efb072...`), clocks CPU4-7 2256 MHz / NPU 1 GHz / DDR 2112 MHz,
pre/post SoC temp 61.9 -> 73.9 °C (NPU 60.1 -> 71.2 °C):

| backend / reference                        | prefill (`pp128`)        | decode (`tg64`)        |
| ------------------------------------------ | -----------------------: | ---------------------: |
| this backend (direct DRM, 3-trial median)  | **458.84 tok/s**         | **18.09 tok/s**        |
| this backend (3 trials: min .. max)        | 458.42 .. 459.30 tok/s   | 17.88 .. 18.13 tok/s   |
| tinygrad `regress-qwen25-15b`              | 432.30 tok/s             | 17.63 tok/s            |
| alex `ggml-rknpu2` (`librknnrt`, `-nkvo`)  | 278.94 tok/s             | 14.73 tok/s            |
| prior `librknnrt` port on this branch      | 182.47 tok/s             | 13.69 tok/s            |
| CPU-only (`-DGGML_RKNPU2=OFF`, `-t 4`)     |  89.50 tok/s             | 12.85 tok/s            |

All 3 trials of `llama-bench -p 128 -n 64 -r 3 -t 4`:

- `pp128`: `458.42`, `459.30`, `458.84` tok/s (median `458.84`, mean `458.85 ± 0.44`)
- `tg64`: `18.13`, `17.88`, `18.09` tok/s (median `18.09`, mean `18.03 ± 0.14`)

`llama-completion` greedy (`-n 32 --temp 0 -t 4 -no-cnv`) produces coherent text at
`17.93 tok/s`.

### Numerical & operator validation

| check                                             | RKNPU (direct DRM) | reference                      |
| ------------------------------------------------- | -----------------: | -----------------------------: |
| `test-backend-ops` quantized `MUL_MAT` (10 types) |       483 / 483 OK |                  CPU reference |
| Qwen2.5-1.5B Q8_0 PPL (4 x 512)                   |  13.8487 ± 1.32393 | 13.8353 (alex) / 13.3037 (CPU) |
| Qwen3.5-0.8B Q8_0 PPL (2 x 512)                   |  14.0774 ± 1.92670 |                  14.1064 (CPU) |

## Limitations

- Linux aarch64 / RK3588 kernel `rknpu` DRM driver only (tested on driver 0.9.8).
- Single-owner NPU: acquires `/tmp/rk3588_npu_submit.lock`; run one NPU process at a time.
- W8A8 per-row activation / per-channel weight INT8 quantization: models with extreme
  activation outliers (e.g. GPT-2 117M `GELU`) degrade under naive W8A8 INT8 and are better
  run in FP16 or on CPU.
