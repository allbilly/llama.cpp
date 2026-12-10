# ggml-rknpu2

RK3588 NPU backend for llama.cpp. It accelerates `MUL_MAT` only; attention, norms, RoPE,
softmax, sampling and the KV cache stay on the CPU.

The Rockchip runtime is external. Build with:

```sh
cmake -S . -B build-rknpu -DGGML_RKNPU2=ON \
  -DRKNPU2_RUNTIME_ROOT=/path/to/rknn/runtime
```

The runtime root must contain `include/rknn_api.h`, `include/rknn_matmul_api.h` and
`librknnrt.so`. See [`docs/backend/RKNPU2.md`](../../docs/backend/RKNPU2.md) for the run
command, `-nkvo` requirement, supported types and measured results.

The matmul/packing code is derived from the `ggml-rknpu2` backend in
`alexinthesky/llama.cpp` (MIT), which descends from `invisiofficial/rk-llama.cpp`.
