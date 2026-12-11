# ggml-rknpu2

Direct-DRM INT8 W8A8 NPU backend for Rockchip RK3588 in `llama.cpp` — zero proprietary
dependencies (no `librknnrt.so` or `rknn_api.h` required).

It accelerates `GGML_OP_MUL_MAT` (plus fused 1D bias `ADD` and fused `gate + up + SWIGLU -> down`
FFN) directly through `/dev/dri/card*`, while attention, norms, RoPE, softmax, sampling, and
the KV cache stay on the CPU.

Build with:

```sh
cmake -S . -B build-rknpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_RKNPU2=ON
cmake --build build-rknpu --target llama-bench llama-completion -j8
```

See [`docs/backend/RKNPU2.md`](../../docs/backend/RKNPU2.md) for architecture details, run
commands, supported ops, and measured RK3588 benchmarks.
