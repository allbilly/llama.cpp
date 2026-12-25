# FreeANE on Apple M1

FreeANE is an optional accelerator for contiguous 2D `MUL_MAT` with F16
weights, F32 inputs and F32 output. For `[M,K]` inputs and `[N,K]` weights,
`M` is at most 512 and the runtime checks `N` and `K`. Single-row decode
defaults to CPU. Quantized weights, scaled operations, explicit precision
requests and Hadamard transforms stay off ANE. Prepared plans consume extra
memory on first use. Keep read-only model mappings unchanged. FP16 rounding
can affect generation.

## Requirements

- Native ARM64. On Asahi Linux the supported target is the base M1 (T8103)
  with the `ane` DRM accelerator driver and read/write access to its
  `/dev/accel/accelN` node. The private submit ABI can vary across kernels.
  Run one ANE client at a time.
- Experimental macOS support dynamically loads Apple's private
  `AppleNeuralEngine` framework. OS updates may break discovery, model
  compilation or execution. Check distribution requirements before shipping.
  Disable Metal for isolated measurements.
- If the runtime cannot open a device the backend reports zero devices.
  A failure after scheduling an operation fails graph execution.

## Install and verify

Install a compatible 0.1.x [FreeANE](https://github.com/allbilly/freeane)
runtime. Run the hardware tests on the target before installing:

```sh
cmake -S ~/freeane -B build-runtime -DCMAKE_BUILD_TYPE=Release
cmake --build build-runtime -j4
ctest --test-dir build-runtime --output-on-failure
cmake --install build-runtime --prefix "$HOME/.local"
```

From the llama.cpp root:

```sh
cmake -B build-ane -DCMAKE_BUILD_TYPE=Release -DGGML_FREEANE=ON \
  -DGGML_METAL=OFF -DCMAKE_PREFIX_PATH="$HOME/.local"
cmake --build build-ane -j4 --target test-backend-ops llama-bench
FREEANE_FORCE_MATMUL=1 build-ane/bin/test-backend-ops test -b FreeANE -o MUL_MAT
build-ane/bin/llama-bench -m "$MODEL" -dev FreeANE -ngl 99 -p 512 -n 128 -t 4 -r 3
```

Set `MODEL` to an F16 GGUF. Check the device submission count at shutdown.
`FREEANE_FORCE_MATMUL=1` includes single-row operations for validation.
For CPU comparisons use a separate build with `GGML_FREEANE=OFF` and
`-dev none -ngl 0`. For plugins enable `GGML_BACKEND_DL` and `BUILD_SHARED_LIBS`
and build `ggml-cpu` and `ggml-freeane` alongside the executables.
