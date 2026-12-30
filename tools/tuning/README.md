# Offline backend tuning

Offline kernel tuners for the Metal and FreeANE backends.
Each tuner sweeps a config grid on the machine it runs on and prints pasteable table rows for the backend's generated tuning table.

This is not a test: it never reports pass/fail on performance.
A non-zero exit code means bad arguments or a wrong environment (no matching device, missing proc bridges), never a perf result.

| tuner | backend | tunes | table |
|---|---|---|---|
| `fa-vec` | Metal | flash-attn vec `(Q, NE)` per `(dtype, head size, KV depth, batch width)` | `ggml/src/ggml-metal/ggml-metal-tuning.cpp` |
| `freeane-split` | FreeANE (Linux aarch64) | decode split `host_rows` per `(device, threads, N, K)` | `ggml/src/ggml-freeane/ggml-freeane-tuning.cpp` |

The executable is named `ggml-metal-tuning` when Metal is enabled, and `ggml-freeane-tuning` when only FreeANE is enabled.
If both backends are enabled, `ggml-metal-tuning` contains both tuners.

## FreeANE decode split

The FreeANE backend can run the host share of a single-token F16 projection on the main thread plus three NEON workers while the ANE computes the remaining prefix rows.
The generated table in `ggml/src/ggml-freeane/ggml-freeane-tuning.cpp` records the chosen `host_rows` for each measured `(device, threads, N, K)`.
The runtime only looks up that table; it never benchmarks or autotunes during inference.

Build on the target Linux aarch64 machine with the FreeANE package installed:

```bash
cmake -B build-ane -DGGML_FREEANE=ON -DCMAKE_PREFIX_PATH="$HOME/.local" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TOOLS=ON
cmake --build build-ane --target ggml-freeane-tuning -j
```

Run the sweep on the four performance cores (the split path uses four host threads):

```bash
mkdir -p tools/tuning/results
taskset -c 4-7 ./build-ane/bin/ggml-freeane-tuning freeane-split \
  --reps 7 --seed 1234 \
  --csv tools/tuning/results/freeane-split-m1.csv \
  > tools/tuning/results/freeane-split-m1-rows.txt \
  2> tools/tuning/results/freeane-split-m1.log
```

The default sweep covers SmolLM2-135M shapes and generic hidden/projection sizes across several `K` classes.
`--shapes 576x576,3072x576` restricts it to a subset; `--reps`, `--seed`, and the cooldown options work as for the Metal tuner.
The tuner maps synthetic F16 weights read-only into the backend, so weight preparation is outside the timed calls.
Each projection node is repeated enough to make a timed sample about a millisecond, and every candidate records the median and `(p75 - p25) / median` spread.
The CSV has one row per measured candidate with `device,threads,n,k,host_rows,median_us,spread_pct,selected,note`.

Candidate `host_rows` values are `0` (ANE-only), `N` (CPU-only), and 32-row-aligned intermediate splits, including the runtime ANE tile boundaries.
A candidate is selected only when it beats the relevant baseline by at least 4%:

- CPU-only must beat ANE-only by 4% to replace it.
- A hybrid split must beat both ANE-only and CPU-only by 4%.
- Otherwise the shape stays ANE-only and emits no table row; the runtime fallback for an unknown device or shape is also ANE-only (`host_rows = 0`).

The tuner prints one pasteable row per selected shape to stdout and diagnostics to stderr.
Copy the rows into `split_tuned_table` in `ggml/src/ggml-freeane/ggml-freeane-tuning.cpp`, keeping the generated header comment and the raw sweep files under `tools/tuning/results/`.
The table is keyed by the Linux device-tree token (`apple,t8103` on the base M1) and the host thread count, so rows from another SoC or worker count do not silently apply.
Commit the CSV, log, and rows output with the table update so the selection and noise margin are reviewable.

At runtime:

- unset or `LLAMA_FREEANE_SPLIT=off` keeps whole projections on ANE (the default);
- `LLAMA_FREEANE_SPLIT=auto` uses the generated table for the current device and shape;
- `LLAMA_FREEANE_SPLIT=<1..100>` forces that percentage of rows onto the host, rounded down to a 32-row boundary (`100` runs the whole projection on the host).

Validate the result with the backend tests and counters:

```bash
FREEANE_FORCE_MATMUL=1 taskset -c 4-7 ./build-ane/bin/test-backend-ops test -b FreeANE -o MUL_MAT
FREEANE_FORCE_MATMUL=1 LLAMA_FREEANE_DECODE_QKV=1 LLAMA_FREEANE_SPLIT=auto \
  taskset -c 4-7 ./build-ane/bin/llama-bench -m "$HOME/.cache/freeane/models/SmolLM2-135M-Instruct-F16.gguf" \
  -dev FreeANE -ngl 99 -fa 1 -p 0 -n 128 -t 1 -r 3 -v
```

Check the `split projections` and `device submissions` counters and compare greedy output against CPU and ANE-only runs.
Host rows accumulate in FP32 while ANE rows use FP16, so the selected split is part of the numerical behavior and must stay fixed for a given device and shape.

## Adding a device to the FA-vec table

Build on the target machine:

```bash
cmake -B build -DGGML_METAL=ON
cmake --build build --target ggml-metal-tuning -j
cmake --build build --target test-backend-ops -j
```

Sweep the grid (6 dtypes x 10 head sizes x 4 KV depths x 9 batch widths; a few hours):

```bash
./build/bin/ggml-metal-tuning fa-vec > fa_vec_rows.txt 2> fa_vec_sweep.log
```

`fa_vec_rows.txt` holds nothing but table rows: the min-max-regret target, the aggregate benefit gate, the short-KV drop and the pointwise compression are already applied.
The rows carry the SKU token the runtime reported, but `fa_vec_tuned_table` is keyed by Apple GPU family, so that column has to be retagged before the rows compile.
Your family number is on the `MTLGPUFamilyApple<N>` line the backend logs at init, near the top of `fa_vec_sweep.log`; `N` is the value, and the `MTLGPUFamilyCommon`/`MTLGPUFamilyMetal` lines beside it are not it.
If your log is the only sweep for that family, its rows become the family's segment; where the family already has rows, post the log and let the two be compared before anything is replaced.
A config represents a bucket only if it is no slower than the baseline config at every point that bucket covers, so a config that wins on average but loses at one batch width leaves its bucket at baseline.
`fa_vec_sweep.log` holds the per-cell timings, bucket coverage, noise floor, any cooldown activity, and every config the no-harm rule refused together with the point that refused it.
Post both, always: the rows now speak for every device in the family, so the log is what makes them reviewable.

Long sweeps can be split.
`--dtype f16,q4_0` and `--dk 128,192` restrict the grid, and the emitted rows for one `(dtype, head size)` do not depend on the others.
Concatenating the shard outputs in the order the full grid would visit them gives the same rows a single run prints.

Then validate the numerics, where Metal is compared against the CPU reference:

```bash
./build/bin/test-backend-ops test -o FLASH_ATTN_EXT -b MTL0
```

This forces every legal `(Q, NE)` on `dk=128` and `dk=576`.
The tuner itself does no numerical checks, so the other head sizes have no automated numerical coverage.

If the device is not in `enum ggml_metal_device_id` yet, register it in `ggml/src/ggml-metal/ggml-metal-device.{h,m}` first.
The tuner emits whatever token the runtime reports for the machine, so an unregistered device emits `GGML_METAL_DEVICE_GENERIC` and its rows would apply to every unknown device.

## Thermal throttling

Long sweeps heat the device, and a throttled measurement is indistinguishable from a slow kernel.
The tuner re-measures a fixed baseline config every four candidates as an anchor.
When the anchor drifts more than `--cool-drift` (10% by default) from the coolest anchor seen in that cell, the tuner:

1. discards every candidate measured since the last clean anchor,
2. sleeps with exponential backoff until the anchor comes back within `--cool-eps` (3%),
3. re-measures the discarded candidates.

If it cannot cool down within `--cool-max-wait` seconds, or a cell needs more than `--cool-max-retry` rounds, that cell is dropped from the table and reported on stderr.

`--no-cooldown` only warns on drift and keeps the measurement.
Use it to reproduce a sweep taken without cooling.
