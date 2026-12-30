#pragma once

#include <cstddef>

namespace ggml_freeane_tuning {

// Decode split: the main thread plus SPLIT_WORKERS host workers.
constexpr int SPLIT_WORKERS = 3;
constexpr int SPLIT_THREADS = SPLIT_WORKERS + 1;

struct split_entry {
    const char * device;
    int threads;
    int n;
    int k;
    int host_rows;
};

// Runtime split selection. Override, if set, wins over LLAMA_FREEANE_SPLIT.
int split_host_rows(int m, int n, int k);
int split_host_rows_for_device(const char * device, int threads, int n, int k);
const char * split_device_token();
int split_threads();

// Tuning-only override; a negative value clears it.
void split_set_override(int host_rows);
void split_clear_override();

} // namespace ggml_freeane_tuning
