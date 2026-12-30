#pragma once

struct tuner_opts {
    const char * dtype_filter   = nullptr;  // comma-separated, e.g. "f16,q4_0"; null = all
    const char * dk_filter      = nullptr;  // comma-separated dk values, e.g. "128,192"; null = all
    const char * shape_filter   = nullptr;  // comma-separated NxK shapes, e.g. "576x576,3072x576"; null = all
    const char * csv_path       = nullptr;  // optional raw measurements CSV output
    int          reps           = 7;
    unsigned     seed           = 1234;
    bool         cooldown       = true;
    double       cool_drift     = 0.10;
    double       cool_eps       = 0.03;
    int          cool_max_wait  = 120;
    int          cool_max_retry = 2;
};
