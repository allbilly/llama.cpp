#pragma once

#include "ggml-backend.h"
#include "tuner.h"

bool tuner_freeane_split_run(ggml_backend_t backend, ggml_backend_dev_t dev, const tuner_opts & opts);
