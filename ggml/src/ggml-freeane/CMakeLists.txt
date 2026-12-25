find_package(freeane 0.1.0 CONFIG REQUIRED)

ggml_add_backend_library(ggml-freeane ggml-freeane.cpp)
target_link_libraries(ggml-freeane PRIVATE freeane::freeane)
