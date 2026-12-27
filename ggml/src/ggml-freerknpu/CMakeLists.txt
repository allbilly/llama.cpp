find_package(freerknpu 0.4.0 CONFIG REQUIRED)

ggml_add_backend_library(ggml-freerknpu ggml-freerknpu.cpp)
target_link_libraries(ggml-freerknpu PRIVATE freerknpu::freerknpu)

if (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    if (GGML_NATIVE)
        target_compile_options(ggml-freerknpu PRIVATE -mcpu=native)
    else()
        target_compile_options(ggml-freerknpu PRIVATE -march=armv8.2-a+fp16+dotprod)
    endif()
endif()

if (GGML_OPENMP_ENABLED)
    target_compile_definitions(ggml-freerknpu PRIVATE GGML_USE_OPENMP)
    target_link_libraries(ggml-freerknpu PRIVATE ${GGML_OPENMP_TARGET_CXX})
endif()
