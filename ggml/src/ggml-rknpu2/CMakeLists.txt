# Direct-DRM RKNPU2 backend for Rockchip RK3588 (no proprietary runtime required).

find_package(OpenMP)

ggml_add_backend_library(ggml-rknpu2
    ggml-rknpu2.cpp
)

target_include_directories(ggml-rknpu2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

if (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    if (GGML_NATIVE)
        target_compile_options(ggml-rknpu2 PRIVATE -mcpu=native)
    else()
        target_compile_options(ggml-rknpu2 PRIVATE -march=armv8.2-a+fp16+dotprod)
    endif()
endif()

if (OpenMP_CXX_FOUND)
    target_link_libraries(ggml-rknpu2 PRIVATE OpenMP::OpenMP_CXX)
endif()
