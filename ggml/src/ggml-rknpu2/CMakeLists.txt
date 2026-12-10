# RKNPU2 backend for Rockchip RK3588.
#
# The Rockchip runtime is intentionally external: point RKNPU2_RUNTIME_ROOT at the
# SDK directory containing include/rknn_api.h and librknnrt.so (or set the cache
# variables RKNPU2_INCLUDE_DIR / RKNPU2_LIBRARY directly). Nothing proprietary is
# copied into the llama.cpp tree.

find_package(OpenMP REQUIRED)

ggml_add_backend_library(ggml-rknpu2
    ggml-rknpu2.cpp
    rknpu2-quantization.cpp
    rknpu2-calibration.cpp
    rknpu2-configuration.cpp
)

set(RKNPU2_RUNTIME_ROOT "" CACHE PATH "Root of the Rockchip RKNN runtime SDK")

find_path(RKNPU2_INCLUDE_DIR
    NAMES rknn_api.h rknn_matmul_api.h
    HINTS
        ${RKNPU2_RUNTIME_ROOT}/include
        ${RKNPU2_RUNTIME_ROOT}/libs/include
    PATHS
        /usr/include
        /usr/local/include
)

find_library(RKNPU2_LIBRARY
    NAMES rknnrt
    HINTS
        ${RKNPU2_RUNTIME_ROOT}/lib
        ${RKNPU2_RUNTIME_ROOT}/libs
        ${RKNPU2_RUNTIME_ROOT}
    PATHS
        /usr/lib
        /usr/local/lib
        /usr/lib/aarch64-linux-gnu
)

if (NOT RKNPU2_INCLUDE_DIR OR NOT RKNPU2_LIBRARY)
    message(FATAL_ERROR
        "RKNPU2 runtime not found. Set -DRKNPU2_RUNTIME_ROOT=/path/to/rknn/runtime "
        "(expects include/rknn_api.h and librknnrt.so), or set RKNPU2_INCLUDE_DIR "
        "and RKNPU2_LIBRARY explicitly.")
endif()

message(STATUS "RKNPU2 include: ${RKNPU2_INCLUDE_DIR}")
message(STATUS "RKNPU2 library: ${RKNPU2_LIBRARY}")

target_include_directories(ggml-rknpu2
    PRIVATE
        ${RKNPU2_INCLUDE_DIR}
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ggml-rknpu2 PRIVATE
    ${RKNPU2_LIBRARY}
    OpenMP::OpenMP_CXX
)

target_compile_definitions(ggml-rknpu2 PRIVATE HAVE_OPENMP=1)

get_filename_component(RKNPU2_LIBRARY_DIR "${RKNPU2_LIBRARY}" DIRECTORY)
set_target_properties(ggml-rknpu2 PROPERTIES
    BUILD_RPATH "${RKNPU2_LIBRARY_DIR}"
    INSTALL_RPATH "${RKNPU2_LIBRARY_DIR}"
)
