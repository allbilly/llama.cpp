if (NOT DEFINED FREENVDLA_DIR)
    message(FATAL_ERROR "GGML_NVDLA=ON requires -DFREENVDLA_DIR=/path/to/freenvdla")
endif()

if (NOT TARGET freenvdla)
    add_subdirectory(${FREENVDLA_DIR} ${CMAKE_BINARY_DIR}/freenvdla-build EXCLUDE_FROM_ALL)
endif()

ggml_add_backend_library(ggml-nvdla
    ggml-nvdla.cpp
)

target_link_libraries(ggml-nvdla PRIVATE freenvdla)
