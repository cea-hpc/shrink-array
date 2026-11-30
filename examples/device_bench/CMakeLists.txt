# Copyright 2026 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
#
# device_bench: device::Array (chunk/device/) against a flat device array, the
# stage-0 measurements of docs/gpu_design.md section 13 on the library's code.
# Built with the device validations (-DCHUNK_DEVICE_CORE_CHECK=ON), in
# CHUNK_DEVICE_LANGUAGE (CUDA or HIP). Only the include path of a library target,
# not its compile options (host flags such as -march would reach the device compiler).

enable_language(${CHUNK_DEVICE_LANGUAGE})
add_executable(device_bench device_bench.cu)
set_source_files_properties(device_bench.cu PROPERTIES LANGUAGE ${CHUNK_DEVICE_LANGUAGE})
set_target_properties(device_bench PROPERTIES ${CHUNK_DEVICE_LANGUAGE}_STANDARD 20
                      ${CHUNK_DEVICE_LANGUAGE}_STANDARD_REQUIRED ON)
target_compile_options(device_bench PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Werror=all-warnings>)
target_include_directories(device_bench PRIVATE
        $<TARGET_PROPERTY:chunk_zero_any,INTERFACE_INCLUDE_DIRECTORIES>
        ${PROJECT_SOURCE_DIR}/fast_allocators/public)

# device_pattern_bench: the pattern variant on a mesh connectivity (docs/gpu_design.md 8.4,
# stage 4), against a flat int array and zero_any.
add_executable(device_pattern_bench device_pattern_bench.cu)
set_source_files_properties(device_pattern_bench.cu PROPERTIES LANGUAGE ${CHUNK_DEVICE_LANGUAGE})
set_target_properties(device_pattern_bench PROPERTIES ${CHUNK_DEVICE_LANGUAGE}_STANDARD 20
                      ${CHUNK_DEVICE_LANGUAGE}_STANDARD_REQUIRED ON)
target_compile_options(device_pattern_bench PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Werror=all-warnings>)
target_include_directories(device_pattern_bench PRIVATE
        $<TARGET_PROPERTY:chunk_zero_any,INTERFACE_INCLUDE_DIRECTORIES>
        ${PROJECT_SOURCE_DIR}/fast_allocators/public)

# device_hybrid_bench: the hybrid mode (docs/gpu_design.md 11, stage 6), GPU and host phases in
# turn on an array in shared memory against one in device memory (the host through copies).
add_executable(device_hybrid_bench device_hybrid_bench.cu)
set_source_files_properties(device_hybrid_bench.cu PROPERTIES LANGUAGE ${CHUNK_DEVICE_LANGUAGE})
set_target_properties(device_hybrid_bench PROPERTIES ${CHUNK_DEVICE_LANGUAGE}_STANDARD 20
                      ${CHUNK_DEVICE_LANGUAGE}_STANDARD_REQUIRED ON)
target_compile_options(device_hybrid_bench PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Werror=all-warnings>)
target_include_directories(device_hybrid_bench PRIVATE
        $<TARGET_PROPERTY:chunk_zero_any,INTERFACE_INCLUDE_DIRECTORIES>
        ${PROJECT_SOURCE_DIR}/fast_allocators/public)
