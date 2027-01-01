# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
# ============================================================================
# formal/: reduced models of the lock-free handshakes (docs/formal_models.md),
# checked by GenMC. Two kinds of tests, both under the label `formal`:
#
#   formal_native_<model>  each model compiled as an ordinary C program and run
#                          a few hundred times: proves it is a real program, a
#                          weak oracle for the protocol (needs a C compiler);
#   formal_genmc           formal/run_genmc.sh: every configuration and every
#                          mutation under GenMC, verdicts compared with the
#                          expected ones. Registered only when `genmc` is found
#                          (GENMC_EXECUTABLE, or on the PATH).
#
# Nothing here is built into the library or installed.
# ============================================================================

include(CheckLanguage)
check_language(C)
if(CMAKE_C_COMPILER)
    enable_language(C)
    # No LTO for the models (compile_all.sh --lto): they gain nothing from it,
    # and their C compiler is not always the C++ one -- the oneapi builds take
    # the system cc. gcc 15.2's lto1 died on motif_offset.c there with an
    # internal compiler error ("resolution sub id ... not in object file").
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)
    set(_formal_models writer_compressor compressor_flush reader_reclaim motif_offset range_edges queue_handback optimistic_read
                        device_claim)
    foreach(_m IN LISTS _formal_models)
        add_executable(formal_native_${_m} ${_m}.c)
        target_compile_definitions(formal_native_${_m} PRIVATE NATIVE SHAPE_SYMMETRIC)
        # A model's property is an assert(): CMake's C flags of a Release build
        # carry -DNDEBUG, which compiled every one of them out -- the test then
        # passed whatever the model did.
        target_compile_options(formal_native_${_m} PRIVATE -UNDEBUG)
        set_target_properties(formal_native_${_m} PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
        find_package(Threads REQUIRED)
        target_link_libraries(formal_native_${_m} PRIVATE Threads::Threads)
        # 300 runs: the stress is the point, one run explores one interleaving.
        # range_edges loops 100000 times in one process already (its window is
        # a store-buffering one, a few instructions wide): 3 processes are
        # 300000 runs, where 300 took past ctest's 1500 s on the CI runners.
        if(_m STREQUAL "range_edges")
            set(_runs 3)
        else()
            set(_runs 300)
        endif()
        add_test(NAME formal_native_${_m}
                 COMMAND ${CMAKE_COMMAND} -E env SHRINK_FORMAL_RUNS=${_runs}
                         ${CMAKE_CURRENT_SOURCE_DIR}/run_native.sh $<TARGET_FILE:formal_native_${_m}>)
        set_property(TEST formal_native_${_m} PROPERTY LABELS formal)
    endforeach()
    # queue_handback with two passes: the source under the forced schedule that
    # makes the order of the hand-back matter (DEMO_SCHEDULE: one deterministic
    # interleaving, slept through: one process of 20 runs, ~4.5 s), then free runs.
    foreach(_t IN ITEMS formal_native_queue_handback_two_passes formal_native_queue_handback_two_passes_schedule)
        add_executable(${_t} queue_handback.c)
        target_compile_definitions(${_t} PRIVATE NATIVE SHAPE_SYMMETRIC TWO_PASSES)
        if(_t MATCHES "_schedule$")
            target_compile_definitions(${_t} PRIVATE DEMO_SCHEDULE)
            set(_runs 1)
        else()
            set(_runs 300)
        endif()
        target_compile_options(${_t} PRIVATE -UNDEBUG)
        set_target_properties(${_t} PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
        target_link_libraries(${_t} PRIVATE Threads::Threads)
        add_test(NAME ${_t}
                 COMMAND ${CMAKE_COMMAND} -E env SHRINK_FORMAL_RUNS=${_runs}
                         ${CMAKE_CURRENT_SOURCE_DIR}/run_native.sh $<TARGET_FILE:${_t}>)
        set_property(TEST ${_t} PROPERTY LABELS formal)
    endforeach()
    # device_claim over a phase of two kernels, arena 0: every write appended or failed, the
    # second kernel's writes kept over them (Array::keep_late, the vote after an append).
    add_executable(formal_native_device_claim_two_kernels device_claim.c)
    target_compile_definitions(formal_native_device_claim_two_kernels PRIVATE NATIVE TWO_KERNELS ARENA=0)
    target_compile_options(formal_native_device_claim_two_kernels PRIVATE -UNDEBUG)
    set_target_properties(formal_native_device_claim_two_kernels PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
    target_link_libraries(formal_native_device_claim_two_kernels PRIVATE Threads::Threads)
    add_test(NAME formal_native_device_claim_two_kernels
             COMMAND ${CMAKE_COMMAND} -E env SHRINK_FORMAL_RUNS=300
                     ${CMAKE_CURRENT_SOURCE_DIR}/run_native.sh $<TARGET_FILE:formal_native_device_claim_two_kernels>)
    set_property(TEST formal_native_device_claim_two_kernels PROPERTY LABELS formal)
else()
    message(STATUS "formal/: no C compiler, the native model tests are not registered")
endif()

find_program(GENMC_EXECUTABLE genmc DOC "GenMC model checker (formal/run_genmc.sh)")
if(GENMC_EXECUTABLE)
    add_test(NAME formal_genmc
             COMMAND ${CMAKE_COMMAND} -E env GENMC=${GENMC_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/run_genmc.sh)
    set_property(TEST formal_genmc PROPERTY LABELS formal)
    message(STATUS "formal/: genmc found (${GENMC_EXECUTABLE}), test formal_genmc registered")
else()
    message(STATUS "formal/: genmc not found, test formal_genmc not registered (docs/formal_models.md says how to install it)")
endif()
