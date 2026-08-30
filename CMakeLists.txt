cmake_minimum_required(VERSION 3.20)
project(barelm C CXX)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Embed RPATH into binaries for dynamic library loading
set(CMAKE_BUILD_RPATH_USE_ORIGIN TRUE)
set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
set(CMAKE_INSTALL_RPATH "$ORIGIN")

# Compiler Warnings and Optimization Flags
if(MSVC)
    add_compile_options(/W4 /arch:AVX2)
    # Apply /O2 only in non-Debug configurations to prevent /RTC1 collision
    add_compile_options("$<$<NOT:$<CONFIG:Debug>>:/O2>" "$<$<NOT:$<CONFIG:Debug>>:/fp:fast>")
else()
    add_compile_options(-Wall -Wextra -pedantic -funroll-loops)
    add_compile_options("$<$<NOT:$<CONFIG:Debug>>:-O3>")
endif()

# AddressSanitizer & UndefinedBehaviorSanitizer
option(ENABLE_SANITY "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(ENABLE_SANITY AND NOT MSVC AND NOT EMSCRIPTEN)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

# OpenMP Multithreading Support
if(NOT EMSCRIPTEN)
    find_package(OpenMP)
    if(OpenMP_C_FOUND)
        message(STATUS "OpenMP detected. Multithreaded execution enabled.")
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    endif()
endif()

# Architecture SIMD Dispatch
if(EMSCRIPTEN)
    message(STATUS "Configuring for WebAssembly (WASM SIMD128)")
    add_compile_options(-msimd128)
    add_link_options(
        "-sWASM=1"
        "-sALLOW_MEMORY_GROWTH=1"
        "-sALLOW_TABLE_GROWTH=1"
        "-sMAXIMUM_MEMORY=2147483648"
        "-sINITIAL_MEMORY=536870912"
        "-sEXPORTED_FUNCTIONS=['_barelm_init','_barelm_free','_barelm_generate','_malloc','_free']"
        "-sEXPORTED_RUNTIME_METHODS=['ccall','cwrap','FS','UTF8ToString','addFunction','removeFunction']"
        "-sRESERVED_FUNCTION_POINTERS=20"
    )
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    message(STATUS "Target: x86-64 Architecture (AVX2 + FMA)")
    if(NOT MSVC)
        add_compile_options(-mavx2 -mfma)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    message(STATUS "Target: ARM64 Architecture (NEON)")
endif()

include_directories(include)

set(CORE_SOURCES
    src/arena.c
    src/mmap_loader.c
    src/quant.c
    src/kernels_avx2.c
    src/tokenizer.c
    src/nn.c
)

if(EMSCRIPTEN)
    # WASM Target: produces barelm.js + barelm.wasm
    add_executable(barelm ${CORE_SOURCES})
    set_target_properties(barelm PROPERTIES OUTPUT_NAME "barelm" SUFFIX ".js")
else()
    # Native shared library
    add_library(barelm SHARED ${CORE_SOURCES})
    if(OpenMP_C_FOUND)
        target_link_libraries(barelm PRIVATE OpenMP::OpenMP_C)
    endif()
    if(UNIX AND NOT APPLE)
        target_link_libraries(barelm PRIVATE m)
    endif()

    # Native CLI executable
    add_executable(barelm_cli src/main.c)
    target_link_libraries(barelm_cli PRIVATE barelm)
    if(UNIX AND NOT APPLE)
        target_link_libraries(barelm_cli PRIVATE m)
    endif()

    # Tests & Benchmarks
    enable_testing()

    add_executable(test_arena tests/test_arena.c src/arena.c)
    add_test(NAME MemoryArenaTest COMMAND test_arena)

    add_executable(test_kernels tests/test_kernels.c src/quant.c src/kernels_avx2.c)
    if(UNIX AND NOT APPLE)
        target_link_libraries(test_kernels PRIVATE m)
    endif()
    add_test(NAME MathKernelsTest COMMAND test_kernels)

    add_executable(bench_kernels benchmarks/bench_kernels.c src/quant.c src/kernels_avx2.c)
    if(OpenMP_C_FOUND)
        target_link_libraries(bench_kernels PRIVATE OpenMP::OpenMP_C)
    endif()
    if(UNIX AND NOT APPLE)
        target_link_libraries(bench_kernels PRIVATE m)
    endif()
endif()