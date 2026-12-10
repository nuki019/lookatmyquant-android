cmake_minimum_required(VERSION 3.20)
project(lamq_android VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(LAMQ_ENABLE_VULKAN "Build with Vulkan Compute backend" ON)
option(LAMQ_ENABLE_OPENMP "Build with OpenMP multi-threading" ON)
option(LAMQ_BUILD_TESTS   "Build unit tests" ON)

# --- Compiler optimization flags ---
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    add_compile_options(-O3 -Wall -Wextra -Wno-unused-parameter -fno-math-errno)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
        add_compile_options(-march=armv8.2-a+fp16+dotprod)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        add_compile_options(-march=native)
    endif()
elseif(MSVC)
    add_compile_options(/O2 /W3 /utf-8)
endif()

# --- OpenMP ---
if(LAMQ_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        message(STATUS "LAMQ: OpenMP enabled")
    else()
        message(WARNING "LAMQ: OpenMP not found, building single-threaded CPU fallback")
    endif()
endif()

# --- Vulkan + GLSL -> SPIR-V ---
set(LAMQ_VULKAN_ENABLED OFF)
if(LAMQ_ENABLE_VULKAN)
    find_package(Vulkan)
    if(Vulkan_FOUND)
        set(LAMQ_VULKAN_ENABLED ON)
        message(STATUS "LAMQ: Vulkan enabled (${Vulkan_LIBRARIES})")
    else()
        message(WARNING "LAMQ: Vulkan SDK/headers not found; building CPU-only backend")
    endif()
endif()

set(SHADER_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/fused_gemv_rtr.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/fused_gemv_lm.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/fused_gemv_nvfp4.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/fused_gemv_fp16.comp
)

set(SPIRV_OUTPUTS "")
if(LAMQ_VULKAN_ENABLED)
    find_program(GLSLC_EXECUTABLE NAMES glslc)
    find_program(GLSLANG_EXECUTABLE NAMES glslangValidator)
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/shaders)
    foreach(SHADER ${SHADER_SOURCES})
        get_filename_component(SHADER_NAME ${SHADER} NAME)
        set(SPV_OUT ${CMAKE_CURRENT_BINARY_DIR}/shaders/${SHADER_NAME}.spv)
        if(GLSLC_EXECUTABLE)
            add_custom_command(
                OUTPUT ${SPV_OUT}
                COMMAND ${GLSLC_EXECUTABLE} -O --target-env=vulkan1.1 ${SHADER} -o ${SPV_OUT}
                DEPENDS ${SHADER}
                COMMENT "Compiling GLSL -> SPIR-V: ${SHADER_NAME}"
            )
            list(APPEND SPIRV_OUTPUTS ${SPV_OUT})
        elseif(GLSLANG_EXECUTABLE)
            add_custom_command(
                OUTPUT ${SPV_OUT}
                COMMAND ${GLSLANG_EXECUTABLE} -V --target-env vulkan1.1 ${SHADER} -o ${SPV_OUT}
                DEPENDS ${SHADER}
                COMMENT "Compiling GLSL -> SPIR-V: ${SHADER_NAME}"
            )
            list(APPEND SPIRV_OUTPUTS ${SPV_OUT})
        endif()
    endforeach()
    if(SPIRV_OUTPUTS)
        add_custom_target(lamq_shaders ALL DEPENDS ${SPIRV_OUTPUTS})
    else()
        message(WARNING "LAMQ: Neither glslc nor glslangValidator found; compile shaders/*.comp to shaders/*.comp.spv manually.")
    endif()
endif()

# --- Core Engine Library ---
add_library(lamq_core STATIC
    src/safetensors.cpp
    src/codecs.cpp
    src/storage.cpp
    src/backend_cpu.cpp
    src/backend_vulkan.cpp
    src/qwen4_model.cpp
    src/tokenizer.cpp
)

target_include_directories(lamq_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(OpenMP_CXX_FOUND)
    if(ANDROID)
        target_compile_options(lamq_core PUBLIC -fopenmp)
        target_link_options(lamq_core PUBLIC -fopenmp -static-openmp)
    else()
        target_link_libraries(lamq_core PUBLIC OpenMP::OpenMP_CXX)
    endif()
endif()

if(UNIX AND NOT APPLE AND NOT ANDROID)
    target_link_libraries(lamq_core PUBLIC pthread)
endif()

if(LAMQ_VULKAN_ENABLED)
    target_compile_definitions(lamq_core PUBLIC LAMQ_HAS_VULKAN=1)
    target_link_libraries(lamq_core PUBLIC Vulkan::Vulkan)
    if(TARGET lamq_shaders)
        add_dependencies(lamq_core lamq_shaders)
    endif()
else()
    target_compile_definitions(lamq_core PUBLIC LAMQ_HAS_VULKAN=0)
endif()

# --- CLI Executable (desktop / Termux / optional Android ADB CLI) ---
option(LAMQ_BUILD_ANDROID_CLI "Build CLI binary for Android ADB benchmarking" OFF)
if(NOT ANDROID OR LAMQ_BUILD_ANDROID_CLI)
    add_executable(lamq-android src/main.cpp)
    target_link_libraries(lamq-android PRIVATE lamq_core)
endif()
if(ANDROID)
    # --- Android APK JNI Shared Library ---
    add_library(lamq_jni SHARED src/jni_bridge.cpp)
    target_link_libraries(lamq_jni PRIVATE lamq_core log android)
endif()

# --- Unit Tests ---
if(LAMQ_BUILD_TESTS AND NOT ANDROID)
    enable_testing()
    add_executable(test_codecs_parity tests/test_codecs_parity.cpp)
    target_link_libraries(test_codecs_parity PRIVATE lamq_core)
    add_test(NAME codecs_parity COMMAND test_codecs_parity)
endif()
