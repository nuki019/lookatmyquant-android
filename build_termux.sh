#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

echo "=== [1/3] Installing Termux dependencies (Clang, CMake, Ninja, Vulkan, Shaderc) ==="
pkg update -y
pkg install -y clang cmake ninja pkg-config vulkan-headers vulkan-loader-android shaderc libopenmp

BUILD_DIR="build-termux"
echo "=== [2/3] Configuring & Building lamq-android (C++20 + ARM NEON + Vulkan Compute) ==="
cmake -S . -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DLAMQ_ENABLE_VULKAN=ON \
    -DLAMQ_ENABLE_OPENMP=ON \
    -DLAMQ_BUILD_TESTS=ON

cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo "=== [3/3] Running C++ unit & parity self-tests ==="
"./${BUILD_DIR}/test_codecs_parity"

echo ""
echo "Build complete! Binary: ./${BUILD_DIR}/lamq-android"
echo "SPIR-V shaders: ./${BUILD_DIR}/shaders/*.comp.spv"
echo ""
echo "Example run (3.5GB Mobile Split):"
echo "  ./${BUILD_DIR}/lamq-android \\"
echo "    --model /sdcard/models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB \\"
echo "    --shader-dir ./${BUILD_DIR}/shaders \\"
echo "    --router-mode fast --backend auto --lru-mb 256 \\"
echo "    --prompt 'What is 17 times 23? Show the steps.' --stats"
