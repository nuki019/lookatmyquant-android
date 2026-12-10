param(
    [string]$NdkPath = $env:ANDROID_NDK_HOME,
    [int]$ApiLevel = 29,
    [string]$BuildDir = "build-android-arm64",
    [switch]$PushToDevice
)

$ErrorActionPreference = "Stop"

if (-not $NdkPath -or -not (Test-Path $NdkPath)) {
    throw "ANDROID_NDK_HOME is not set or does not exist. Pass -NdkPath <path-to-ndk>."
}

$Toolchain = Join-Path $NdkPath "build\cmake\android.toolchain.cmake"
if (-not (Test-Path $Toolchain)) {
    throw "Cannot find android.toolchain.cmake at $Toolchain"
}

Write-Host "=== Configuring Android arm64-v8a (API $ApiLevel) ===" -ForegroundColor Cyan
cmake -S . -B $BuildDir -G Ninja `
    -DCMAKE_TOOLCHAIN_FILE="$Toolchain" `
    -DANDROID_ABI=arm64-v8a `
    -DANDROID_PLATFORM="android-$ApiLevel" `
    -DCMAKE_BUILD_TYPE=Release `
    -DLAMQ_ENABLE_VULKAN=ON `
    -DLAMQ_ENABLE_OPENMP=ON

Write-Host "=== Building lamq-android ===" -ForegroundColor Cyan
cmake --build $BuildDir --parallel

if ($PushToDevice) {
    Write-Host "=== Pushing binary & SPIR-V shaders via ADB ===" -ForegroundColor Cyan
    adb shell "mkdir -p /data/local/tmp/lamq/shaders"
    adb push "$BuildDir/lamq-android" /data/local/tmp/lamq/
    adb push "$BuildDir/test_codecs_parity" /data/local/tmp/lamq/
    Get-ChildItem "$BuildDir/shaders/*.spv" -ErrorAction SilentlyContinue | ForEach-Object {
        adb push $_.FullName /data/local/tmp/lamq/shaders/
    }
    adb shell "chmod +x /data/local/tmp/lamq/lamq-android /data/local/tmp/lamq/test_codecs_parity"
    Write-Host "Running device self-test..." -ForegroundColor Green
    adb shell "/data/local/tmp/lamq/test_codecs_parity"
}
