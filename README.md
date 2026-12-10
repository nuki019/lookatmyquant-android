# `lookatmyquant-android` — Qwen4-35B-A3B Android 运行时与 APK（C++20 + ARM NEON + Vulkan 1.1）

专为 **8GB–16GB 内存主流安卓手机** 设计的零重依赖本地大模型推理引擎与 Android App，原生读取上游 [`ShinMegamiBoson/lookatmyquant`](https://github.com/ShinMegamiBoson/lookatmyquant) 发布的 **`qwen4-packed-1-split`（3.5 GB 峰值内存冷热分层版）** 与 **`qwen4-packed-1`** 权重，无需任何格式转换。

已在真机 **高通 Adreno 825（骁龙 8 系）** 上跑通 18.56 GB 完整 `Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB` 权重端到端中英文对话。

---

## 核心特性

1. **全量化格式精确位级解码**：
   - 周期性 Row-Trellis（`rtr1`–`rtr5` 及分数位宽 `rtr1p5` / `rtr2p25` / `rtr2p5` / `rtr2p75` / `rtr3p5`）
   - Lloyd–Max（`lm4` / `lm5` / `lm6` / `lm8`）
   - `nvfp4r`（E2M1 + E4M3 + Block-16 Hadamard）与归一化 Sylvester FWHT
2. **手机端冷热分层流式存储引擎**：
   - `ColdExpertLRUStore`：4096 字节对齐多线程 `pread` 流式加载 `layer_XX_cold.bin`，内置可调大小的共享 LRU 缓存（`128M` / `256M` / `512M` / `1024M` / `2048M`）。
   - `PLETableReader`：0-RAM 1.6 亿行 Layer-1 n-gram 查表（支持压缩分桶 `ple_ngram.bin` 与 `bf16_sharded`）。
   - `StreamingEmbedding`：0-RAM `pread` 词嵌入直读。
   - 支持 `fast` / `balanced` / `stock` 路由模式热切换。
3. **双算子后端（Vulkan 1.1 Compute + ARMv8.2 NEON / OpenMP）**：
   - `shaders/fused_gemv_{rtr,lm,nvfp4,fp16}.comp`：面向 Adreno / Mali 移动 GPU 统一内存的融合反量化 GEMV Compute Shaders，支持 Vulkan 1.1 `subgroupAdd` 零屏障归约、4 行输入向量寄存器复用、片上 `shared` LUT 缓存、持久化 LRU 显存缓存与 16 MB 统一内存冷专家环形池。
   - 自动将窄矩阵（Hyper-Connections）路由至 ARM NEON + OpenMP（`schedule(guided)` 大小核动态均衡），避免移动 GPU 驱动高频提交开销。
4. **完整 Android App（`android-app/`）**：
   - 内置**多线程并发 + 分片断点续传 + 自动指数退避重试 + 国内 `hf-mirror` 镜像**下载器，支持直接下载全部权重，也支持勾选本地解压目录（如 QQ 闪传 / ADB 拷入）。
   - 内置逐阶段真实耗时 Profiler（`HC / GDN / QSA / MoE / IO / Hd` ms/token）。
   - 安全 UTF-8 字节流回调，完整支持中文与多字节 Emoji 流式输出。

---

## 目录结构

- `include/lamq/` & `src/`：C++20 核心推理引擎、量化编解码、冷热存储引擎、Vulkan 1.1 / ARM NEON 后端、BPE Tokenizer 与 JNI 桥接。
- `shaders/`：GLSL 450 Vulkan 1.1 Compute Shaders（`.comp` 及预编译 `.comp.spv`）。
- `android-app/`：完整 Gradle + NDK（CMake + Kotlin）Android Studio 工程，输出 `arm64-v8a` APK。
- `tests/`：量化编解码精度对拍测试（`test_codecs_parity.cpp`、`verify_against_upstream.py`）、40 层全形状基准测试与权重下载脚本。

---

## 快速构建

### 方式一：构建 Android APK（Gradle + NDK）
确保已安装 JDK 17+、Android SDK（API 34）与 Android NDK（r27+）：
```bash
cd android-app
./gradlew assembleDebug
```
生成的 APK 位于 `android-app/app/build/outputs/apk/debug/app-debug.apk`。也可直接前往本仓库 **Releases** 页面下载已编译好的 `arm64-v8a` Debug APK。

### 方式二：手机 Termux 原生编译 CLI
```bash
chmod +x build_termux.sh
./build_termux.sh
./build-termux/lamq-android \
  --model /sdcard/models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB \
  --shader-dir ./build-termux/shaders \
  --router-mode fast \
  --backend auto \
  --lru-mb 512 \
  --prompt "What is 17 times 23? Show the steps." \
  --stats
```

---

## 致谢

本项目权重格式与量化算法完全兼容并致谢上游项目 [`ShinMegamiBoson/lookatmyquant`](https://github.com/ShinMegamiBoson/lookatmyquant)。
