#pragma once

#include "lamq/codecs.hpp"
#include "lamq/safetensors.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lamq {

// View over a single packed linear or expert weight matrix [rows x cols]
struct PackedMatrixView {
    QuantFmt fmt = QuantFmt::UNKNOWN;
    uint32_t rows = 0;
    uint32_t cols = 0;

    // For FP16/BF16 dense weights
    const uint16_t* dense_u16 = nullptr;
    DType dense_dtype = DType::BF16;

    // For RTR / LM / NVFP4R
    const uint8_t* codes = nullptr;
    size_t codes_bytes = 0;
    const float* scales_f32 = nullptr;   // [rows] converted to f32 (or nullptr if scales_f16 used)
    const uint16_t* scales_f16 = nullptr;// [rows] fp16 scales (zero-copy from safetensors/cold blob)
    const float* lut = nullptr;          // [4096] for RTR, [2^k] for LM
    size_t lut_entries = 0;

    // For NVFP4R
    const uint8_t* block_scales = nullptr; // [rows, cols/16] E4M3
    float outer = 1.0f;
    const float* s_blk = nullptr;          // [16]

    // Rotation signs (optional; nullptr means no rotation on that side)
    const float* s_in = nullptr;           // [cols]
    const float* s_out = nullptr;          // [rows]
    bool x_is_prerotated = false;          // true for MoE gu when caller already applied RHT_in(x, exp.gu.s_in)
    bool is_transient = false;             // true for cold-expert LRU blobs (do NOT persist pointer in GPU cache)

    // Optional Stage-4 dense adapters
    const float* row_scale = nullptr;      // [rows]
    const float* lora_A = nullptr;         // [rank, cols]
    const float* lora_B = nullptr;         // [rows, rank]
    uint32_t lora_rank = 0;
};

class IComputeBackend {
public:
    virtual ~IComputeBackend() = default;
    virtual const char* name() const = 0;

    // Full packed linear forward: handles RHT_in / block16_rht_in, fused dequant-GEMV, RHT_out, Stage-4 row_scale + LoRA
    virtual void packed_gemv(const PackedMatrixView& W, const float* x, float* y) = 0;

    // Optional GPU command-buffer batching (no-op on CPU; merges many GEMVs into 1 vkQueueSubmit on Vulkan!)
    virtual void begin_batch() {}
    virtual void batch_barrier() {}
    virtual void flush_batch() {}

    // Dense FP32 matrix-vector multiply: y[rows] = W[rows, cols] @ x[cols]
    virtual void dense_gemv_f32(const float* W, uint32_t rows, uint32_t cols, const float* x, float* y) = 0;

    // Qwen4 RMSNorm (1 + w) variant; if group_size > 0, normalizes each group independently
    virtual void rmsnorm_1plus(const float* x, const float* w, float* y,
                               uint32_t dim, float eps, uint32_t group_size = 0) = 0;

    // GDN output RMSNorm (* w) + sigmoid/silu gate
    virtual void rmsnorm_gated(const float* x, const float* gate, const float* w, float* y,
                               uint32_t dim, float eps, bool use_silu = false) = 0;
};

struct Q8Vec {
    std::vector<int8_t>  q;     // [cols]
    std::vector<float>   s;     // [cols / 32]
    std::vector<int32_t> sum8;  // [cols / 32] = 8 * sum(q[b*32..b*32+31]) for zero-sub Q4_0 sdot
    uint32_t cols = 0;
};

class CpuNeonBackend : public IComputeBackend {
public:
    const char* name() const override {
#if defined(__ARM_NEON) || defined(__aarch64__)
        return "CPU (ARM NEON + OpenMP)";
#else
        return "CPU (Scalar/AVX + OpenMP)";
#endif
    }

    void packed_gemv(const PackedMatrixView& W, const float* x, float* y) override;
    void dense_gemv_f32(const float* W, uint32_t rows, uint32_t cols, const float* x, float* y) override;
    void rmsnorm_1plus(const float* x, const float* w, float* y,
                       uint32_t dim, float eps, uint32_t group_size = 0) override;
    void rmsnorm_gated(const float* x, const float* gate, const float* w, float* y,
                       uint32_t dim, float eps, bool use_silu = false) override;

    // Raw fused dequant-GEMV without input/output RHT or LoRA (also used as fallback by VulkanBackend)
    void fused_gemv_raw(const PackedMatrixView& W, const float* xr, float* y);

    // Pre-quantized Q8_0 activation helpers (avoids redundant per-matrix quantization in MoE/GDN/QSA)
    static void quantize_q8_0(const float* x, uint32_t cols, Q8Vec& out);
    void q4_0_gemv_prequant(const PackedMatrixView& W, const Q8Vec& qx, float* y, bool allow_omp = true);
    void q8_0_gemv_prequant(const int8_t* wq, const float* ws, uint32_t rows, uint32_t cols,
                            const Q8Vec& qx, float* y, bool allow_omp = true);
};

class VulkanBackend : public IComputeBackend {
public:
    VulkanBackend();
    ~VulkanBackend() override;

    // Initialize Vulkan device and load SPIR-V shaders from shader_dir
    bool init(const std::string& shader_dir);
    bool is_ready() const { return ready_; }
    const std::string& device_name() const { return device_name_; }

    const char* name() const override { return name_str_.c_str(); }

    void packed_gemv(const PackedMatrixView& W, const float* x, float* y) override;
    void begin_batch() override;
    void batch_barrier() override;
    void flush_batch() override;
    void dense_gemv_f32(const float* W, uint32_t rows, uint32_t cols, const float* x, float* y) override;
    void rmsnorm_1plus(const float* x, const float* w, float* y,
                       uint32_t dim, float eps, uint32_t group_size = 0) override;
    void rmsnorm_gated(const float* x, const float* gate, const float* w, float* y,
                       uint32_t dim, float eps, bool use_silu = false) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    CpuNeonBackend cpu_fallback_;
    bool ready_ = false;
    std::string device_name_;
    std::string name_str_ = "Vulkan Compute (uninitialized)";
};

std::unique_ptr<IComputeBackend> create_backend(const std::string& mode, const std::string& shader_dir);

} // namespace lamq
