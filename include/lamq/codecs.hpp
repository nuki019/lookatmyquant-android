#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace lamq {

// Qwen4 disk format IDs (exact match to runtime_cuda/qwen4/codec.py FMT_TO_ID)
enum class QuantFmt : uint8_t {
    RTR1    = 0,
    RTR2    = 1,
    RTR3    = 2,
    RTR4    = 3,
    LM4     = 4,
    LM5     = 5,
    LM6     = 6,
    LM8     = 7,
    NVFP4R  = 8,
    FP16    = 9,
    MEAN    = 10,
    RTR1P5  = 11,
    RTR2P25 = 12,
    RTR2P5  = 13,
    RTR2P75 = 14,
    RTR3P5  = 15,
    RTR5    = 16,
    Q4_0    = 17,
    ZERO    = 254,
    UNKNOWN = 255
};

QuantFmt parse_quant_fmt(const std::string& name);
std::string quant_fmt_name(QuantFmt fmt);
bool is_rtr_fmt(QuantFmt fmt);
bool is_lm_fmt(QuantFmt fmt);

// Periodic bit-width sequence for RTR formats (max period = 4)
struct RtrSchedule {
    uint32_t period = 1;
    uint32_t bits_per_period = 2;
    uint32_t offsets[4] = {0, 0, 0, 0}; // rtr_period_offsets(steps)[i] = sum(steps[i+1:])
};

RtrSchedule get_rtr_schedule(QuantFmt fmt);
uint32_t rtr_wpr(uint32_t n, QuantFmt fmt);

// Exact scalar conversions
inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    // Round-to-nearest-even
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

float fp16_to_f32(uint16_t h);
uint16_t f32_to_fp16(float f);

// NVFP4 lookup tables
const std::array<float, 16>& e2m1_table();
const std::array<float, 256>& e4m3_table();

// Normalized Sylvester FWHT along power-of-2 vector x[0..n)
void fwht_pow2_inplace(float* x, size_t n);

// Block-16 Hadamard input rotation for nvfp4r: xb = (x * s_blk) @ H16.T
void block16_rht_in(const float* x, const float* s_blk, float* out, size_t n);

// Unpack little-endian bit-packed +/-1 signs
void unpack_signs(const uint8_t* packed, float* out, size_t n);

// Row decoders (output: float32[n])
void decode_rtr_row(
    const uint32_t* row_words, uint32_t wpr,
    float scale, const float* lut_4096,
    QuantFmt fmt, uint32_t n, float* out);

void decode_lm_row(
    const uint8_t* row_bytes,
    float scale, const float* lut,
    QuantFmt fmt, uint32_t n, float* out);

// Q4_0 (group=32 symmetric INT4 + FP16 scale; split-16 nibble layout for zero-overhead ARMv8.2 sdot)
void quantize_row_q4_0(const float* row, uint32_t cols, uint8_t* out_codes, uint16_t* out_scales_f16);
void decode_q4_0_row(const uint8_t* row_codes, const uint16_t* row_scales_f16, uint32_t cols, float* out);

void decode_nvfp4_row(
    const uint8_t* row_codes,        // n / 2 bytes
    const uint8_t* row_block_scales, // n / 16 bytes (E4M3)
    float outer,
    uint32_t n, float* out);

// Exact Qwen4 Layer-1 n-gram hash IDs (matches compute_qwen4_ngram_ids_np)
// input_ids: [T], prev_ctx: [ngram_size - 1] (updated in-place)
// out_ids: [T * (ngram_size - 1) * heads_per_ngram]
void compute_qwen4_ngram_ids(
    const int64_t* input_ids, size_t T,
    int64_t* prev_ctx, int ngram_size, int heads_per_ngram,
    int64_t eos_token_id,
    const int64_t* layer_multipliers,
    const int64_t* heads_vocab_sizes,
    const int64_t* heads_offsets,
    int64_t* out_ids);

} // namespace lamq
