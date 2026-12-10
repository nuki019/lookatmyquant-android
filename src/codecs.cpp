#include "lamq/codecs.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace lamq {

QuantFmt parse_quant_fmt(const std::string& name) {
    if (name == "rtr1")    return QuantFmt::RTR1;
    if (name == "rtr1p5")  return QuantFmt::RTR1P5;
    if (name == "rtr2")    return QuantFmt::RTR2;
    if (name == "rtr2p25") return QuantFmt::RTR2P25;
    if (name == "rtr2p5")  return QuantFmt::RTR2P5;
    if (name == "rtr2p75") return QuantFmt::RTR2P75;
    if (name == "rtr3")    return QuantFmt::RTR3;
    if (name == "rtr3p5")  return QuantFmt::RTR3P5;
    if (name == "rtr4")    return QuantFmt::RTR4;
    if (name == "rtr5")    return QuantFmt::RTR5;
    if (name == "lm4")     return QuantFmt::LM4;
    if (name == "lm5")     return QuantFmt::LM5;
    if (name == "lm6")     return QuantFmt::LM6;
    if (name == "lm8")     return QuantFmt::LM8;
    if (name == "nvfp4r" || name == "nvfp4") return QuantFmt::NVFP4R;
    if (name == "fp16" || name == "bf16")    return QuantFmt::FP16;
    if (name == "q4_0")                      return QuantFmt::Q4_0;
    if (name == "mean")    return QuantFmt::MEAN;
    if (name == "zero")    return QuantFmt::ZERO;
    return QuantFmt::UNKNOWN;
}

std::string quant_fmt_name(QuantFmt fmt) {
    switch (fmt) {
        case QuantFmt::RTR1:    return "rtr1";
        case QuantFmt::RTR1P5:  return "rtr1p5";
        case QuantFmt::RTR2:    return "rtr2";
        case QuantFmt::RTR2P25: return "rtr2p25";
        case QuantFmt::RTR2P5:  return "rtr2p5";
        case QuantFmt::RTR2P75: return "rtr2p75";
        case QuantFmt::RTR3:    return "rtr3";
        case QuantFmt::RTR3P5:  return "rtr3p5";
        case QuantFmt::RTR4:    return "rtr4";
        case QuantFmt::RTR5:    return "rtr5";
        case QuantFmt::LM4:     return "lm4";
        case QuantFmt::LM5:     return "lm5";
        case QuantFmt::LM6:     return "lm6";
        case QuantFmt::LM8:     return "lm8";
        case QuantFmt::NVFP4R:  return "nvfp4r";
        case QuantFmt::FP16:    return "fp16";
        case QuantFmt::Q4_0:    return "q4_0";
        case QuantFmt::MEAN:    return "mean";
        case QuantFmt::ZERO:    return "zero";
        default:                return "unknown";
    }
}

bool is_rtr_fmt(QuantFmt fmt) {
    switch (fmt) {
        case QuantFmt::RTR1: case QuantFmt::RTR1P5: case QuantFmt::RTR2:
        case QuantFmt::RTR2P25: case QuantFmt::RTR2P5: case QuantFmt::RTR2P75:
        case QuantFmt::RTR3: case QuantFmt::RTR3P5: case QuantFmt::RTR4:
        case QuantFmt::RTR5:
            return true;
        default:
            return false;
    }
}

bool is_lm_fmt(QuantFmt fmt) {
    return fmt == QuantFmt::LM4 || fmt == QuantFmt::LM5 ||
           fmt == QuantFmt::LM6 || fmt == QuantFmt::LM8;
}

RtrSchedule get_rtr_schedule(QuantFmt fmt) {
    switch (fmt) {
        case QuantFmt::RTR1:    return {1, 1,  {0, 0, 0, 0}};
        case QuantFmt::RTR1P5:  return {2, 3,  {2, 0, 0, 0}};       // steps (1, 2)
        case QuantFmt::RTR2:    return {1, 2,  {0, 0, 0, 0}};
        case QuantFmt::RTR2P25: return {4, 9,  {7, 5, 3, 0}};       // steps (2, 2, 2, 3)
        case QuantFmt::RTR2P5:  return {2, 5,  {3, 0, 0, 0}};       // steps (2, 3)
        case QuantFmt::RTR2P75: return {4, 11, {9, 6, 3, 0}};       // steps (2, 3, 3, 3)
        case QuantFmt::RTR3:    return {1, 3,  {0, 0, 0, 0}};
        case QuantFmt::RTR3P5:  return {2, 7,  {4, 0, 0, 0}};       // steps (3, 4)
        case QuantFmt::RTR4:    return {1, 4,  {0, 0, 0, 0}};
        case QuantFmt::RTR5:    return {1, 5,  {0, 0, 0, 0}};
        default: throw std::runtime_error("Not an RTR format");
    }
}

uint32_t rtr_wpr(uint32_t n, QuantFmt fmt) {
    RtrSchedule s = get_rtr_schedule(fmt);
    return ((n / s.period) * s.bits_per_period) / 32;
}

float fp16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t f32_to_fp16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | ((mant + (1u << (shift - 1))) >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

const std::array<float, 16>& e2m1_table() {
    static const std::array<float, 16> tbl = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return tbl;
}

const std::array<float, 256>& e4m3_table() {
    static const std::array<float, 256> tbl = []() {
        std::array<float, 256> t{};
        for (int b = 0; b < 256; ++b) {
            float sign = (b & 0x80) ? -1.0f : 1.0f;
            int exp = (b >> 3) & 0xF;
            int mant = b & 0x7;
            if (exp == 15 && mant == 7) {
                t[b] = 0.0f;
            } else if (exp == 0) {
                t[b] = sign * (static_cast<float>(mant) / 8.0f) * std::ldexp(1.0f, -6);
            } else {
                t[b] = sign * (1.0f + static_cast<float>(mant) / 8.0f) * std::ldexp(1.0f, exp - 7);
            }
        }
        return t;
    }();
    return tbl;
}

void fwht_pow2_inplace(float* __restrict x, size_t n) {
    // Specialized stride-1, stride-2, stride-4 passes in registers (zero L1 bank conflicts)
    if (n >= 4) {
        for (size_t i = 0; i < n; i += 4) {
            float a0 = x[i], a1 = x[i + 1], a2 = x[i + 2], a3 = x[i + 3];
            float b0 = a0 + a1, b1 = a0 - a1;
            float b2 = a2 + a3, b3 = a2 - a3;
            x[i]     = b0 + b2;
            x[i + 1] = b1 + b3;
            x[i + 2] = b0 - b2;
            x[i + 3] = b1 - b3;
        }
    } else if (n == 2) {
        float a = x[0], b = x[1];
        x[0] = a + b; x[1] = a - b;
    }

    for (size_t h = 4; h < n; h <<= 1) {
        const size_t step = h << 1;
        for (size_t i = 0; i < n; i += step) {
            float* __restrict p0 = x + i;
            float* __restrict p1 = x + i + h;
#if defined(__ARM_NEON) || defined(__aarch64__)
            for (size_t j = 0; j < h; j += 4) {
                float32x4_t va = vld1q_f32(p0 + j);
                float32x4_t vb = vld1q_f32(p1 + j);
                vst1q_f32(p0 + j, vaddq_f32(va, vb));
                vst1q_f32(p1 + j, vsubq_f32(va, vb));
            }
#else
            for (size_t j = 0; j < h; ++j) {
                float a = p0[j];
                float b = p1[j];
                p0[j] = a + b;
                p1[j] = a - b;
            }
#endif
        }
    }
    const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vsc = vdupq_n_f32(inv_sqrt_n);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vsc));
    }
    for (; i < n; ++i) x[i] *= inv_sqrt_n;
#else
    for (size_t i = 0; i < n; ++i) {
        x[i] *= inv_sqrt_n;
    }
#endif
}

void block16_rht_in(const float* x, const float* s_blk, float* out, size_t n) {
    for (size_t base = 0; base < n; base += 16) {
        float tmp[16];
        for (int i = 0; i < 16; ++i) {
            tmp[i] = x[base + i] * s_blk[i];
        }
        fwht_pow2_inplace(tmp, 16);
        std::memcpy(out + base, tmp, 16 * sizeof(float));
    }
}

void unpack_signs(const uint8_t* packed, float* out, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint8_t b = packed[i >> 3];
        out[i]     = (b & 1u)   ? 1.0f : -1.0f;
        out[i + 1] = (b & 2u)   ? 1.0f : -1.0f;
        out[i + 2] = (b & 4u)   ? 1.0f : -1.0f;
        out[i + 3] = (b & 8u)   ? 1.0f : -1.0f;
        out[i + 4] = (b & 16u)  ? 1.0f : -1.0f;
        out[i + 5] = (b & 32u)  ? 1.0f : -1.0f;
        out[i + 6] = (b & 64u)  ? 1.0f : -1.0f;
        out[i + 7] = (b & 128u) ? 1.0f : -1.0f;
    }
    for (; i < n; ++i) {
        uint8_t bit = (packed[i >> 3] >> (i & 7)) & 1u;
        out[i] = bit ? 1.0f : -1.0f;
    }
}

void decode_rtr_row(
    const uint32_t* row_words, uint32_t wpr,
    float scale, const float* lut_4096,
    QuantFmt fmt, uint32_t n, float* out)
{
    const RtrSchedule s = get_rtr_schedule(fmt);
    const uint32_t num_periods = n / s.period;

    for (uint32_t c = 0; c < n; ++c) {
        uint32_t p = c / s.period;
        uint32_t r = c % s.period;
        uint32_t bp = (num_periods - 1u - p) * s.bits_per_period + s.offsets[r];
        uint32_t wi = bp >> 5;
        uint32_t off = bp & 31u;
        uint64_t lo = (wi < wpr) ? static_cast<uint64_t>(row_words[wi]) : 0ULL;
        uint64_t hi = (wi + 1u < wpr) ? static_cast<uint64_t>(row_words[wi + 1u]) : 0ULL;
        uint32_t state = static_cast<uint32_t>(((lo | (hi << 32)) >> off) & 4095ULL);
        out[c] = lut_4096[state] * scale;
    }
}

void decode_lm_row(
    const uint8_t* row_bytes,
    float scale, const float* lut,
    QuantFmt fmt, uint32_t n, float* out)
{
    if (fmt == QuantFmt::LM8) {
        for (uint32_t c = 0; c < n; ++c) {
            out[c] = lut[row_bytes[c]] * scale;
        }
    } else if (fmt == QuantFmt::LM4) {
        for (uint32_t i = 0; i < n / 2; ++i) {
            uint8_t b = row_bytes[i];
            out[2 * i]     = lut[b & 0xFu] * scale;
            out[2 * i + 1] = lut[(b >> 4) & 0xFu] * scale;
        }
    } else if (fmt == QuantFmt::LM6) {
        for (uint32_t i = 0, c = 0; c < n; i += 3, c += 4) {
            uint32_t v = static_cast<uint32_t>(row_bytes[i])
                       | (static_cast<uint32_t>(row_bytes[i + 1]) << 8)
                       | (static_cast<uint32_t>(row_bytes[i + 2]) << 16);
            out[c]     = lut[v & 63u] * scale;
            out[c + 1] = lut[(v >> 6) & 63u] * scale;
            out[c + 2] = lut[(v >> 12) & 63u] * scale;
            out[c + 3] = lut[(v >> 18) & 63u] * scale;
        }
    } else if (fmt == QuantFmt::LM5) {
        const auto* words = reinterpret_cast<const uint32_t*>(row_bytes);
        const uint32_t wpr = (5u * n) / 32u;
        for (uint32_t c = 0; c < n; ++c) {
            uint32_t bp = 5u * c;
            uint32_t wi = bp >> 5;
            uint32_t off = bp & 31u;
            uint64_t lo = (wi < wpr) ? static_cast<uint64_t>(words[wi]) : 0ULL;
            uint64_t hi = (wi + 1u < wpr) ? static_cast<uint64_t>(words[wi + 1u]) : 0ULL;
            uint32_t idx = static_cast<uint32_t>(((lo | (hi << 32)) >> off) & 31ULL);
            out[c] = lut[idx] * scale;
        }
    } else {
        throw std::runtime_error("Unsupported LM format");
    }
}

void decode_nvfp4_row(
    const uint8_t* row_codes,
    const uint8_t* row_block_scales,
    float outer,
    uint32_t n, float* out)
{
    const auto& e2m1 = e2m1_table();
    const auto& e4m3 = e4m3_table();
    for (uint32_t blk = 0; blk < n / 16; ++blk) {
        const float bs = e4m3[row_block_scales[blk]] * outer;
        const uint8_t* cptr = row_codes + blk * 8;
        float* dst = out + blk * 16;
        for (int i = 0; i < 8; ++i) {
            uint8_t b = cptr[i];
            dst[2 * i]     = e2m1[b & 0xFu] * bs;
            dst[2 * i + 1] = e2m1[(b >> 4) & 0xFu] * bs;
        }
    }
}

void compute_qwen4_ngram_ids(
    const int64_t* input_ids, size_t T,
    int64_t* prev_ctx, int ngram_size, int heads_per_ngram,
    int64_t eos_token_id,
    const int64_t* layer_multipliers,
    const int64_t* heads_vocab_sizes,
    const int64_t* heads_offsets,
    int64_t* out_ids)
{
    const size_t ctx_len = static_cast<size_t>(ngram_size - 1);
    const size_t S = ctx_len + T;
    const size_t total_heads = ctx_len * static_cast<size_t>(heads_per_ngram);

    std::vector<int64_t> hist(S);
    for (size_t i = 0; i < ctx_len; ++i) hist[i] = prev_ctx[i];
    for (size_t i = 0; i < T; ++i) hist[ctx_len + i] = input_ids[i];

    // Update prev_ctx with last ctx_len tokens
    for (size_t i = 0; i < ctx_len; ++i) {
        prev_ctx[i] = hist[S - ctx_len + i];
    }

    // Compute EOS segment positions
    std::vector<int64_t> pos_in_seg(S);
    int64_t prev_eos_inc = -1;
    for (size_t t = 0; t < S; ++t) {
        int64_t prev_eos = prev_eos_inc;
        pos_in_seg[t] = static_cast<int64_t>(t) - (prev_eos + 1);
        if (hist[t] == eos_token_id) {
            prev_eos_inc = static_cast<int64_t>(t);
        }
    }

    // Compute shifted tokens and hash for positions [ctx_len .. S)
    for (size_t ti = 0; ti < T; ++ti) {
        const size_t t = ctx_len + ti;
        int64_t shifted[8]; // ngram_size <= 8
        shifted[0] = hist[t];
        for (int sh = 1; sh < ngram_size; ++sh) {
            if (pos_in_seg[t] >= sh && t >= static_cast<size_t>(sh)) {
                shifted[sh] = hist[t - static_cast<size_t>(sh)];
            } else {
                shifted[sh] = eos_token_id;
            }
        }

        uint64_t acc = static_cast<uint64_t>(shifted[0]) * static_cast<uint64_t>(layer_multipliers[0]);
        for (int ng = 2; ng <= ngram_size; ++ng) {
            acc ^= static_cast<uint64_t>(shifted[ng - 1]) * static_cast<uint64_t>(layer_multipliers[ng - 1]);
            int64_t mixed = static_cast<int64_t>(acc);
            int s_idx = (ng - 2) * heads_per_ngram;
            for (int h = 0; h < heads_per_ngram; ++h) {
                int hh = s_idx + h;
                int64_t d = heads_vocab_sizes[hh];
                int64_t r = mixed % d;
                if (r < 0) r += d;
                out_ids[ti * total_heads + static_cast<size_t>(hh)] = r + heads_offsets[hh];
            }
        }
    }
}

void quantize_row_q4_0(const float* row, uint32_t cols, uint8_t* out_codes, uint16_t* out_scales_f16) {
    const uint32_t nb = cols / 32;
    for (uint32_t b = 0; b < nb; ++b) {
        const float* src = row + static_cast<size_t>(b) * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(src[i]);
            if (a > amax) amax = a;
        }
        // Symmetric Q4_0: int4 in [-8, +7], stored as uint4 [0..15] = q + 8
        const float d = amax / 7.0f;
        const uint16_t dh = f32_to_fp16(d);
        const float d_eff = fp16_to_f32(dh);
        const float id = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
        out_scales_f16[b] = dh;

        uint8_t* dst = out_codes + static_cast<size_t>(b) * 16;
        for (int i = 0; i < 16; ++i) {
            int q0 = static_cast<int>(std::lrintf(src[i] * id)) + 8;
            int q1 = static_cast<int>(std::lrintf(src[i + 16] * id)) + 8;
            q0 = std::max(0, std::min(15, q0));
            q1 = std::max(0, std::min(15, q1));
            dst[i] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

void decode_q4_0_row(const uint8_t* row_codes, const uint16_t* row_scales_f16, uint32_t cols, float* out) {
    const uint32_t nb = cols / 32;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_f32(row_scales_f16[b]);
        const uint8_t* src = row_codes + static_cast<size_t>(b) * 16;
        float* dst = out + static_cast<size_t>(b) * 32;
        for (int i = 0; i < 16; ++i) {
            uint8_t v = src[i];
            dst[i]      = static_cast<float>(static_cast<int>(v & 0x0F) - 8) * d;
            dst[i + 16] = static_cast<float>(static_cast<int>(v >> 4) - 8) * d;
        }
    }
}

} // namespace lamq
