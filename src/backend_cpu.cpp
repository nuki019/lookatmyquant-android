#include "lamq/backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace lamq {

namespace {

inline float dot_f32(const float* a, const float* b, uint32_t n) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),     vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float32x4_t sum = vaddq_f32(acc0, acc1);
    float res = vaddvq_f32(sum);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
#else
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc0 += a[i]     * b[i];
        acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2];
        acc3 += a[i + 3] * b[i + 3];
    }
    float res = (acc0 + acc1) + (acc2 + acc3);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
#endif
}

inline float row_scale_at(const PackedMatrixView& W, uint32_t r) {
    if (W.scales_f32) return W.scales_f32[r];
    if (W.scales_f16) return fp16_to_f32(W.scales_f16[r]);
    return 1.0f;
}

inline uint32_t extract_12b(const uint32_t* rw, uint32_t wpr, uint32_t bp) {
    uint32_t wi = bp >> 5;
    uint32_t off = bp & 31u;
    uint64_t lo = (wi < wpr) ? static_cast<uint64_t>(rw[wi]) : 0ULL;
    uint64_t hi = (wi + 1u < wpr) ? static_cast<uint64_t>(rw[wi + 1u]) : 0ULL;
    return static_cast<uint32_t>(((lo | (hi << 32)) >> off) & 4095ULL);
}

inline void apply_post_adapters(const PackedMatrixView& W, const float* x_orig, float* y) {
    if (W.row_scale) {
        for (uint32_t r = 0; r < W.rows; ++r) y[r] *= W.row_scale[r];
    }
    if (W.lora_rank > 0 && W.lora_A && W.lora_B) {
        thread_local std::vector<float> tmp;
        tmp.resize(W.lora_rank);
        for (uint32_t k = 0; k < W.lora_rank; ++k) {
            tmp[k] = dot_f32(W.lora_A + static_cast<size_t>(k) * W.cols, x_orig, W.cols);
        }
        for (uint32_t r = 0; r < W.rows; ++r) {
            y[r] += dot_f32(W.lora_B + static_cast<size_t>(r) * W.lora_rank, tmp.data(), W.lora_rank);
        }
    }
}

} // namespace

void CpuNeonBackend::fused_gemv_raw(const PackedMatrixView& W, const float* xr, float* y) {
    const uint32_t rows = W.rows;
    const uint32_t cols = W.cols;

    if (W.fmt == QuantFmt::FP16) {
        #pragma omp parallel for schedule(guided) if(rows >= 64)
        for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
            const uint16_t* row = W.dense_u16 + static_cast<size_t>(r) * cols;
            float acc = 0.0f;
            if (W.dense_dtype == DType::BF16) {
                for (uint32_t c = 0; c < cols; ++c) acc += bf16_to_f32(row[c]) * xr[c];
            } else {
                for (uint32_t c = 0; c < cols; ++c) acc += fp16_to_f32(row[c]) * xr[c];
            }
            y[r] = acc;
        }
        return;
    }

    if (is_rtr_fmt(W.fmt)) {
        const RtrSchedule sched = get_rtr_schedule(W.fmt);
        const uint32_t wpr = rtr_wpr(cols, W.fmt);
        const auto* words = reinterpret_cast<const uint32_t*>(W.codes);
        const float* lut = W.lut;

        auto load64_safe = [wpr](const uint32_t* rw, uint32_t wi) -> uint64_t {
            if (wi + 1u < wpr) {
                uint64_t v;
                std::memcpy(&v, rw + wi, sizeof(uint64_t));
                return v;
            }
            return (wi < wpr) ? static_cast<uint64_t>(rw[wi]) : 0ULL;
        };

        if (sched.period == 1u && sched.bits_per_period == 3u && (cols & 31u) == 0u) {
            // Ultra-fast specialized RTR3: 3 uint32 words + peek w3 = 32 consecutive columns, ARM NEON vfmaq_f32!
            const uint32_t n_blk32 = cols >> 5;
            #pragma omp parallel for schedule(guided) if(rows >= 64)
            for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
                const uint32_t* rw = words + static_cast<size_t>(r) * wpr;
#if defined(__ARM_NEON) || defined(__aarch64__)
                float32x4_t v0 = vdupq_n_f32(0.0f);
                float32x4_t v1 = vdupq_n_f32(0.0f);
                for (uint32_t blk = 0; blk < n_blk32; ++blk) {
                    uint32_t wb = (n_blk32 - 1u - blk) * 3u;
                    uint32_t c_end = (blk << 5) + 31u;
                    uint32_t w0 = rw[wb];
                    uint32_t w1 = rw[wb + 1u];
                    uint32_t w2 = rw[wb + 2u];
                    uint32_t w3 = (wb + 3u < wpr) ? rw[wb + 3u] : 0u;
                    const float* xp = xr + (blk << 5);
                    float l0[4] = {
                        lut[((w2 >> 29u) | (w3 << 3u)) & 4095u],
                        lut[((w2 >> 26u) | (w3 << 6u)) & 4095u],
                        lut[((w2 >> 23u) | (w3 << 9u)) & 4095u],
                        lut[(w2 >> 20u) & 4095u]
                    };
                    float l1[4] = {
                        lut[(w2 >> 17u) & 4095u],
                        lut[(w2 >> 14u) & 4095u],
                        lut[(w2 >> 11u) & 4095u],
                        lut[(w2 >> 8u) & 4095u]
                    };
                    float l2[4] = {
                        lut[(w2 >> 5u) & 4095u],
                        lut[(w2 >> 2u) & 4095u],
                        lut[((w1 >> 31u) | (w2 << 1u)) & 4095u],
                        lut[((w1 >> 28u) | (w2 << 4u)) & 4095u]
                    };
                    float l3[4] = {
                        lut[((w1 >> 25u) | (w2 << 7u)) & 4095u],
                        lut[((w1 >> 22u) | (w2 << 10u)) & 4095u],
                        lut[(w1 >> 19u) & 4095u],
                        lut[(w1 >> 16u) & 4095u]
                    };
                    float l4[4] = {
                        lut[(w1 >> 13u) & 4095u],
                        lut[(w1 >> 10u) & 4095u],
                        lut[(w1 >> 7u) & 4095u],
                        lut[(w1 >> 4u) & 4095u]
                    };
                    float l5[4] = {
                        lut[(w1 >> 1u) & 4095u],
                        lut[((w0 >> 30u) | (w1 << 2u)) & 4095u],
                        lut[((w0 >> 27u) | (w1 << 5u)) & 4095u],
                        lut[((w0 >> 24u) | (w1 << 8u)) & 4095u]
                    };
                    float l6[4] = {
                        lut[((w0 >> 21u) | (w1 << 11u)) & 4095u],
                        lut[(w0 >> 18u) & 4095u],
                        lut[(w0 >> 15u) & 4095u],
                        lut[(w0 >> 12u) & 4095u]
                    };
                    float l7[4] = {
                        lut[(w0 >> 9u) & 4095u],
                        lut[(w0 >> 6u) & 4095u],
                        lut[(w0 >> 3u) & 4095u],
                        lut[w0 & 4095u]
                    };
                    (void)c_end;
                    v0 = vfmaq_f32(v0, vld1q_f32(l0), vld1q_f32(xp));
                    v1 = vfmaq_f32(v1, vld1q_f32(l1), vld1q_f32(xp + 4));
                    v0 = vfmaq_f32(v0, vld1q_f32(l2), vld1q_f32(xp + 8));
                    v1 = vfmaq_f32(v1, vld1q_f32(l3), vld1q_f32(xp + 12));
                    v0 = vfmaq_f32(v0, vld1q_f32(l4), vld1q_f32(xp + 16));
                    v1 = vfmaq_f32(v1, vld1q_f32(l5), vld1q_f32(xp + 20));
                    v0 = vfmaq_f32(v0, vld1q_f32(l6), vld1q_f32(xp + 24));
                    v1 = vfmaq_f32(v1, vld1q_f32(l7), vld1q_f32(xp + 28));
                }
                float acc = vaddvq_f32(vaddq_f32(v0, v1));
#else
                float acc = 0.0f;
                for (uint32_t c = 0; c < cols; ++c) {
                    acc += lut[extract_12b(rw, wpr, (cols - 1u - c) * 3u)] * xr[c];
                }
#endif
                y[r] = acc * row_scale_at(W, static_cast<uint32_t>(r));
            }
        } else if (sched.period == 1u && sched.bits_per_period == 2u && (cols & 15u) == 0u) {
            // Ultra-fast specialized RTR2: 1 uint32 word + peek w1 = 16 consecutive columns, ARM NEON vfmaq_f32!
            const uint32_t n_blk16 = cols >> 4;
            #pragma omp parallel for schedule(guided) if(rows >= 64)
            for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
                const uint32_t* rw = words + static_cast<size_t>(r) * wpr;
#if defined(__ARM_NEON) || defined(__aarch64__)
                float32x4_t v0 = vdupq_n_f32(0.0f);
                float32x4_t v1 = vdupq_n_f32(0.0f);
                for (uint32_t blk = 0; blk < n_blk16; ++blk) {
                    uint32_t wb = n_blk16 - 1u - blk;
                    uint64_t w64 = load64_safe(rw, wb);
                    const float* xp = xr + (blk << 4);
                    float l0[4] = {lut[(w64 >> 30) & 4095u], lut[(w64 >> 28) & 4095u], lut[(w64 >> 26) & 4095u], lut[(w64 >> 24) & 4095u]};
                    float l1[4] = {lut[(w64 >> 22) & 4095u], lut[(w64 >> 20) & 4095u], lut[(w64 >> 18) & 4095u], lut[(w64 >> 16) & 4095u]};
                    float l2[4] = {lut[(w64 >> 14) & 4095u], lut[(w64 >> 12) & 4095u], lut[(w64 >> 10) & 4095u], lut[(w64 >> 8) & 4095u]};
                    float l3[4] = {lut[(w64 >> 6) & 4095u],  lut[(w64 >> 4) & 4095u],  lut[(w64 >> 2) & 4095u],  lut[w64 & 4095u]};
                    v0 = vfmaq_f32(v0, vld1q_f32(l0), vld1q_f32(xp));
                    v1 = vfmaq_f32(v1, vld1q_f32(l1), vld1q_f32(xp + 4));
                    v0 = vfmaq_f32(v0, vld1q_f32(l2), vld1q_f32(xp + 8));
                    v1 = vfmaq_f32(v1, vld1q_f32(l3), vld1q_f32(xp + 12));
                }
                float acc = vaddvq_f32(vaddq_f32(v0, v1));
#else
                float acc = 0.0f;
                for (uint32_t c = 0; c < cols; ++c) {
                    acc += lut[extract_12b(rw, wpr, (cols - 1u - c) * 2u)] * xr[c];
                }
#endif
                y[r] = acc * row_scale_at(W, static_cast<uint32_t>(r));
            }
        } else if (sched.period == 1u) {
            const uint32_t bpp = sched.bits_per_period;
            #pragma omp parallel for schedule(guided) if(rows >= 64)
            for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
                const uint32_t* rw = words + static_cast<size_t>(r) * wpr;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                uint32_t bp = (cols - 1u) * bpp;
                uint32_t c = 0;
                for (; c + 4 <= cols; c += 4) {
                    a0 += lut[extract_12b(rw, wpr, bp)]           * xr[c];
                    a1 += lut[extract_12b(rw, wpr, bp - bpp)]     * xr[c + 1];
                    a2 += lut[extract_12b(rw, wpr, bp - 2 * bpp)] * xr[c + 2];
                    a3 += lut[extract_12b(rw, wpr, bp - 3 * bpp)] * xr[c + 3];
                    bp -= 4 * bpp;
                }
                float acc = (a0 + a1) + (a2 + a3);
                for (; c < cols; ++c) {
                    acc += lut[extract_12b(rw, wpr, (cols - 1u - c) * bpp)] * xr[c];
                }
                y[r] = acc * row_scale_at(W, static_cast<uint32_t>(r));
            }
        } else if (sched.period == 2u) {
            // Specialized branch-free 64-bit load + ARM NEON kernel for rtr1p5, rtr2p5, rtr3p5
            const uint32_t bpp = sched.bits_per_period;
            const uint32_t off0 = sched.offsets[0];
            const uint32_t off1 = sched.offsets[1];
            const uint32_t num_p = cols >> 1;
            #pragma omp parallel for schedule(guided) if(rows >= 64)
            for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
                const uint32_t* rw = words + static_cast<size_t>(r) * wpr;
#if defined(__ARM_NEON) || defined(__aarch64__)
                float32x4_t vacc = vdupq_n_f32(0.0f);
                uint32_t base_bp = (num_p - 1u) * bpp;
                uint32_t p = 0;
                for (; p + 2 <= num_p; p += 2) {
                    uint32_t bpA = base_bp;
                    uint32_t bpB = base_bp - bpp;
                    uint32_t wiA = bpA >> 5; uint32_t shA = bpA & 31u;
                    uint32_t wiB = bpB >> 5; uint32_t shB = bpB & 31u;
                    uint64_t wA = load64_safe(rw, wiA);
                    uint64_t wB = (wiB == wiA) ? wA : load64_safe(rw, wiB);
                    float l[4] = {
                        lut[(wA >> (shA + off0)) & 4095u],
                        lut[(wA >> (shA + off1)) & 4095u],
                        lut[(wB >> (shB + off0)) & 4095u],
                        lut[(wB >> (shB + off1)) & 4095u]
                    };
                    vacc = vfmaq_f32(vacc, vld1q_f32(l), vld1q_f32(xr + (p << 1)));
                    base_bp -= 2 * bpp;
                }
                float acc = vaddvq_f32(vacc);
                for (; p < num_p; ++p) {
                    uint32_t c = p << 1;
                    acc += lut[extract_12b(rw, wpr, base_bp + off0)] * xr[c]
                         + lut[extract_12b(rw, wpr, base_bp + off1)] * xr[c + 1];
                    base_bp -= bpp;
                }
                y[r] = acc * row_scale_at(W, static_cast<uint32_t>(r));
#else
                float a0 = 0.0f, a1 = 0.0f;
                uint32_t base_bp = (num_p - 1u) * bpp;
                for (uint32_t p = 0; p < num_p; ++p) {
                    uint32_t c = p << 1;
                    a0 += lut[extract_12b(rw, wpr, base_bp + off0)] * xr[c];
                    a1 += lut[extract_12b(rw, wpr, base_bp + off1)] * xr[c + 1];
                    base_bp -= bpp;
                }
                y[r] = (a0 + a1) * row_scale_at(W, static_cast<uint32_t>(r));
#endif
            }
        } else {
            // Period 4 (rtr2p25, rtr2p75) — single 64-bit load + ARM NEON 4-col FMA
            const uint32_t bpp = sched.bits_per_period;
            const uint32_t o0 = sched.offsets[0], o1 = sched.offsets[1], o2 = sched.offsets[2], o3 = sched.offsets[3];
            const uint32_t num_p = cols >> 2;
            #pragma omp parallel for schedule(guided) if(rows >= 64)
            for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
                const uint32_t* rw = words + static_cast<size_t>(r) * wpr;
#if defined(__ARM_NEON) || defined(__aarch64__)
                float32x4_t vacc = vdupq_n_f32(0.0f);
                uint32_t base_bp = (num_p - 1u) * bpp;
                for (uint32_t p = 0; p < num_p; ++p) {
                    uint32_t wi = base_bp >> 5;
                    uint32_t sh = base_bp & 31u;
                    uint64_t w64 = load64_safe(rw, wi);
                    float l[4] = {
                        lut[(w64 >> (sh + o0)) & 4095u],
                        lut[(w64 >> (sh + o1)) & 4095u],
                        lut[(w64 >> (sh + o2)) & 4095u],
                        lut[(w64 >> (sh + o3)) & 4095u]
                    };
                    vacc = vfmaq_f32(vacc, vld1q_f32(l), vld1q_f32(xr + (p << 2)));
                    base_bp -= bpp;
                }
                y[r] = vaddvq_f32(vacc) * row_scale_at(W, static_cast<uint32_t>(r));
#else
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                uint32_t base_bp = (num_p - 1u) * bpp;
                for (uint32_t p = 0; p < num_p; ++p) {
                    uint32_t c = p << 2;
                    a0 += lut[extract_12b(rw, wpr, base_bp + o0)] * xr[c];
                    a1 += lut[extract_12b(rw, wpr, base_bp + o1)] * xr[c + 1];
                    a2 += lut[extract_12b(rw, wpr, base_bp + o2)] * xr[c + 2];
                    a3 += lut[extract_12b(rw, wpr, base_bp + o3)] * xr[c + 3];
                    base_bp -= bpp;
                }
                y[r] = ((a0 + a1) + (a2 + a3)) * row_scale_at(W, static_cast<uint32_t>(r));
#endif
            }
        }
        return;
    }

    if (is_lm_fmt(W.fmt)) {
        size_t stride = 0;
        if (W.fmt == QuantFmt::LM8) stride = cols;
        else if (W.fmt == QuantFmt::LM4) stride = cols / 2;
        else if (W.fmt == QuantFmt::LM6) stride = (3 * cols) / 4;
        else if (W.fmt == QuantFmt::LM5) stride = (5 * cols) / 8;

        const float* lut = W.lut;
        #pragma omp parallel for schedule(guided) if(rows >= 64)
        for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
            const uint8_t* rb = W.codes + static_cast<size_t>(r) * stride;
            float acc = 0.0f;
            if (W.fmt == QuantFmt::LM8) {
#if defined(__ARM_NEON) || defined(__aarch64__)
                float32x4_t v0 = vdupq_n_f32(0.0f);
                float32x4_t v1 = vdupq_n_f32(0.0f);
                uint32_t c = 0;
                for (; c + 8 <= cols; c += 8) {
                    float l0[4] = {lut[rb[c]],     lut[rb[c + 1]], lut[rb[c + 2]], lut[rb[c + 3]]};
                    float l1[4] = {lut[rb[c + 4]], lut[rb[c + 5]], lut[rb[c + 6]], lut[rb[c + 7]]};
                    v0 = vfmaq_f32(v0, vld1q_f32(l0), vld1q_f32(xr + c));
                    v1 = vfmaq_f32(v1, vld1q_f32(l1), vld1q_f32(xr + c + 4));
                }
                acc = vaddvq_f32(vaddq_f32(v0, v1));
                for (; c < cols; ++c) acc += lut[rb[c]] * xr[c];
#else
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                uint32_t c = 0;
                for (; c + 4 <= cols; c += 4) {
                    a0 += lut[rb[c]]     * xr[c];
                    a1 += lut[rb[c + 1]] * xr[c + 1];
                    a2 += lut[rb[c + 2]] * xr[c + 2];
                    a3 += lut[rb[c + 3]] * xr[c + 3];
                }
                acc = (a0 + a1) + (a2 + a3);
                for (; c < cols; ++c) acc += lut[rb[c]] * xr[c];
#endif
            } else if (W.fmt == QuantFmt::LM4) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                uint32_t i = 0, n2 = cols / 2;
                for (; i + 2 <= n2; i += 2) {
                    uint8_t b0 = rb[i], b1 = rb[i + 1];
                    a0 += lut[b0 & 0xFu] * xr[2 * i];
                    a1 += lut[(b0 >> 4) & 0xFu] * xr[2 * i + 1];
                    a2 += lut[b1 & 0xFu] * xr[2 * i + 2];
                    a3 += lut[(b1 >> 4) & 0xFu] * xr[2 * i + 3];
                }
                acc = (a0 + a1) + (a2 + a3);
                for (; i < n2; ++i) {
                    uint8_t b = rb[i];
                    acc += lut[b & 0xFu] * xr[2 * i] + lut[(b >> 4) & 0xFu] * xr[2 * i + 1];
                }
            } else if (W.fmt == QuantFmt::LM6) {
#if defined(__ARM_NEON) || defined(__aarch64__)
                float32x4_t vacc = vdupq_n_f32(0.0f);
                for (uint32_t i = 0, c = 0; c < cols; i += 3, c += 4) {
                    uint32_t v = static_cast<uint32_t>(rb[i])
                               | (static_cast<uint32_t>(rb[i + 1]) << 8)
                               | (static_cast<uint32_t>(rb[i + 2]) << 16);
                    float l[4] = {lut[v & 63u], lut[(v >> 6) & 63u], lut[(v >> 12) & 63u], lut[(v >> 18) & 63u]};
                    vacc = vfmaq_f32(vacc, vld1q_f32(l), vld1q_f32(xr + c));
                }
                acc = vaddvq_f32(vacc);
#else
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t i = 0, c = 0; c < cols; i += 3, c += 4) {
                    uint32_t v = static_cast<uint32_t>(rb[i])
                               | (static_cast<uint32_t>(rb[i + 1]) << 8)
                               | (static_cast<uint32_t>(rb[i + 2]) << 16);
                    a0 += lut[v & 63u] * xr[c];
                    a1 += lut[(v >> 6) & 63u] * xr[c + 1];
                    a2 += lut[(v >> 12) & 63u] * xr[c + 2];
                    a3 += lut[(v >> 18) & 63u] * xr[c + 3];
                }
                acc = (a0 + a1) + (a2 + a3);
#endif
            } else if (W.fmt == QuantFmt::LM5) {
                // Branch-free 5-byte (40-bit) -> 8 x 5-bit indices unroll
#if defined(__ARM_NEON) || defined(__aarch64__)
                float32x4_t v0 = vdupq_n_f32(0.0f);
                float32x4_t v1 = vdupq_n_f32(0.0f);
                for (uint32_t bi = 0, c = 0; c < cols; bi += 5, c += 8) {
                    uint64_t v = static_cast<uint64_t>(rb[bi])
                               | (static_cast<uint64_t>(rb[bi + 1]) << 8)
                               | (static_cast<uint64_t>(rb[bi + 2]) << 16)
                               | (static_cast<uint64_t>(rb[bi + 3]) << 24)
                               | (static_cast<uint64_t>(rb[bi + 4]) << 32);
                    float l0[4] = {lut[v & 31u], lut[(v >> 5) & 31u], lut[(v >> 10) & 31u], lut[(v >> 15) & 31u]};
                    float l1[4] = {lut[(v >> 20) & 31u], lut[(v >> 25) & 31u], lut[(v >> 30) & 31u], lut[(v >> 35) & 31u]};
                    v0 = vfmaq_f32(v0, vld1q_f32(l0), vld1q_f32(xr + c));
                    v1 = vfmaq_f32(v1, vld1q_f32(l1), vld1q_f32(xr + c + 4));
                }
                acc = vaddvq_f32(vaddq_f32(v0, v1));
#else
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t bi = 0, c = 0; c < cols; bi += 5, c += 8) {
                    uint64_t v = static_cast<uint64_t>(rb[bi])
                               | (static_cast<uint64_t>(rb[bi + 1]) << 8)
                               | (static_cast<uint64_t>(rb[bi + 2]) << 16)
                               | (static_cast<uint64_t>(rb[bi + 3]) << 24)
                               | (static_cast<uint64_t>(rb[bi + 4]) << 32);
                    a0 += lut[v & 31u] * xr[c]           + lut[(v >> 20) & 31u] * xr[c + 4];
                    a1 += lut[(v >> 5) & 31u] * xr[c + 1]  + lut[(v >> 25) & 31u] * xr[c + 5];
                    a2 += lut[(v >> 10) & 31u] * xr[c + 2] + lut[(v >> 30) & 31u] * xr[c + 6];
                    a3 += lut[(v >> 15) & 31u] * xr[c + 3] + lut[(v >> 35) & 31u] * xr[c + 7];
                }
                acc = (a0 + a1) + (a2 + a3);
#endif
            }
            y[r] = acc * row_scale_at(W, static_cast<uint32_t>(r));
        }
        return;
    }

    if (W.fmt == QuantFmt::NVFP4R) {
        const auto& e2m1 = e2m1_table();
        const auto& e4m3 = e4m3_table();
        const uint32_t n_blocks = cols / 16;

        #pragma omp parallel for schedule(guided) if(rows >= 64)
        for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
            const uint8_t* rc = W.codes + static_cast<size_t>(r) * (cols / 2);
            const uint8_t* rs = W.block_scales + static_cast<size_t>(r) * n_blocks;
            float acc = 0.0f;
            for (uint32_t blk = 0; blk < n_blocks; ++blk) {
                const float bs = e4m3[rs[blk]] * W.outer;
                const uint8_t* cptr = rc + blk * 8;
                const float* xptr = xr + blk * 16;
#if defined(__ARM_NEON) || defined(__aarch64__)
                float32x4_t v0 = vdupq_n_f32(0.0f);
                float32x4_t v1 = vdupq_n_f32(0.0f);
                for (int i = 0; i < 8; i += 4) {
                    uint8_t b0 = cptr[i], b1 = cptr[i + 1], b2 = cptr[i + 2], b3 = cptr[i + 3];
                    float l0[4] = {e2m1[b0 & 0xFu], e2m1[b0 >> 4], e2m1[b1 & 0xFu], e2m1[b1 >> 4]};
                    float l1[4] = {e2m1[b2 & 0xFu], e2m1[b2 >> 4], e2m1[b3 & 0xFu], e2m1[b3 >> 4]};
                    v0 = vfmaq_f32(v0, vld1q_f32(l0), vld1q_f32(xptr + 2 * i));
                    v1 = vfmaq_f32(v1, vld1q_f32(l1), vld1q_f32(xptr + 2 * i + 4));
                }
                acc += vaddvq_f32(vaddq_f32(v0, v1)) * bs;
#else
                float bsum = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    uint8_t b = cptr[i];
                    bsum += e2m1[b & 0xFu] * xptr[2 * i] + e2m1[(b >> 4) & 0xFu] * xptr[2 * i + 1];
                }
                acc += bsum * bs;
#endif
            }
            y[r] = acc;
        }
        return;
    }

    if (W.fmt == QuantFmt::Q4_0) {
        const uint32_t nb = cols / 32;
        const size_t q_stride = static_cast<size_t>(nb) * 16;
        thread_local std::vector<int8_t> qx_buf;
        thread_local std::vector<float>  sx_buf;
        qx_buf.resize(cols);
        sx_buf.resize(nb);
        int8_t* qx = qx_buf.data();
        float*  sx = sx_buf.data();

        // Quantize activation vector x to Q8_0 (block-32) once per GEMV (ARM NEON vectorized!)
        for (uint32_t b = 0; b < nb; ++b) {
            const float* xp = xr + static_cast<size_t>(b) * 32;
            int8_t* qp = qx + static_cast<size_t>(b) * 32;
#if defined(__aarch64__)
            float32x4_t vmax0 = vabsq_f32(vld1q_f32(xp));
            float32x4_t vmax1 = vabsq_f32(vld1q_f32(xp + 4));
            float32x4_t vmax2 = vabsq_f32(vld1q_f32(xp + 8));
            float32x4_t vmax3 = vabsq_f32(vld1q_f32(xp + 12));
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xp + 16)));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xp + 20)));
            vmax2 = vmaxq_f32(vmax2, vabsq_f32(vld1q_f32(xp + 24)));
            vmax3 = vmaxq_f32(vmax3, vabsq_f32(vld1q_f32(xp + 28)));
            float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3)));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            sx[b] = d;
            float32x4_t vid = vdupq_n_f32(id);
            for (int i = 0; i < 32; i += 16) {
                int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + i),      vid));
                int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + i + 4),  vid));
                int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + i + 8),  vid));
                int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + i + 12), vid));
                int16x8_t q01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                int16x8_t q23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                vst1q_s8(qp + i, vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23)));
            }
#else
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) { float a = std::fabs(xp[i]); if (a > amax) amax = a; }
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            sx[b] = d;
            for (int i = 0; i < 32; ++i) qp[i] = static_cast<int8_t>(std::lrintf(xp[i] * id));
#endif
        }

        const uint8_t* qs_base = W.codes;
        const uint16_t* sc_base = W.scales_f16;

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        // 4-row unrolled sdot kernel (reuses x 4x + vpaddq_s32 parallel reduction: 1.85x faster than 1-row!)
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        const int8x16_t off8 = vdupq_n_s8(8);
        const auto* sc_f16 = reinterpret_cast<const __fp16*>(sc_base);
        const int64_t r4_end = static_cast<int64_t>(rows & ~3u);

        #pragma omp parallel for schedule(guided) if(rows >= 64)
        for (int64_t r = 0; r < r4_end; r += 4) {
            const uint8_t* qr0 = qs_base + static_cast<size_t>(r) * q_stride;
            const uint8_t* qr1 = qr0 + q_stride;
            const uint8_t* qr2 = qr1 + q_stride;
            const uint8_t* qr3 = qr2 + q_stride;
            const __fp16*  sr0 = sc_f16 + static_cast<size_t>(r) * nb;
            const __fp16*  sr1 = sr0 + nb;
            const __fp16*  sr2 = sr1 + nb;
            const __fp16*  sr3 = sr2 + nb;

            float32x4_t acc = vdupq_n_f32(0.0f);
            for (uint32_t b = 0; b < nb; ++b) {
                __builtin_prefetch(qr0 + b * 16 + 128, 0, 1);
                __builtin_prefetch(qr1 + b * 16 + 128, 0, 1);
                __builtin_prefetch(qr2 + b * 16 + 128, 0, 1);
                __builtin_prefetch(qr3 + b * 16 + 128, 0, 1);
                int8x16_t x0 = vld1q_s8(qx + b * 32);
                int8x16_t x1 = vld1q_s8(qx + b * 32 + 16);

                uint8x16_t p0 = vld1q_u8(qr0 + b * 16);
                uint8x16_t p1 = vld1q_u8(qr1 + b * 16);
                uint8x16_t p2 = vld1q_u8(qr2 + b * 16);
                uint8x16_t p3 = vld1q_u8(qr3 + b * 16);

                int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)), off8), x0),
                                         vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), off8), x1);
                int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)), off8), x0),
                                         vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), off8), x1);
                int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p2, mask_lo)), off8), x0),
                                         vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), off8), x1);
                int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p3, mask_lo)), off8), x0),
                                         vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), off8), x1);

                int32x4_t p01 = vpaddq_s32(d0, d1);
                int32x4_t p23 = vpaddq_s32(d2, d3);
                int32x4_t sums = vpaddq_s32(p01, p23);
                float16x4_t sh = {sr0[b], sr1[b], sr2[b], sr3[b]};
                float32x4_t sc = vmulq_n_f32(vcvt_f32_f16(sh), sx[b]);
                acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), sc);
            }
            vst1q_f32(y + r, acc);
        }
        for (uint32_t r = static_cast<uint32_t>(r4_end); r < rows; ++r) {
            const uint8_t* qr = qs_base + static_cast<size_t>(r) * q_stride;
            const __fp16*  sr = sc_f16 + static_cast<size_t>(r) * nb;
            float acc = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                uint8x16_t p = vld1q_u8(qr + b * 16);
                int8x16_t x0 = vld1q_s8(qx + b * 32);
                int8x16_t x1 = vld1q_s8(qx + b * 32 + 16);
                int32x4_t dot = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p, mask_lo)), off8), x0),
                                          vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p, 4)), off8), x1);
                acc += static_cast<float>(vaddvq_s32(dot)) * (static_cast<float>(sr[b]) * sx[b]);
            }
            y[r] = acc;
        }
#else
        #pragma omp parallel for schedule(guided) if(rows >= 64)
        for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
            const uint8_t* qr = qs_base + static_cast<size_t>(r) * q_stride;
            const uint16_t* sr = sc_base + static_cast<size_t>(r) * nb;
            float acc = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* qp = qr + b * 16;
                const int8_t* xp0 = qx + b * 32;
                const int8_t* xp1 = xp0 + 16;
                int32_t isum = 0;
                for (int i = 0; i < 16; ++i) {
                    uint8_t v = qp[i];
                    isum += (static_cast<int32_t>(v & 0x0F) - 8) * static_cast<int32_t>(xp0[i])
                          + (static_cast<int32_t>(v >> 4) - 8)   * static_cast<int32_t>(xp1[i]);
                }
                acc += static_cast<float>(isum) * (fp16_to_f32(sr[b]) * sx[b]);
            }
            y[r] = acc;
        }
#endif
        return;
    }

    throw std::runtime_error("Unsupported QuantFmt in CpuNeonBackend::fused_gemv_raw");
}

void CpuNeonBackend::packed_gemv(const PackedMatrixView& W, const float* x, float* y) {
    thread_local std::vector<float> xr_buf;
    const float* xr = x;

    if (!W.x_is_prerotated) {
        if (W.fmt == QuantFmt::NVFP4R && W.s_blk) {
            xr_buf.resize(W.cols);
            block16_rht_in(x, W.s_blk, xr_buf.data(), W.cols);
            xr = xr_buf.data();
        } else if (W.s_in) {
            xr_buf.resize(W.cols);
            for (uint32_t c = 0; c < W.cols; ++c) xr_buf[c] = x[c] * W.s_in[c];
            fwht_pow2_inplace(xr_buf.data(), W.cols);
            xr = xr_buf.data();
        }
    }

    fused_gemv_raw(W, xr, y);

    if (W.s_out && W.fmt != QuantFmt::NVFP4R) {
        fwht_pow2_inplace(y, W.rows);
        for (uint32_t r = 0; r < W.rows; ++r) y[r] *= W.s_out[r];
    }

    apply_post_adapters(W, x, y);
}

void CpuNeonBackend::dense_gemv_f32(const float* W, uint32_t rows, uint32_t cols, const float* x, float* y) {
    #pragma omp parallel for schedule(guided) if(rows >= 64)
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        y[r] = dot_f32(W + static_cast<size_t>(r) * cols, x, cols);
    }
}

void CpuNeonBackend::rmsnorm_1plus(const float* x, const float* w, float* y,
                                   uint32_t dim, float eps, uint32_t group_size)
{
    uint32_t gs = (group_size > 0) ? group_size : dim;
    uint32_t groups = dim / gs;
    for (uint32_t g = 0; g < groups; ++g) {
        const float* xg = x + g * gs;
        const float* wg = w + g * gs;
        float* yg = y + g * gs;
        float ss = dot_f32(xg, xg, gs);
        float inv = 1.0f / std::sqrt(ss / static_cast<float>(gs) + eps);
        for (uint32_t i = 0; i < gs; ++i) {
            yg[i] = (xg[i] * inv) * (1.0f + wg[i]);
        }
    }
}

void CpuNeonBackend::rmsnorm_gated(const float* x, const float* gate, const float* w, float* y,
                                   uint32_t dim, float eps, bool use_silu)
{
    float ss = dot_f32(x, x, dim);
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
    for (uint32_t i = 0; i < dim; ++i) {
        float normed = bf16_to_f32(f32_to_bf16(x[i] * inv)) * w[i];
        float g = gate[i];
        float sig = 1.0f / (1.0f + std::exp(-g));
        y[i] = normed * (use_silu ? (g * sig) : sig);
    }
}

} // namespace lamq
