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
        thread_local Q8Vec qx;
        quantize_q8_0(xr, cols, qx);
        q4_0_gemv_prequant(W, qx, y, true);
        return;
    }

    throw std::runtime_error("Unsupported QuantFmt in CpuNeonBackend::fused_gemv_raw");
}

void CpuNeonBackend::quantize_q8_0(const float* x, uint32_t cols, Q8Vec& out) {
    const uint32_t nb = cols / 32;
    out.cols = cols;
    out.q.resize(cols);
    out.s.resize(nb);
    out.sum8.resize(nb);
    int8_t*  qx = out.q.data();
    float*   sx = out.s.data();
    int32_t* s8 = out.sum8.data();

    for (uint32_t b = 0; b < nb; ++b) {
        const float* xp = x + static_cast<size_t>(b) * 32;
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

        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp),      vid));
        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 4),  vid));
        int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 8),  vid));
        int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 12), vid));
        int8x16_t lo = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))),
                                   vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3))));
        vst1q_s8(qp, lo);

        int32x4_t q4 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 16), vid));
        int32x4_t q5 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 20), vid));
        int32x4_t q6 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 24), vid));
        int32x4_t q7 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 28), vid));
        int8x16_t hi = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5))),
                                   vqmovn_s16(vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7))));
        vst1q_s8(qp + 16, hi);

        int32_t bsum = static_cast<int32_t>(vaddlvq_s8(lo)) + static_cast<int32_t>(vaddlvq_s8(hi));
        s8[b] = bsum * 8;
#else
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) { float a = std::fabs(xp[i]); if (a > amax) amax = a; }
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        sx[b] = d;
        int32_t bsum = 0;
        for (int i = 0; i < 32; ++i) {
            int8_t qv = static_cast<int8_t>(std::lrintf(xp[i] * id));
            qp[i] = qv;
            bsum += qv;
        }
        s8[b] = bsum * 8;
#endif
    }
}

void CpuNeonBackend::q4_0_gemv_prequant(const PackedMatrixView& W, const Q8Vec& qv, float* y, bool allow_omp) {
    const uint32_t rows = W.rows;
    const uint32_t cols = W.cols;
    const uint32_t nb = cols / 32;
    const size_t q_stride = static_cast<size_t>(nb) * 16;
    const int8_t*  qx = qv.q.data();
    const float*   sx = qv.s.data();
    const int32_t* s8 = qv.sum8.data();
    const uint8_t*  qs_base = W.codes;
    const uint16_t* sc_base = W.scales_f16;

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    // 4-row unrolled, 2-block unrolled, ZERO-vsubq_s8 sdot kernel!
    // Identity: sum((q_i - 8) * x_i) = sum(q_i * x_i) - 8 * sum(x_i)
    // Since q_i in [0..15] is already a valid non-negative int8_t, we skip all 8 vsubq_s8 per block!
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const auto* sc_f16 = reinterpret_cast<const __fp16*>(sc_base);
    const int64_t r4_end = static_cast<int64_t>(rows & ~3u);
    const bool use_omp = allow_omp && (rows >= 64);

    #pragma omp parallel for schedule(static) if(use_omp)
    for (int64_t r = 0; r < r4_end; r += 4) {
        const uint8_t* qr0 = qs_base + static_cast<size_t>(r) * q_stride;
        const uint8_t* qr1 = qr0 + q_stride;
        const uint8_t* qr2 = qr1 + q_stride;
        const uint8_t* qr3 = qr2 + q_stride;
        const __fp16*  sr0 = sc_f16 + static_cast<size_t>(r) * nb;
        const __fp16*  sr1 = sr0 + nb;
        const __fp16*  sr2 = sr1 + nb;
        const __fp16*  sr3 = sr2 + nb;

        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        uint32_t b = 0;
        for (; b + 2 <= nb; b += 2) {
            __builtin_prefetch(qr0 + (b + 8) * 16, 0, 1);
            __builtin_prefetch(qr1 + (b + 8) * 16, 0, 1);
            __builtin_prefetch(qr2 + (b + 8) * 16, 0, 1);
            __builtin_prefetch(qr3 + (b + 8) * 16, 0, 1);

            // Block b
            int8x16_t x0a = vld1q_s8(qx + b * 32);
            int8x16_t x1a = vld1q_s8(qx + b * 32 + 16);
            uint8x16_t p0a = vld1q_u8(qr0 + b * 16);
            uint8x16_t p1a = vld1q_u8(qr1 + b * 16);
            uint8x16_t p2a = vld1q_u8(qr2 + b * 16);
            uint8x16_t p3a = vld1q_u8(qr3 + b * 16);

            int32x4_t d0a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p0a, mask_lo)), x0a),
                                      vreinterpretq_s8_u8(vshrq_n_u8(p0a, 4)), x1a);
            int32x4_t d1a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p1a, mask_lo)), x0a),
                                      vreinterpretq_s8_u8(vshrq_n_u8(p1a, 4)), x1a);
            int32x4_t d2a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p2a, mask_lo)), x0a),
                                      vreinterpretq_s8_u8(vshrq_n_u8(p2a, 4)), x1a);
            int32x4_t d3a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p3a, mask_lo)), x0a),
                                      vreinterpretq_s8_u8(vshrq_n_u8(p3a, 4)), x1a);

            // Block b + 1
            int8x16_t x0b = vld1q_s8(qx + (b + 1) * 32);
            int8x16_t x1b = vld1q_s8(qx + (b + 1) * 32 + 16);
            uint8x16_t p0b = vld1q_u8(qr0 + (b + 1) * 16);
            uint8x16_t p1b = vld1q_u8(qr1 + (b + 1) * 16);
            uint8x16_t p2b = vld1q_u8(qr2 + (b + 1) * 16);
            uint8x16_t p3b = vld1q_u8(qr3 + (b + 1) * 16);

            int32x4_t d0b = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p0b, mask_lo)), x0b),
                                      vreinterpretq_s8_u8(vshrq_n_u8(p0b, 4)), x1b);
            int32x4_t d1b = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p1b, mask_lo)), x0b),
                                      vreinterpretq_s8_u8(vshrq_n_u8(p1b, 4)), x1b);
            int32x4_t d2b = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p2b, mask_lo)), x0b),
                                      vreinterpretq_s8_u8(vshrq_n_u8(p2b, 4)), x1b);
            int32x4_t d3b = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p3b, mask_lo)), x0b),
                                      vreinterpretq_s8_u8(vshrq_n_u8(p3b, 4)), x1b);

            int32x4_t sumsa = vsubq_s32(vpaddq_s32(vpaddq_s32(d0a, d1a), vpaddq_s32(d2a, d3a)), vdupq_n_s32(s8[b]));
            float16x4_t sha = {sr0[b], sr1[b], sr2[b], sr3[b]};
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sumsa), vmulq_n_f32(vcvt_f32_f16(sha), sx[b]));

            int32x4_t sumsb = vsubq_s32(vpaddq_s32(vpaddq_s32(d0b, d1b), vpaddq_s32(d2b, d3b)), vdupq_n_s32(s8[b + 1]));
            float16x4_t shb = {sr0[b + 1], sr1[b + 1], sr2[b + 1], sr3[b + 1]};
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(sumsb), vmulq_n_f32(vcvt_f32_f16(shb), sx[b + 1]));
        }
        float32x4_t acc = vaddq_f32(acc0, acc1);
        for (; b < nb; ++b) {
            int8x16_t x0 = vld1q_s8(qx + b * 32);
            int8x16_t x1 = vld1q_s8(qx + b * 32 + 16);
            uint8x16_t p0 = vld1q_u8(qr0 + b * 16);
            uint8x16_t p1 = vld1q_u8(qr1 + b * 16);
            uint8x16_t p2 = vld1q_u8(qr2 + b * 16);
            uint8x16_t p3 = vld1q_u8(qr3 + b * 16);
            int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)), x0),
                                     vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), x1);
            int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)), x0),
                                     vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), x1);
            int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p2, mask_lo)), x0),
                                     vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), x1);
            int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p3, mask_lo)), x0),
                                     vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), x1);
            int32x4_t sums = vsubq_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)), vdupq_n_s32(s8[b]));
            float16x4_t sh = {sr0[b], sr1[b], sr2[b], sr3[b]};
            acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), vmulq_n_f32(vcvt_f32_f16(sh), sx[b]));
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
            int32x4_t dot = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p, mask_lo)), x0),
                                      vreinterpretq_s8_u8(vshrq_n_u8(p, 4)), x1);
            acc += static_cast<float>(vaddvq_s32(dot) - s8[b]) * (static_cast<float>(sr[b]) * sx[b]);
        }
        y[r] = acc;
    }
#else
    const bool use_omp = allow_omp && (rows >= 64);
    #pragma omp parallel for schedule(static) if(use_omp)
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
                isum += static_cast<int32_t>(v & 0x0F) * static_cast<int32_t>(xp0[i])
                      + static_cast<int32_t>(v >> 4)   * static_cast<int32_t>(xp1[i]);
            }
            acc += static_cast<float>(isum - s8[b]) * (fp16_to_f32(sr[b]) * sx[b]);
        }
        y[r] = acc;
    }
#endif
}

void CpuNeonBackend::q8_0_gemv_prequant(const int8_t* wq, const float* ws, uint32_t rows, uint32_t cols,
                                        const Q8Vec& qv, float* y, bool allow_omp) {
    const uint32_t nb = cols / 32;
    const int8_t* qx = qv.q.data();
    const float*  sx = qv.s.data();
    const bool use_omp = allow_omp && (rows >= 64);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int64_t r4_end = static_cast<int64_t>(rows & ~3u);
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int64_t r = 0; r < r4_end; r += 4) {
        const int8_t* wr0 = wq + static_cast<size_t>(r) * cols;
        const int8_t* wr1 = wr0 + cols;
        const int8_t* wr2 = wr1 + cols;
        const int8_t* wr3 = wr2 + cols;
        const float*  sr0 = ws + static_cast<size_t>(r) * nb;
        const float*  sr1 = sr0 + nb;
        const float*  sr2 = sr1 + nb;
        const float*  sr3 = sr2 + nb;
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (uint32_t b = 0; b < nb; ++b) {
            int8x16_t x0 = vld1q_s8(qx + b * 32);
            int8x16_t x1 = vld1q_s8(qx + b * 32 + 16);
            int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr0 + b * 32), x0), vld1q_s8(wr0 + b * 32 + 16), x1);
            int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr1 + b * 32), x0), vld1q_s8(wr1 + b * 32 + 16), x1);
            int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr2 + b * 32), x0), vld1q_s8(wr2 + b * 32 + 16), x1);
            int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr3 + b * 32), x0), vld1q_s8(wr3 + b * 32 + 16), x1);
            int32x4_t sums = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
            float32x4_t sw = {sr0[b], sr1[b], sr2[b], sr3[b]};
            acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), vmulq_n_f32(sw, sx[b]));
        }
        vst1q_f32(y + r, acc);
    }
    for (uint32_t r = static_cast<uint32_t>(r4_end); r < rows; ++r) {
        const int8_t* wr = wq + static_cast<size_t>(r) * cols;
        const float*  sr = ws + static_cast<size_t>(r) * nb;
        float acc = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            int32x4_t dot = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + b * 32), vld1q_s8(qx + b * 32)),
                                      vld1q_s8(wr + b * 32 + 16), vld1q_s8(qx + b * 32 + 16));
            acc += static_cast<float>(vaddvq_s32(dot)) * (sr[b] * sx[b]);
        }
        y[r] = acc;
    }
#else
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        const int8_t* wr = wq + static_cast<size_t>(r) * cols;
        const float*  sr = ws + static_cast<size_t>(r) * nb;
        float acc = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            int32_t isum = 0;
            for (int i = 0; i < 32; ++i) isum += static_cast<int32_t>(wr[b * 32 + i]) * static_cast<int32_t>(qx[b * 32 + i]);
            acc += static_cast<float>(isum) * (sr[b] * sx[b]);
        }
        y[r] = acc;
    }
#endif
}

void CpuNeonBackend::q4_0_gemm_prequant(const PackedMatrixView& W, const Q8Vec* qxs, uint32_t M,
                                        float* ys, uint32_t y_stride, bool allow_omp) {
    if (M == 0) return;
    if (M == 1) {
        q4_0_gemv_prequant(W, qxs[0], ys, allow_omp);
        return;
    }
    const uint32_t rows = W.rows;
    const uint32_t cols = W.cols;
    const uint32_t nb = cols / 32;
    const size_t q_stride = static_cast<size_t>(nb) * 16;
    const uint8_t*  qs_base = W.codes;
    const uint16_t* sc_base = W.scales_f16;

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const auto* sc_f16 = reinterpret_cast<const __fp16*>(sc_base);
    const int64_t r4_end = static_cast<int64_t>(rows & ~3u);
    const bool use_omp = allow_omp && (rows >= 64);

    // Tile over M in chunks of up to 4 tokens so acc[0..3] stay in NEON registers (zero spills!)
    for (uint32_t m0 = 0; m0 < M; m0 += 4) {
        const uint32_t mc = std::min<uint32_t>(4u, M - m0);
        const int8_t*  qptrs[4];
        const float*   sptrs[4];
        const int32_t* s8ptrs[4];
        float*         yptrs[4];
        for (uint32_t j = 0; j < mc; ++j) {
            qptrs[j]  = qxs[m0 + j].q.data();
            sptrs[j]  = qxs[m0 + j].s.data();
            s8ptrs[j] = qxs[m0 + j].sum8.data();
            yptrs[j]  = ys + static_cast<size_t>(m0 + j) * y_stride;
        }

        #pragma omp parallel for schedule(static) if(use_omp)
        for (int64_t r = 0; r < r4_end; r += 4) {
            const uint8_t* qr0 = qs_base + static_cast<size_t>(r) * q_stride;
            const uint8_t* qr1 = qr0 + q_stride;
            const uint8_t* qr2 = qr1 + q_stride;
            const uint8_t* qr3 = qr2 + q_stride;
            const __fp16*  sr0 = sc_f16 + static_cast<size_t>(r) * nb;
            const __fp16*  sr1 = sr0 + nb;
            const __fp16*  sr2 = sr1 + nb;
            const __fp16*  sr3 = sr2 + nb;

            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f);
            float32x4_t acc3 = vdupq_n_f32(0.0f);

            for (uint32_t b = 0; b < nb; ++b) {
                __builtin_prefetch(qr0 + (b + 8) * 16, 0, 1);
                __builtin_prefetch(qr1 + (b + 8) * 16, 0, 1);
                __builtin_prefetch(qr2 + (b + 8) * 16, 0, 1);
                __builtin_prefetch(qr3 + (b + 8) * 16, 0, 1);

                // Load & unpack 4 rows of Q4_0 weights ONCE for all mc tokens!
                uint8x16_t p0 = vld1q_u8(qr0 + b * 16);
                uint8x16_t p1 = vld1q_u8(qr1 + b * 16);
                uint8x16_t p2 = vld1q_u8(qr2 + b * 16);
                uint8x16_t p3 = vld1q_u8(qr3 + b * 16);

                int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(p0, mask_lo));
                int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(p0, 4));
                int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(p1, mask_lo));
                int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(p1, 4));
                int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(p2, mask_lo));
                int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(p2, 4));
                int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(p3, mask_lo));
                int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(p3, 4));

                float16x4_t sh = {sr0[b], sr1[b], sr2[b], sr3[b]};
                float32x4_t sw = vcvt_f32_f16(sh);

                auto dot_tok = [&](uint32_t j, float32x4_t& acc) {
                    int8x16_t x0 = vld1q_s8(qptrs[j] + b * 32);
                    int8x16_t x1 = vld1q_s8(qptrs[j] + b * 32 + 16);
                    int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, x0), w0h, x1);
                    int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, x0), w1h, x1);
                    int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, x0), w2h, x1);
                    int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, x0), w3h, x1);
                    int32x4_t sums = vsubq_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)),
                                               vdupq_n_s32(s8ptrs[j][b]));
                    acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), vmulq_n_f32(sw, sptrs[j][b]));
                };

                dot_tok(0, acc0);
                if (mc >= 2) dot_tok(1, acc1);
                if (mc >= 3) dot_tok(2, acc2);
                if (mc >= 4) dot_tok(3, acc3);
            }
            vst1q_f32(yptrs[0] + r, acc0);
            if (mc >= 2) vst1q_f32(yptrs[1] + r, acc1);
            if (mc >= 3) vst1q_f32(yptrs[2] + r, acc2);
            if (mc >= 4) vst1q_f32(yptrs[3] + r, acc3);
        }
        for (uint32_t r = static_cast<uint32_t>(r4_end); r < rows; ++r) {
            const uint8_t* qr = qs_base + static_cast<size_t>(r) * q_stride;
            const __fp16*  sr = sc_f16 + static_cast<size_t>(r) * nb;
            float acc[4] = {};
            for (uint32_t b = 0; b < nb; ++b) {
                uint8x16_t p = vld1q_u8(qr + b * 16);
                int8x16_t wl = vreinterpretq_s8_u8(vandq_u8(p, mask_lo));
                int8x16_t wh = vreinterpretq_s8_u8(vshrq_n_u8(p, 4));
                float sw = static_cast<float>(sr[b]);
                for (uint32_t j = 0; j < mc; ++j) {
                    int32x4_t dot = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl, vld1q_s8(qptrs[j] + b * 32)),
                                              wh, vld1q_s8(qptrs[j] + b * 32 + 16));
                    acc[j] += static_cast<float>(vaddvq_s32(dot) - s8ptrs[j][b]) * (sw * sptrs[j][b]);
                }
            }
            for (uint32_t j = 0; j < mc; ++j) yptrs[j][r] = acc[j];
        }
    }
#else
    for (uint32_t m = 0; m < M; ++m) {
        q4_0_gemv_prequant(W, qxs[m], ys + static_cast<size_t>(m) * y_stride, allow_omp);
    }
#endif
}

void CpuNeonBackend::q8_0_gemm_prequant(const int8_t* wq, const float* ws, uint32_t rows, uint32_t cols,
                                        const Q8Vec* qxs, uint32_t M, float* ys, uint32_t y_stride, bool allow_omp) {
    if (M == 0) return;
    if (M == 1) {
        q8_0_gemv_prequant(wq, ws, rows, cols, qxs[0], ys, allow_omp);
        return;
    }
    const uint32_t nb = cols / 32;
    const bool use_omp = allow_omp && (rows >= 64);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int64_t r4_end = static_cast<int64_t>(rows & ~3u);
    for (uint32_t m0 = 0; m0 < M; m0 += 4) {
        const uint32_t mc = std::min<uint32_t>(4u, M - m0);
        const int8_t* qptrs[4];
        const float*  sptrs[4];
        float*        yptrs[4];
        for (uint32_t j = 0; j < mc; ++j) {
            qptrs[j] = qxs[m0 + j].q.data();
            sptrs[j] = qxs[m0 + j].s.data();
            yptrs[j] = ys + static_cast<size_t>(m0 + j) * y_stride;
        }
        #pragma omp parallel for schedule(static) if(use_omp)
        for (int64_t r = 0; r < r4_end; r += 4) {
            const int8_t* wr0 = wq + static_cast<size_t>(r) * cols;
            const int8_t* wr1 = wr0 + cols;
            const int8_t* wr2 = wr1 + cols;
            const int8_t* wr3 = wr2 + cols;
            const float*  sr0 = ws + static_cast<size_t>(r) * nb;
            const float*  sr1 = sr0 + nb;
            const float*  sr2 = sr1 + nb;
            const float*  sr3 = sr2 + nb;
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
            for (uint32_t b = 0; b < nb; ++b) {
                int8x16_t w0a = vld1q_s8(wr0 + b * 32), w0b = vld1q_s8(wr0 + b * 32 + 16);
                int8x16_t w1a = vld1q_s8(wr1 + b * 32), w1b = vld1q_s8(wr1 + b * 32 + 16);
                int8x16_t w2a = vld1q_s8(wr2 + b * 32), w2b = vld1q_s8(wr2 + b * 32 + 16);
                int8x16_t w3a = vld1q_s8(wr3 + b * 32), w3b = vld1q_s8(wr3 + b * 32 + 16);
                float32x4_t sw = {sr0[b], sr1[b], sr2[b], sr3[b]};
                auto dt = [&](uint32_t j, float32x4_t& acc) {
                    int8x16_t x0 = vld1q_s8(qptrs[j] + b * 32), x1 = vld1q_s8(qptrs[j] + b * 32 + 16);
                    int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0a, x0), w0b, x1);
                    int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1a, x0), w1b, x1);
                    int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2a, x0), w2b, x1);
                    int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3a, x0), w3b, x1);
                    int32x4_t sums = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                    acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), vmulq_n_f32(sw, sptrs[j][b]));
                };
                dt(0, acc0);
                if (mc >= 2) dt(1, acc1);
                if (mc >= 3) dt(2, acc2);
                if (mc >= 4) dt(3, acc3);
            }
            vst1q_f32(yptrs[0] + r, acc0);
            if (mc >= 2) vst1q_f32(yptrs[1] + r, acc1);
            if (mc >= 3) vst1q_f32(yptrs[2] + r, acc2);
            if (mc >= 4) vst1q_f32(yptrs[3] + r, acc3);
        }
        for (uint32_t r = static_cast<uint32_t>(r4_end); r < rows; ++r) {
            for (uint32_t j = 0; j < mc; ++j) {
                const int8_t* wr = wq + static_cast<size_t>(r) * cols;
                const float*  sr = ws + static_cast<size_t>(r) * nb;
                float acc = 0.0f;
                for (uint32_t b = 0; b < nb; ++b) {
                    int32x4_t dot = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + b * 32), vld1q_s8(qptrs[j] + b * 32)),
                                              vld1q_s8(wr + b * 32 + 16), vld1q_s8(qptrs[j] + b * 32 + 16));
                    acc += static_cast<float>(vaddvq_s32(dot)) * (sr[b] * sptrs[j][b]);
                }
                yptrs[j][r] = acc;
            }
        }
    }
#else
    for (uint32_t m = 0; m < M; ++m) {
        q8_0_gemv_prequant(wq, ws, rows, cols, qxs[m], ys + static_cast<size_t>(m) * y_stride, allow_omp);
    }
#endif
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

#if defined(__ARM_NEON) || defined(__aarch64__)
static inline float32x4_t neon_fast_sigmoid_cpu(float32x4_t x) {
    float32x4_t z = vnegq_f32(x);
    z = vmaxq_f32(vdupq_n_f32(-88.0f), vminq_f32(vdupq_n_f32(88.0f), z));
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2   = vdupq_n_f32(0.6931471805599453f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(z, log2e));
    float32x4_t r  = vfmsq_f32(z, fx, ln2);
    float32x4_t p  = vfmaq_f32(vdupq_n_f32(0.16666667f), r, vdupq_n_f32(0.041666668f));
    p = vfmaq_f32(vdupq_n_f32(0.5f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    float32x4_t emx = vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
    return vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), emx));
}
#endif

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
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t vinv = vdupq_n_f32(inv);
        float32x4_t vone = vdupq_n_f32(1.0f);
        uint32_t i = 0;
        for (; i + 8 <= gs; i += 8) {
            float32x4_t x0 = vmulq_f32(vld1q_f32(xg + i),     vinv);
            float32x4_t x1 = vmulq_f32(vld1q_f32(xg + i + 4), vinv);
            vst1q_f32(yg + i,     vmulq_f32(x0, vaddq_f32(vone, vld1q_f32(wg + i))));
            vst1q_f32(yg + i + 4, vmulq_f32(x1, vaddq_f32(vone, vld1q_f32(wg + i + 4))));
        }
        for (; i < gs; ++i) yg[i] = (xg[i] * inv) * (1.0f + wg[i]);
#else
        for (uint32_t i = 0; i < gs; ++i) {
            yg[i] = (xg[i] * inv) * (1.0f + wg[i]);
        }
#endif
    }
}

void CpuNeonBackend::rmsnorm_gated(const float* x, const float* gate, const float* w, float* y,
                                   uint32_t dim, float eps, bool use_silu)
{
    float ss = dot_f32(x, x, dim);
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vinv = vdupq_n_f32(inv);
    uint32_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        float32x4_t vx = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i));
        float32x4_t vg = vld1q_f32(gate + i);
        float32x4_t vsig = neon_fast_sigmoid_cpu(vg);
        if (use_silu) vsig = vmulq_f32(vg, vsig);
        vst1q_f32(y + i, vmulq_f32(vx, vsig));
    }
    for (; i < dim; ++i) {
        float normed = (x[i] * inv) * w[i];
        float g = gate[i];
        float sig = 1.0f / (1.0f + std::exp(-g));
        y[i] = normed * (use_silu ? (g * sig) : sig);
    }
#else
    for (uint32_t i = 0; i < dim; ++i) {
        float normed = bf16_to_f32(f32_to_bf16(x[i] * inv)) * w[i];
        float g = gate[i];
        float sig = 1.0f / (1.0f + std::exp(-g));
        y[i] = normed * (use_silu ? (g * sig) : sig);
    }
#endif
}

} // namespace lamq
