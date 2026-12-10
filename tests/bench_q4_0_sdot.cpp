#include <arm_neon.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <omp.h>
#include <vector>

// Interleaved Q4_0 block (18 bytes/32 weights) or split qs/scales; 4-row unrolled sdot kernel reuses x 4x!
struct Q4_0Matrix {
    uint32_t rows, cols;
    std::vector<uint8_t> qs;     // rows * (cols / 2)
    std::vector<__fp16>  scales; // rows * (cols / 32)
};

static inline void quantize_x_q8_0(const float* x, int8_t* qx, float* sx, uint32_t cols) {
    uint32_t nb = cols / 32;
    for (uint32_t b = 0; b < nb; ++b) {
        const float* xp = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(xp[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        sx[b] = d;
        int8_t* qp = qx + b * 32;
        for (int i = 0; i < 32; ++i) qp[i] = static_cast<int8_t>(std::lrintf(xp[i] * id));
    }
}

static void gemv_q4_0_sdot_4row(const Q4_0Matrix& W, const int8_t* __restrict qx, const float* __restrict sx, float* __restrict y) {
    const uint32_t rows = W.rows;
    const uint32_t nb = W.cols / 32;
    const size_t q_stride = static_cast<size_t>(nb) * 16;
    const uint8_t* qs_base = W.qs.data();
    const __fp16* sc_base = W.scales.data();
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int8x16_t off8 = vdupq_n_s8(8);

    const int64_t r4_end = static_cast<int64_t>(rows & ~3u);
    #pragma omp parallel for schedule(guided)
    for (int64_t r = 0; r < r4_end; r += 4) {
        const uint8_t* qr0 = qs_base + static_cast<size_t>(r) * q_stride;
        const uint8_t* qr1 = qr0 + q_stride;
        const uint8_t* qr2 = qr1 + q_stride;
        const uint8_t* qr3 = qr2 + q_stride;
        const __fp16*  sr0 = sc_base + static_cast<size_t>(r) * nb;
        const __fp16*  sr1 = sr0 + nb;
        const __fp16*  sr2 = sr1 + nb;
        const __fp16*  sr3 = sr2 + nb;

        float32x4_t acc = vdupq_n_f32(0.0f);
        for (uint32_t b = 0; b < nb; ++b) {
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
            float32x4_t sc = {
                static_cast<float>(sr0[b]) * sx[b],
                static_cast<float>(sr1[b]) * sx[b],
                static_cast<float>(sr2[b]) * sx[b],
                static_cast<float>(sr3[b]) * sx[b]
            };
            acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), sc);
        }
        vst1q_f32(y + r, acc);
    }
}

int main() {
    const uint32_t R = 4096, C = 4096;
    const int N_MATS = 28; // 252 MB total >> L3 cache
    std::vector<Q4_0Matrix> mats(N_MATS);
    for (int m = 0; m < N_MATS; ++m) {
        mats[m].rows = R; mats[m].cols = C;
        mats[m].qs.assign(static_cast<size_t>(R) * (C / 2), static_cast<uint8_t>(0x35 + m));
        mats[m].scales.assign(static_cast<size_t>(R) * (C / 32), static_cast<__fp16>(0.01f));
    }
    std::vector<float> x(C, 0.1f), y(R, 0.0f), sx(C / 32);
    std::vector<int8_t> qx(C);
    quantize_x_q8_0(x.data(), qx.data(), sx.data(), C);

    for (int nt : {4, 6, 8}) {
        omp_set_num_threads(nt);
        gemv_q4_0_sdot_4row(mats[0], qx.data(), sx.data(), y.data());
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 3; ++it) {
            for (int m = 0; m < N_MATS; ++m) {
                gemv_q4_0_sdot_4row(mats[m], qx.data(), sx.data(), y.data());
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double bytes = 3.0 * N_MATS * (static_cast<double>(R) * (C / 2) + static_cast<double>(R) * (C / 32) * 2.0);
        double gbs = (bytes / 1e9) / sec;
        printf("Q4_0 4-row sdot (%d threads): %5.1f GB/s | Projected Qwen4-35B-A3B = %5.1f tok/s (y0=%.3f)\n",
               nt, gbs, gbs / 1.58, y[0]);
    }
    return 0;
}
