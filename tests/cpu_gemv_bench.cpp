#include "lamq/backend.hpp"
#include "lamq/codecs.hpp"

#include <arm_neon.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <omp.h>
#include <vector>

using namespace lamq;

// llama.cpp-style 1-stream interleaved Q4_0_4_4 superblock:
// 4 rows x 32 weights packed contiguously: [4 x fp16 scales (8B)] [4 x 16B nibbles (64B)] = 72 bytes!
struct alignas(8) BlockQ4_0_4x4 {
    __fp16   sc[4];
    uint8_t  qs[64]; // row0[16], row1[16], row2[16], row3[16]
};

// 8-row 1-stream interleaved Q4_0_8_4 superblock:
// 8 rows x 32 weights packed contiguously: [8 x fp16 scales (16B)] [8 x 16B nibbles (128B)] = 144 bytes!
// Reuses x0/x1 8x instead of 4x!
struct alignas(16) BlockQ4_0_8x4 {
    __fp16   sc[8];
    uint8_t  qs[128];
};

static void gemv_q4_0_4x4(const BlockQ4_0_4x4* blks, uint32_t rows, uint32_t cols,
                          const Q8Vec& qv, float* y, bool guided) {
    const uint32_t nb = cols / 32;
    const uint32_t r4 = rows / 4;
    const int8_t*  qx = qv.q.data();
    const float*   sx = qv.s.data();
    const int32_t* s8 = qv.sum8.data();
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);

    #pragma omp parallel for schedule(runtime)
    for (int64_t g = 0; g < static_cast<int64_t>(r4); ++g) {
        const BlockQ4_0_4x4* bp = blks + static_cast<size_t>(g) * nb;
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        for (uint32_t b = 0; b + 2 <= nb; b += 2) {
            __builtin_prefetch(bp + b + 4, 0, 1);
            const BlockQ4_0_4x4& b0 = bp[b];
            const BlockQ4_0_4x4& b1 = bp[b + 1];

            int8x16_t x0a = vld1q_s8(qx + b * 32), x1a = vld1q_s8(qx + b * 32 + 16);
            uint8x16_t p0a = vld1q_u8(b0.qs + 0),  p1a = vld1q_u8(b0.qs + 16);
            uint8x16_t p2a = vld1q_u8(b0.qs + 32), p3a = vld1q_u8(b0.qs + 48);
            int32x4_t d0a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p0a, mask_lo)), x0a), vreinterpretq_s8_u8(vshrq_n_u8(p0a, 4)), x1a);
            int32x4_t d1a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p1a, mask_lo)), x0a), vreinterpretq_s8_u8(vshrq_n_u8(p1a, 4)), x1a);
            int32x4_t d2a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p2a, mask_lo)), x0a), vreinterpretq_s8_u8(vshrq_n_u8(p2a, 4)), x1a);
            int32x4_t d3a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p3a, mask_lo)), x0a), vreinterpretq_s8_u8(vshrq_n_u8(p3a, 4)), x1a);
            int32x4_t sumsa = vsubq_s32(vpaddq_s32(vpaddq_s32(d0a, d1a), vpaddq_s32(d2a, d3a)), vdupq_n_s32(s8[b]));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sumsa), vmulq_n_f32(vcvt_f32_f16(vld1_f16(b0.sc)), sx[b]));

            int8x16_t x0b = vld1q_s8(qx + (b + 1) * 32), x1b = vld1q_s8(qx + (b + 1) * 32 + 16);
            uint8x16_t p0b = vld1q_u8(b1.qs + 0),  p1b = vld1q_u8(b1.qs + 16);
            uint8x16_t p2b = vld1q_u8(b1.qs + 32), p3b = vld1q_u8(b1.qs + 48);
            int32x4_t d0b = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p0b, mask_lo)), x0b), vreinterpretq_s8_u8(vshrq_n_u8(p0b, 4)), x1b);
            int32x4_t d1b = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p1b, mask_lo)), x0b), vreinterpretq_s8_u8(vshrq_n_u8(p1b, 4)), x1b);
            int32x4_t d2b = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p2b, mask_lo)), x0b), vreinterpretq_s8_u8(vshrq_n_u8(p2b, 4)), x1b);
            int32x4_t d3b = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p3b, mask_lo)), x0b), vreinterpretq_s8_u8(vshrq_n_u8(p3b, 4)), x1b);
            int32x4_t sumsb = vsubq_s32(vpaddq_s32(vpaddq_s32(d0b, d1b), vpaddq_s32(d2b, d3b)), vdupq_n_s32(s8[b + 1]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(sumsb), vmulq_n_f32(vcvt_f32_f16(vld1_f16(b1.sc)), sx[b + 1]));
        }
        vst1q_f32(y + g * 4, vaddq_f32(acc0, acc1));
    }
}

static void gemv_q4_0_8x4(const BlockQ4_0_8x4* blks, uint32_t rows, uint32_t cols,
                          const Q8Vec& qv, float* y) {
    const uint32_t nb = cols / 32;
    const uint32_t r8 = rows / 8;
    const int8_t*  qx = qv.q.data();
    const float*   sx = qv.s.data();
    const int32_t* s8 = qv.sum8.data();
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);

    #pragma omp parallel for schedule(runtime)
    for (int64_t g = 0; g < static_cast<int64_t>(r8); ++g) {
        const BlockQ4_0_8x4* bp = blks + static_cast<size_t>(g) * nb;
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        for (uint32_t b = 0; b < nb; ++b) {
            __builtin_prefetch(bp + b + 3, 0, 1);
            const BlockQ4_0_8x4& blk = bp[b];
            int8x16_t x0 = vld1q_s8(qx + b * 32), x1 = vld1q_s8(qx + b * 32 + 16);
            int32x4_t vs8 = vdupq_n_s32(s8[b]);

            uint8x16_t p0 = vld1q_u8(blk.qs +  0), p1 = vld1q_u8(blk.qs + 16);
            uint8x16_t p2 = vld1q_u8(blk.qs + 32), p3 = vld1q_u8(blk.qs + 48);
            int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), x1);
            int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), x1);
            int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p2, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), x1);
            int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p3, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), x1);
            int32x4_t s03 = vsubq_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)), vs8);
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s03), vmulq_n_f32(vcvt_f32_f16(vld1_f16(blk.sc + 0)), sx[b]));

            uint8x16_t p4 = vld1q_u8(blk.qs + 64), p5 = vld1q_u8(blk.qs + 80);
            uint8x16_t p6 = vld1q_u8(blk.qs + 96), p7 = vld1q_u8(blk.qs + 112);
            int32x4_t d4 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p4, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p4, 4)), x1);
            int32x4_t d5 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p5, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p5, 4)), x1);
            int32x4_t d6 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p6, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p6, 4)), x1);
            int32x4_t d7 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p7, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p7, 4)), x1);
            int32x4_t s47 = vsubq_s32(vpaddq_s32(vpaddq_s32(d4, d5), vpaddq_s32(d6, d7)), vs8);
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(s47), vmulq_n_f32(vcvt_f32_f16(vld1_f16(blk.sc + 4)), sx[b]));
        }
        vst1q_f32(y + g * 8 + 0, acc0);
        vst1q_f32(y + g * 8 + 4, acc1);
    }
}

int main() {
    CpuNeonBackend cpu;
    // Test GDN-sized (8192 x 2048 = 9.4 MB) and LM-Head-sized (65536 x 2048 = 75.5 MB, exceeds L3!)
    for (uint32_t R : {8192u, 65536u}) {
        const uint32_t C = 2048;
        const uint32_t nb = C / 32;
        const double bytes_mb = static_cast<double>(R) * (C / 2 + nb * 2) / (1024.0 * 1024.0);
        const int iters = (R == 8192u) ? 40 : 12;

        std::vector<uint8_t> codes(static_cast<size_t>(R) * (C / 2), 0x35);
        std::vector<uint16_t> scales(static_cast<size_t>(R) * nb, f32_to_fp16(0.01f));
        std::vector<BlockQ4_0_4x4> b4x4(static_cast<size_t>(R / 4) * nb);
        std::vector<BlockQ4_0_8x4> b8x4(static_cast<size_t>(R / 8) * nb);
        std::memset(b4x4.data(), 0x35, b4x4.size() * sizeof(BlockQ4_0_4x4));
        std::memset(b8x4.data(), 0x35, b8x4.size() * sizeof(BlockQ4_0_8x4));

        std::vector<float> x(C, 0.1f), y(R, 0.0f);
        Q8Vec qx[4];
        for (int m = 0; m < 4; ++m) CpuNeonBackend::quantize_q8_0(x.data(), C, qx[m]);
        std::vector<float> y4(static_cast<size_t>(R) * 4, 0.0f);

        PackedMatrixView W{};
        W.fmt = QuantFmt::Q4_0; W.rows = R; W.cols = C;
        W.codes = codes.data(); W.scales_f16 = scales.data();

        auto run = [&](const char* label, auto fn, double mul = 1.0) {
            fn(); // warmup
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) fn();
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            printf("  [%u x %u] %-26s : %6.3f ms | %5.1f GB/s (eff %5.1f GB/s)\n",
                   R, C, label, ms, bytes_mb / ms, (bytes_mb * mul) / ms);
        };

        printf("\n=== Matrix %u x %u (%.1f MB) | OMP_NUM_THREADS=%d ===\n", R, C, bytes_mb, omp_get_max_threads());
        run("Q4_0 row-major (8-stream)", [&]() { cpu.q4_0_gemv_prequant(W, qx[0], y.data(), true); });
        omp_set_schedule(omp_sched_static, 0);
        run("Q4_0_4x4 1-stream (static)", [&]() { gemv_q4_0_4x4(b4x4.data(), R, C, qx[0], y.data(), false); });
        omp_set_schedule(omp_sched_guided, 16);
        run("Q4_0_4x4 1-stream (guided)", [&]() { gemv_q4_0_4x4(b4x4.data(), R, C, qx[0], y.data(), true); });
        omp_set_schedule(omp_sched_static, 0);
        run("Q4_0_8x4 1-stream (static)", [&]() { gemv_q4_0_8x4(b8x4.data(), R, C, qx[0], y.data()); });
        run("Q4_0 M=4 i8mm GEMM (4 tok)", [&]() { cpu.q4_0_gemm_prequant(W, qx, 4, y4.data(), R, true); }, 4.0);
    }
    return 0;
}
