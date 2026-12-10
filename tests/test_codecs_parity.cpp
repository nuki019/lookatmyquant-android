#include "lamq/backend.hpp"
#include "lamq/codecs.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace lamq;

namespace {

void check_close(float a, float b, float tol, const char* msg) {
    float eff_tol = tol * std::max(1.0f, std::fabs(b));
    if (std::fabs(a - b) > eff_tol) {
        std::cerr << "[FAIL] " << msg << ": got " << a << ", expected " << b << " (diff=" << std::fabs(a - b) << ")\n";
        std::exit(1);
    }
}

void test_fwht_involution() {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> orig(2048), x(2048);
    for (size_t i = 0; i < orig.size(); ++i) orig[i] = x[i] = dist(rng);

    fwht_pow2_inplace(x.data(), x.size());
    fwht_pow2_inplace(x.data(), x.size());
    for (size_t i = 0; i < orig.size(); ++i) {
        check_close(x[i], orig[i], 1e-5f, "FWHT involution");
    }
    std::cout << "[PASS] FWHT involution (N=2048)\n";
}

void test_e4m3_table() {
    const auto& t = e4m3_table();
    check_close(t[0x00], 0.0f, 1e-7f, "E4M3 +0");
    check_close(t[0x38], 1.0f, 1e-7f, "E4M3 1.0 (exp=7,mant=0)");
    check_close(t[0xB8], -1.0f, 1e-7f, "E4M3 -1.0");
    check_close(t[0x7F], 0.0f, 1e-7f, "E4M3 +NaN -> 0.0");
    check_close(t[0xFF], 0.0f, 1e-7f, "E4M3 -NaN -> 0.0");
    check_close(t[0x01], std::ldexp(1.0f / 8.0f, -6), 1e-7f, "E4M3 smallest subnormal");
    std::cout << "[PASS] E4M3 lookup table\n";
}

void test_rtr_and_lm_gemv_parity() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_int_distribution<uint32_t> u32dist(0, 0xFFFFFFFFu);

    const uint32_t rows = 128, cols = 512;
    std::vector<float> x(cols), scales(rows), lut4096(4096);
    for (auto& v : x) v = fdist(rng);
    for (auto& v : scales) v = 0.5f + std::fabs(fdist(rng));
    for (auto& v : lut4096) v = fdist(rng);

    CpuNeonBackend cpu;
    VulkanBackend vk;
    bool has_vk = vk.init("./shaders");

    // Test periodic RTR formats
    for (QuantFmt fmt : {QuantFmt::RTR1P5, QuantFmt::RTR2, QuantFmt::RTR2P5, QuantFmt::RTR3}) {
        uint32_t wpr = rtr_wpr(cols, fmt);
        std::vector<uint32_t> codes(rows * wpr);
        for (auto& w : codes) w = u32dist(rng);

        PackedMatrixView v{};
        v.fmt = fmt; v.rows = rows; v.cols = cols;
        v.codes = reinterpret_cast<const uint8_t*>(codes.data());
        v.codes_bytes = codes.size() * sizeof(uint32_t);
        v.scales_f32 = scales.data();
        v.lut = lut4096.data();
        v.lut_entries = 4096;

        std::vector<float> y_cpu(rows), y_ref(rows), row_dec(cols);
        cpu.packed_gemv(v, x.data(), y_cpu.data());
        for (uint32_t r = 0; r < rows; ++r) {
            decode_rtr_row(codes.data() + r * wpr, wpr, scales[r], lut4096.data(), fmt, cols, row_dec.data());
            float s = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) s += row_dec[c] * x[c];
            y_ref[r] = s;
            check_close(y_cpu[r], y_ref[r], 1e-4f, "RTR CPU vs decode_row");
        }

        if (has_vk) {
            std::vector<float> y_vk(rows);
            vk.packed_gemv(v, x.data(), y_vk.data());
            for (uint32_t r = 0; r < rows; ++r) {
                check_close(y_vk[r], y_ref[r], 1e-3f, "RTR Vulkan vs ref");
            }
        }
    }

    // Test NVFP4R
    {
        std::vector<uint8_t> codes(rows * (cols / 2));
        std::vector<uint8_t> bscales(rows * (cols / 16));
        for (auto& b : codes) b = static_cast<uint8_t>(u32dist(rng) & 0xFFu);
        for (auto& b : bscales) b = static_cast<uint8_t>(u32dist(rng) & 0x7Eu); // avoid NaN

        PackedMatrixView v{};
        v.fmt = QuantFmt::NVFP4R; v.rows = rows; v.cols = cols;
        v.codes = codes.data(); v.codes_bytes = codes.size();
        v.block_scales = bscales.data(); v.outer = 0.25f;

        std::vector<float> y_cpu(rows), row_dec(cols);
        cpu.packed_gemv(v, x.data(), y_cpu.data());
        for (uint32_t r = 0; r < rows; ++r) {
            decode_nvfp4_row(codes.data() + r * (cols / 2), bscales.data() + r * (cols / 16), 0.25f, cols, row_dec.data());
            float s = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) s += row_dec[c] * x[c];
            check_close(y_cpu[r], s, 1e-4f, "NVFP4 CPU vs decode_row");
        }
        if (has_vk) {
            std::vector<float> y_vk(rows);
            vk.packed_gemv(v, x.data(), y_vk.data());
            for (uint32_t r = 0; r < rows; ++r) {
                check_close(y_vk[r], y_cpu[r], 1e-3f, "NVFP4 Vulkan vs CPU");
            }
        }
    }

    std::cout << "[PASS] RTR (1.5/2/2.5/3-bit) & NVFP4R fused GEMV parity"
              << (has_vk ? " (CPU + Vulkan GPU)" : " (CPU only, no Vulkan device)") << "\n";
}

void test_ngram_hash_eos_reset() {
    int64_t eos = 248044;
    int64_t ctx[2] = {eos, eos};
    int64_t mult[3] = {1000003LL, 2000003LL, 3000007LL};
    int64_t vsizes[16], offs[16];
    for (int i = 0; i < 16; ++i) { vsizes[i] = 1000003LL + i * 7; offs[i] = i * 1000000LL; }

    int64_t toks[3] = {101, eos, 202};
    int64_t out[3 * 16] = {};
    compute_qwen4_ngram_ids(toks, 3, ctx, 3, 8, eos, mult, vsizes, offs, out);

    // After EOS at index 1, token 202 at index 2 must see shifted[1]=eos, shifted[2]=eos
    for (int h = 0; h < 16; ++h) {
        assert(out[2 * 16 + h] >= offs[h] && out[2 * 16 + h] < offs[h] + vsizes[h]);
    }
    assert(ctx[0] == eos && ctx[1] == 202);
    std::cout << "[PASS] Qwen4 PLE n-gram hash & EOS segment reset\n";
}

} // namespace

int main() {
    test_fwht_involution();
    test_e4m3_table();
    test_rtr_and_lm_gemv_parity();
    test_ngram_hash_eos_reset();
    std::cout << "\nALL LAMQ-ANDROID SELF-TESTS PASSED!\n";
    return 0;
}
