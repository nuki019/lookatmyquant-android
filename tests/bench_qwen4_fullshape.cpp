#include "lamq/backend.hpp"
#include "lamq/codecs.hpp"
#include "lamq/safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace lamq;

namespace {

struct SynthLinear {
    PackedMatrixView view{};
    std::vector<uint8_t> codes;
    std::vector<float> scales;
    std::vector<float> s_in;
    std::vector<float> s_out;

    void init(QuantFmt fmt, uint32_t rows, uint32_t cols, const float* lut, std::mt19937& rng, bool use_rot = true) {
        view.fmt = fmt;
        view.rows = rows;
        view.cols = cols;
        view.lut = lut;
        view.lut_entries = is_rtr_fmt(fmt) ? 4096 : (fmt == QuantFmt::LM6 ? 64 : 16);

        size_t row_bytes = 0;
        if (is_rtr_fmt(fmt)) row_bytes = static_cast<size_t>(rtr_wpr(cols, fmt)) * 4;
        else if (fmt == QuantFmt::LM6) row_bytes = (3 * cols) / 4;
        else if (fmt == QuantFmt::LM4) row_bytes = cols / 2;
        else if (fmt == QuantFmt::LM8) row_bytes = cols;

        codes.resize(static_cast<size_t>(rows) * row_bytes);
        uint32_t* p32 = reinterpret_cast<uint32_t*>(codes.data());
        for (size_t i = 0; i < codes.size() / 4; ++i) p32[i] = rng();

        scales.assign(rows, 0.02f);
        view.codes = codes.data();
        view.codes_bytes = codes.size();
        view.scales_f32 = scales.data();

        if (use_rot) {
            s_in.assign(cols, 1.0f);
            s_out.assign(rows, 1.0f);
            view.s_in = s_in.data();
            view.s_out = s_out.data();
        }
    }
};

// Create a real 4KB-aligned cold-expert file on disk to measure actual storage pread latency
void ensure_cold_blob_file(const std::string& path, size_t total_mb) {
    std::ifstream check(path, std::ios::binary | std::ios::ate);
    if (check && static_cast<size_t>(check.tellg()) >= total_mb * 1024ULL * 1024ULL) return;
    check.close();

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot create cold blob file: " + path);
    std::vector<uint8_t> chunk(1024 * 1024, 0x5Au);
    for (size_t i = 0; i < total_mb; ++i) {
        ofs.write(reinterpret_cast<const char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
    }
    ofs.flush();
}

} // namespace

int main(int argc, char** argv) {
    std::string backend_mode = "auto";
    std::string shader_dir = "./shaders";
    std::string cold_file = "/data/local/tmp/lamq_bench_cold.bin";
    std::string router_mode = "fast"; // "fast" (~59.3 MB/tok) or "stock" (~141.0 MB/tok) or "ram" (0 MB/tok)
    bool single_submit = false;
    int num_tokens = 5;
    int warmup = 1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--backend") backend_mode = next();
        else if (a == "--shader-dir") shader_dir = next();
        else if (a == "--cold-file") cold_file = next();
        else if (a == "--router-mode") router_mode = next();
        else if (a == "--single-submit") single_submit = true;
        else if (a == "--tokens") num_tokens = std::stoi(next());
        else if (a == "--warmup") warmup = std::stoi(next());
    }

    auto backend = create_backend(backend_mode, shader_dir);
    std::cout << "============================================================\n";
    std::cout << "LAMQ Qwen4-35B-A3B 1:1 Full-Shape 40-Layer Benchmark\n";
    std::cout << "Backend     : " << backend->name() << "\n";
    std::cout << "Router Mode : " << router_mode << "\n";
    std::cout << "Tokens      : " << num_tokens << " (warmup=" << warmup << ")\n";
    std::cout << "============================================================\n";

    std::mt19937 rng(2026);
    std::vector<float> lut4096(4096), lut64(64);
    for (size_t i = 0; i < 4096; ++i) lut4096[i] = (static_cast<float>(i % 33) - 16.0f) * 0.05f;
    for (size_t i = 0; i < 64; ++i)   lut64[i]   = (static_cast<float>(i) - 32.0f) * 0.05f;

    // Exact Qwen4-35B-A3B dimensions
    constexpr uint32_t H = 2048;
    constexpr uint32_t CH = 8192;
    constexpr uint32_t I = 512;
    constexpr uint32_t E = 256;
    constexpr uint32_t K = 8;
    constexpr uint32_t VOCAB = 248320;
    constexpr uint32_t LAYERS = 40; // 30 GDN + 10 QSA

    // Build exact-dimension synthetic packed matrices (reused across layers to keep VM RAM < 2 GB)
    SynthLinear hc_down, hc_up;
    hc_down.init(QuantFmt::RTR4, 256, CH, lut4096.data(), rng);
    hc_up.init(QuantFmt::RTR4, CH, 256, lut4096.data(), rng);

    SynthLinear gdn_qkv, gdn_z, gdn_out;
    gdn_qkv.init(QuantFmt::RTR3, 8192, H, lut4096.data(), rng);
    gdn_z.init(QuantFmt::RTR3, 4096, H, lut4096.data(), rng);
    gdn_out.init(QuantFmt::RTR3, H, 4096, lut4096.data(), rng);

    SynthLinear qsa_q, qsa_k, qsa_v, qsa_o;
    qsa_q.init(QuantFmt::RTR3, 8192, H, lut4096.data(), rng);
    qsa_k.init(QuantFmt::RTR4, 512, H, lut4096.data(), rng);
    qsa_v.init(QuantFmt::RTR4, 512, H, lut4096.data(), rng);
    qsa_o.init(QuantFmt::RTR3, H, 4096, lut4096.data(), rng);

    SynthLinear sh_g, sh_u, sh_d;
    sh_g.init(QuantFmt::RTR3, I, H, lut4096.data(), rng);
    sh_u.init(QuantFmt::RTR3, I, H, lut4096.data(), rng);
    sh_d.init(QuantFmt::RTR3, H, I, lut4096.data(), rng);

    SynthLinear exp_gu, exp_dn;
    exp_gu.init(QuantFmt::RTR2P5, 2 * I, H, lut4096.data(), rng, true);
    exp_gu.view.x_is_prerotated = true;
    exp_dn.init(QuantFmt::RTR2, H, I, lut4096.data(), rng, true);

    // LM Head: 248320 x 2048 in LM6 (matches Qwen4-35B-A3B head_packed)
    SynthLinear lm_head;
    lm_head.init(QuantFmt::LM6, VOCAB, H, lut64.data(), rng, false);

    std::vector<float> hc_norm(CH, 0.0f), router_w(E * H, 0.01f);
    std::vector<float> gdn_state(32ULL * 128 * 128, 0.0f);
    std::vector<float> h(CH, 0.1f), h_norm(CH), mix_w(256), up_out(CH), x(H, 0.1f);
    std::vector<float> qkv(8192), z(4096), attn_o(H), sh_tmp(I), sh_tmp2(I), gu_o(2 * I), mid(I), dn_o(H);
    std::vector<float> rlogits(E), logits(VOCAB);

    // Cold expert flash I/O simulation (exact bytes/token from upstream 3.5GB split benchmarks)
    size_t cold_mb_per_tok = 0;
    if (router_mode == "fast") cold_mb_per_tok = 60;       // 59.3 MB/tok
    else if (router_mode == "stock") cold_mb_per_tok = 141; // 141.0 MB/tok
    else cold_mb_per_tok = 0;                              // all-in-RAM (14.7GB tier)

    RandomAccessFile cold_raf;
    std::vector<uint8_t> io_buf;
    constexpr size_t COLD_EXPERT_BYTES = 850 * 1024; // ~850 KB per cold expert (gu + dn)
    if (cold_mb_per_tok > 0) {
        ensure_cold_blob_file(cold_file, 256);
        cold_raf.open(cold_file);
        io_buf.resize(COLD_EXPERT_BYTES);
    }

    double sum_hc = 0, sum_gdn = 0, sum_qsa = 0, sum_moe = 0, sum_io = 0, sum_head = 0, sum_total = 0;

    for (int step = -warmup; step < num_tokens; ++step) {
        double t_hc = 0, t_gdn = 0, t_qsa = 0, t_moe = 0, t_io = 0, t_head = 0;
        auto t_tok0 = std::chrono::steady_clock::now();

        size_t cold_reads_this_tok = (cold_mb_per_tok * 1024ULL * 1024ULL) / COLD_EXPERT_BYTES;
        size_t cold_reads_done = 0;

        if (single_submit) backend->begin_batch();

        for (uint32_t li = 0; li < LAYERS; ++li) {
            // 1. Attention HC
            auto a0 = std::chrono::steady_clock::now();
            backend->rmsnorm_1plus(h.data(), hc_norm.data(), h_norm.data(), CH, 1e-6f, H);
            backend->packed_gemv(hc_down.view, h_norm.data(), mix_w.data());
            backend->packed_gemv(hc_up.view, mix_w.data(), up_out.data());
            auto a1 = std::chrono::steady_clock::now();
            t_hc += std::chrono::duration<double, std::milli>(a1 - a0).count();

            // 2. GDN (30 layers) or QSA (10 layers)
            if (((li + 1) % 4) != 0) {
                auto g0 = std::chrono::steady_clock::now();
                if (!single_submit) backend->begin_batch();
                backend->packed_gemv(gdn_qkv.view, x.data(), qkv.data());
                backend->packed_gemv(gdn_z.view, x.data(), z.data());
                if (!single_submit) backend->flush_batch();
                for (int hh = 0; hh < 32; ++hh) {
                    float* S = gdn_state.data() + static_cast<size_t>(hh) * 128 * 128;
                    for (int i = 0; i < 128 * 128; ++i) S[i] = S[i] * 0.99f + 1e-4f;
                }
                backend->packed_gemv(gdn_out.view, z.data(), attn_o.data());
                auto g1 = std::chrono::steady_clock::now();
                t_gdn += std::chrono::duration<double, std::milli>(g1 - g0).count();
            } else {
                auto q0 = std::chrono::steady_clock::now();
                if (!single_submit) backend->begin_batch();
                backend->packed_gemv(qsa_q.view, x.data(), qkv.data());
                backend->packed_gemv(qsa_k.view, x.data(), sh_tmp.data());
                backend->packed_gemv(qsa_v.view, x.data(), sh_tmp2.data());
                if (!single_submit) backend->flush_batch();
                backend->packed_gemv(qsa_o.view, z.data(), attn_o.data());
                auto q1 = std::chrono::steady_clock::now();
                t_qsa += std::chrono::duration<double, std::milli>(q1 - q0).count();
            }

            // 3. MoE HC
            auto mhc0 = std::chrono::steady_clock::now();
            backend->rmsnorm_1plus(h.data(), hc_norm.data(), h_norm.data(), CH, 1e-6f, H);
            backend->packed_gemv(hc_down.view, h_norm.data(), mix_w.data());
            backend->packed_gemv(hc_up.view, mix_w.data(), up_out.data());
            auto mhc1 = std::chrono::steady_clock::now();
            t_hc += std::chrono::duration<double, std::milli>(mhc1 - mhc0).count();

            // 4. MoE (Batched Stage A: 10 GEMVs -> 1 submit; Stage B: 9 GEMVs -> 1 submit)
            auto m0 = std::chrono::steady_clock::now();
            backend->dense_gemv_f32(router_w.data(), E, H, x.data(), rlogits.data());
            fwht_pow2_inplace(x.data(), H);
            if (!single_submit) backend->begin_batch();
            backend->packed_gemv(sh_g.view, x.data(), sh_tmp.data());
            backend->packed_gemv(sh_u.view, x.data(), sh_tmp2.data());
            for (uint32_t k = 0; k < K; ++k) {
                backend->packed_gemv(exp_gu.view, x.data(), gu_o.data());
            }
            if (!single_submit) backend->flush_batch();
            else backend->batch_barrier();

            for (uint32_t i = 0; i < I; ++i) mid[i] = gu_o[i] * gu_o[I + i];

            if (!single_submit) backend->begin_batch();
            backend->packed_gemv(sh_d.view, sh_tmp.data(), attn_o.data());
            for (uint32_t k = 0; k < K; ++k) {
                backend->packed_gemv(exp_dn.view, mid.data(), dn_o.data());
            }
            if (!single_submit) backend->flush_batch();
            else backend->batch_barrier();
            auto m1 = std::chrono::steady_clock::now();
            t_moe += std::chrono::duration<double, std::milli>(m1 - m0).count();

            // 5. Cold flash pread I/O (4KB-aligned)
            if (cold_mb_per_tok > 0) {
                size_t target_done = ((li + 1) * cold_reads_this_tok) / LAYERS;
                auto io0 = std::chrono::steady_clock::now();
                while (cold_reads_done < target_done) {
                    uint64_t off = ((cold_reads_done * 97ULL + step * 13ULL) % 240ULL) * 1024ULL * 1024ULL;
                    off &= ~4095ULL;
                    cold_raf.pread_exact(io_buf.data(), COLD_EXPERT_BYTES, off);
                    ++cold_reads_done;
                }
                auto io1 = std::chrono::steady_clock::now();
                t_io += std::chrono::duration<double, std::milli>(io1 - io0).count();
            }
        }

        // 6. LM Head (248320 x 2048)
        auto hd0 = std::chrono::steady_clock::now();
        backend->packed_gemv(lm_head.view, x.data(), logits.data());
        if (single_submit) backend->flush_batch();
        auto hd1 = std::chrono::steady_clock::now();
        t_head = std::chrono::duration<double, std::milli>(hd1 - hd0).count();

        auto t_tok1 = std::chrono::steady_clock::now();
        double t_tot = std::chrono::duration<double, std::milli>(t_tok1 - t_tok0).count();

        if (step >= 0) {
            sum_hc += t_hc; sum_gdn += t_gdn; sum_qsa += t_qsa;
            sum_moe += t_moe; sum_io += t_io; sum_head += t_head; sum_total += t_tot;
            std::cout << "  Token " << (step + 1) << "/" << num_tokens << ": "
                      << std::fixed << std::setprecision(1) << t_tot << " ms ("
                      << std::setprecision(2) << (1000.0 / t_tot) << " tok/s)\n";
        }
    }

    double inv = 1.0 / static_cast<double>(num_tokens);
    double avg_tot = sum_total * inv;
    std::cout << "\n--- Average Per-Token Breakdown (" << num_tokens << " tokens) ---\n"
              << std::fixed << std::setprecision(1)
              << "  Hyper-Connections (80x) : " << (sum_hc * inv) << " ms\n"
              << "  Gated DeltaNet (30x)    : " << (sum_gdn * inv) << " ms\n"
              << "  QSA Sparse Attn (10x)   : " << (sum_qsa * inv) << " ms\n"
              << "  MoE Top-8 + Shared (40x): " << (sum_moe * inv) << " ms\n"
              << "  Cold Flash pread I/O    : " << (sum_io * inv) << " ms (" << cold_mb_per_tok << " MB/tok)\n"
              << "  LM Head (248K vocab)    : " << (sum_head * inv) << " ms\n"
              << "  -------------------------------------------------\n"
              << "  TOTAL                   : " << avg_tot << " ms/tok  =>  "
              << std::setprecision(2) << (1000.0 / avg_tot) << " tok/s\n";
    return 0;
}
