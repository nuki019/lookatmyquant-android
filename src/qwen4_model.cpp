#include "lamq/qwen4_model.hpp"
#include "lamq/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__ANDROID__)
#include <cstdlib>
#include <fstream>
#include <sched.h>
#include <unistd.h>
#endif
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace lamq {

namespace {
constexpr uint64_t kHot8x4Magic = 0x3478385F34514D4CULL; // "LMQ4_8x4"
constexpr uint32_t kHot8x4Version = 1;
struct Hot8x4Header {
    uint64_t magic = 0;
    uint32_t version = 0;
    uint32_t num_entries = 0;
    uint64_t total_bytes = 0;
    uint64_t reserved[5] = {};
};
static_assert(sizeof(Hot8x4Header) == 64, "Hot8x4Header must be 64 bytes");

inline size_t align64(size_t n) { return (n + 63u) & ~size_t(63u); }

inline void release_mmap_pages(const void* ptr, size_t nbytes) {
#if !defined(_WIN32)
    if (!ptr || nbytes < 8192) return;
    constexpr uintptr_t kPage = 4096;
    uintptr_t a = (reinterpret_cast<uintptr_t>(ptr) + kPage - 1) & ~(kPage - 1);
    uintptr_t b = (reinterpret_cast<uintptr_t>(ptr) + nbytes) & ~(kPage - 1);
    if (b > a) {
        ::madvise(reinterpret_cast<void*>(a), static_cast<size_t>(b - a), MADV_DONTNEED);
    }
#else
    (void)ptr; (void)nbytes;
#endif
}
} // namespace

namespace {

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

#if defined(__ARM_NEON) || defined(__aarch64__)
static inline float32x4_t neon_fast_sig(float32x4_t x) {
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

inline void silu_mul_vec(const float* a, const float* b, float* dst, uint32_t n) {
    uint32_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        vst1q_f32(dst + i, vmulq_f32(vmulq_f32(va, neon_fast_sig(va)), vb));
    }
#endif
    for (; i < n; ++i) dst[i] = silu_f(a[i]) * b[i];
}

inline void silu_vec_inplace(float* v, uint32_t n) {
    uint32_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        float32x4_t va = vld1q_f32(v + i);
        vst1q_f32(v + i, vmulq_f32(va, neon_fast_sig(va)));
    }
#endif
    for (; i < n; ++i) v[i] = silu_f(v[i]);
}

inline float softplus_f(float x) {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

std::string pad2(int i) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d", i);
    return std::string(buf);
}

// Transpose conv1d weight [C, 1, K] -> [K, C]
std::vector<float> transpose_conv_ck_to_kc(const std::vector<float>& src, uint32_t C, uint32_t K) {
    std::vector<float> dst(static_cast<size_t>(K) * C);
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t k = 0; k < K; ++k) {
            dst[static_cast<size_t>(k) * C + c] = src[static_cast<size_t>(c) * K + k];
        }
    }
    return dst;
}

void apply_partial_rope_inplace(float* vec, uint32_t rot_dim, const float* cos_p, const float* sin_p) {
    uint32_t half = rot_dim / 2;
    for (uint32_t i = 0; i < half; ++i) {
        float x0 = vec[i];
        float x1 = vec[i + half];
        vec[i]        = x0 * cos_p[i]        - x1 * sin_p[i];
        vec[i + half] = x1 * cos_p[i + half] + x0 * sin_p[i + half];
    }
}

void quantize_q8_32(const float* src, int8_t* q_dst, float* sc_dst, uint32_t dim) {
    for (uint32_t blk = 0; blk < dim / 32; ++blk) {
        const float* b = src + blk * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(b[i]));
        float sc = std::max(amax, 1e-8f) / 127.0f;
        float inv = 1.0f / sc;
        sc_dst[blk] = sc;
        for (int i = 0; i < 32; ++i) {
            int v = static_cast<int>(std::lround(b[i] * inv));
            q_dst[blk * 32 + i] = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
    }
}

inline float dot_q8_32(const float* q, const int8_t* k_q8, const float* k_sc, uint32_t dim) {
    float acc = 0.0f;
    for (uint32_t blk = 0; blk < dim / 32; ++blk) {
        float bsum = 0.0f;
        const float* qb = q + blk * 32;
        const int8_t* kb = k_q8 + blk * 32;
        for (int i = 0; i < 32; ++i) bsum += qb[i] * static_cast<float>(kb[i]);
        acc += bsum * k_sc[blk];
    }
    return acc;
}

inline void accum_q8_32(float weight, const int8_t* v_q8, const float* v_sc, float* out, uint32_t dim) {
    for (uint32_t blk = 0; blk < dim / 32; ++blk) {
        float w = weight * v_sc[blk];
        const int8_t* vb = v_q8 + blk * 32;
        float* ob = out + blk * 32;
        for (int i = 0; i < 32; ++i) ob[i] += w * static_cast<float>(vb[i]);
    }
}

size_t format_row_stride_bytes(QuantFmt fmt, uint32_t cols) {
    if (is_rtr_fmt(fmt)) return static_cast<size_t>(rtr_wpr(cols, fmt)) * sizeof(uint32_t);
    if (fmt == QuantFmt::LM8) return cols;
    if (fmt == QuantFmt::LM4) return cols / 2;
    if (fmt == QuantFmt::LM6) return (3 * cols) / 4;
    if (fmt == QuantFmt::LM5) return (5 * cols) / 8;
    if (fmt == QuantFmt::NVFP4R) return cols / 2;
    if (fmt == QuantFmt::Q4_0)   return cols / 2;
    if (fmt == QuantFmt::FP16) return cols * 2;
    return 0;
}

} // namespace

// ==================== Qwen4Config ====================

Qwen4Config Qwen4Config::load_from_dir(const std::string& model_dir) {
    Qwen4Config c;
    JsonValue root = JsonParser::parse_file(model_dir + "/config.json");
    const JsonValue& tc = root.contains("text_config") ? root.at("text_config") : root;

    auto get_u32 = [&](const char* k, uint32_t def) -> uint32_t {
        return tc.contains(k) ? static_cast<uint32_t>(tc.at(k).as_int(def)) : def;
    };
    auto get_f32 = [&](const char* k, float def) -> float {
        return tc.contains(k) ? static_cast<float>(tc.at(k).as_double(def)) : def;
    };

    c.vocab_size = get_u32("vocab_size", c.vocab_size);
    c.hidden_size = get_u32("hidden_size", c.hidden_size);
    c.num_hidden_layers = get_u32("num_hidden_layers", c.num_hidden_layers);
    c.num_attention_heads = get_u32("num_attention_heads", c.num_attention_heads);
    c.num_key_value_heads = get_u32("num_key_value_heads", c.num_key_value_heads);
    c.head_dim = get_u32("head_dim", c.head_dim);
    c.hc_count = get_u32("hc_count", c.hc_count);
    c.hc_lowrank = get_u32("hc_lowrank", c.hc_lowrank);
    c.linear_conv_kernel_dim = get_u32("linear_conv_kernel_dim", c.linear_conv_kernel_dim);
    c.linear_num_key_heads = get_u32("linear_num_key_heads", c.linear_num_key_heads);
    c.linear_num_value_heads = get_u32("linear_num_value_heads", c.linear_num_value_heads);
    c.linear_key_head_dim = get_u32("linear_key_head_dim", c.linear_key_head_dim);
    c.linear_value_head_dim = get_u32("linear_value_head_dim", c.linear_value_head_dim);
    if (tc.contains("output_gate_type")) c.output_gate_type = tc.at("output_gate_type").as_string();
    c.num_experts = get_u32("num_experts", c.num_experts);
    c.num_experts_per_tok = get_u32("num_experts_per_tok", c.num_experts_per_tok);
    c.moe_intermediate_size = get_u32("moe_intermediate_size", c.moe_intermediate_size);
    c.shared_expert_intermediate_size = get_u32("shared_expert_intermediate_size", c.shared_expert_intermediate_size);
    if (tc.contains("norm_topk_prob")) c.norm_topk_prob = tc.at("norm_topk_prob").as_bool(true);
    c.rms_norm_eps = get_f32("rms_norm_eps", c.rms_norm_eps);
    c.partial_rotary_factor = get_f32("partial_rotary_factor", c.partial_rotary_factor);
    c.rope_theta = get_f32("rope_theta", c.rope_theta);
    c.indexer_budget = get_u32("indexer_budget", c.indexer_budget);
    c.indexer_compress_ratio = get_u32("indexer_compress_ratio", c.indexer_compress_ratio);
    c.indexer_head_dim = get_u32("indexer_head_dim", c.indexer_head_dim);
    c.indexer_kv_heads = get_u32("indexer_kv_heads", c.indexer_kv_heads);
    c.indexer_n_heads = get_u32("indexer_n_heads", c.indexer_n_heads);
    c.ple_embed_dim = get_u32("ple_embed_dim", c.ple_embed_dim);
    if (tc.contains("eos_token_id") && tc.at("eos_token_id").is_int()) {
        c.eos_token_id = tc.at("eos_token_id").as_int();
    }

    if (tc.contains("ple_layer_ids") && tc.at("ple_layer_ids").is_array()) {
        c.ple_layer_ids.clear();
        for (const auto& v : tc.at("ple_layer_ids").as_array()) {
            c.ple_layer_ids.push_back(static_cast<int>(v.as_int()));
        }
    }

    c.is_full_attn.resize(c.num_hidden_layers);
    if (tc.contains("layer_types") && tc.at("layer_types").is_array() &&
        tc.at("layer_types").as_array().size() == c.num_hidden_layers) {
        const auto& lt = tc.at("layer_types").as_array();
        for (uint32_t i = 0; i < c.num_hidden_layers; ++i) {
            c.is_full_attn[i] = (lt[i].as_string() == "full_attention");
        }
    } else {
        for (uint32_t i = 0; i < c.num_hidden_layers; ++i) {
            c.is_full_attn[i] = (((i + 1) % 4) == 0);
        }
    }
    return c;
}

bool Qwen4Config::has_ple(int layer_idx) const {
    for (int id : ple_layer_ids) {
        if (id == layer_idx + 1) return true;
    }
    return false;
}

// ==================== Qwen4Model Loading ====================

void Qwen4Model::load_packed_linear(
    const SafetensorsFile& st, const std::string& prefix,
    const JsonValue& lin_meta, int layer_idx, const std::string& sub,
    PackedLinear& out)
{
    std::string fmt_str = lin_meta.at("fmt").as_string();
    out.view.fmt  = parse_quant_fmt(fmt_str);
    if (lin_meta.contains("shape") && lin_meta.at("shape").is_array()) {
        out.view.rows = static_cast<uint32_t>(lin_meta.at("shape").as_array().at(0).as_int());
        out.view.cols = static_cast<uint32_t>(lin_meta.at("shape").as_array().at(1).as_int());
    } else {
        out.view.rows = static_cast<uint32_t>(lin_meta.at("rows").as_int());
        out.view.cols = cfg_.hidden_size;
    }

    if (out.view.fmt == QuantFmt::FP16) {
        const auto& tm = st.meta(prefix + "dense");
        out.view.dense_u16 = reinterpret_cast<const uint16_t*>(st.data_ptr(prefix + "dense"));
        out.view.dense_dtype = tm.dtype;
    } else if (out.view.fmt == QuantFmt::Q4_0) {
        out.view.codes = st.data_ptr(prefix + "codes");
        out.view.codes_bytes = static_cast<size_t>(st.meta(prefix + "codes").nbytes);
        out.view.scales_f16 = reinterpret_cast<const uint16_t*>(st.data_ptr(prefix + "block_scales"));
        if (dynamic_cast<CpuNeonBackend*>(backend_.get()) != nullptr && (out.view.cols & 31u) == 0) {
            size_t r8 = (out.view.rows + 7u) / 8u;
            size_t nb = out.view.cols / 32u;
            size_t need = r8 * nb * 144u;
            size_t aligned = align64(need);
            if (hot_8x4_mmap_ && hot_8x4_cursor_ + aligned <= hot_8x4_mmap_size_) {
                out.view.q4_8x4 = hot_8x4_mmap_ + hot_8x4_cursor_;
                hot_8x4_cursor_ += aligned;
                ++hot_8x4_entries_;
            } else if (hot_8x4_build_fp_) {
                thread_local std::vector<uint8_t> tmp_buf;
                tmp_buf.assign(aligned, 0);
                CpuNeonBackend::repack_q4_0_to_8x4(out.view.codes, out.view.scales_f16,
                                                   out.view.rows, out.view.cols,
                                                   tmp_buf.data(), true);
                size_t off = hot_8x4_cursor_;
                if (std::fwrite(tmp_buf.data(), 1, aligned, hot_8x4_build_fp_) == aligned) {
                    hot_8x4_bindings_.push_back(Hot8x4Binding{&out.view.q4_8x4, off});
                    hot_8x4_cursor_ += aligned;
                    ++hot_8x4_entries_;
                } else {
                    std::fclose(hot_8x4_build_fp_);
                    hot_8x4_build_fp_ = nullptr;
                    out.q4_8x4_owned = tmp_buf;
                    out.view.q4_8x4 = out.q4_8x4_owned.data();
                }
                release_mmap_pages(out.view.codes, out.view.codes_bytes);
                release_mmap_pages(out.view.scales_f16, static_cast<size_t>(st.meta(prefix + "block_scales").nbytes));
            } else {
                out.q4_8x4_owned.resize(need);
                CpuNeonBackend::repack_q4_0_to_8x4(out.view.codes, out.view.scales_f16,
                                                   out.view.rows, out.view.cols,
                                                   out.q4_8x4_owned.data(), true);
                out.view.q4_8x4 = out.q4_8x4_owned.data();
                release_mmap_pages(out.view.codes, out.view.codes_bytes);
                release_mmap_pages(out.view.scales_f16, static_cast<size_t>(st.meta(prefix + "block_scales").nbytes));
            }
        }
    } else if (out.view.fmt == QuantFmt::NVFP4R) {
        out.view.codes = st.data_ptr(prefix + "codes");
        out.view.codes_bytes = static_cast<size_t>(st.meta(prefix + "codes").nbytes);
        out.view.block_scales = st.data_ptr(prefix + "block_scales");
        auto outer_v = st.read_f32(prefix + "outer");
        out.view.outer = outer_v.empty() ? 1.0f : outer_v[0];
        if (st.contains(prefix + "s_blk")) {
            out.s_blk_owned = st.read_f32(prefix + "s_blk");
            out.view.s_blk = out.s_blk_owned.data();
        }
    } else {
        out.view.codes = st.data_ptr(prefix + "codes");
        out.view.codes_bytes = static_cast<size_t>(st.meta(prefix + "codes").nbytes);
        out.scales_owned = st.read_f32(prefix + "scales");
        out.view.scales_f32 = out.scales_owned.data();

        if (st.contains(prefix + "s_in")) {
            out.s_in_owned = st.read_f32(prefix + "s_in");
            out.view.s_in = out.s_in_owned.data();
        }
        if (st.contains(prefix + "s_out")) {
            out.s_out_owned = st.read_f32(prefix + "s_out");
            out.view.s_out = out.s_out_owned.data();
        }
        if (st.contains(prefix + "lut")) {
            out.lut_owned = st.read_f32(prefix + "lut");
            out.view.lut = out.lut_owned.data();
            out.view.lut_entries = out.lut_owned.size();
        } else {
            auto it = global_luts_.find(fmt_str);
            if (it != global_luts_.end()) {
                out.view.lut = it->second.data();
                out.view.lut_entries = it->second.size();
            }
        }
    }

    // Optional Stage-4 row_scale & LoRA adapters from steering.safetensors (skip if already fused into Q4_0!)
    bool fused_adapters = lin_meta.contains("fused_adapters") && lin_meta.at("fused_adapters").as_bool(false);
    if (!fused_adapters && layer_idx >= 0 && !sub.empty()) {
        std::string rs_key = "stage4_row_scale." + std::to_string(layer_idx) + "." + sub;
        if (steering_st_.contains(rs_key)) {
            out.row_scale_owned = steering_st_.read_f32(rs_key);
            out.view.row_scale = out.row_scale_owned.data();
        }
        std::string la_key = "lora." + std::to_string(layer_idx) + "." + sub + ".A";
        std::string lb_key = "lora." + std::to_string(layer_idx) + "." + sub + ".B";
        if (steering_st_.contains(la_key) && steering_st_.contains(lb_key)) {
            out.lora_A_owned = steering_st_.read_f32(la_key);
            out.lora_B_owned = steering_st_.read_f32(lb_key);
            out.view.lora_rank = static_cast<uint32_t>(steering_st_.meta(la_key).shape.at(0));
            out.view.lora_A = out.lora_A_owned.data();
            out.view.lora_B = out.lora_B_owned.data();
        }
    }
}

Qwen4Model::~Qwen4Model() {
    close_hot_8x4_mmap();
}

void Qwen4Model::close_hot_8x4_mmap() {
    if (hot_8x4_build_fp_) {
        std::fclose(hot_8x4_build_fp_);
        hot_8x4_build_fp_ = nullptr;
    }
#if !defined(_WIN32)
    if (hot_8x4_mmap_) {
        ::munmap(const_cast<uint8_t*>(hot_8x4_mmap_), hot_8x4_mmap_size_);
        hot_8x4_mmap_ = nullptr;
        hot_8x4_mmap_size_ = 0;
    }
#endif
    hot_8x4_cursor_ = 0;
    hot_8x4_entries_ = 0;
    hot_8x4_bindings_.clear();
}

void Qwen4Model::pin_omp_threads_to_big_cores() {
#if defined(__ANDROID__)
    ::setenv("KMP_BLOCKTIME", "0", 0);
#if defined(_OPENMP)
    if (!std::getenv("OMP_NUM_THREADS") && omp_get_max_threads() > 4) {
        omp_set_num_threads(4);
    }
#endif
    static cpu_set_t s_big_mask;
    static bool s_mask_ready = false;
    if (!s_mask_ready) {
        long ncpus = sysconf(_SC_NPROCESSORS_CONF);
        if (ncpus > 4 && ncpus <= 64) {
            std::vector<std::pair<long, int>> freqs;
            freqs.reserve(static_cast<size_t>(ncpus));
            for (int c = 0; c < static_cast<int>(ncpus); ++c) {
                std::ifstream ifs("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq/cpuinfo_max_freq");
                long f = 0;
                if (ifs >> f) freqs.emplace_back(f, c);
            }
            if (freqs.size() >= 4) {
                std::sort(freqs.begin(), freqs.end(), [](const auto& a, const auto& b) {
                    return a.first > b.first;
                });
                CPU_ZERO(&s_big_mask);
                for (int i = 0; i < 4; ++i) CPU_SET(freqs[static_cast<size_t>(i)].second, &s_big_mask);
                s_mask_ready = true;
            }
        }
    }
    if (s_mask_ready) {
        ::sched_setaffinity(0, sizeof(s_big_mask), &s_big_mask);
        #pragma omp parallel
        {
            ::sched_setaffinity(0, sizeof(s_big_mask), &s_big_mask);
        }
    }
#endif
}

bool Qwen4Model::load(const std::string& model_dir, const LoadOptions& opts) {
    close_hot_8x4_mmap();
    pin_omp_threads_to_big_cores();
    opts_ = opts;
    cfg_ = Qwen4Config::load_from_dir(model_dir);
    backend_ = create_backend(opts.backend_mode, opts.shader_dir);

    // Offline zero-copy mmap cache for Q4_0_8x4 hot weights (eliminates 3.6 GB anon heap + 5s repack!)
    const std::string hot_cache_path = model_dir + "/hot_q4_8x4.v1.bin";
    const std::string hot_cache_tmp  = model_dir + "/hot_q4_8x4.v1.bin.tmp";
    bool using_hot_disk_cache = false;
#if !defined(_WIN32)
    if (dynamic_cast<CpuNeonBackend*>(backend_.get()) != nullptr) {
        int fd = ::open(hot_cache_path.c_str(), O_RDONLY);
        if (fd >= 0) {
            struct stat st{};
            if (::fstat(fd, &st) == 0 && st.st_size >= static_cast<off_t>(sizeof(Hot8x4Header))) {
                void* mp = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
                if (mp != MAP_FAILED) {
                    const auto* hdr = reinterpret_cast<const Hot8x4Header*>(mp);
                    if (hdr->magic == kHot8x4Magic && hdr->version == kHot8x4Version &&
                        hdr->total_bytes == static_cast<uint64_t>(st.st_size)) {
                        hot_8x4_mmap_ = static_cast<const uint8_t*>(mp);
                        hot_8x4_mmap_size_ = static_cast<size_t>(st.st_size);
                        hot_8x4_cursor_ = sizeof(Hot8x4Header);
                        hot_8x4_entries_ = 0;
                        using_hot_disk_cache = true;
                        ::madvise(mp, hot_8x4_mmap_size_, MADV_NORMAL);
                    } else {
                        ::munmap(mp, static_cast<size_t>(st.st_size));
                    }
                }
            }
            ::close(fd);
        }
        if (!using_hot_disk_cache) {
            hot_8x4_build_fp_ = std::fopen(hot_cache_tmp.c_str(), "wb");
            if (hot_8x4_build_fp_) {
                Hot8x4Header empty_hdr{};
                if (std::fwrite(&empty_hdr, 1, sizeof(empty_hdr), hot_8x4_build_fp_) == sizeof(empty_hdr)) {
                    hot_8x4_cursor_ = sizeof(Hot8x4Header);
                    hot_8x4_entries_ = 0;
                    hot_8x4_bindings_.clear();
                    using_hot_disk_cache = true;
                } else {
                    std::fclose(hot_8x4_build_fp_);
                    hot_8x4_build_fp_ = nullptr;
                }
            }
        }
    }
#endif

    // 1. Load global LUTs
    SafetensorsFile luts_st;
    if (!luts_st.open(model_dir + "/luts.safetensors", true)) {
        throw std::runtime_error("Cannot open luts.safetensors");
    }
    for (const auto& [k, _] : luts_st.all_tensors()) {
        global_luts_[k] = luts_st.read_f32(k);
    }

    // 2. Load steering.safetensors
    if (!steering_st_.open(model_dir + "/steering.safetensors", true)) {
        throw std::runtime_error("Cannot open steering.safetensors");
    }

    // Discover available split router modes
    router_modes_.clear();
    const std::string rpref = "split.routers.";
    const std::string rsuf  = ".layer_00";
    for (const auto& [k, _] : steering_st_.all_tensors()) {
        if (k.size() > rpref.size() + rsuf.size() &&
            k.compare(0, rpref.size(), rpref) == 0 &&
            k.compare(k.size() - rsuf.size(), rsuf.size(), rsuf) == 0) {
            router_modes_.push_back(k.substr(rpref.size(), k.size() - rpref.size() - rsuf.size()));
        }
    }
    std::sort(router_modes_.begin(), router_modes_.end());

    // 3. Embedding & PLE N-gram table
    if (!embedding_.open(model_dir, global_luts_)) {
        throw std::runtime_error("Cannot open embed_packed.safetensors");
    }
    ple_reader_.open(model_dir, global_luts_);

    // 4. Cold expert LRU store (auto-cap against MemAvailable on Android to prevent ZRAM swap thrashing!)
    size_t effective_lru_mb = opts.cold_lru_mb;
#if defined(__ANDROID__)
    if (dynamic_cast<CpuNeonBackend*>(backend_.get()) != nullptr && effective_lru_mb > 512) {
        std::ifstream mfs("/proc/meminfo");
        std::string key;
        size_t kb = 0;
        while (mfs >> key) {
            if (key == "MemAvailable:") {
                if (mfs >> kb) {
                    size_t avail_mb = kb / 1024;
                    // Physical RAM must keep BOTH hot_q4_8x4 (~3.4 GB mmap page cache) AND cold LRU resident
                    // without evicting hot pages or triggering ZRAM swap -> always reserve 4.5 GB!
                    size_t reserve_mb = 4500;
                    size_t safe_lru_mb = (avail_mb > reserve_mb + 512) ? (avail_mb - reserve_mb) : 512;
                    if (effective_lru_mb > safe_lru_mb) {
                        effective_lru_mb = safe_lru_mb;
                    }
                }
                break;
            }
            mfs.ignore(256, '\n');
        }
    }
#endif
    cold_store_ = std::make_unique<ColdExpertLRUStore>(effective_lru_mb * 1024ULL * 1024ULL);
    if (dynamic_cast<CpuNeonBackend*>(backend_.get()) != nullptr) {
        cold_store_->set_repack_q4_8x4(true);
    }

    // 5. Load all layers
    layers_.resize(cfg_.num_hidden_layers);
    for (uint32_t li = 0; li < cfg_.num_hidden_layers; ++li) {
        auto& lw = layers_[li];
        lw.layer_idx = static_cast<int>(li);
        lw.is_full_attn = cfg_.is_full_attn[li];
        lw.has_ple = cfg_.has_ple(static_cast<int>(li));

        std::string idx2 = pad2(static_cast<int>(li));
        JsonValue meta = JsonParser::parse_file(model_dir + "/layer_" + idx2 + "_meta.json");
        lw.is_split = meta.contains("is_split") && meta.at("is_split").as_bool(false);

        if (!lw.packed_st.open(model_dir + "/layer_" + idx2 + "_packed.safetensors", true)) {
            throw std::runtime_error("Cannot open layer_" + idx2 + "_packed.safetensors");
        }

        const std::string sp = "model.language_model.layers." + std::to_string(li) + ".";
        const auto& lins = meta.at("linears");

        auto load_lin = [&](const std::string& sub, PackedLinear& dst) {
            load_packed_linear(lw.packed_st, "lin." + sub + ".", lins.at(sub), static_cast<int>(li), sub, dst);
        };

        // Hyper-Connections
        lw.attn_hc_norm   = steering_st_.read_f32(sp + "attn_hyper_connection.hc_norm.weight");
        lw.attn_hc_inject = steering_st_.read_f32(sp + "attn_hyper_connection.block_inject_weight.weight");
        load_lin("attn_hyper_connection.input_mix_weight_down", lw.attn_hc_down);
        load_lin("attn_hyper_connection.input_mix_weight_up",   lw.attn_hc_up);

        lw.mlp_hc_norm   = steering_st_.read_f32(sp + "mlp_hyper_connection.hc_norm.weight");
        lw.mlp_hc_inject = steering_st_.read_f32(sp + "mlp_hyper_connection.block_inject_weight.weight");
        load_lin("mlp_hyper_connection.input_mix_weight_down", lw.mlp_hc_down);
        load_lin("mlp_hyper_connection.input_mix_weight_up",   lw.mlp_hc_up);

        // PLE
        if (lw.has_ple) {
            lw.ple_norm_key   = steering_st_.read_f32(sp + "ple.norm_key.weight");
            lw.ple_norm_query = steering_st_.read_f32(sp + "ple.norm_query.weight");
            lw.ple_norm_conv  = steering_st_.read_f32(sp + "ple.norm_conv.weight");
            auto raw_conv = steering_st_.read_f32(sp + "ple.conv1d.weight");
            lw.ple_conv_w = transpose_conv_ck_to_kc(raw_conv, cfg_.hc_count * cfg_.hidden_size, cfg_.ple_conv_kernel_size);
            lw.ple_multipliers = steering_st_.read_i64(sp + "ple.ple_embedding.layer_multipliers");
            lw.ple_vocab_sizes = steering_st_.read_i64(sp + "ple.ple_embedding.ngram_heads_vocab_sizes");
            lw.ple_offsets     = steering_st_.read_i64(sp + "ple.ple_embedding.ngram_heads_offsets");
            load_lin("ple.key_proj", lw.ple_key_proj);
            load_lin("ple.value_proj", lw.ple_val_proj);
        }

        // Attention or GDN
        if (lw.is_full_attn) {
            load_lin("self_attn.q_proj", lw.qsa_q_proj);
            load_lin("self_attn.k_proj", lw.qsa_k_proj);
            load_lin("self_attn.v_proj", lw.qsa_v_proj);
            load_lin("self_attn.o_proj", lw.qsa_o_proj);
            lw.qsa_q_norm     = steering_st_.read_f32(sp + "self_attn.q_norm.weight");
            lw.qsa_k_norm     = steering_st_.read_f32(sp + "self_attn.k_norm.weight");
            lw.qsa_idx_qk_w   = steering_st_.read_f32(sp + "self_attn.indexer.index_qk_proj.weight");
            lw.qsa_idx_q_norm = steering_st_.read_f32(sp + "self_attn.indexer.q_layernorm.weight");
            lw.qsa_idx_k_norm = steering_st_.read_f32(sp + "self_attn.indexer.k_layernorm.weight");
        } else {
            load_lin("linear_attn.in_proj_qkv", lw.gdn_in_qkv);
            load_lin("linear_attn.in_proj_z",   lw.gdn_in_z);
            load_lin("linear_attn.out_proj",    lw.gdn_out_proj);
            lw.gdn_in_a = steering_st_.read_f32(sp + "linear_attn.in_proj_a.weight");
            lw.gdn_in_b = steering_st_.read_f32(sp + "linear_attn.in_proj_b.weight");
            uint32_t qkv_dim = 2 * cfg_.linear_num_key_heads * cfg_.linear_key_head_dim
                             + cfg_.linear_num_value_heads * cfg_.linear_value_head_dim;
            lw.gdn_conv_w  = transpose_conv_ck_to_kc(
                steering_st_.read_f32(sp + "linear_attn.conv1d.weight"), qkv_dim, cfg_.linear_conv_kernel_dim);
            lw.gdn_A_log   = steering_st_.read_f32(sp + "linear_attn.A_log");
            lw.gdn_dt_bias = steering_st_.read_f32(sp + "linear_attn.dt_bias");
            lw.gdn_norm_w  = steering_st_.read_f32(sp + "linear_attn.norm.weight");
        }

        // MoE Router (apply split mode override if present)
        std::string split_rkey = "split.routers." + opts_.router_mode + ".layer_" + idx2;
        if (steering_st_.contains(split_rkey)) {
            lw.router_w = steering_st_.read_f32(split_rkey);
        } else {
            lw.router_w = steering_st_.read_f32(sp + "mlp.gate.weight");
        }
        // Pre-quantize router_w [E, H] to Q8_0 (4x less DRAM: 80MB -> 20MB/tok, >0.9999 cosine)
        {
            const uint32_t E = cfg_.num_experts;
            const uint32_t H = cfg_.hidden_size;
            const uint32_t nb = H / 32;
            lw.router_q8.resize(static_cast<size_t>(E) * H);
            lw.router_q8_sc.resize(static_cast<size_t>(E) * nb);
            Q8Vec tmp;
            for (uint32_t e = 0; e < E; ++e) {
                CpuNeonBackend::quantize_q8_0(lw.router_w.data() + static_cast<size_t>(e) * H, H, tmp);
                std::memcpy(lw.router_q8.data() + static_cast<size_t>(e) * H, tmp.q.data(), H);
                std::memcpy(lw.router_q8_sc.data() + static_cast<size_t>(e) * nb, tmp.s.data(), nb * sizeof(float));
            }
        }

        lw.shared_gate_w = steering_st_.read_f32(sp + "mlp.shared_expert_gate.weight");
        load_lin("mlp.shared_expert.gate_proj", lw.shared_gate_proj);
        load_lin("mlp.shared_expert.up_proj",   lw.shared_up_proj);
        load_lin("mlp.shared_expert.down_proj", lw.shared_down_proj);

        // Routed experts
        if (lw.packed_st.contains("exp.gu.s_in")) {
            lw.exp_gu_s_in = lw.packed_st.read_f32("exp.gu.s_in");
        }
        lw.exp_gu_fmt  = lw.packed_st.read_u8("exp.gu.fmt");
        lw.exp_dn_fmt  = lw.packed_st.read_u8("exp.dn.fmt");
        lw.exp_gu_slot = lw.packed_st.read_i32(lw.packed_st.contains("exp.gu.hot_slot") ? "exp.gu.hot_slot" : "exp.gu.slot");
        lw.exp_dn_slot = lw.packed_st.read_i32(lw.packed_st.contains("exp.dn.hot_slot") ? "exp.dn.hot_slot" : "exp.dn.slot");

        const auto& exp_meta = meta.at("experts");
        auto load_side_slabs = [&](const std::string& side, const JsonValue& fmts_json,
                                   uint32_t rows, uint32_t cols,
                                   std::unordered_map<uint8_t, ExpertSlab>& slabs,
                                   std::unordered_map<uint8_t, bool>& out_rot_map,
                                   std::unordered_map<uint8_t, std::vector<float>>& lut_ov) {
            auto process_fmt = [&](const std::string& fstr, bool out_rot, const std::string& lut_key) {
                QuantFmt fmt = parse_quant_fmt(fstr);
                uint8_t fid = static_cast<uint8_t>(fmt);
                out_rot_map[fid] = (fmt != QuantFmt::NVFP4R) && out_rot;

                // Resolve LUT override priority
                const float* lut_ptr = nullptr;
                std::string pfx = "exp." + side + "." + fstr + ".";
                if (!lut_key.empty() && lw.packed_st.contains(lut_key)) {
                    lut_ov[fid] = lw.packed_st.read_f32(lut_key);
                    lut_ptr = lut_ov[fid].data();
                } else if (!lut_key.empty() && global_luts_.count(lut_key)) {
                    lut_ptr = global_luts_.at(lut_key).data();
                } else if (lw.packed_st.contains(pfx + "lut")) {
                    lut_ov[fid] = lw.packed_st.read_f32(pfx + "lut");
                    lut_ptr = lut_ov[fid].data();
                } else if (global_luts_.count(fstr)) {
                    lut_ptr = global_luts_.at(fstr).data();
                }

                if (!lw.packed_st.contains(pfx + "codes")) return; // Cold-only format
                ExpertSlab slab;
                slab.fmt = fmt;
                slab.out_rot = out_rot_map[fid];
                slab.lut = lut_ptr;
                slab.codes = lw.packed_st.data_ptr(pfx + "codes");
                slab.codes_row_stride = format_row_stride_bytes(fmt, cols);
                slab.codes_expert_stride = slab.codes_row_stride * rows;

                bool bind_slab_from_build = false;
                size_t slab_build_off = 0;
                if (fmt == QuantFmt::Q4_0) {
                    slab.scales_f16 = reinterpret_cast<const uint16_t*>(lw.packed_st.data_ptr(pfx + "block_scales"));
                    slab.scales_expert_stride = static_cast<size_t>(rows) * (cols / 32);
                    if (dynamic_cast<CpuNeonBackend*>(backend_.get()) != nullptr && (cols & 31u) == 0 && slab.codes_expert_stride > 0) {
                        size_t codes_total = static_cast<size_t>(lw.packed_st.meta(pfx + "codes").nbytes);
                        size_t scales_total = static_cast<size_t>(lw.packed_st.meta(pfx + "block_scales").nbytes);
                        size_t num_exp = codes_total / slab.codes_expert_stride;
                        slab.q4_8x4_expert_stride = static_cast<size_t>((rows + 7u) / 8u) * (cols / 32u) * 144u;
                        size_t need = num_exp * slab.q4_8x4_expert_stride;
                        size_t aligned = align64(need);
                        if (hot_8x4_mmap_ && hot_8x4_cursor_ + aligned <= hot_8x4_mmap_size_) {
                            slab.q4_8x4_ptr = hot_8x4_mmap_ + hot_8x4_cursor_;
                            hot_8x4_cursor_ += aligned;
                            ++hot_8x4_entries_;
                        } else if (hot_8x4_build_fp_) {
                            thread_local std::vector<uint8_t> tmp_slab;
                            tmp_slab.assign(aligned, 0);
                            uint8_t* dst_slab = tmp_slab.data();
                            #pragma omp parallel for schedule(static) if(num_exp >= 4)
                            for (int64_t ei = 0; ei < static_cast<int64_t>(num_exp); ++ei) {
                                CpuNeonBackend::repack_q4_0_to_8x4(
                                    slab.codes + static_cast<size_t>(ei) * slab.codes_expert_stride,
                                    slab.scales_f16 + static_cast<size_t>(ei) * slab.scales_expert_stride,
                                    rows, cols,
                                    dst_slab + static_cast<size_t>(ei) * slab.q4_8x4_expert_stride,
                                    false);
                            }
                            slab_build_off = hot_8x4_cursor_;
                            if (std::fwrite(tmp_slab.data(), 1, aligned, hot_8x4_build_fp_) == aligned) {
                                bind_slab_from_build = true;
                                hot_8x4_cursor_ += aligned;
                                ++hot_8x4_entries_;
                            } else {
                                std::fclose(hot_8x4_build_fp_);
                                hot_8x4_build_fp_ = nullptr;
                                slab.q4_8x4_owned = tmp_slab;
                                slab.q4_8x4_ptr = slab.q4_8x4_owned.data();
                            }
                            release_mmap_pages(slab.codes, codes_total);
                            release_mmap_pages(slab.scales_f16, scales_total);
                        } else {
                            slab.q4_8x4_owned.resize(need);
                            #pragma omp parallel for schedule(static) if(num_exp >= 4)
                            for (int64_t ei = 0; ei < static_cast<int64_t>(num_exp); ++ei) {
                                CpuNeonBackend::repack_q4_0_to_8x4(
                                    slab.codes + static_cast<size_t>(ei) * slab.codes_expert_stride,
                                    slab.scales_f16 + static_cast<size_t>(ei) * slab.scales_expert_stride,
                                    rows, cols,
                                    slab.q4_8x4_owned.data() + static_cast<size_t>(ei) * slab.q4_8x4_expert_stride,
                                    false);
                            }
                            slab.q4_8x4_ptr = slab.q4_8x4_owned.data();
                            release_mmap_pages(slab.codes, codes_total);
                            release_mmap_pages(slab.scales_f16, scales_total);
                        }
                    }
                } else if (fmt == QuantFmt::NVFP4R) {
                    slab.block_scales = lw.packed_st.data_ptr(pfx + "block_scales");
                    slab.bscales_expert_stride = static_cast<size_t>(rows) * (cols / 16);
                    slab.outer = reinterpret_cast<const float*>(lw.packed_st.data_ptr(pfx + "outer"));
                    if (lw.packed_st.contains(pfx + "s_blk")) {
                        slab.s_blk = reinterpret_cast<const float*>(lw.packed_st.data_ptr(pfx + "s_blk"));
                    }
                } else {
                    const auto& sc_meta = lw.packed_st.meta(pfx + "scales");
                    if (sc_meta.dtype == DType::F16) {
                        slab.scales_f16 = reinterpret_cast<const uint16_t*>(lw.packed_st.data_ptr(pfx + "scales"));
                    } else {
                        slab.scales_f32 = reinterpret_cast<const float*>(lw.packed_st.data_ptr(pfx + "scales"));
                    }
                    slab.scales_expert_stride = rows;
                    if (lw.packed_st.contains(pfx + "s_in_bits")) {
                        slab.s_in_bits = lw.packed_st.data_ptr(pfx + "s_in_bits");
                        slab.sin_bits_stride = (cols + 7) / 8;
                    }
                    if (slab.out_rot && lw.packed_st.contains(pfx + "s_out_bits")) {
                        slab.s_out_bits = lw.packed_st.data_ptr(pfx + "s_out_bits");
                        slab.sout_bits_stride = (rows + 7) / 8;
                    }
                }
                auto [ins_it, _ok] = slabs.emplace(fid, std::move(slab));
                if (bind_slab_from_build) {
                    hot_8x4_bindings_.push_back(Hot8x4Binding{&ins_it->second.q4_8x4_ptr, slab_build_off});
                } else if (!ins_it->second.q4_8x4_owned.empty()) {
                    ins_it->second.q4_8x4_ptr = ins_it->second.q4_8x4_owned.data();
                }
            };

            if (fmts_json.is_object()) {
                for (const auto& [fstr, fmeta] : fmts_json.as_object()) {
                    bool out_rot = fmeta.is_object() && fmeta.contains("out_rot") ? fmeta.at("out_rot").as_bool(true) : true;
                    std::string lk = (fmeta.is_object() && fmeta.contains("lut_key")) ? fmeta.at("lut_key").as_string() : "";
                    process_fmt(fstr, out_rot, lk);
                }
            } else if (fmts_json.is_array()) {
                for (const auto& fv : fmts_json.as_array()) process_fmt(fv.as_string(), true, "");
            }
        };

        load_side_slabs("gu", exp_meta.at("gu_formats"), 2 * cfg_.moe_intermediate_size, cfg_.hidden_size,
                        lw.gu_slabs, lw.gu_out_rot, lw.lut_overrides_gu);
        load_side_slabs("dn", exp_meta.at("dn_formats"), cfg_.hidden_size, cfg_.moe_intermediate_size,
                        lw.dn_slabs, lw.dn_out_rot, lw.lut_overrides_dn);

        if (lw.is_split && exp_meta.contains("cold_file") && exp_meta.contains("cold_index")) {
            cold_store_->register_layer(static_cast<int>(li),
                model_dir + "/" + exp_meta.at("cold_file").as_string(),
                exp_meta.at("cold_index"));
        }
    }

    // 6. Final HC mixer
    final_hc_norm_ = steering_st_.read_f32("model.language_model.hyper_connection_mixer.hc_norm.weight");
    final_hc_down_ = steering_st_.read_f32("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
    final_hc_up_   = steering_st_.read_f32("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");

    // 7. Bucketed LM Head
    JsonValue head_meta = JsonParser::parse_file(model_dir + "/head_meta.json");
    if (!head_st_.open(model_dir + "/head_packed.safetensors", true)) {
        throw std::runtime_error("Cannot open head_packed.safetensors");
    }
    const auto& hbuckets = head_meta.at("buckets").as_array();
    head_buckets_.resize(hbuckets.size());
    for (size_t kb = 0; kb < hbuckets.size(); ++kb) {
        std::string pfx = "b" + std::to_string(kb) + ".";
        head_buckets_[kb].rows = head_st_.read_i32(pfx + "rows");
        load_packed_linear(head_st_, pfx, hbuckets[kb], -1, "", head_buckets_[kb].lin);
    }

    // Finalize offline hot_q4_8x4.v1.bin if we built it on this first run, then mmap & bind all pointers!
#if !defined(_WIN32)
    if (hot_8x4_build_fp_) {
        Hot8x4Header hdr{};
        hdr.magic = kHot8x4Magic;
        hdr.version = kHot8x4Version;
        hdr.num_entries = hot_8x4_entries_;
        hdr.total_bytes = static_cast<uint64_t>(hot_8x4_cursor_);
        std::fseek(hot_8x4_build_fp_, 0, SEEK_SET);
        std::fwrite(&hdr, 1, sizeof(hdr), hot_8x4_build_fp_);
        std::fflush(hot_8x4_build_fp_);
        std::fclose(hot_8x4_build_fp_);
        hot_8x4_build_fp_ = nullptr;
        if (std::rename(hot_cache_tmp.c_str(), hot_cache_path.c_str()) == 0) {
            int fd = ::open(hot_cache_path.c_str(), O_RDONLY);
            if (fd >= 0) {
                void* mp = ::mmap(nullptr, hot_8x4_cursor_, PROT_READ, MAP_PRIVATE, fd, 0);
                ::close(fd);
                if (mp != MAP_FAILED) {
                    hot_8x4_mmap_ = static_cast<const uint8_t*>(mp);
                    hot_8x4_mmap_size_ = hot_8x4_cursor_;
                    for (const auto& b : hot_8x4_bindings_) {
                        *b.target_ptr = hot_8x4_mmap_ + b.offset;
                    }
                    hot_8x4_bindings_.clear();
                }
            }
        }
    }
#endif

    // 8. Precompute Partial RoPE tables
    uint32_t rot_dim = static_cast<uint32_t>(cfg_.head_dim * cfg_.partial_rotary_factor);
    uint32_t half = rot_dim / 2;
    rope_cos_.resize(static_cast<size_t>(opts_.max_context) * rot_dim);
    rope_sin_.resize(static_cast<size_t>(opts_.max_context) * rot_dim);
    std::vector<double> inv_freq(half);
    for (uint32_t i = 0; i < half; ++i) {
        inv_freq[i] = 1.0 / std::pow(static_cast<double>(cfg_.rope_theta), static_cast<double>(2 * i) / rot_dim);
    }
    for (uint32_t p = 0; p < opts_.max_context; ++p) {
        float* cp = rope_cos_.data() + static_cast<size_t>(p) * rot_dim;
        float* sp = rope_sin_.data() + static_cast<size_t>(p) * rot_dim;
        for (uint32_t i = 0; i < half; ++i) {
            double ang = static_cast<double>(p) * inv_freq[i];
            float c = bf16_to_f32(f32_to_bf16(static_cast<float>(std::cos(ang))));
            float s = bf16_to_f32(f32_to_bf16(static_cast<float>(std::sin(ang))));
            cp[i] = cp[i + half] = c;
            sp[i] = sp[i + half] = s;
        }
    }

    logits_.resize(cfg_.vocab_size);
    init_gpu_graph();
    reset_state();
    return true;
}

void Qwen4Model::init_gpu_graph() {
    use_gpu_graph_ = false;
    auto* vk = dynamic_cast<VulkanBackend*>(backend_.get());
    if (!vk || !vk->has_gpu_graph()) return;
    if (cfg_.hc_count != 4 || cfg_.linear_key_head_dim != 128 ||
        cfg_.linear_value_head_dim != 128 || cfg_.head_dim != 256) return;

    auto is_pure_q4 = [](const PackedLinear& pl) {
        const auto& v = pl.view;
        return v.fmt == QuantFmt::Q4_0 && !v.s_in && !v.s_out && !v.lora_rank && !v.row_scale;
    };
    for (const auto& lw : layers_) {
        if (!is_pure_q4(lw.attn_hc_down) || !is_pure_q4(lw.attn_hc_up) ||
            !is_pure_q4(lw.mlp_hc_down)  || !is_pure_q4(lw.mlp_hc_up)  ||
            !is_pure_q4(lw.shared_gate_proj) || !is_pure_q4(lw.shared_up_proj) || !is_pure_q4(lw.shared_down_proj) ||
            lw.router_q8.empty()) {
            return;
        }
        if (lw.is_full_attn) {
            if (!is_pure_q4(lw.qsa_q_proj) || !is_pure_q4(lw.qsa_k_proj) ||
                !is_pure_q4(lw.qsa_v_proj) || !is_pure_q4(lw.qsa_o_proj)) return;
        } else {
            if (!is_pure_q4(lw.gdn_in_qkv) || !is_pure_q4(lw.gdn_in_z) || !is_pure_q4(lw.gdn_out_proj)) return;
        }
    }

    // Pack all small FP32 layer weights + RoPE tables into 1 contiguous GPU param buffer
    const uint32_t rot_dim = static_cast<uint32_t>(cfg_.head_dim * cfg_.partial_rotary_factor);
    const uint32_t qkv_dim = 2 * cfg_.linear_num_key_heads * cfg_.linear_key_head_dim
                           + cfg_.linear_num_value_heads * cfg_.linear_value_head_dim;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t N_VH = cfg_.linear_num_value_heads;

    std::vector<float> param_blob;
    auto push_vec = [&](const std::vector<float>& v) -> uint32_t {
        uint32_t off = static_cast<uint32_t>(param_blob.size());
        param_blob.insert(param_blob.end(), v.begin(), v.end());
        return off;
    };

    gpu_layers_.assign(cfg_.num_hidden_layers, GpuLayerOffsets{});
    uint32_t gdn_idx = 0, qsa_idx = 0;
    for (uint32_t li = 0; li < cfg_.num_hidden_layers; ++li) {
        const auto& lw = layers_[li];
        auto& gl = gpu_layers_[li];
        gl.attn_hc_norm   = push_vec(lw.attn_hc_norm);
        gl.attn_hc_inject = push_vec(lw.attn_hc_inject);
        gl.mlp_hc_norm    = push_vec(lw.mlp_hc_norm);
        gl.mlp_hc_inject  = push_vec(lw.mlp_hc_inject);
        gl.shared_gate_w  = push_vec(lw.shared_gate_w);
        if (lw.is_full_attn) {
            gl.qsa_qnorm = push_vec(lw.qsa_q_norm);
            gl.qsa_knorm = push_vec(lw.qsa_k_norm);
            uint32_t per_layer_u32 = cfg_.num_key_value_heads * opts_.max_context * 128u;
            gl.qsa_kc = (2u * qsa_idx) * per_layer_u32;
            gl.qsa_vc = (2u * qsa_idx + 1u) * per_layer_u32;
            ++qsa_idx;
        } else {
            gl.gdn_conv_w = push_vec(lw.gdn_conv_w);
            gl.gdn_prm = static_cast<uint32_t>(param_blob.size());
            param_blob.insert(param_blob.end(), lw.gdn_in_a.begin(), lw.gdn_in_a.end());
            param_blob.insert(param_blob.end(), lw.gdn_in_b.begin(), lw.gdn_in_b.end());
            param_blob.insert(param_blob.end(), lw.gdn_A_log.begin(), lw.gdn_A_log.end());
            param_blob.insert(param_blob.end(), lw.gdn_dt_bias.begin(), lw.gdn_dt_bias.end());
            param_blob.insert(param_blob.end(), lw.gdn_norm_w.begin(), lw.gdn_norm_w.end());
            gl.gdn_cstate = gdn_idx * 3u * qkv_dim;
            gl.gdn_rec    = gdn_idx * N_VH * (128u * 64u);
            ++gdn_idx;
        }
    }
    // Interleaved per-pos RoPE [pos * 2 * rot_dim]: cos[rot_dim], sin[rot_dim]
    gpu_rope_base_ = static_cast<uint32_t>(param_blob.size());
    param_blob.resize(param_blob.size() + static_cast<size_t>(opts_.max_context) * 2u * rot_dim);
    for (uint32_t p = 0; p < opts_.max_context; ++p) {
        float* dst = param_blob.data() + gpu_rope_base_ + static_cast<size_t>(p) * 2u * rot_dim;
        std::memcpy(dst,           rope_cos_.data() + static_cast<size_t>(p) * rot_dim, rot_dim * sizeof(float));
        std::memcpy(dst + rot_dim, rope_sin_.data() + static_cast<size_t>(p) * rot_dim, rot_dim * sizeof(float));
    }

    size_t conv_bytes = static_cast<size_t>(gdn_idx) * 3u * qkv_dim * sizeof(float);
    size_t rec_bytes  = static_cast<size_t>(gdn_idx) * N_VH * 128u * 64u * sizeof(uint32_t);
    size_t kv_bytes   = static_cast<size_t>(qsa_idx) * 2u * cfg_.num_key_value_heads * opts_.max_context * 128u * sizeof(uint32_t);
    vk->graph_init_buffers(param_blob.size() * sizeof(float), conv_bytes, rec_bytes, kv_bytes);
    vk->graph_set_cold_cache_bytes(opts_.cold_lru_mb * 1024ULL * 1024ULL);
    if (cold_store_) cold_store_->set_max_bytes(0); // Avoid double-caching in CPU RAM when GPU LRU owns cold experts!
    std::memcpy(vk->graph_param_ptr(), param_blob.data(), param_blob.size() * sizeof(float));
    use_gpu_graph_ = true;
    std::cerr << "[lamq-android] GPU-Resident Vulkan 1.3 OpSDot Graph ENABLED ("
              << (param_blob.size() * 4 / 1024) << " KB params, "
              << ((conv_bytes + rec_bytes + kv_bytes) / (1024 * 1024)) << " MB state)\n";
}

void Qwen4Model::reset_state() {
    state_.pos = 0;
    state_.ple_prev_ctx.assign(static_cast<size_t>(cfg_.ngram_size - 1), cfg_.eos_token_id);
    state_.ple_conv_state.assign(9ULL * cfg_.hc_count * cfg_.hidden_size, 0.0f);

    state_.gdn_conv_state.assign(cfg_.num_hidden_layers, {});
    state_.gdn_rec_state.assign(cfg_.num_hidden_layers, {});
    state_.qsa_k_q8.assign(cfg_.num_hidden_layers, {});
    state_.qsa_v_q8.assign(cfg_.num_hidden_layers, {});
    state_.qsa_k_sc.assign(cfg_.num_hidden_layers, {});
    state_.qsa_v_sc.assign(cfg_.num_hidden_layers, {});
    state_.qsa_k_bf16.assign(cfg_.num_hidden_layers, {});
    state_.qsa_v_bf16.assign(cfg_.num_hidden_layers, {});
    state_.qsa_k_raw.assign(cfg_.num_hidden_layers, {});
    state_.qsa_k_cmp.assign(cfg_.num_hidden_layers, {});

    uint32_t qkv_dim = 2 * cfg_.linear_num_key_heads * cfg_.linear_key_head_dim
                     + cfg_.linear_num_value_heads * cfg_.linear_value_head_dim;

    for (uint32_t li = 0; li < cfg_.num_hidden_layers; ++li) {
        if (cfg_.is_full_attn[li]) {
            if (opts_.kv_q8) {
                state_.qsa_k_q8[li].assign(static_cast<size_t>(cfg_.num_key_value_heads) * opts_.max_context * cfg_.head_dim, 0);
                state_.qsa_v_q8[li].assign(static_cast<size_t>(cfg_.num_key_value_heads) * opts_.max_context * cfg_.head_dim, 0);
                state_.qsa_k_sc[li].assign(static_cast<size_t>(cfg_.num_key_value_heads) * opts_.max_context * (cfg_.head_dim / 32), 0.0f);
                state_.qsa_v_sc[li].assign(static_cast<size_t>(cfg_.num_key_value_heads) * opts_.max_context * (cfg_.head_dim / 32), 0.0f);
            } else {
                state_.qsa_k_bf16[li].assign(static_cast<size_t>(cfg_.num_key_value_heads) * opts_.max_context * cfg_.head_dim, 0);
                state_.qsa_v_bf16[li].assign(static_cast<size_t>(cfg_.num_key_value_heads) * opts_.max_context * cfg_.head_dim, 0);
            }
            state_.qsa_k_raw[li].assign(8ULL * cfg_.indexer_head_dim, 0.0f);
            state_.qsa_k_cmp[li].assign((opts_.max_context / cfg_.indexer_compress_ratio) * cfg_.indexer_head_dim, 0.0f);
        } else {
            state_.gdn_conv_state[li].assign(3ULL * qkv_dim, 0.0f);
            state_.gdn_rec_state[li].assign(
                static_cast<size_t>(cfg_.linear_num_value_heads) * cfg_.linear_key_head_dim * cfg_.linear_value_head_dim, 0);
        }
    }
    if (cold_store_) cold_store_->reset_stats();
    if (use_gpu_graph_) {
        if (auto* vk = dynamic_cast<VulkanBackend*>(backend_.get())) vk->graph_reset_state();
    }
    prof_.reset();
}

// ==================== Forward Blocks ====================

void Qwen4Model::apply_hc_pre(
    const std::vector<float>& h, const std::vector<float>& hc_norm,
    const PackedLinear& down, const PackedLinear& up,
    const std::vector<float>& inject_w,
    std::vector<float>& mixed_out, float inj_out[4])
{
    const uint32_t C = cfg_.hc_count;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t CH = C * H;
    const float inv_c = 1.0f / static_cast<float>(C);

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (dynamic_cast<CpuNeonBackend*>(backend_.get()) != nullptr &&
        down.view.q4_8x4 && up.view.q4_8x4 &&
        !down.view.s_in && !down.view.s_out && !down.view.lora_rank && !down.view.row_scale &&
        !up.view.s_in && !up.view.s_out && !up.view.lora_rank && !up.view.row_scale &&
        C == 4 && (H & 31u) == 0 && (cfg_.hc_lowrank & 31u) == 0)
    {
        // Fused single-OMP-region Hyper-Connections:
        // rmsnorm(4x2048) + Q8_0(8192) + inject_w(4x8192) + hc_down(256x8192) + silu + Q8_0(256) + hc_up(8192x256) + sigmoid_mix
        // Eliminates 80+ OpenMP fork/joins and the 32KB up_out buffer!
        const uint32_t LR = cfg_.hc_lowrank;
        const uint32_t nb_ch = CH / 32u;
        const uint32_t nb_h  = H / 32u;
        const uint32_t nb_lr = LR / 32u;
        const uint32_t r8_dn = LR / 8u;

        thread_local std::vector<float> tl_hn, tl_mix, tl_up;
        thread_local Q8Vec tl_qhn, tl_qmix;
        tl_hn.resize(CH);
        tl_mix.resize(LR);
        tl_up.resize(CH);
        tl_qhn.cols = CH;  tl_qhn.q.resize(CH);  tl_qhn.s.resize(nb_ch);  tl_qhn.sum8.resize(nb_ch);
        tl_qmix.cols = LR; tl_qmix.q.resize(LR); tl_qmix.s.resize(nb_lr); tl_qmix.sum8.resize(nb_lr);
        mixed_out.resize(H);

        // Capture raw pointers BEFORE #pragma omp parallel (never touch thread_local inside OMP!)
        const float* h_ptr   = h.data();
        const float* nrm_ptr = hc_norm.data();
        const float* iw_ptr  = inject_w.data();
        const uint8_t* dn_8x4 = down.view.q4_8x4;
        const uint8_t* up_8x4 = up.view.q4_8x4;
        float*   hn_ptr  = tl_hn.data();
        float*   mix_ptr = tl_mix.data();
        float*   up_ptr  = tl_up.data();
        int8_t*  qh_q    = tl_qhn.q.data();
        float*   qh_s    = tl_qhn.s.data();
        int32_t* qh_s8   = tl_qhn.sum8.data();
        int8_t*  qm_q    = tl_qmix.q.data();
        float*   qm_s    = tl_qmix.s.data();
        int32_t* qm_s8   = tl_qmix.sum8.data();
        float*   out_ptr = mixed_out.data();
        const float eps  = cfg_.rms_norm_eps;

        float inj_part[4][4] = {}; // [stream c][out row r]

        auto neon_sigmoid = [](float32x4_t x) -> float32x4_t {
            float32x4_t nx = vnegq_f32(vmaxq_f32(vminq_f32(x, vdupq_n_f32(16.0f)), vdupq_n_f32(-16.0f)));
            float32x4_t z = vmulq_f32(nx, vdupq_n_f32(1.4426950408889634f));
            float32x4_t kf = vrndnq_f32(z);
            float32x4_t r = vmlsq_f32(nx, kf, vdupq_n_f32(0.6931471805599453f));
            float32x4_t p = vfmaq_f32(vdupq_n_f32(0.16666667f), r, vdupq_n_f32(0.04166667f));
            p = vfmaq_f32(vdupq_n_f32(0.5f), r, p);
            p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
            p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
            int32x4_t ki = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(kf), vdupq_n_s32(127)), 23);
            float32x4_t ex = vmulq_f32(p, vreinterpretq_f32_s32(ki));
            return vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), ex));
        };

        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);

        #pragma omp parallel
        {
            // Stage 1: 4 threads handle 1 stream (2048 floats) each: RMSNorm + Q8_0 quant + inject_w partial dot!
            #pragma omp for schedule(static)
            for (int c = 0; c < 4; ++c) {
                const size_t off = static_cast<size_t>(c) * H;
                const float* xg = h_ptr + off;
                const float* wg = nrm_ptr + off;
                float* yg = hn_ptr + off;

                float32x4_t vss0 = vdupq_n_f32(0.0f), vss1 = vdupq_n_f32(0.0f);
                for (uint32_t i = 0; i < H; i += 8) {
                    float32x4_t a = vld1q_f32(xg + i), b = vld1q_f32(xg + i + 4);
                    vss0 = vfmaq_f32(vss0, a, a);
                    vss1 = vfmaq_f32(vss1, b, b);
                }
                float inv = 1.0f / std::sqrt((vaddvq_f32(vaddq_f32(vss0, vss1))) / static_cast<float>(H) + eps);
                float32x4_t vinv = vdupq_n_f32(inv);
                float32x4_t vone = vdupq_n_f32(1.0f);

                const float* iw0 = iw_ptr + 0ULL * CH + off;
                const float* iw1 = iw_ptr + 1ULL * CH + off;
                const float* iw2 = iw_ptr + 2ULL * CH + off;
                const float* iw3 = iw_ptr + 3ULL * CH + off;
                float32x4_t ia0 = vdupq_n_f32(0.0f), ia1 = vdupq_n_f32(0.0f);
                float32x4_t ia2 = vdupq_n_f32(0.0f), ia3 = vdupq_n_f32(0.0f);

                // Fused per-32-block: RMSNorm -> store hn -> inject_w dot -> Q8_0 quantize (all in registers/L1!)
                for (uint32_t b = 0; b < nb_h; ++b) {
                    const uint32_t i0 = b * 32u;
                    float32x4_t yv[8];
                    float32x4_t vamax = vdupq_n_f32(0.0f);
                    for (uint32_t k = 0; k < 8; ++k) {
                        uint32_t i = i0 + k * 4u;
                        float32x4_t v = vmulq_f32(vmulq_f32(vld1q_f32(xg + i), vinv), vaddq_f32(vone, vld1q_f32(wg + i)));
                        vst1q_f32(yg + i, v);
                        yv[k] = v;
                        vamax = vmaxq_f32(vamax, vabsq_f32(v));
                        ia0 = vfmaq_f32(ia0, vld1q_f32(iw0 + i), v);
                        ia1 = vfmaq_f32(ia1, vld1q_f32(iw1 + i), v);
                        ia2 = vfmaq_f32(ia2, vld1q_f32(iw2 + i), v);
                        ia3 = vfmaq_f32(ia3, vld1q_f32(iw3 + i), v);
                    }
                    float amax = vmaxvq_f32(vamax);
                    float d = amax / 127.0f;
                    float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                    const uint32_t gb = static_cast<uint32_t>(c) * nb_h + b;
                    qh_s[gb] = d;
                    float32x4_t vid = vdupq_n_f32(id);
                    int32x4_t vsum = vdupq_n_s32(0);
                    int8_t* qp = qh_q + static_cast<size_t>(gb) * 32u;
                    for (uint32_t k = 0; k < 8; k += 4) {
                        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(yv[k + 0], vid));
                        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(yv[k + 1], vid));
                        int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(yv[k + 2], vid));
                        int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(yv[k + 3], vid));
                        vsum = vaddq_s32(vsum, vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3)));
                        int8x16_t pack = vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(q0), vmovn_s32(q1))),
                                                     vmovn_s16(vcombine_s16(vmovn_s32(q2), vmovn_s32(q3))));
                        vst1q_s8(qp + (k * 4u), pack);
                    }
                    qh_s8[gb] = 8 * vaddvq_s32(vsum);
                }
                inj_part[c][0] = vaddvq_f32(ia0);
                inj_part[c][1] = vaddvq_f32(ia1);
                inj_part[c][2] = vaddvq_f32(ia2);
                inj_part[c][3] = vaddvq_f32(ia3);
            }

            // Stage 2: hc_down [256, 8192] Q4_0_8x4 + SiLU
            #pragma omp for schedule(static)
            for (int g = 0; g < static_cast<int>(r8_dn); ++g) {
                const uint8_t* bp = dn_8x4 + static_cast<size_t>(g) * nb_ch * 144u;
                float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
                for (uint32_t b = 0; b < nb_ch; ++b) {
                    __builtin_prefetch(bp + (b + 4) * 144, 0, 1);
                    const uint8_t* blk = bp + static_cast<size_t>(b) * 144u;
                    const auto* sc = reinterpret_cast<const __fp16*>(blk);
                    const uint8_t* qs = blk + 16;
                    int8x16_t x0 = vld1q_s8(qh_q + b * 32u);
                    int8x16_t x1 = vld1q_s8(qh_q + b * 32u + 16u);
                    int32x4_t vs8 = vdupq_n_s32(qh_s8[b]);

                    uint8x16_t p0 = vld1q_u8(qs +  0), p1 = vld1q_u8(qs + 16);
                    uint8x16_t p2 = vld1q_u8(qs + 32), p3 = vld1q_u8(qs + 48);
                    int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), x1);
                    int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), x1);
                    int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p2, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), x1);
                    int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p3, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), x1);
                    int32x4_t s03 = vsubq_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)), vs8);
                    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s03), vmulq_n_f32(vcvt_f32_f16(vld1_f16(sc + 0)), qh_s[b]));

                    uint8x16_t p4 = vld1q_u8(qs + 64), p5 = vld1q_u8(qs + 80);
                    uint8x16_t p6 = vld1q_u8(qs + 96), p7 = vld1q_u8(qs + 112);
                    int32x4_t d4 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p4, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p4, 4)), x1);
                    int32x4_t d5 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p5, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p5, 4)), x1);
                    int32x4_t d6 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p6, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p6, 4)), x1);
                    int32x4_t d7 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p7, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p7, 4)), x1);
                    int32x4_t s47 = vsubq_s32(vpaddq_s32(vpaddq_s32(d4, d5), vpaddq_s32(d6, d7)), vs8);
                    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(s47), vmulq_n_f32(vcvt_f32_f16(vld1_f16(sc + 4)), qh_s[b]));
                }
                float32x4_t x0v = vmulq_n_f32(acc0, inv_c);
                float32x4_t x1v = vmulq_n_f32(acc1, inv_c);
                vst1q_f32(mix_ptr + g * 8 + 0, vmulq_f32(x0v, neon_sigmoid(x0v)));
                vst1q_f32(mix_ptr + g * 8 + 4, vmulq_f32(x1v, neon_sigmoid(x1v)));
            }

            // Stage 3: Quantize mix_w[256] (8 blocks) + finalize inj_out[4]
            #pragma omp single
            {
                for (uint32_t b = 0; b < nb_lr; ++b) {
                    const float* xp = mix_ptr + b * 32u;
                    float32x4_t vamax = vdupq_n_f32(0.0f);
                    for (uint32_t i = 0; i < 32; i += 4) vamax = vmaxq_f32(vamax, vabsq_f32(vld1q_f32(xp + i)));
                    float amax = vmaxvq_f32(vamax);
                    float d = amax / 127.0f;
                    float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                    qm_s[b] = d;
                    float32x4_t vid = vdupq_n_f32(id);
                    int32x4_t vsum = vdupq_n_s32(0);
                    int8_t* qp = qm_q + b * 32u;
                    for (uint32_t i = 0; i < 32; i += 16) {
                        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + i +  0), vid));
                        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + i +  4), vid));
                        int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + i +  8), vid));
                        int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + i + 12), vid));
                        vsum = vaddq_s32(vsum, vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3)));
                        int8x16_t pack = vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(q0), vmovn_s32(q1))),
                                                     vmovn_s16(vcombine_s16(vmovn_s32(q2), vmovn_s32(q3))));
                        vst1q_s8(qp + i, pack);
                    }
                    qm_s8[b] = 8 * vaddvq_s32(vsum);
                }
                for (uint32_t r = 0; r < 4; ++r) {
                    float sum = inj_part[0][r] + inj_part[1][r] + inj_part[2][r] + inj_part[3][r];
                    inj_out[r] = 2.0f * sigmoid_f(sum * inv_c);
                }
            }

            // Stage 4a: 100% sequential hc_up [8192, 256] Q4_0_8x4 (zero L1D stride conflict!)
            const uint32_t r8_up = CH / 8u;
            #pragma omp for schedule(static)
            for (int g = 0; g < static_cast<int>(r8_up); ++g) {
                const uint8_t* bp = up_8x4 + static_cast<size_t>(g) * nb_lr * 144u;
                __builtin_prefetch(bp + nb_lr * 144u * 2, 0, 1);
                float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
                for (uint32_t b = 0; b < nb_lr; ++b) {
                    const uint8_t* blk = bp + static_cast<size_t>(b) * 144u;
                    const auto* sc = reinterpret_cast<const __fp16*>(blk);
                    const uint8_t* qs = blk + 16;
                    int8x16_t x0 = vld1q_s8(qm_q + b * 32u);
                    int8x16_t x1 = vld1q_s8(qm_q + b * 32u + 16u);
                    int32x4_t vs8 = vdupq_n_s32(qm_s8[b]);

                    uint8x16_t p0 = vld1q_u8(qs +  0), p1 = vld1q_u8(qs + 16);
                    uint8x16_t p2 = vld1q_u8(qs + 32), p3 = vld1q_u8(qs + 48);
                    int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), x1);
                    int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), x1);
                    int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p2, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), x1);
                    int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p3, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), x1);
                    int32x4_t s03 = vsubq_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)), vs8);
                    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s03), vmulq_n_f32(vcvt_f32_f16(vld1_f16(sc + 0)), qm_s[b]));

                    uint8x16_t p4 = vld1q_u8(qs + 64), p5 = vld1q_u8(qs + 80);
                    uint8x16_t p6 = vld1q_u8(qs + 96), p7 = vld1q_u8(qs + 112);
                    int32x4_t d4 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p4, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p4, 4)), x1);
                    int32x4_t d5 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p5, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p5, 4)), x1);
                    int32x4_t d6 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p6, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p6, 4)), x1);
                    int32x4_t d7 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p7, mask_lo)), x0), vreinterpretq_s8_u8(vshrq_n_u8(p7, 4)), x1);
                    int32x4_t s47 = vsubq_s32(vpaddq_s32(vpaddq_s32(d4, d5), vpaddq_s32(d6, d7)), vs8);
                    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(s47), vmulq_n_f32(vcvt_f32_f16(vld1_f16(sc + 4)), qm_s[b]));
                }
                vst1q_f32(up_ptr + g * 8 + 0, acc0);
                vst1q_f32(up_ptr + g * 8 + 4, acc1);
            }

            // Stage 4b: Parallel neon_sigmoid + hc_mix -> mixed_out[2048]
            const float32x4_t vinv_c = vdupq_n_f32(inv_c);
            #pragma omp for schedule(static)
            for (int d = 0; d < static_cast<int>(H); d += 4) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (uint32_t c = 0; c < 4; ++c) {
                    size_t idx = static_cast<size_t>(c) * H + static_cast<size_t>(d);
                    acc = vfmaq_f32(acc, neon_sigmoid(vld1q_f32(up_ptr + idx)), vld1q_f32(hn_ptr + idx));
                }
                vst1q_f32(out_ptr + d, vmulq_f32(acc, vinv_c));
            }
        }
        return;
    }
#endif

    thread_local std::vector<float> h_norm, mix_w, up_out;
    h_norm.resize(CH);
    backend_->rmsnorm_1plus(h.data(), hc_norm.data(), h_norm.data(), CH, cfg_.rms_norm_eps, H);

    mix_w.resize(cfg_.hc_lowrank);
    backend_->packed_gemv(down.view, h_norm.data(), mix_w.data());
    for (float& v : mix_w) v = silu_f(v * inv_c);

    up_out.resize(CH);
    backend_->packed_gemv(up.view, mix_w.data(), up_out.data());

    mixed_out.resize(H);
    const float* u0 = up_out.data();
    const float* hn0 = h_norm.data();
#if defined(__aarch64__)
    auto neon_sigmoid = [](float32x4_t x) -> float32x4_t {
        // Range-reduced degree-4 polynomial exp(-x) -> 1 / (1 + exp(-x)), max err < 5e-6
        float32x4_t nx = vnegq_f32(vmaxq_f32(vminq_f32(x, vdupq_n_f32(16.0f)), vdupq_n_f32(-16.0f)));
        float32x4_t z = vmulq_f32(nx, vdupq_n_f32(1.4426950408889634f)); // log2(e)
        float32x4_t kf = vrndnq_f32(z);
        float32x4_t r = vmlsq_f32(nx, kf, vdupq_n_f32(0.6931471805599453f)); // r = nx - k*ln2
        float32x4_t p = vfmaq_f32(vdupq_n_f32(0.16666667f), r, vdupq_n_f32(0.04166667f));
        p = vfmaq_f32(vdupq_n_f32(0.5f), r, p);
        p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
        p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
        int32x4_t ki = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(kf), vdupq_n_s32(127)), 23);
        float32x4_t ex = vmulq_f32(p, vreinterpretq_f32_s32(ki));
        return vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), ex));
    };
    const float32x4_t vinv = vdupq_n_f32(inv_c);
    for (uint32_t d = 0; d < H; d += 4) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (uint32_t c = 0; c < C; ++c) {
            size_t idx = static_cast<size_t>(c) * H + d;
            acc = vfmaq_f32(acc, neon_sigmoid(vld1q_f32(u0 + idx)), vld1q_f32(hn0 + idx));
        }
        vst1q_f32(mixed_out.data() + d, vmulq_f32(acc, vinv));
    }
#else
    #pragma omp parallel for schedule(guided)
    for (int64_t d = 0; d < static_cast<int64_t>(H); ++d) {
        float acc = 0.0f;
        for (uint32_t c = 0; c < C; ++c) {
            size_t idx = static_cast<size_t>(c) * H + static_cast<size_t>(d);
            acc += sigmoid_f(u0[idx]) * hn0[idx];
        }
        mixed_out[static_cast<size_t>(d)] = acc * inv_c;
    }
#endif

    float inj_raw[4] = {};
    backend_->dense_gemv_f32(inject_w.data(), C, CH, h_norm.data(), inj_raw);
    for (uint32_t c = 0; c < C; ++c) {
        inj_out[c] = 2.0f * sigmoid_f(inj_raw[c] * inv_c);
    }
}

void Qwen4Model::apply_ple(const LayerWeights& lw, int64_t token_id, std::vector<float>& h) {
    const uint32_t C = cfg_.hc_count;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t CH = C * H;
    const size_t n_heads = static_cast<size_t>(cfg_.ngram_size - 1) * static_cast<size_t>(cfg_.heads_per_ngram);

    std::vector<int64_t> ng_ids(n_heads);
    compute_qwen4_ngram_ids(
        &token_id, 1, state_.ple_prev_ctx.data(),
        cfg_.ngram_size, cfg_.heads_per_ngram, cfg_.eos_token_id,
        lw.ple_multipliers.data(), lw.ple_vocab_sizes.data(), lw.ple_offsets.data(),
        ng_ids.data());

    std::vector<float> ple_emb(cfg_.ple_embed_dim);
    ple_reader_.lookup_token_mean(ng_ids.data(), n_heads, ple_emb.data());

    std::vector<float> k_raw(CH), val(H);
    backend_->packed_gemv(lw.ple_key_proj.view, ple_emb.data(), k_raw.data());
    backend_->packed_gemv(lw.ple_val_proj.view, ple_emb.data(), val.data());

    std::vector<float> key_n(CH), q_n(CH);
    backend_->rmsnorm_1plus(k_raw.data(), lw.ple_norm_key.data(), key_n.data(), CH, cfg_.rms_norm_eps, H);
    backend_->rmsnorm_1plus(h.data(),     lw.ple_norm_query.data(), q_n.data(), CH, cfg_.rms_norm_eps, H);

    std::vector<float> gv(CH);
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
    for (uint32_t c = 0; c < C; ++c) {
        float g0 = 0.0f;
        for (uint32_t d = 0; d < H; ++d) g0 += key_n[c * H + d] * q_n[c * H + d];
        g0 *= inv_sqrt_h;
        float sgn = (g0 > 0.0f) ? 1.0f : ((g0 < 0.0f) ? -1.0f : 0.0f);
        float gate = std::sqrt(std::max(std::fabs(g0), 1e-6f)) * sgn;
        float sg = sigmoid_f(gate);
        for (uint32_t d = 0; d < H; ++d) gv[c * H + d] = sg * val[d];
    }

    std::vector<float> gv_norm(CH);
    backend_->rmsnorm_1plus(gv.data(), lw.ple_norm_conv.data(), gv_norm.data(), CH, cfg_.rms_norm_eps, H);

    // Dilated depthwise causal Conv1D (kernel=4, dilation=3, buffer len=9)
    // Taps at offsets 0, 3, 6 in state_ (oldest = 0) and current = gv_norm
    const float* s0 = state_.ple_conv_state.data() + 0ULL * CH;
    const float* s3 = state_.ple_conv_state.data() + 3ULL * CH;
    const float* s6 = state_.ple_conv_state.data() + 6ULL * CH;
    const float* w0 = lw.ple_conv_w.data() + 0ULL * CH;
    const float* w1 = lw.ple_conv_w.data() + 1ULL * CH;
    const float* w2 = lw.ple_conv_w.data() + 2ULL * CH;
    const float* w3 = lw.ple_conv_w.data() + 3ULL * CH;

    for (uint32_t i = 0; i < CH; ++i) {
        float c_out = s0[i] * w0[i] + s3[i] * w1[i] + s6[i] * w2[i] + gv_norm[i] * w3[i];
        h[i] += gv[i] + silu_f(c_out);
    }

    // Shift state left by 1 slot
    std::memmove(state_.ple_conv_state.data(), state_.ple_conv_state.data() + CH, 8ULL * CH * sizeof(float));
    std::memcpy(state_.ple_conv_state.data() + 8ULL * CH, gv_norm.data(), CH * sizeof(float));
}

namespace {
inline void gdn_head_step_f16(
    uint16_t* S_u16, uint32_t DK, uint32_t DV,
    const float* qh, const float* khp, const float* vh,
    float dec, float beta, float* oh)
{
    float kv_mem[256] = {};
#if defined(__aarch64__)
    auto* S = reinterpret_cast<__fp16*>(S_u16);
    // 8-wide FP16 (vld1q_f16 -> lo/hi vcvt_f32_f16) cuts load/store ops in half!
    for (uint32_t dk = 0; dk < DK; ++dk) {
        const __fp16* Srow = S + dk * DV;
        float32x4_t vk = vdupq_n_f32(khp[dk] * dec);
        for (uint32_t dv = 0; dv < DV; dv += 8) {
            float16x8_t h8 = vld1q_f16(Srow + dv);
            vst1q_f32(kv_mem + dv + 0, vfmaq_f32(vld1q_f32(kv_mem + dv + 0), vcvt_f32_f16(vget_low_f16(h8)),  vk));
            vst1q_f32(kv_mem + dv + 4, vfmaq_f32(vld1q_f32(kv_mem + dv + 4), vcvt_f32_f16(vget_high_f16(h8)), vk));
        }
    }
    float delta[256];
    float32x4_t vbeta = vdupq_n_f32(beta);
    for (uint32_t dv = 0; dv < DV; dv += 4) {
        vst1q_f32(delta + dv, vmulq_f32(vsubq_f32(vld1q_f32(vh + dv), vld1q_f32(kv_mem + dv)), vbeta));
    }
    std::memset(oh, 0, DV * sizeof(float));
    float32x4_t vdec = vdupq_n_f32(dec);
    for (uint32_t dk = 0; dk < DK; ++dk) {
        __fp16* Srow = S + dk * DV;
        float32x4_t vk = vdupq_n_f32(khp[dk]);
        float32x4_t vq = vdupq_n_f32(qh[dk]);
        for (uint32_t dv = 0; dv < DV; dv += 8) {
            float16x8_t h8 = vld1q_f16(Srow + dv);
            float32x4_t s0 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h8)),  vdec), vk, vld1q_f32(delta + dv + 0));
            float32x4_t s1 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h8)), vdec), vk, vld1q_f32(delta + dv + 4));
            vst1q_f16(Srow + dv, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
            vst1q_f32(oh + dv + 0, vfmaq_f32(vld1q_f32(oh + dv + 0), s0, vq));
            vst1q_f32(oh + dv + 4, vfmaq_f32(vld1q_f32(oh + dv + 4), s1, vq));
        }
    }
#else
    for (uint32_t dk = 0; dk < DK; ++dk) {
        const uint16_t* Srow = S_u16 + dk * DV;
        float k_val = khp[dk] * dec;
        for (uint32_t dv = 0; dv < DV; ++dv) kv_mem[dv] += fp16_to_f32(Srow[dv]) * k_val;
    }
    float delta[256];
    for (uint32_t dv = 0; dv < DV; ++dv) delta[dv] = (vh[dv] - kv_mem[dv]) * beta;
    std::memset(oh, 0, DV * sizeof(float));
    for (uint32_t dk = 0; dk < DK; ++dk) {
        uint16_t* Srow = S_u16 + dk * DV;
        float k_val = khp[dk], q_val = qh[dk];
        for (uint32_t dv = 0; dv < DV; ++dv) {
            float sv = fp16_to_f32(Srow[dv]) * dec + k_val * delta[dv];
            Srow[dv] = f32_to_fp16(sv);
            oh[dv] += sv * q_val;
        }
    }
#endif
}
} // namespace

void Qwen4Model::apply_gdn(const LayerWeights& lw, const std::vector<float>& x, std::vector<float>& out) {
    const uint32_t N_KH = cfg_.linear_num_key_heads;
    const uint32_t N_VH = cfg_.linear_num_value_heads;
    const uint32_t DK = cfg_.linear_key_head_dim;
    const uint32_t DV = cfg_.linear_value_head_dim;
    const uint32_t KEY_DIM = N_KH * DK;
    const uint32_t VAL_DIM = N_VH * DV;
    const uint32_t QKV_DIM = 2 * KEY_DIM + VAL_DIM;

    std::vector<float> mixed_qkv(QKV_DIM), z(VAL_DIM);
    if (auto* cpu_be = dynamic_cast<CpuNeonBackend*>(backend_.get());
        cpu_be && lw.gdn_in_qkv.view.fmt == QuantFmt::Q4_0 && lw.gdn_in_z.view.fmt == QuantFmt::Q4_0 &&
        !lw.gdn_in_qkv.view.s_in && !lw.gdn_in_qkv.view.s_out && !lw.gdn_in_qkv.view.lora_rank && !lw.gdn_in_qkv.view.row_scale &&
        !lw.gdn_in_z.view.s_in && !lw.gdn_in_z.view.s_out && !lw.gdn_in_z.view.lora_rank && !lw.gdn_in_z.view.row_scale) {
        thread_local Q8Vec qx;
        CpuNeonBackend::quantize_q8_0(x.data(), cfg_.hidden_size, qx);
        cpu_be->q4_0_gemv_prequant_pair(lw.gdn_in_qkv.view, lw.gdn_in_z.view, qx, mixed_qkv.data(), z.data());
    } else {
        backend_->begin_batch();
        backend_->packed_gemv(lw.gdn_in_qkv.view, x.data(), mixed_qkv.data());
        backend_->packed_gemv(lw.gdn_in_z.view,   x.data(), z.data());
        backend_->flush_batch();
    }

    std::vector<float> a_p(N_VH), b_p(N_VH);
    backend_->dense_gemv_f32(lw.gdn_in_a.data(), N_VH, cfg_.hidden_size, x.data(), a_p.data());
    backend_->dense_gemv_f32(lw.gdn_in_b.data(), N_VH, cfg_.hidden_size, x.data(), b_p.data());

    // Short causal Conv1D (kernel=4) + SiLU
    auto& cstate = state_.gdn_conv_state[lw.layer_idx];
    const float* c0 = cstate.data() + 0ULL * QKV_DIM;
    const float* c1 = cstate.data() + 1ULL * QKV_DIM;
    const float* c2 = cstate.data() + 2ULL * QKV_DIM;
    const float* w0 = lw.gdn_conv_w.data() + 0ULL * QKV_DIM;
    const float* w1 = lw.gdn_conv_w.data() + 1ULL * QKV_DIM;
    const float* w2 = lw.gdn_conv_w.data() + 2ULL * QKV_DIM;
    const float* w3 = lw.gdn_conv_w.data() + 3ULL * QKV_DIM;

    std::vector<float> y(QKV_DIM);
    for (uint32_t i = 0; i < QKV_DIM; ++i) {
        y[i] = c0[i] * w0[i] + c1[i] * w1[i] + c2[i] * w2[i] + mixed_qkv[i] * w3[i];
    }
    silu_vec_inplace(y.data(), QKV_DIM);
    std::memmove(cstate.data(), cstate.data() + QKV_DIM, 2ULL * QKV_DIM * sizeof(float));
    std::memcpy(cstate.data() + 2ULL * QKV_DIM, mixed_qkv.data(), QKV_DIM * sizeof(float));

    // L2 normalize q and k per key head
    std::vector<float> q_n(KEY_DIM), k_n(KEY_DIM);
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(DK));
    for (uint32_t kh = 0; kh < N_KH; ++kh) {
        float qs = 0.0f, ks = 0.0f;
        for (uint32_t d = 0; d < DK; ++d) {
            float qv = y[kh * DK + d];
            float kv = y[KEY_DIM + kh * DK + d];
            qs += qv * qv;
            ks += kv * kv;
        }
        float qi = q_scale / std::sqrt(qs + 1e-6f);
        float ki = 1.0f / std::sqrt(ks + 1e-6f);
        for (uint32_t d = 0; d < DK; ++d) {
            q_n[kh * DK + d] = y[kh * DK + d] * qi;
            k_n[kh * DK + d] = y[KEY_DIM + kh * DK + d] * ki;
        }
    }

    // Recurrent state update across 32 value heads (8-wide NEON FP16: 32KB/head stays in L1D!)
    auto& rec = state_.gdn_rec_state[lw.layer_idx];
    std::vector<float> core(VAL_DIM);
    const bool use_silu = (cfg_.output_gate_type == "silu");
    const uint32_t rep = N_VH / N_KH;

    #pragma omp parallel for schedule(static)
    for (int h = 0; h < static_cast<int>(N_VH); ++h) {
        uint32_t kh = static_cast<uint32_t>(h) / rep;
        const float* qh = q_n.data() + kh * DK;
        const float* khp = k_n.data() + kh * DK;
        const float* vh = y.data() + 2 * KEY_DIM + static_cast<size_t>(h) * DV;

        float beta = sigmoid_f(b_p[h]);
        float dec  = std::exp(-std::exp(lw.gdn_A_log[h]) * softplus_f(a_p[h] + lw.gdn_dt_bias[h]));

        float oh[256];
        gdn_head_step_f16(
            rec.data() + static_cast<size_t>(h) * DK * DV,
            DK, DV, qh, khp, vh, dec, beta, oh);

        backend_->rmsnorm_gated(oh, z.data() + static_cast<size_t>(h) * DV, lw.gdn_norm_w.data(),
                                core.data() + static_cast<size_t>(h) * DV, DV, cfg_.rms_norm_eps, use_silu);
    }

    out.resize(cfg_.hidden_size);
    backend_->packed_gemv(lw.gdn_out_proj.view, core.data(), out.data());
}

void Qwen4Model::apply_qsa(const LayerWeights& lw, const std::vector<float>& x, std::vector<float>& out) {
    const uint32_t p = state_.pos;
    if (p >= opts_.max_context) throw std::runtime_error("Context length exceeded --max-context");

    const uint32_t Hq = cfg_.num_attention_heads;
    const uint32_t Hkv = cfg_.num_key_value_heads;
    const uint32_t D = cfg_.head_dim;
    const uint32_t rot_dim = static_cast<uint32_t>(D * cfg_.partial_rotary_factor);
    const uint32_t gs = cfg_.indexer_compress_ratio;
    const uint32_t idim = cfg_.indexer_head_dim;
    const uint32_t ih = cfg_.indexer_n_heads;

    std::vector<float> q_raw(Hq * 2 * D), k_raw(Hkv * D), v_raw(Hkv * D);
    if (auto* cpu_be = dynamic_cast<CpuNeonBackend*>(backend_.get());
        cpu_be && lw.qsa_q_proj.view.fmt == QuantFmt::Q4_0 && lw.qsa_k_proj.view.fmt == QuantFmt::Q4_0 && lw.qsa_v_proj.view.fmt == QuantFmt::Q4_0 &&
        !lw.qsa_q_proj.view.s_in && !lw.qsa_q_proj.view.s_out && !lw.qsa_q_proj.view.lora_rank && !lw.qsa_q_proj.view.row_scale &&
        !lw.qsa_k_proj.view.s_in && !lw.qsa_k_proj.view.s_out && !lw.qsa_k_proj.view.lora_rank && !lw.qsa_k_proj.view.row_scale &&
        !lw.qsa_v_proj.view.s_in && !lw.qsa_v_proj.view.s_out && !lw.qsa_v_proj.view.lora_rank && !lw.qsa_v_proj.view.row_scale) {
        thread_local Q8Vec qx;
        CpuNeonBackend::quantize_q8_0(x.data(), cfg_.hidden_size, qx);
        cpu_be->q4_0_gemv_prequant(lw.qsa_q_proj.view, qx, q_raw.data(), true);
        cpu_be->q4_0_gemv_prequant(lw.qsa_k_proj.view, qx, k_raw.data(), true);
        cpu_be->q4_0_gemv_prequant(lw.qsa_v_proj.view, qx, v_raw.data(), true);
    } else {
        backend_->begin_batch();
        backend_->packed_gemv(lw.qsa_q_proj.view, x.data(), q_raw.data());
        backend_->packed_gemv(lw.qsa_k_proj.view, x.data(), k_raw.data());
        backend_->packed_gemv(lw.qsa_v_proj.view, x.data(), v_raw.data());
        backend_->flush_batch();
    }

    std::vector<float> q(Hq * D), gate(Hq * D), k(Hkv * D);
    const float* cos_p = rope_cos_.data() + static_cast<size_t>(p) * rot_dim;
    const float* sin_p = rope_sin_.data() + static_cast<size_t>(p) * rot_dim;

    for (uint32_t h = 0; h < Hq; ++h) {
        const float* src = q_raw.data() + h * 2 * D;
        backend_->rmsnorm_1plus(src, lw.qsa_q_norm.data(), q.data() + h * D, D, cfg_.rms_norm_eps);
        apply_partial_rope_inplace(q.data() + h * D, rot_dim, cos_p, sin_p);
        std::memcpy(gate.data() + h * D, src + D, D * sizeof(float));
    }
    for (uint32_t h = 0; h < Hkv; ++h) {
        backend_->rmsnorm_1plus(k_raw.data() + h * D, lw.qsa_k_norm.data(), k.data() + h * D, D, cfg_.rms_norm_eps);
        apply_partial_rope_inplace(k.data() + h * D, rot_dim, cos_p, sin_p);
    }

    // Store KV into cache
    for (uint32_t h = 0; h < Hkv; ++h) {
        size_t pos_off = (static_cast<size_t>(h) * opts_.max_context + p) * D;
        if (opts_.kv_q8) {
            size_t sc_off = (static_cast<size_t>(h) * opts_.max_context + p) * (D / 32);
            quantize_q8_32(k.data() + h * D, &state_.qsa_k_q8[lw.layer_idx][pos_off], &state_.qsa_k_sc[lw.layer_idx][sc_off], D);
            quantize_q8_32(v_raw.data() + h * D, &state_.qsa_v_q8[lw.layer_idx][pos_off], &state_.qsa_v_sc[lw.layer_idx][sc_off], D);
        } else {
            for (uint32_t d = 0; d < D; ++d) {
                state_.qsa_k_bf16[lw.layer_idx][pos_off + d] = f32_to_bf16(k[h * D + d]);
                state_.qsa_v_bf16[lw.layer_idx][pos_off + d] = f32_to_bf16(v_raw[h * D + d]);
            }
        }
    }

    // Indexer Q/K and group compression
    std::vector<float> iqk((ih + 1) * idim);
    backend_->dense_gemv_f32(lw.qsa_idx_qk_w.data(), (ih + 1) * idim, cfg_.hidden_size, x.data(), iqk.data());

    std::vector<float> iq(ih * idim);
    for (uint32_t h = 0; h < ih; ++h) {
        backend_->rmsnorm_1plus(iqk.data() + h * idim, lw.qsa_idx_q_norm.data(), iq.data() + h * idim, idim, cfg_.rms_norm_eps);
        apply_partial_rope_inplace(iq.data() + h * idim, rot_dim, cos_p, sin_p);
    }
    const float* ik = iqk.data() + ih * idim;
    std::memcpy(&state_.qsa_k_raw[lw.layer_idx][(p % 8) * idim], ik, idim * sizeof(float));

    if (((p + 1) % gs) == 0) {
        uint32_t g = p / gs;
        std::vector<float> mean_k(idim, 0.0f), cmp_k(idim);
        for (uint32_t j = 0; j < gs; ++j) {
            const float* src = &state_.qsa_k_raw[lw.layer_idx][((4 * g + j) % 8) * idim];
            for (uint32_t d = 0; d < idim; ++d) mean_k[d] += src[d];
        }
        for (uint32_t d = 0; d < idim; ++d) mean_k[d] *= (1.0f / static_cast<float>(gs));
        backend_->rmsnorm_1plus(mean_k.data(), lw.qsa_idx_k_norm.data(), cmp_k.data(), idim, cfg_.rms_norm_eps);
        apply_partial_rope_inplace(cmp_k.data(), rot_dim,
            rope_cos_.data() + static_cast<size_t>(4 * g) * rot_dim,
            rope_sin_.data() + static_cast<size_t>(4 * g) * rot_dim);
        std::memcpy(&state_.qsa_k_cmp[lw.layer_idx][g * idim], cmp_k.data(), idim * sizeof(float));
    }

    // Build selected token indices
    std::vector<uint32_t> sel_tokens;
    const uint32_t end = p + 1;
    if (end <= cfg_.indexer_budget) {
        sel_tokens.resize(end);
        std::iota(sel_tokens.begin(), sel_tokens.end(), 0u);
    } else {
        uint32_t completed = end / gs;
        uint32_t keep = std::min(cfg_.indexer_budget / gs, completed);
        std::vector<std::pair<float, uint32_t>> scored(completed);
        for (uint32_t g = 0; g < completed; ++g) {
            const float* ck = &state_.qsa_k_cmp[lw.layer_idx][g * idim];
            float sc = 0.0f;
            for (uint32_t h = 0; h < ih; ++h) {
                float dsum = 0.0f;
                const float* qh = iq.data() + h * idim;
                for (uint32_t d = 0; d < idim; ++d) dsum += qh[d] * ck[d];
                if (dsum > 0.0f) sc += dsum;
            }
            scored[g] = {sc, g};
        }
        std::partial_sort(scored.begin(), scored.begin() + keep, scored.end(),
            [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second; // ties select earlier group
            });
        sel_tokens.reserve(keep * gs + (end % gs));
        for (uint32_t i = 0; i < keep; ++i) {
            uint32_t base = scored[i].second * gs;
            for (uint32_t j = 0; j < gs; ++j) sel_tokens.push_back(base + j);
        }
        for (uint32_t t = completed * gs; t < end; ++t) sel_tokens.push_back(t);
    }

    // GQA attention over sel_tokens
    std::vector<float> attn_out(Hq * D, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const uint32_t rep = Hq / Hkv;

    #pragma omp parallel for schedule(static)
    for (int h = 0; h < static_cast<int>(Hq); ++h) {
        uint32_t kvh = static_cast<uint32_t>(h) / rep;
        const float* qh = q.data() + static_cast<size_t>(h) * D;
        std::vector<float> scores(sel_tokens.size());
        float max_s = -1e30f;

        for (size_t i = 0; i < sel_tokens.size(); ++i) {
            uint32_t t = sel_tokens[i];
            size_t pos_off = (static_cast<size_t>(kvh) * opts_.max_context + t) * D;
            float s = 0.0f;
            if (opts_.kv_q8) {
                size_t sc_off = (static_cast<size_t>(kvh) * opts_.max_context + t) * (D / 32);
                s = dot_q8_32(qh, &state_.qsa_k_q8[lw.layer_idx][pos_off], &state_.qsa_k_sc[lw.layer_idx][sc_off], D);
            } else {
                const uint16_t* kp = &state_.qsa_k_bf16[lw.layer_idx][pos_off];
                for (uint32_t d = 0; d < D; ++d) s += qh[d] * bf16_to_f32(kp[d]);
            }
            s *= scale;
            scores[i] = s;
            if (s > max_s) max_s = s;
        }

        float sum_e = 0.0f;
        for (float& s : scores) { s = std::exp(s - max_s); sum_e += s; }
        float inv_sum = 1.0f / sum_e;

        float* oh = attn_out.data() + static_cast<size_t>(h) * D;
        for (size_t i = 0; i < sel_tokens.size(); ++i) {
            float w = scores[i] * inv_sum;
            uint32_t t = sel_tokens[i];
            size_t pos_off = (static_cast<size_t>(kvh) * opts_.max_context + t) * D;
            if (opts_.kv_q8) {
                size_t sc_off = (static_cast<size_t>(kvh) * opts_.max_context + t) * (D / 32);
                accum_q8_32(w, &state_.qsa_v_q8[lw.layer_idx][pos_off], &state_.qsa_v_sc[lw.layer_idx][sc_off], oh, D);
            } else {
                const uint16_t* vp = &state_.qsa_v_bf16[lw.layer_idx][pos_off];
                for (uint32_t d = 0; d < D; ++d) oh[d] += w * bf16_to_f32(vp[d]);
            }
        }
        const float* gh = gate.data() + static_cast<size_t>(h) * D;
        for (uint32_t d = 0; d < D; ++d) oh[d] *= sigmoid_f(gh[d]);
    }

    out.resize(cfg_.hidden_size);
    backend_->packed_gemv(lw.qsa_o_proj.view, attn_out.data(), out.data());
}

void Qwen4Model::apply_moe(const LayerWeights& lw, const std::vector<float>& x, std::vector<float>& out) {
    const uint32_t H = cfg_.hidden_size;
    const uint32_t I = cfg_.moe_intermediate_size;
    const uint32_t E = cfg_.num_experts;
    uint32_t K = (opts_.top_k_override > 0 && opts_.top_k_override <= cfg_.num_experts_per_tok)
               ? opts_.top_k_override : cfg_.num_experts_per_tok;

    // 1. Router logits -> softmax -> top-K (pre-quantize x to Q8_0 once for router + shared + all 8 routed experts!)
    auto* cpu_be_top = dynamic_cast<CpuNeonBackend*>(backend_.get());
    thread_local Q8Vec qx_moe_tls;
    const Q8Vec* qx_moe_ptr = &qx_moe_tls;
    std::vector<float> rlogits(E);
    if (cpu_be_top && !lw.router_q8.empty()) {
        CpuNeonBackend::quantize_q8_0(x.data(), H, qx_moe_tls);
        cpu_be_top->q8_0_gemv_prequant(lw.router_q8.data(), lw.router_q8_sc.data(), E, H, *qx_moe_ptr, rlogits.data(), true);
    } else {
        backend_->dense_gemv_f32(lw.router_w.data(), E, H, x.data(), rlogits.data());
    }
    float max_l = *std::max_element(rlogits.begin(), rlogits.end());
    float sum_e = 0.0f;
    for (float& v : rlogits) { v = std::exp(v - max_l); sum_e += v; }
    for (float& v : rlogits) v /= sum_e;

    std::vector<uint32_t> idx(E);
    std::iota(idx.begin(), idx.end(), 0u);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
        [&](uint32_t a, uint32_t b) { return rlogits[a] > rlogits[b]; });

    float wsum = 0.0f;
    float topw[16];
    for (uint32_t k = 0; k < K; ++k) { topw[k] = rlogits[idx[k]]; wsum += topw[k]; }
    if (cfg_.norm_topk_prob && wsum > 0.0f) {
        for (uint32_t k = 0; k < K; ++k) topw[k] /= wsum;
    }
    // Dynamic Top-P MoE Pruning (K = 5..8): skip tail experts (<3% weight) once cumulative prob >= 0.90!
    if (K >= 6 && opts_.top_k_override == 0) {
        float cum = 0.0f;
        uint32_t eff_k = 0;
        for (uint32_t k = 0; k < K; ++k) {
            cum += topw[k];
            eff_k = k + 1;
            if (eff_k >= 5 && cum >= 0.90f) break;
        }
        if (eff_k < K && cum > 0.0f) {
            K = eff_k;
            for (uint32_t k = 0; k < K; ++k) topw[k] /= cum;
        }
    }

    // 2. Shared input rotation xr_gu = RHT_in(x, exp.gu.s_in) once per token (skipped for pure Q4_0!)
    std::vector<float> xr_gu;
    if (!lw.exp_gu_s_in.empty()) {
        xr_gu.resize(H);
        for (uint32_t d = 0; d < H; ++d) xr_gu[d] = x[d] * lw.exp_gu_s_in[d];
        fwht_pow2_inplace(xr_gu.data(), H);
    }

    auto resolve_lut = [&](const std::unordered_map<uint8_t, std::vector<float>>& ov, QuantFmt fmt) -> const float* {
        auto it = ov.find(static_cast<uint8_t>(fmt));
        if (it != ov.end()) return it->second.data();
        auto git = global_luts_.find(quant_fmt_name(fmt));
        return (git != global_luts_.end()) ? git->second.data() : nullptr;
    };

    // 3. Fast Path for CPU Backend: Pre-quantized Q8_0 + Balanced 4-Core Expert-Parallel MoE!
    if (auto* cpu_be = cpu_be_top) {
        out.assign(H, 0.0f);
        thread_local std::vector<float> dn_outs_flat;
        dn_outs_flat.resize(static_cast<size_t>(K) * H);
        float* dn_outs_ptr = dn_outs_flat.data();

        // Scheme D: Partition K experts into hot/cached-first vs cold-miss-last,
        // and immediately trigger A720 background prefetcher for cold misses so UFS I/O overlaps with shared_expert + hot experts!
        uint32_t task_order[16];
        int miss_ids[16];
        uint32_t n_fast = 0, n_miss = 0;
        uint32_t miss_pos[16];
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t e = idx[k];
            bool is_miss = (lw.exp_gu_slot[e] < 0) && (!cold_store_->is_cached(lw.layer_idx, static_cast<int>(e)));
            if (is_miss) {
                miss_ids[n_miss] = static_cast<int>(e);
                miss_pos[n_miss] = k;
                ++n_miss;
            } else {
                task_order[n_fast++] = k;
            }
        }
        for (uint32_t m = 0; m < n_miss; ++m) task_order[n_fast + m] = miss_pos[m];
        if (n_miss > 0) {
            cold_store_->prefetch_async(lw.layer_idx, miss_ids, n_miss);
        }

        // 3a. Compute shared expert across ALL 4 cores reusing pre-quantized qx_moe (overlaps with A720 cold prefetch!)
        {
            thread_local std::vector<float> sh_g, sh_u;
            sh_g.resize(cfg_.shared_expert_intermediate_size);
            sh_u.resize(cfg_.shared_expert_intermediate_size);
            if (lw.shared_gate_proj.view.fmt == QuantFmt::Q4_0 && !lw.shared_gate_proj.view.s_in && !lw.shared_gate_proj.view.s_out && !lw.shared_gate_proj.view.lora_rank && !lw.shared_gate_proj.view.row_scale) {
                cpu_be->q4_0_gemv_prequant_pair(lw.shared_gate_proj.view, lw.shared_up_proj.view, *qx_moe_ptr, sh_g.data(), sh_u.data());
            } else {
                cpu_be->packed_gemv(lw.shared_gate_proj.view, x.data(), sh_g.data());
                cpu_be->packed_gemv(lw.shared_up_proj.view,   x.data(), sh_u.data());
            }
            silu_mul_vec(sh_g.data(), sh_u.data(), sh_g.data(), static_cast<uint32_t>(sh_g.size()));
            cpu_be->packed_gemv(lw.shared_down_proj.view, sh_g.data(), out.data());
        }

        // 3b. Run the 8 routed experts (hot & LRU-hit experts execute FIRST while A720 finishes prefetching misses!)
        double max_io_ms = 0.0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(max:max_io_ms)
        for (int task = 0; task < static_cast<int>(K); ++task) {
            const uint32_t k = task_order[static_cast<uint32_t>(task)];
            const uint32_t e = idx[k];
            const int32_t slot = lw.exp_gu_slot[e];
            std::shared_ptr<const ColdExpertBlob> cblob;
            if (slot < 0) {
                auto t0 = std::chrono::steady_clock::now();
                cblob = cold_store_->get(lw.layer_idx, static_cast<int>(e));
                auto t1 = std::chrono::steady_clock::now();
                double dt = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (dt > max_io_ms) max_io_ms = dt;
            }

            // gu projection (thread_local scratch avoids 640 heap allocs/token!)
            QuantFmt gu_fmt = static_cast<QuantFmt>(lw.exp_gu_fmt[e]);
            PackedMatrixView gu_v{};
            gu_v.fmt = gu_fmt; gu_v.rows = 2 * I; gu_v.cols = H;
            thread_local std::vector<float> gu_s_out, gu_out;
            gu_out.resize(2 * I);
            if (slot >= 0) {
                const auto& gs = lw.gu_slabs.at(static_cast<uint8_t>(gu_fmt));
                gu_v.codes = gs.codes + static_cast<size_t>(slot) * gs.codes_expert_stride;
                gu_v.lut   = gs.lut;
                if (gu_fmt == QuantFmt::Q4_0) {
                    gu_v.scales_f16 = gs.scales_f16 + static_cast<size_t>(slot) * gs.scales_expert_stride;
                    if (gs.q4_8x4_ptr) {
                        gu_v.q4_8x4 = gs.q4_8x4_ptr + static_cast<size_t>(slot) * gs.q4_8x4_expert_stride;
                    }
                    gu_v.x_is_prerotated = false;
                } else if (gu_fmt == QuantFmt::NVFP4R) {
                    gu_v.block_scales = gs.block_scales + static_cast<size_t>(slot) * gs.bscales_expert_stride;
                    gu_v.outer = gs.outer[slot];
                    gu_v.s_blk = gs.s_blk ? (gs.s_blk + static_cast<size_t>(slot) * 16) : nullptr;
                    gu_v.x_is_prerotated = false;
                } else {
                    gu_v.scales_f16 = gs.scales_f16 ? (gs.scales_f16 + static_cast<size_t>(slot) * gs.scales_expert_stride) : nullptr;
                    gu_v.scales_f32 = gs.scales_f32 ? (gs.scales_f32 + static_cast<size_t>(slot) * gs.scales_expert_stride) : nullptr;
                    gu_v.x_is_prerotated = true;
                    if (gs.out_rot && gs.s_out_bits) {
                        gu_s_out.resize(2 * I);
                        unpack_signs(gs.s_out_bits + static_cast<size_t>(slot) * gs.sout_bits_stride, gu_s_out.data(), 2 * I);
                        gu_v.s_out = gu_s_out.data();
                    }
                }
            } else {
                gu_v.codes = cblob->ptr("gu", "codes");
                gu_v.lut   = resolve_lut(lw.lut_overrides_gu, gu_fmt);
                if (gu_fmt == QuantFmt::Q4_0) {
                    gu_v.scales_f16 = reinterpret_cast<const uint16_t*>(cblob->ptr("gu", "block_scales"));
                    gu_v.q4_8x4 = cblob->gu_q4_8x4;
                    gu_v.x_is_prerotated = false;
                } else if (gu_fmt == QuantFmt::NVFP4R) {
                    gu_v.block_scales = cblob->ptr("gu", "block_scales");
                    gu_v.outer = *reinterpret_cast<const float*>(cblob->ptr("gu", "outer"));
                    gu_v.s_blk = reinterpret_cast<const float*>(cblob->ptr("gu", "s_blk"));
                    gu_v.x_is_prerotated = false;
                } else {
                    const auto* sp = cblob->part("gu", "scales");
                    if (sp->dtype == DType::F16) gu_v.scales_f16 = reinterpret_cast<const uint16_t*>(cblob->ptr("gu", "scales"));
                    else gu_v.scales_f32 = reinterpret_cast<const float*>(cblob->ptr("gu", "scales"));
                    gu_v.x_is_prerotated = true;
                    auto or_it = lw.gu_out_rot.find(static_cast<uint8_t>(gu_fmt));
                    bool do_or = (or_it == lw.gu_out_rot.end()) ? true : or_it->second;
                    if (do_or && cblob->ptr("gu", "s_out_bits")) {
                        gu_s_out.resize(2 * I);
                        unpack_signs(cblob->ptr("gu", "s_out_bits"), gu_s_out.data(), 2 * I);
                        gu_v.s_out = gu_s_out.data();
                    }
                }
            }
            if (gu_fmt == QuantFmt::Q4_0) {
                cpu_be->q4_0_gemv_prequant(gu_v, *qx_moe_ptr, gu_out.data(), false);
            } else {
                cpu_be->packed_gemv(gu_v, (gu_fmt == QuantFmt::NVFP4R) ? x.data() : xr_gu.data(), gu_out.data());
            }

            // SwiGLU in L1 cache (NEON vectorized!)
            thread_local std::vector<float> mid;
            mid.resize(I);
            silu_mul_vec(gu_out.data(), gu_out.data() + I, mid.data(), I);

            // dn projection
            QuantFmt dn_fmt = static_cast<QuantFmt>(lw.exp_dn_fmt[e]);
            PackedMatrixView dn_v{};
            dn_v.fmt = dn_fmt; dn_v.rows = H; dn_v.cols = I;
            thread_local std::vector<float> dn_s_in, dn_s_out;
            if (slot >= 0) {
                const auto& ds = lw.dn_slabs.at(static_cast<uint8_t>(dn_fmt));
                int32_t dslot = lw.exp_dn_slot[e];
                dn_v.codes = ds.codes + static_cast<size_t>(dslot) * ds.codes_expert_stride;
                dn_v.lut   = ds.lut;
                if (dn_fmt == QuantFmt::Q4_0) {
                    dn_v.scales_f16 = ds.scales_f16 + static_cast<size_t>(dslot) * ds.scales_expert_stride;
                    if (ds.q4_8x4_ptr) {
                        dn_v.q4_8x4 = ds.q4_8x4_ptr + static_cast<size_t>(dslot) * ds.q4_8x4_expert_stride;
                    }
                } else if (dn_fmt == QuantFmt::NVFP4R) {
                    dn_v.block_scales = ds.block_scales + static_cast<size_t>(dslot) * ds.bscales_expert_stride;
                    dn_v.outer = ds.outer[dslot];
                    dn_v.s_blk = ds.s_blk ? (ds.s_blk + static_cast<size_t>(dslot) * 16) : nullptr;
                } else {
                    dn_v.scales_f16 = ds.scales_f16 ? (ds.scales_f16 + static_cast<size_t>(dslot) * ds.scales_expert_stride) : nullptr;
                    dn_v.scales_f32 = ds.scales_f32 ? (ds.scales_f32 + static_cast<size_t>(dslot) * ds.scales_expert_stride) : nullptr;
                    if (ds.s_in_bits) {
                        dn_s_in.resize(I);
                        unpack_signs(ds.s_in_bits + static_cast<size_t>(dslot) * ds.sin_bits_stride, dn_s_in.data(), I);
                        dn_v.s_in = dn_s_in.data();
                    }
                    if (ds.out_rot && ds.s_out_bits) {
                        dn_s_out.resize(H);
                        unpack_signs(ds.s_out_bits + static_cast<size_t>(dslot) * ds.sout_bits_stride, dn_s_out.data(), H);
                        dn_v.s_out = dn_s_out.data();
                    }
                }
            } else {
                dn_v.codes = cblob->ptr("dn", "codes");
                dn_v.lut   = resolve_lut(lw.lut_overrides_dn, dn_fmt);
                if (dn_fmt == QuantFmt::Q4_0) {
                    dn_v.scales_f16 = reinterpret_cast<const uint16_t*>(cblob->ptr("dn", "block_scales"));
                    dn_v.q4_8x4 = cblob->dn_q4_8x4;
                } else if (dn_fmt == QuantFmt::NVFP4R) {
                    dn_v.block_scales = cblob->ptr("dn", "block_scales");
                    dn_v.outer = *reinterpret_cast<const float*>(cblob->ptr("dn", "outer"));
                    dn_v.s_blk = reinterpret_cast<const float*>(cblob->ptr("dn", "s_blk"));
                } else {
                    const auto* sp = cblob->part("dn", "scales");
                    if (sp->dtype == DType::F16) dn_v.scales_f16 = reinterpret_cast<const uint16_t*>(cblob->ptr("dn", "scales"));
                    else dn_v.scales_f32 = reinterpret_cast<const float*>(cblob->ptr("dn", "scales"));
                    if (cblob->ptr("dn", "s_in_bits")) {
                        dn_s_in.resize(I);
                        unpack_signs(cblob->ptr("dn", "s_in_bits"), dn_s_in.data(), I);
                        dn_v.s_in = dn_s_in.data();
                    }
                    auto or_it = lw.dn_out_rot.find(static_cast<uint8_t>(dn_fmt));
                    bool do_or = (or_it == lw.dn_out_rot.end()) ? true : or_it->second;
                    if (do_or && cblob->ptr("dn", "s_out_bits")) {
                        dn_s_out.resize(H);
                        unpack_signs(cblob->ptr("dn", "s_out_bits"), dn_s_out.data(), H);
                        dn_v.s_out = dn_s_out.data();
                    }
                }
            }
            if (dn_fmt == QuantFmt::Q4_0) {
                thread_local Q8Vec qmid;
                CpuNeonBackend::quantize_q8_0(mid.data(), I, qmid);
                cpu_be->q4_0_gemv_prequant(dn_v, qmid, dn_outs_ptr + static_cast<size_t>(k) * H, false);
            } else {
                cpu_be->packed_gemv(dn_v, mid.data(), dn_outs_ptr + static_cast<size_t>(k) * H);
            }
        }
        prof_.io_ms += max_io_ms;

        float sh_gate_logit = 0.0f;
        for (uint32_t d = 0; d < H; ++d) sh_gate_logit += x[d] * lw.shared_gate_w[d];
        float sh_sig = sigmoid_f(sh_gate_logit);
        for (uint32_t d = 0; d < H; ++d) out[d] *= sh_sig;
        for (uint32_t k = 0; k < K; ++k) {
            float w = topw[k];
            const float* src = dn_outs_flat.data() + static_cast<size_t>(k) * H;
            for (uint32_t d = 0; d < H; ++d) out[d] += w * src[d];
        }
        return;
    }

    // 3. GPU Batched Stage A (10 independent GEMVs -> 1 GPU submit): shared_gate + shared_up + 8x routed gu
    std::vector<float> sh_g(cfg_.shared_expert_intermediate_size);
    std::vector<float> sh_u(cfg_.shared_expert_intermediate_size);
    std::vector<std::shared_ptr<const ColdExpertBlob>> cold_blobs(K);
    std::vector<std::vector<float>> gu_outs(K, std::vector<float>(2 * I));
    std::vector<std::vector<float>> gu_s_out(K);

    // Pre-fetch all cold experts for this layer in parallel across UFS 4.0 queues!
    auto io0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic) if(K >= 2)
    for (int kk = 0; kk < static_cast<int>(K); ++kk) {
        uint32_t e = idx[static_cast<size_t>(kk)];
        if (lw.exp_gu_slot[e] < 0) {
            cold_blobs[static_cast<size_t>(kk)] = cold_store_->get(lw.layer_idx, static_cast<int>(e));
        }
    }
    auto io1 = std::chrono::steady_clock::now();
    prof_.io_ms += std::chrono::duration<double, std::milli>(io1 - io0).count();

    backend_->begin_batch();
    backend_->packed_gemv(lw.shared_gate_proj.view, x.data(), sh_g.data());
    backend_->packed_gemv(lw.shared_up_proj.view,   x.data(), sh_u.data());

    for (uint32_t k = 0; k < K; ++k) {
        uint32_t e = idx[k];
        int32_t slot = lw.exp_gu_slot[e];
        QuantFmt gu_fmt = static_cast<QuantFmt>(lw.exp_gu_fmt[e]);
        PackedMatrixView gu_v{};
        gu_v.fmt = gu_fmt; gu_v.rows = 2 * I; gu_v.cols = H;

        if (slot >= 0) {
            const auto& gs = lw.gu_slabs.at(static_cast<uint8_t>(gu_fmt));
            gu_v.codes = gs.codes + static_cast<size_t>(slot) * gs.codes_expert_stride;
            gu_v.lut   = gs.lut;
            if (gu_fmt == QuantFmt::Q4_0) {
                gu_v.scales_f16 = gs.scales_f16 + static_cast<size_t>(slot) * gs.scales_expert_stride;
                gu_v.x_is_prerotated = false;
            } else if (gu_fmt == QuantFmt::NVFP4R) {
                gu_v.block_scales = gs.block_scales + static_cast<size_t>(slot) * gs.bscales_expert_stride;
                gu_v.outer = gs.outer[slot];
                gu_v.s_blk = gs.s_blk ? (gs.s_blk + static_cast<size_t>(slot) * 16) : nullptr;
                gu_v.x_is_prerotated = false;
            } else {
                gu_v.scales_f16 = gs.scales_f16 ? (gs.scales_f16 + static_cast<size_t>(slot) * gs.scales_expert_stride) : nullptr;
                gu_v.scales_f32 = gs.scales_f32 ? (gs.scales_f32 + static_cast<size_t>(slot) * gs.scales_expert_stride) : nullptr;
                gu_v.x_is_prerotated = true;
                if (gs.out_rot && gs.s_out_bits) {
                    gu_s_out[k].resize(2 * I);
                    unpack_signs(gs.s_out_bits + static_cast<size_t>(slot) * gs.sout_bits_stride, gu_s_out[k].data(), 2 * I);
                    gu_v.s_out = gu_s_out[k].data();
                }
            }
        } else {
            gu_v.is_transient = true;
            gu_v.codes = cold_blobs[k]->ptr("gu", "codes");
            gu_v.lut   = resolve_lut(lw.lut_overrides_gu, gu_fmt);
            if (gu_fmt == QuantFmt::Q4_0) {
                gu_v.scales_f16 = reinterpret_cast<const uint16_t*>(cold_blobs[k]->ptr("gu", "block_scales"));
                gu_v.x_is_prerotated = false;
            } else if (gu_fmt == QuantFmt::NVFP4R) {
                gu_v.block_scales = cold_blobs[k]->ptr("gu", "block_scales");
                gu_v.outer = *reinterpret_cast<const float*>(cold_blobs[k]->ptr("gu", "outer"));
                gu_v.s_blk = reinterpret_cast<const float*>(cold_blobs[k]->ptr("gu", "s_blk"));
                gu_v.x_is_prerotated = false;
            } else {
                const auto* sp = cold_blobs[k]->part("gu", "scales");
                if (sp->dtype == DType::F16) gu_v.scales_f16 = reinterpret_cast<const uint16_t*>(cold_blobs[k]->ptr("gu", "scales"));
                else gu_v.scales_f32 = reinterpret_cast<const float*>(cold_blobs[k]->ptr("gu", "scales"));
                gu_v.x_is_prerotated = true;
                auto or_it = lw.gu_out_rot.find(static_cast<uint8_t>(gu_fmt));
                bool do_or = (or_it == lw.gu_out_rot.end()) ? true : or_it->second;
                if (do_or && cold_blobs[k]->ptr("gu", "s_out_bits")) {
                    gu_s_out[k].resize(2 * I);
                    unpack_signs(cold_blobs[k]->ptr("gu", "s_out_bits"), gu_s_out[k].data(), 2 * I);
                    gu_v.s_out = gu_s_out[k].data();
                }
            }
        }
        backend_->packed_gemv(gu_v, (gu_fmt == QuantFmt::NVFP4R || gu_fmt == QuantFmt::Q4_0) ? x.data() : xr_gu.data(), gu_outs[k].data());
    }
    backend_->flush_batch();

    // 4. SwiGLU activations
    for (size_t i = 0; i < sh_g.size(); ++i) sh_g[i] = silu_f(sh_g[i]) * sh_u[i];
    std::vector<std::vector<float>> mids(K, std::vector<float>(I));
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t i = 0; i < I; ++i) mids[k][i] = silu_f(gu_outs[k][i]) * gu_outs[k][I + i];
    }

    // 5. Stage B Batch (9 independent GEMVs -> 1 GPU submit): shared_down + 8x routed dn
    out.assign(H, 0.0f);
    std::vector<std::vector<float>> dn_outs(K, std::vector<float>(H));
    std::vector<std::vector<float>> dn_s_in(K), dn_s_out(K);

    backend_->begin_batch();
    backend_->packed_gemv(lw.shared_down_proj.view, sh_g.data(), out.data());

    for (uint32_t k = 0; k < K; ++k) {
        uint32_t e = idx[k];
        int32_t slot = lw.exp_gu_slot[e];
        QuantFmt dn_fmt = static_cast<QuantFmt>(lw.exp_dn_fmt[e]);
        PackedMatrixView dn_v{};
        dn_v.fmt = dn_fmt; dn_v.rows = H; dn_v.cols = I;

        if (slot >= 0) {
            const auto& ds = lw.dn_slabs.at(static_cast<uint8_t>(dn_fmt));
            int32_t dslot = lw.exp_dn_slot[e];
            dn_v.codes = ds.codes + static_cast<size_t>(dslot) * ds.codes_expert_stride;
            dn_v.lut   = ds.lut;
            if (dn_fmt == QuantFmt::Q4_0) {
                dn_v.scales_f16 = ds.scales_f16 + static_cast<size_t>(dslot) * ds.scales_expert_stride;
            } else if (dn_fmt == QuantFmt::NVFP4R) {
                dn_v.block_scales = ds.block_scales + static_cast<size_t>(dslot) * ds.bscales_expert_stride;
                dn_v.outer = ds.outer[dslot];
                dn_v.s_blk = ds.s_blk ? (ds.s_blk + static_cast<size_t>(dslot) * 16) : nullptr;
            } else {
                dn_v.scales_f16 = ds.scales_f16 ? (ds.scales_f16 + static_cast<size_t>(dslot) * ds.scales_expert_stride) : nullptr;
                dn_v.scales_f32 = ds.scales_f32 ? (ds.scales_f32 + static_cast<size_t>(dslot) * ds.scales_expert_stride) : nullptr;
                if (ds.s_in_bits) {
                    dn_s_in[k].resize(I);
                    unpack_signs(ds.s_in_bits + static_cast<size_t>(dslot) * ds.sin_bits_stride, dn_s_in[k].data(), I);
                    dn_v.s_in = dn_s_in[k].data();
                }
                if (ds.out_rot && ds.s_out_bits) {
                    dn_s_out[k].resize(H);
                    unpack_signs(ds.s_out_bits + static_cast<size_t>(dslot) * ds.sout_bits_stride, dn_s_out[k].data(), H);
                    dn_v.s_out = dn_s_out[k].data();
                }
            }
        } else {
            dn_v.is_transient = true;
            dn_v.codes = cold_blobs[k]->ptr("dn", "codes");
            dn_v.lut   = resolve_lut(lw.lut_overrides_dn, dn_fmt);
            if (dn_fmt == QuantFmt::Q4_0) {
                dn_v.scales_f16 = reinterpret_cast<const uint16_t*>(cold_blobs[k]->ptr("dn", "block_scales"));
            } else if (dn_fmt == QuantFmt::NVFP4R) {
                dn_v.block_scales = cold_blobs[k]->ptr("dn", "block_scales");
                dn_v.outer = *reinterpret_cast<const float*>(cold_blobs[k]->ptr("dn", "outer"));
                dn_v.s_blk = reinterpret_cast<const float*>(cold_blobs[k]->ptr("dn", "s_blk"));
            } else {
                const auto* sp = cold_blobs[k]->part("dn", "scales");
                if (sp->dtype == DType::F16) dn_v.scales_f16 = reinterpret_cast<const uint16_t*>(cold_blobs[k]->ptr("dn", "scales"));
                else dn_v.scales_f32 = reinterpret_cast<const float*>(cold_blobs[k]->ptr("dn", "scales"));
                if (cold_blobs[k]->ptr("dn", "s_in_bits")) {
                    dn_s_in[k].resize(I);
                    unpack_signs(cold_blobs[k]->ptr("dn", "s_in_bits"), dn_s_in[k].data(), I);
                    dn_v.s_in = dn_s_in[k].data();
                }
                auto or_it = lw.dn_out_rot.find(static_cast<uint8_t>(dn_fmt));
                bool do_or = (or_it == lw.dn_out_rot.end()) ? true : or_it->second;
                if (do_or && cold_blobs[k]->ptr("dn", "s_out_bits")) {
                    dn_s_out[k].resize(H);
                    unpack_signs(cold_blobs[k]->ptr("dn", "s_out_bits"), dn_s_out[k].data(), H);
                    dn_v.s_out = dn_s_out[k].data();
                }
            }
        }
        backend_->packed_gemv(dn_v, mids[k].data(), dn_outs[k].data());
    }
    backend_->flush_batch();

    // 6. Weighted combine
    float sh_gate_logit = 0.0f;
    for (uint32_t d = 0; d < H; ++d) sh_gate_logit += x[d] * lw.shared_gate_w[d];
    float sh_sig = sigmoid_f(sh_gate_logit);
    for (uint32_t d = 0; d < H; ++d) out[d] *= sh_sig;
    for (uint32_t k = 0; k < K; ++k) {
        float w = topw[k];
        for (uint32_t d = 0; d < H; ++d) out[d] += w * dn_outs[k][d];
    }
}

void Qwen4Model::compute_lm_head(const std::vector<float>& h_final) {
    std::fill(logits_.begin(), logits_.end(), -1e30f);
    std::vector<std::vector<float>> parts(head_buckets_.size());
    auto* cpu_be = dynamic_cast<CpuNeonBackend*>(backend_.get());
    if (cpu_be) {
        thread_local Q8Vec q_hf;
        bool has_q4 = false;
        for (const auto& hb : head_buckets_) {
            if (hb.lin.view.fmt == QuantFmt::Q4_0) { has_q4 = true; break; }
        }
        if (has_q4) CpuNeonBackend::quantize_q8_0(h_final.data(), cfg_.hidden_size, q_hf);
        for (size_t b = 0; b < head_buckets_.size(); ++b) {
            parts[b].resize(head_buckets_[b].rows.size());
            if (head_buckets_[b].lin.view.fmt == QuantFmt::Q4_0) {
                cpu_be->q4_0_gemv_prequant(head_buckets_[b].lin.view, q_hf, parts[b].data(), true);
            } else {
                cpu_be->packed_gemv(head_buckets_[b].lin.view, h_final.data(), parts[b].data());
            }
        }
    } else {
        backend_->begin_batch();
        for (size_t b = 0; b < head_buckets_.size(); ++b) {
            parts[b].resize(head_buckets_[b].rows.size());
            backend_->packed_gemv(head_buckets_[b].lin.view, h_final.data(), parts[b].data());
        }
        backend_->flush_batch();
    }
    for (size_t b = 0; b < head_buckets_.size(); ++b) {
        for (size_t i = 0; i < head_buckets_[b].rows.size(); ++i) {
            logits_[static_cast<size_t>(head_buckets_[b].rows[i])] = parts[b][i];
        }
    }
}

const std::vector<float>& Qwen4Model::forward_token_vulkan_graph(int64_t token_id) {
    auto* vk = static_cast<VulkanBackend*>(backend_.get());
    const uint32_t C = cfg_.hc_count; // 4
    const uint32_t H = cfg_.hidden_size; // 2048
    const uint32_t CH = C * H; // 8192
    const uint32_t I = cfg_.moe_intermediate_size; // 512
    const uint32_t E = cfg_.num_experts; // 256
    uint32_t K = (opts_.top_k_override > 0 && opts_.top_k_override <= cfg_.num_experts_per_tok)
               ? opts_.top_k_override : cfg_.num_experts_per_tok;
    const uint32_t N_KH = cfg_.linear_num_key_heads;
    const uint32_t N_VH = cfg_.linear_num_value_heads;
    const uint32_t QKV_DIM = 2 * N_KH * cfg_.linear_key_head_dim + N_VH * cfg_.linear_value_head_dim;
    const uint32_t Hq = cfg_.num_attention_heads;
    const uint32_t Hkv = cfg_.num_key_value_heads;
    const uint32_t rot_dim = static_cast<uint32_t>(cfg_.head_dim * cfg_.partial_rotary_factor);
    const uint32_t pos = state_.pos;
    const bool use_silu = (cfg_.output_gate_type == "silu");
    const uint32_t gdn_flags = (use_silu ? 1u : 0u) | (N_KH << 8u) | (N_VH << 16u);

    // Byte offsets in buf_arena aligned to 768 bytes (= lcm(256, 48)) so every offset is
    // simultaneously valid for dynamic SSBO binding, float indexing (/4), and Q8Block indexing (/48)!
    auto a768 = [](uint32_t b) { return ((b + 767u) / 768u) * 768u; };
    uint32_t cur = 0;
    auto alloc = [&](uint32_t bytes) { uint32_t o = cur; cur += a768(bytes); return o; };

    const uint32_t B_H       = alloc(CH * 4);
    const uint32_t B_HN      = alloc(CH * 4);
    const uint32_t B_HC_MID  = alloc(256 * 4);
    const uint32_t B_HC_UP   = alloc(CH * 4);
    const uint32_t B_INJ     = alloc(16 * 4);
    const uint32_t B_MIXED   = alloc(H * 4);
    const uint32_t B_Q8_8K   = alloc((CH / 32) * 48);
    const uint32_t B_Q8_2K   = alloc((H / 32) * 48);
    const uint32_t B_Q8_4K   = alloc((4096 / 32) * 48);
    const uint32_t B_Q8_256  = alloc((256 / 32) * 48);
    const uint32_t B_Q8_512  = alloc((512 / 32) * 48);
    const uint32_t B_QKV     = alloc(std::max(QKV_DIM, Hq * 512u) * 4);
    const uint32_t B_Z       = alloc(4096 * 4);
    const uint32_t B_CONV_Y  = alloc(QKV_DIM * 4);
    const uint32_t B_CORE    = alloc(4096 * 4);
    const uint32_t B_DELTA   = alloc(H * 4);
    const uint32_t B_RLOGITS = alloc(E * 4);
    const uint32_t B_TOPW    = alloc(16 * 4);
    const uint32_t B_SH_G    = alloc(I * 4);
    const uint32_t B_SH_U    = alloc(I * 4);
    const uint32_t B_SH_MID  = alloc(I * 4);
    const uint32_t B_SH_OUT  = alloc(H * 4);
    const uint32_t EXP_GU_STRIDE  = a768(2 * I * 4);
    const uint32_t EXP_MID_STRIDE = a768(I * 4);
    const uint32_t EXP_Q8_STRIDE  = a768((I / 32) * 48);
    const uint32_t B_EXP_GU  = alloc(K * EXP_GU_STRIDE);
    const uint32_t B_EXP_MID = alloc(K * EXP_MID_STRIDE);
    const uint32_t B_EXP_Q8  = alloc(K * EXP_Q8_STRIDE);
    const uint32_t B_EXP_DN  = alloc(K * H * 4); // H*4 = 8192 is 256-aligned & contiguous!

    float* act = vk->graph_act_ptr();

    // 1. Input embedding -> copy into B_H [4 * H]
    std::vector<float> emb(H);
    embedding_.lookup(token_id, emb.data());
    for (uint32_t c = 0; c < C; ++c) {
        std::memcpy(act + (B_H / 4) + c * H, emb.data(), H * sizeof(float));
    }

    auto record_hc_pre = [&](uint32_t norm_off, uint32_t inj_w_off,
                             const PackedLinear& down, const PackedLinear& up) {
        vk->graph_rmsnorm(B_H / 4, B_HN / 4, norm_off, C, H, cfg_.rms_norm_eps, false);
        vk->graph_barrier();
        vk->graph_quantize_q8(B_HN / 4, B_Q8_8K / 48, CH);
        vk->graph_barrier();
        vk->graph_q4_0_gemv(down.view, B_Q8_8K, B_HC_MID);
        vk->graph_barrier();
        vk->graph_hc_mix(B_HN / 4, B_HC_MID / 4, B_INJ / 4, inj_w_off, H, 0u);
        vk->graph_barrier();
        vk->graph_quantize_q8(B_HC_MID / 4, B_Q8_256 / 48, 256);
        vk->graph_barrier();
        vk->graph_q4_0_gemv(up.view, B_Q8_256, B_HC_UP);
        vk->graph_barrier();
        vk->graph_hc_mix(B_HN / 4, B_HC_UP / 4, B_MIXED / 4, 0u, H, 1u);
        vk->graph_barrier();
    };

    vk->graph_begin();
    for (uint32_t li = 0; li < cfg_.num_hidden_layers; ++li) {
        const auto& lw = layers_[li];
        const auto& gl = gpu_layers_[li];

        if (lw.has_ple) {
            vk->graph_submit_and_wait();
            std::vector<float> h_cpu(CH);
            std::memcpy(h_cpu.data(), act + (B_H / 4), CH * sizeof(float));
            apply_ple(lw, token_id, h_cpu);
            std::memcpy(act + (B_H / 4), h_cpu.data(), CH * sizeof(float));
            vk->graph_begin();
        }

        // A. Attention / GDN sublayer (100% GPU-resident, zero CPU sync!)
        record_hc_pre(gl.attn_hc_norm, gl.attn_hc_inject, lw.attn_hc_down, lw.attn_hc_up);
        vk->graph_quantize_q8(B_MIXED / 4, B_Q8_2K / 48, H);
        vk->graph_barrier();

        if (lw.is_full_attn) {
            vk->graph_q4_0_gemv(lw.qsa_q_proj.view, B_Q8_2K, B_QKV);
            vk->graph_q4_0_gemv(lw.qsa_k_proj.view, B_Q8_2K, B_Z);
            vk->graph_q4_0_gemv(lw.qsa_v_proj.view, B_Q8_2K, B_CONV_Y);
            vk->graph_barrier();
            uint32_t rope_off = gpu_rope_base_ + pos * 2u * rot_dim;
            vk->graph_qsa_kv_store(B_Z / 4, B_CONV_Y / 4, gl.qsa_knorm, rope_off,
                                   gl.qsa_kc, gl.qsa_vc, pos, opts_.max_context, rot_dim, cfg_.rms_norm_eps, Hkv);
            vk->graph_barrier();
            vk->graph_qsa_attn(B_QKV / 4, B_CORE / 4, gl.qsa_qnorm, rope_off,
                               gl.qsa_kc, gl.qsa_vc, pos + 1u, opts_.max_context, Hq / Hkv, rot_dim, cfg_.rms_norm_eps, Hq);
            vk->graph_barrier();
            vk->graph_quantize_q8(B_CORE / 4, B_Q8_4K / 48, Hq * cfg_.head_dim);
            vk->graph_barrier();
            vk->graph_q4_0_gemv(lw.qsa_o_proj.view, B_Q8_4K, B_DELTA);
        } else {
            vk->graph_q4_0_gemv(lw.gdn_in_qkv.view, B_Q8_2K, B_QKV);
            vk->graph_q4_0_gemv(lw.gdn_in_z.view,   B_Q8_2K, B_Z);
            vk->graph_barrier();
            vk->graph_gdn_conv1d(B_QKV / 4, B_CONV_Y / 4, gl.gdn_conv_w, gl.gdn_cstate, QKV_DIM);
            vk->graph_barrier();
            vk->graph_gdn_step(B_MIXED / 4, B_CONV_Y / 4, B_Z / 4, B_CORE / 4,
                               gl.gdn_prm, gl.gdn_rec, H, gdn_flags, cfg_.rms_norm_eps);
            vk->graph_barrier();
            vk->graph_quantize_q8(B_CORE / 4, B_Q8_4K / 48, N_VH * cfg_.linear_value_head_dim);
            vk->graph_barrier();
            vk->graph_q4_0_gemv(lw.gdn_out_proj.view, B_Q8_4K, B_DELTA);
        }
        vk->graph_barrier();
        vk->graph_hc_mix(B_H / 4, B_INJ / 4, B_DELTA / 4, 0u, H, 2u);
        vk->graph_barrier();

        // B. MLP HC pre + Router + Shared Expert (chained into SAME submit!)
        record_hc_pre(gl.mlp_hc_norm, gl.mlp_hc_inject, lw.mlp_hc_down, lw.mlp_hc_up);
        vk->graph_quantize_q8(B_MIXED / 4, B_Q8_2K / 48, H);
        vk->graph_barrier();

        vk->graph_q8_0_router(lw.router_q8.data(), lw.router_q8_sc.data(), E, H, B_Q8_2K, B_RLOGITS);
        vk->graph_q4_0_gemv(lw.shared_gate_proj.view, B_Q8_2K, B_SH_G);
        vk->graph_q4_0_gemv(lw.shared_up_proj.view,   B_Q8_2K, B_SH_U);
        vk->graph_barrier();
        vk->graph_swiglu(B_SH_G / 4, B_SH_U / 4, B_SH_MID / 4, I);
        vk->graph_barrier();
        vk->graph_quantize_q8(B_SH_MID / 4, B_Q8_512 / 48, I);
        vk->graph_barrier();
        vk->graph_q4_0_gemv(lw.shared_down_proj.view, B_Q8_512, B_SH_OUT);

        // Single per-layer sync to read 256 router logits (1 KB) and dispatch selected top-K experts!
        auto tm0 = std::chrono::steady_clock::now();
        vk->graph_submit_and_wait();

        const float* rptr = act + (B_RLOGITS / 4);
        float max_l = rptr[0];
        for (uint32_t e = 1; e < E; ++e) if (rptr[e] > max_l) max_l = rptr[e];
        float rprob[256];
        float sum_e = 0.0f;
        for (uint32_t e = 0; e < E; ++e) { rprob[e] = std::exp(rptr[e] - max_l); sum_e += rprob[e]; }
        uint32_t idx[256];
        for (uint32_t e = 0; e < E; ++e) idx[e] = e;
        std::partial_sort(idx, idx + K, idx + E, [&](uint32_t a, uint32_t b) { return rprob[a] > rprob[b]; });
        float wsum = 0.0f;
        float* topw_gpu = act + (B_TOPW / 4);
        for (uint32_t k = 0; k < K; ++k) { topw_gpu[k] = rprob[idx[k]] / sum_e; wsum += topw_gpu[k]; }
        if (cfg_.norm_topk_prob && wsum > 0.0f) {
            for (uint32_t k = 0; k < K; ++k) topw_gpu[k] /= wsum;
        }

        // Parallel UFS 4.0 prefetch ONLY for cold experts NOT already in zero-copy GPU LRU cache!
        auto io0 = std::chrono::steady_clock::now();
        std::vector<std::shared_ptr<const ColdExpertBlob>> cold_blobs(K);
        bool need_upload[16] = {};
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t e = idx[k];
            if (lw.exp_gu_slot[e] < 0) {
                uint64_t ckey = (static_cast<uint64_t>(lw.layer_idx) << 16) | static_cast<uint64_t>(e);
                if (!vk->graph_has_cold_expert(ckey)) need_upload[k] = true;
            }
        }
        #pragma omp parallel for schedule(dynamic) if(K >= 2)
        for (int kk = 0; kk < static_cast<int>(K); ++kk) {
            if (need_upload[kk]) {
                cold_blobs[kk] = cold_store_->get(lw.layer_idx, static_cast<int>(idx[kk]));
            }
        }
        for (uint32_t k = 0; k < K; ++k) {
            if (need_upload[k]) {
                uint32_t e = idx[k];
                uint64_t ckey = (static_cast<uint64_t>(lw.layer_idx) << 16) | static_cast<uint64_t>(e);
                vk->graph_upload_cold_expert(
                    ckey,
                    cold_blobs[k]->ptr("gu", "codes"), static_cast<size_t>(2 * I) * (H / 2),
                    reinterpret_cast<const uint16_t*>(cold_blobs[k]->ptr("gu", "block_scales")), static_cast<size_t>(2 * I) * (H / 32) * sizeof(uint16_t),
                    cold_blobs[k]->ptr("dn", "codes"), static_cast<size_t>(H) * (I / 2),
                    reinterpret_cast<const uint16_t*>(cold_blobs[k]->ptr("dn", "block_scales")), static_cast<size_t>(H) * (I / 32) * sizeof(uint16_t));
            }
        }
        auto io1 = std::chrono::steady_clock::now();
        prof_.io_ms += std::chrono::duration<double, std::milli>(io1 - io0).count();

        // Dispatch all K routed experts (ZERO-COPY GPU hits!) AND chain directly into layer li+1!
        vk->graph_begin();
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t e = idx[k];
            int32_t slot = lw.exp_gu_slot[e];
            if (slot >= 0) {
                PackedMatrixView gu_v{};
                gu_v.fmt = QuantFmt::Q4_0; gu_v.rows = 2 * I; gu_v.cols = H;
                const auto& gs = lw.gu_slabs.at(static_cast<uint8_t>(QuantFmt::Q4_0));
                gu_v.codes = gs.codes + static_cast<size_t>(slot) * gs.codes_expert_stride;
                gu_v.scales_f16 = gs.scales_f16 + static_cast<size_t>(slot) * gs.scales_expert_stride;
                vk->graph_q4_0_gemv(gu_v, B_Q8_2K, B_EXP_GU + k * EXP_GU_STRIDE);
            } else {
                uint64_t ckey = (static_cast<uint64_t>(lw.layer_idx) << 16) | static_cast<uint64_t>(e);
                vk->graph_dispatch_cold_expert(ckey, false, 2 * I, H, B_Q8_2K, B_EXP_GU + k * EXP_GU_STRIDE);
            }
        }
        vk->graph_barrier();
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t gu_f = (B_EXP_GU + k * EXP_GU_STRIDE) / 4;
            vk->graph_swiglu(gu_f, gu_f + I, (B_EXP_MID + k * EXP_MID_STRIDE) / 4, I);
        }
        vk->graph_barrier();
        for (uint32_t k = 0; k < K; ++k) {
            vk->graph_quantize_q8((B_EXP_MID + k * EXP_MID_STRIDE) / 4, (B_EXP_Q8 + k * EXP_Q8_STRIDE) / 48, I);
        }
        vk->graph_barrier();
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t e = idx[k];
            int32_t slot = lw.exp_gu_slot[e];
            if (slot >= 0) {
                PackedMatrixView dn_v{};
                dn_v.fmt = QuantFmt::Q4_0; dn_v.rows = H; dn_v.cols = I;
                const auto& ds = lw.dn_slabs.at(static_cast<uint8_t>(QuantFmt::Q4_0));
                int32_t dslot = lw.exp_dn_slot[e];
                dn_v.codes = ds.codes + static_cast<size_t>(dslot) * ds.codes_expert_stride;
                dn_v.scales_f16 = ds.scales_f16 + static_cast<size_t>(dslot) * ds.scales_expert_stride;
                vk->graph_q4_0_gemv(dn_v, B_EXP_Q8 + k * EXP_Q8_STRIDE, B_EXP_DN + k * H * 4);
            } else {
                uint64_t ckey = (static_cast<uint64_t>(lw.layer_idx) << 16) | static_cast<uint64_t>(e);
                vk->graph_dispatch_cold_expert(ckey, true, H, I, B_EXP_Q8 + k * EXP_Q8_STRIDE, B_EXP_DN + k * H * 4);
            }
        }
        vk->graph_barrier();
        vk->graph_moe_combine(B_SH_OUT / 4, B_EXP_DN / 4, B_DELTA / 4, B_MIXED / 4,
                              gl.shared_gate_w, H, K, B_TOPW / 4);
        vk->graph_barrier();
        vk->graph_hc_mix(B_H / 4, B_INJ / 4, B_DELTA / 4, 0u, H, 2u);
        vk->graph_barrier();
        auto tm1 = std::chrono::steady_clock::now();
        prof_.moe_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
    }

    // Flush final layer's MoE + HC post and read back h[CH] (32 KB)
    vk->graph_submit_and_wait();

    std::vector<float> h(CH);
    std::memcpy(h.data(), act + (B_H / 4), CH * sizeof(float));

    // Final HC mixer + LM Head
    std::vector<float> h_norm(CH), mix_w(cfg_.hc_lowrank), up_out(CH), h_final(H, 0.0f);
    const float inv_c = 1.0f / static_cast<float>(C);
    backend_->rmsnorm_1plus(h.data(), final_hc_norm_.data(), h_norm.data(), CH, cfg_.rms_norm_eps, H);
    backend_->dense_gemv_f32(final_hc_down_.data(), cfg_.hc_lowrank, CH, h_norm.data(), mix_w.data());
    for (float& v : mix_w) v = silu_f(v * inv_c);
    backend_->dense_gemv_f32(final_hc_up_.data(), CH, cfg_.hc_lowrank, mix_w.data(), up_out.data());
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t d = 0; d < H; ++d) h_final[d] += sigmoid_f(up_out[c * H + d]) * h_norm[c * H + d];
    }
    for (uint32_t d = 0; d < H; ++d) h_final[d] *= inv_c;

    auto th0 = std::chrono::steady_clock::now();
    compute_lm_head(h_final);
    auto th1 = std::chrono::steady_clock::now();
    prof_.head_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();
    prof_.tokens += 1;

    state_.pos += 1;
    return logits_;
}

const std::vector<float>& Qwen4Model::forward_token(int64_t token_id) {
    if (use_gpu_graph_ && state_.pos < cfg_.indexer_budget) {
        return forward_token_vulkan_graph(token_id);
    }
    const uint32_t C = cfg_.hc_count;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t CH = C * H;

    // 1. Input embedding -> repeat into HC stream [C * H]
    std::vector<float> emb(H);
    embedding_.lookup(token_id, emb.data());

    std::vector<float> h(CH);
    for (uint32_t c = 0; c < C; ++c) {
        std::memcpy(h.data() + c * H, emb.data(), H * sizeof(float));
    }

    // 2. 40 Transformer layers
    std::vector<float> mixed(H), delta(H);
    float inj[4] = {};

    for (uint32_t li = 0; li < cfg_.num_hidden_layers; ++li) {
        const auto& lw = layers_[li];

        if (lw.has_ple) {
            apply_ple(lw, token_id, h);
        }

        // Attention / GDN sublayer with HC
        auto t0 = std::chrono::steady_clock::now();
        apply_hc_pre(h, lw.attn_hc_norm, lw.attn_hc_down, lw.attn_hc_up, lw.attn_hc_inject, mixed, inj);
        auto t1 = std::chrono::steady_clock::now();
        prof_.hc_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (lw.is_full_attn) apply_qsa(lw, mixed, delta);
        else                 apply_gdn(lw, mixed, delta);
        auto t2 = std::chrono::steady_clock::now();
        if (lw.is_full_attn) prof_.qsa_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        else                 prof_.gdn_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();

        for (uint32_t c = 0; c < C; ++c) {
            for (uint32_t d = 0; d < H; ++d) h[c * H + d] += inj[c] * delta[d];
        }

        // MoE sublayer with HC
        auto t3 = std::chrono::steady_clock::now();
        apply_hc_pre(h, lw.mlp_hc_norm, lw.mlp_hc_down, lw.mlp_hc_up, lw.mlp_hc_inject, mixed, inj);
        auto t4 = std::chrono::steady_clock::now();
        prof_.hc_ms += std::chrono::duration<double, std::milli>(t4 - t3).count();

        apply_moe(lw, mixed, delta);
        auto t5 = std::chrono::steady_clock::now();
        prof_.moe_ms += std::chrono::duration<double, std::milli>(t5 - t4).count();

        for (uint32_t c = 0; c < C; ++c) {
            for (uint32_t d = 0; d < H; ++d) h[c * H + d] += inj[c] * delta[d];
        }
    }

    // 3. Final HC mixer (use_combine = false, weights in steering.safetensors)
    std::vector<float> h_norm(CH), mix_w(cfg_.hc_lowrank), up_out(CH), h_final(H, 0.0f);
    const float inv_c = 1.0f / static_cast<float>(C);
    backend_->rmsnorm_1plus(h.data(), final_hc_norm_.data(), h_norm.data(), CH, cfg_.rms_norm_eps, H);
    backend_->dense_gemv_f32(final_hc_down_.data(), cfg_.hc_lowrank, CH, h_norm.data(), mix_w.data());
    for (float& v : mix_w) v = silu_f(v * inv_c);
    backend_->dense_gemv_f32(final_hc_up_.data(), CH, cfg_.hc_lowrank, mix_w.data(), up_out.data());
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t d = 0; d < H; ++d) h_final[d] += sigmoid_f(up_out[c * H + d]) * h_norm[c * H + d];
    }
    for (uint32_t d = 0; d < H; ++d) h_final[d] *= inv_c;

    // 4. Bucketed LM head
    auto th0 = std::chrono::steady_clock::now();
    compute_lm_head(h_final);
    auto th1 = std::chrono::steady_clock::now();
    prof_.head_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();
    prof_.tokens += 1;

    state_.pos += 1;
    return logits_;
}

bool Qwen4Model::supports_cpu_batch() const {
    if (std::getenv("LAMQ_NO_BATCH")) return false;
    if (!dynamic_cast<const CpuNeonBackend*>(backend_.get())) return false;
    auto is_pure_q4 = [](const PackedLinear& pl) {
        const auto& v = pl.view;
        return v.fmt == QuantFmt::Q4_0 && !v.s_in && !v.s_out && !v.lora_rank && !v.row_scale;
    };
    for (const auto& lw : layers_) {
        if (!is_pure_q4(lw.attn_hc_down) || !is_pure_q4(lw.attn_hc_up) ||
            !is_pure_q4(lw.mlp_hc_down)  || !is_pure_q4(lw.mlp_hc_up)  ||
            !is_pure_q4(lw.shared_gate_proj) || !is_pure_q4(lw.shared_up_proj) || !is_pure_q4(lw.shared_down_proj) ||
            lw.router_q8.empty()) return false;
        if (lw.is_full_attn) {
            if (!is_pure_q4(lw.qsa_q_proj) || !is_pure_q4(lw.qsa_k_proj) ||
                !is_pure_q4(lw.qsa_v_proj) || !is_pure_q4(lw.qsa_o_proj)) return false;
        } else {
            if (!is_pure_q4(lw.gdn_in_qkv) || !is_pure_q4(lw.gdn_in_z) || !is_pure_q4(lw.gdn_out_proj)) return false;
        }
    }
    return true;
}

void Qwen4Model::restore_state(const RuntimeState& snap) {
    state_.pos = snap.pos;
    state_.ple_prev_ctx = snap.ple_prev_ctx;
    state_.ple_conv_state = snap.ple_conv_state;
    for (size_t li = 0; li < layers_.size(); ++li) {
        if (layers_[li].is_full_attn) {
            if (li < snap.qsa_k_raw.size() && !snap.qsa_k_raw[li].empty()) state_.qsa_k_raw[li] = snap.qsa_k_raw[li];
            if (li < snap.qsa_k_cmp.size() && !snap.qsa_k_cmp[li].empty()) state_.qsa_k_cmp[li] = snap.qsa_k_cmp[li];
        } else {
            if (li < snap.gdn_conv_state.size() && !snap.gdn_conv_state[li].empty()) state_.gdn_conv_state[li] = snap.gdn_conv_state[li];
            if (li < snap.gdn_rec_state.size()  && !snap.gdn_rec_state[li].empty())  state_.gdn_rec_state[li]  = snap.gdn_rec_state[li];
        }
    }
}

void Qwen4Model::forward_tokens_batch(const int64_t* token_ids, uint32_t M,
                                      std::vector<float>* out_logits,
                                      bool compute_all_logits,
                                      RuntimeState* save_after_first) {
    if (M == 0) return;
    if (M == 1 || !supports_cpu_batch()) {
        if (compute_all_logits && out_logits) out_logits->resize(static_cast<size_t>(M) * cfg_.vocab_size);
        for (uint32_t m = 0; m < M; ++m) {
            forward_token(token_ids[m]);
            if (compute_all_logits && out_logits) {
                std::memcpy(out_logits->data() + static_cast<size_t>(m) * cfg_.vocab_size,
                            logits_.data(), cfg_.vocab_size * sizeof(float));
            }
            if (m == 0 && save_after_first) {
                save_after_first->pos = state_.pos;
                save_after_first->ple_prev_ctx = state_.ple_prev_ctx;
                save_after_first->ple_conv_state = state_.ple_conv_state;
                save_after_first->gdn_conv_state = state_.gdn_conv_state;
                save_after_first->gdn_rec_state  = state_.gdn_rec_state;
                save_after_first->qsa_k_raw      = state_.qsa_k_raw;
                save_after_first->qsa_k_cmp      = state_.qsa_k_cmp;
            }
        }
        return;
    }

    auto* cpu_be = static_cast<CpuNeonBackend*>(backend_.get());
    const uint32_t C = cfg_.hc_count;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t CH = C * H;
    const uint32_t I = cfg_.moe_intermediate_size;
    const uint32_t E = cfg_.num_experts;
    uint32_t K = (opts_.top_k_override > 0 && opts_.top_k_override <= cfg_.num_experts_per_tok)
               ? opts_.top_k_override : cfg_.num_experts_per_tok;
    const float inv_c = 1.0f / static_cast<float>(C);

    if (compute_all_logits && out_logits) {
        out_logits->resize(static_cast<size_t>(M) * cfg_.vocab_size);
    }

    // Process in tiles of up to 4 tokens (matches 4-token register-tiled Q4_0 sdot GEMM!)
    for (uint32_t t0 = 0; t0 < M; t0 += 4) {
        const uint32_t mc = std::min<uint32_t>(4u, M - t0);
        const uint32_t p0 = state_.pos;
        const bool do_snap = (t0 == 0 && save_after_first != nullptr);
        if (do_snap) {
            save_after_first->pos = p0 + 1;
            save_after_first->gdn_conv_state.resize(cfg_.num_hidden_layers);
            save_after_first->gdn_rec_state.resize(cfg_.num_hidden_layers);
            save_after_first->qsa_k_raw.resize(cfg_.num_hidden_layers);
            save_after_first->qsa_k_cmp.resize(cfg_.num_hidden_layers);
        }

        // 1. Embeddings -> h[mc][CH]
        std::vector<std::vector<float>> h(mc, std::vector<float>(CH));
        std::vector<float> emb(H);
        for (uint32_t m = 0; m < mc; ++m) {
            embedding_.lookup(token_ids[t0 + m], emb.data());
            for (uint32_t c = 0; c < C; ++c) {
                std::memcpy(h[m].data() + c * H, emb.data(), H * sizeof(float));
            }
        }

        std::vector<float> mixed_flat(mc * H), delta_flat(mc * H);
        float inj[4][4] = {};

        auto run_hc_pre_batch = [&](const std::vector<float>& hc_norm,
                                    const PackedLinear& down, const PackedLinear& up,
                                    const std::vector<float>& inject_w) {
            std::vector<float> hn_flat(mc * CH), mid_flat(mc * cfg_.hc_lowrank), up_flat(mc * CH);
            Q8Vec q_hn[4], q_mid[4];
            for (uint32_t m = 0; m < mc; ++m) {
                cpu_be->rmsnorm_1plus(h[m].data(), hc_norm.data(), hn_flat.data() + m * CH, CH, cfg_.rms_norm_eps, H);
                CpuNeonBackend::quantize_q8_0(hn_flat.data() + m * CH, CH, q_hn[m]);
            }
            cpu_be->q4_0_gemm_prequant(down.view, q_hn, mc, mid_flat.data(), cfg_.hc_lowrank, true);
            for (uint32_t m = 0; m < mc; ++m) {
                float* mp = mid_flat.data() + m * cfg_.hc_lowrank;
                for (uint32_t i = 0; i < cfg_.hc_lowrank; ++i) mp[i] = silu_f(mp[i] * inv_c);
                CpuNeonBackend::quantize_q8_0(mp, cfg_.hc_lowrank, q_mid[m]);
            }
            cpu_be->q4_0_gemm_prequant(up.view, q_mid, mc, up_flat.data(), CH, true);
            for (uint32_t m = 0; m < mc; ++m) {
                const float* u0 = up_flat.data() + m * CH;
                const float* hn0 = hn_flat.data() + m * CH;
                float* mo = mixed_flat.data() + m * H;
                for (uint32_t d = 0; d < H; ++d) {
                    float acc = 0.0f;
                    for (uint32_t c = 0; c < C; ++c) acc += sigmoid_f(u0[c * H + d]) * hn0[c * H + d];
                    mo[d] = acc * inv_c;
                }
                float inj_raw[4] = {};
                cpu_be->dense_gemv_f32(inject_w.data(), C, CH, hn0, inj_raw);
                for (uint32_t c = 0; c < C; ++c) inj[m][c] = 2.0f * sigmoid_f(inj_raw[c] * inv_c);
            }
        };

        for (uint32_t li = 0; li < cfg_.num_hidden_layers; ++li) {
            const auto& lw = layers_[li];

            if (lw.has_ple) {
                for (uint32_t m = 0; m < mc; ++m) {
                    apply_ple(lw, token_ids[t0 + m], h[m]);
                    if (m == 0 && do_snap) {
                        save_after_first->ple_prev_ctx = state_.ple_prev_ctx;
                        save_after_first->ple_conv_state = state_.ple_conv_state;
                    }
                }
            }

            // A. Attn / GDN sublayer
            auto th0 = std::chrono::steady_clock::now();
            run_hc_pre_batch(lw.attn_hc_norm, lw.attn_hc_down, lw.attn_hc_up, lw.attn_hc_inject);
            auto th1 = std::chrono::steady_clock::now();
            prof_.hc_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();

            Q8Vec q_x[4];
            for (uint32_t m = 0; m < mc; ++m) CpuNeonBackend::quantize_q8_0(mixed_flat.data() + m * H, H, q_x[m]);

            if (!lw.is_full_attn) {
                // Batched GDN
                const uint32_t N_KH = cfg_.linear_num_key_heads;
                const uint32_t N_VH = cfg_.linear_num_value_heads;
                const uint32_t DK = cfg_.linear_key_head_dim;
                const uint32_t DV = cfg_.linear_value_head_dim;
                const uint32_t KEY_DIM = N_KH * DK;
                const uint32_t VAL_DIM = N_VH * DV;
                const uint32_t QKV_DIM = 2 * KEY_DIM + VAL_DIM;
                const bool use_silu = (cfg_.output_gate_type == "silu");
                const uint32_t rep = N_VH / N_KH;

                std::vector<float> qkv_flat(mc * QKV_DIM), z_flat(mc * VAL_DIM), core_flat(mc * VAL_DIM);
                cpu_be->q4_0_gemm_prequant(lw.gdn_in_qkv.view, q_x, mc, qkv_flat.data(), QKV_DIM, true);
                cpu_be->q4_0_gemm_prequant(lw.gdn_in_z.view,   q_x, mc, z_flat.data(),   VAL_DIM, true);

                auto& cstate = state_.gdn_conv_state[li];
                auto& rec    = state_.gdn_rec_state[li];
                std::vector<float> y_conv(QKV_DIM), q_n(KEY_DIM), k_n(KEY_DIM), a_p(N_VH), b_p(N_VH);
                const float q_scale = 1.0f / std::sqrt(static_cast<float>(DK));

                for (uint32_t m = 0; m < mc; ++m) {
                    const float* xm = mixed_flat.data() + m * H;
                    const float* mqkv = qkv_flat.data() + m * QKV_DIM;
                    const float* zm   = z_flat.data() + m * VAL_DIM;
                    float* cm         = core_flat.data() + m * VAL_DIM;

                    cpu_be->dense_gemv_f32(lw.gdn_in_a.data(), N_VH, H, xm, a_p.data());
                    cpu_be->dense_gemv_f32(lw.gdn_in_b.data(), N_VH, H, xm, b_p.data());

                    const float* c0 = cstate.data();
                    const float* c1 = cstate.data() + QKV_DIM;
                    const float* c2 = cstate.data() + 2ULL * QKV_DIM;
                    const float* w0 = lw.gdn_conv_w.data();
                    const float* w1 = w0 + QKV_DIM;
                    const float* w2 = w1 + QKV_DIM;
                    const float* w3 = w2 + QKV_DIM;
                    for (uint32_t i = 0; i < QKV_DIM; ++i) {
                        y_conv[i] = c0[i] * w0[i] + c1[i] * w1[i] + c2[i] * w2[i] + mqkv[i] * w3[i];
                    }
                    silu_vec_inplace(y_conv.data(), QKV_DIM);
                    std::memmove(cstate.data(), cstate.data() + QKV_DIM, 2ULL * QKV_DIM * sizeof(float));
                    std::memcpy(cstate.data() + 2ULL * QKV_DIM, mqkv, QKV_DIM * sizeof(float));

                    for (uint32_t kh = 0; kh < N_KH; ++kh) {
                        float qs = 0.0f, ks = 0.0f;
                        for (uint32_t d = 0; d < DK; ++d) {
                            float qv = y_conv[kh * DK + d], kv = y_conv[KEY_DIM + kh * DK + d];
                            qs += qv * qv; ks += kv * kv;
                        }
                        float qi = q_scale / std::sqrt(qs + 1e-6f);
                        float ki = 1.0f / std::sqrt(ks + 1e-6f);
                        for (uint32_t d = 0; d < DK; ++d) {
                            q_n[kh * DK + d] = y_conv[kh * DK + d] * qi;
                            k_n[kh * DK + d] = y_conv[KEY_DIM + kh * DK + d] * ki;
                        }
                    }

                    #pragma omp parallel for schedule(static)
                    for (int vh_i = 0; vh_i < static_cast<int>(N_VH); ++vh_i) {
                        uint32_t kh = static_cast<uint32_t>(vh_i) / rep;
                        const float* qh = q_n.data() + kh * DK;
                        const float* khp = k_n.data() + kh * DK;
                        const float* vh = y_conv.data() + 2 * KEY_DIM + static_cast<size_t>(vh_i) * DV;
                        float beta = sigmoid_f(b_p[vh_i]);
                        float dec  = std::exp(-std::exp(lw.gdn_A_log[vh_i]) * softplus_f(a_p[vh_i] + lw.gdn_dt_bias[vh_i]));
                        float oh[256];
                        gdn_head_step_f16(
                            rec.data() + static_cast<size_t>(vh_i) * DK * DV,
                            DK, DV, qh, khp, vh, dec, beta, oh);
                        cpu_be->rmsnorm_gated(oh, zm + static_cast<size_t>(vh_i) * DV, lw.gdn_norm_w.data(),
                                              cm + static_cast<size_t>(vh_i) * DV, DV, cfg_.rms_norm_eps, use_silu);
                    }
                    if (m == 0 && do_snap) {
                        save_after_first->gdn_conv_state[li] = cstate;
                        save_after_first->gdn_rec_state[li]  = rec;
                    }
                }

                Q8Vec q_core[4];
                for (uint32_t m = 0; m < mc; ++m) CpuNeonBackend::quantize_q8_0(core_flat.data() + m * VAL_DIM, VAL_DIM, q_core[m]);
                cpu_be->q4_0_gemm_prequant(lw.gdn_out_proj.view, q_core, mc, delta_flat.data(), H, true);
                auto th2 = std::chrono::steady_clock::now();
                prof_.gdn_ms += std::chrono::duration<double, std::milli>(th2 - th1).count();
            } else {
                // Batched QSA projections + sequential causal attention
                const uint32_t Hq = cfg_.num_attention_heads;
                const uint32_t Hkv = cfg_.num_key_value_heads;
                const uint32_t D = cfg_.head_dim;
                const uint32_t rot_dim = static_cast<uint32_t>(D * cfg_.partial_rotary_factor);
                const uint32_t gs = cfg_.indexer_compress_ratio;
                const uint32_t idim = cfg_.indexer_head_dim;
                const uint32_t ih = cfg_.indexer_n_heads;
                const uint32_t rep = Hq / Hkv;
                const float scale = 1.0f / std::sqrt(static_cast<float>(D));

                std::vector<float> q_flat(mc * Hq * 2 * D), k_flat(mc * Hkv * D), v_flat(mc * Hkv * D), ao_flat(mc * Hq * D, 0.0f);
                cpu_be->q4_0_gemm_prequant(lw.qsa_q_proj.view, q_x, mc, q_flat.data(), Hq * 2 * D, true);
                cpu_be->q4_0_gemm_prequant(lw.qsa_k_proj.view, q_x, mc, k_flat.data(), Hkv * D, true);
                cpu_be->q4_0_gemm_prequant(lw.qsa_v_proj.view, q_x, mc, v_flat.data(), Hkv * D, true);

                std::vector<float> q_vec(Hq * D), gate_vec(Hq * D), k_vec(Hkv * D);
                for (uint32_t m = 0; m < mc; ++m) {
                    const uint32_t p = p0 + m;
                    const float* cos_p = rope_cos_.data() + static_cast<size_t>(p) * rot_dim;
                    const float* sin_p = rope_sin_.data() + static_cast<size_t>(p) * rot_dim;
                    const float* qr = q_flat.data() + m * Hq * 2 * D;
                    const float* kr = k_flat.data() + m * Hkv * D;
                    const float* vr = v_flat.data() + m * Hkv * D;

                    for (uint32_t hh = 0; hh < Hq; ++hh) {
                        const float* src = qr + hh * 2 * D;
                        cpu_be->rmsnorm_1plus(src, lw.qsa_q_norm.data(), q_vec.data() + hh * D, D, cfg_.rms_norm_eps);
                        apply_partial_rope_inplace(q_vec.data() + hh * D, rot_dim, cos_p, sin_p);
                        std::memcpy(gate_vec.data() + hh * D, src + D, D * sizeof(float));
                    }
                    for (uint32_t hh = 0; hh < Hkv; ++hh) {
                        cpu_be->rmsnorm_1plus(kr + hh * D, lw.qsa_k_norm.data(), k_vec.data() + hh * D, D, cfg_.rms_norm_eps);
                        apply_partial_rope_inplace(k_vec.data() + hh * D, rot_dim, cos_p, sin_p);
                        size_t pos_off = (static_cast<size_t>(hh) * opts_.max_context + p) * D;
                        if (opts_.kv_q8) {
                            size_t sc_off = (static_cast<size_t>(hh) * opts_.max_context + p) * (D / 32);
                            quantize_q8_32(k_vec.data() + hh * D, &state_.qsa_k_q8[li][pos_off], &state_.qsa_k_sc[li][sc_off], D);
                            quantize_q8_32(vr + hh * D, &state_.qsa_v_q8[li][pos_off], &state_.qsa_v_sc[li][sc_off], D);
                        } else {
                            for (uint32_t d = 0; d < D; ++d) {
                                state_.qsa_k_bf16[li][pos_off + d] = f32_to_bf16(k_vec[hh * D + d]);
                                state_.qsa_v_bf16[li][pos_off + d] = f32_to_bf16(vr[hh * D + d]);
                            }
                        }
                    }

                    // Indexer state maintenance
                    std::vector<float> iqk((ih + 1) * idim);
                    cpu_be->dense_gemv_f32(lw.qsa_idx_qk_w.data(), (ih + 1) * idim, H, mixed_flat.data() + m * H, iqk.data());
                    const float* ik = iqk.data() + ih * idim;
                    std::memcpy(&state_.qsa_k_raw[li][(p % 8) * idim], ik, idim * sizeof(float));
                    if (((p + 1) % gs) == 0) {
                        uint32_t g = p / gs;
                        std::vector<float> mean_k(idim, 0.0f), cmp_k(idim);
                        for (uint32_t j = 0; j < gs; ++j) {
                            const float* src = &state_.qsa_k_raw[li][((4 * g + j) % 8) * idim];
                            for (uint32_t d = 0; d < idim; ++d) mean_k[d] += src[d];
                        }
                        for (uint32_t d = 0; d < idim; ++d) mean_k[d] *= (1.0f / static_cast<float>(gs));
                        cpu_be->rmsnorm_1plus(mean_k.data(), lw.qsa_idx_k_norm.data(), cmp_k.data(), idim, cfg_.rms_norm_eps);
                        apply_partial_rope_inplace(cmp_k.data(), rot_dim,
                            rope_cos_.data() + static_cast<size_t>(4 * g) * rot_dim,
                            rope_sin_.data() + static_cast<size_t>(4 * g) * rot_dim);
                        std::memcpy(&state_.qsa_k_cmp[li][g * idim], cmp_k.data(), idim * sizeof(float));
                    }
                    if (m == 0 && do_snap) {
                        save_after_first->qsa_k_raw[li] = state_.qsa_k_raw[li];
                        save_after_first->qsa_k_cmp[li] = state_.qsa_k_cmp[li];
                    }

                    const uint32_t end = p + 1;
                    float* ao_m = ao_flat.data() + m * Hq * D;
                    #pragma omp parallel for schedule(static)
                    for (int hh = 0; hh < static_cast<int>(Hq); ++hh) {
                        uint32_t kvh = static_cast<uint32_t>(hh) / rep;
                        const float* qh = q_vec.data() + static_cast<size_t>(hh) * D;
                        std::vector<float> scores(end);
                        float max_s = -1e30f;
                        for (uint32_t t = 0; t < end; ++t) {
                            size_t pos_off = (static_cast<size_t>(kvh) * opts_.max_context + t) * D;
                            float s = 0.0f;
                            if (opts_.kv_q8) {
                                size_t sc_off = (static_cast<size_t>(kvh) * opts_.max_context + t) * (D / 32);
                                s = dot_q8_32(qh, &state_.qsa_k_q8[li][pos_off], &state_.qsa_k_sc[li][sc_off], D);
                            } else {
                                const uint16_t* kp = &state_.qsa_k_bf16[li][pos_off];
                                for (uint32_t d = 0; d < D; ++d) s += qh[d] * bf16_to_f32(kp[d]);
                            }
                            s *= scale;
                            scores[t] = s;
                            if (s > max_s) max_s = s;
                        }
                        float sum_e = 0.0f;
                        for (float& s : scores) { s = std::exp(s - max_s); sum_e += s; }
                        float inv_sum = 1.0f / sum_e;
                        float* oh = ao_m + static_cast<size_t>(hh) * D;
                        for (uint32_t t = 0; t < end; ++t) {
                            float w = scores[t] * inv_sum;
                            size_t pos_off = (static_cast<size_t>(kvh) * opts_.max_context + t) * D;
                            if (opts_.kv_q8) {
                                size_t sc_off = (static_cast<size_t>(kvh) * opts_.max_context + t) * (D / 32);
                                accum_q8_32(w, &state_.qsa_v_q8[li][pos_off], &state_.qsa_v_sc[li][sc_off], oh, D);
                            } else {
                                const uint16_t* vp = &state_.qsa_v_bf16[li][pos_off];
                                for (uint32_t d = 0; d < D; ++d) oh[d] += w * bf16_to_f32(vp[d]);
                            }
                        }
                        const float* gh = gate_vec.data() + static_cast<size_t>(hh) * D;
                        for (uint32_t d = 0; d < D; ++d) oh[d] *= sigmoid_f(gh[d]);
                    }
                }
                Q8Vec q_ao[4];
                for (uint32_t m = 0; m < mc; ++m) CpuNeonBackend::quantize_q8_0(ao_flat.data() + m * Hq * D, Hq * D, q_ao[m]);
                cpu_be->q4_0_gemm_prequant(lw.qsa_o_proj.view, q_ao, mc, delta_flat.data(), H, true);
                auto th2 = std::chrono::steady_clock::now();
                prof_.qsa_ms += std::chrono::duration<double, std::milli>(th2 - th1).count();
            }

            for (uint32_t m = 0; m < mc; ++m) {
                const float* dm = delta_flat.data() + m * H;
                for (uint32_t c = 0; c < C; ++c) {
                    float w = inj[m][c];
                    float* hc = h[m].data() + c * H;
                    for (uint32_t d = 0; d < H; ++d) hc[d] += w * dm[d];
                }
            }

            // B. MoE sublayer (Batched Router + Batched Shared Expert + Union-Deduplicated Routed Experts!)
            auto th3 = std::chrono::steady_clock::now();
            run_hc_pre_batch(lw.mlp_hc_norm, lw.mlp_hc_down, lw.mlp_hc_up, lw.mlp_hc_inject);
            auto th4 = std::chrono::steady_clock::now();
            prof_.hc_ms += std::chrono::duration<double, std::milli>(th4 - th3).count();

            for (uint32_t m = 0; m < mc; ++m) CpuNeonBackend::quantize_q8_0(mixed_flat.data() + m * H, H, q_x[m]);
            std::vector<float> rlogits_flat(mc * E);
            cpu_be->q8_0_gemm_prequant(lw.router_q8.data(), lw.router_q8_sc.data(), E, H, q_x, mc, rlogits_flat.data(), E, true);

            // Top-K routing per token & union deduplication across mc tokens!
            struct ExpTask {
                uint32_t eid;
                uint8_t  tok_idx[4];
                float    tok_w[4];
                uint32_t count = 0;
            };
            std::vector<ExpTask> exp_tasks;
            int16_t exp_to_task[256];
            std::memset(exp_to_task, -1, sizeof(exp_to_task));

            for (uint32_t m = 0; m < mc; ++m) {
                float* rl = rlogits_flat.data() + m * E;
                float max_l = *std::max_element(rl, rl + E);
                float sum_e = 0.0f;
                for (uint32_t e = 0; e < E; ++e) { rl[e] = std::exp(rl[e] - max_l); sum_e += rl[e]; }
                uint32_t idx[256];
                for (uint32_t e = 0; e < E; ++e) idx[e] = e;
                std::partial_sort(idx, idx + K, idx + E, [&](uint32_t a, uint32_t b) { return rl[a] > rl[b]; });
                float wsum = 0.0f, topw[16];
                for (uint32_t k = 0; k < K; ++k) { topw[k] = rl[idx[k]] / sum_e; wsum += topw[k]; }
                if (cfg_.norm_topk_prob && wsum > 0.0f) {
                    for (uint32_t k = 0; k < K; ++k) topw[k] /= wsum;
                }
                uint32_t eff_k = K;
                if (K >= 6 && opts_.top_k_override == 0) {
                    float cum = 0.0f;
                    eff_k = 0;
                    for (uint32_t k = 0; k < K; ++k) {
                        cum += topw[k];
                        eff_k = k + 1;
                        if (eff_k >= 5 && cum >= 0.90f) break;
                    }
                    if (eff_k < K && cum > 0.0f) {
                        for (uint32_t k = 0; k < eff_k; ++k) topw[k] /= cum;
                    }
                }
                for (uint32_t k = 0; k < eff_k; ++k) {
                    uint32_t e = idx[k];
                    if (exp_to_task[e] < 0) {
                        exp_to_task[e] = static_cast<int16_t>(exp_tasks.size());
                        ExpTask et{}; et.eid = e;
                        exp_tasks.push_back(et);
                    }
                    auto& et = exp_tasks[exp_to_task[e]];
                    et.tok_idx[et.count] = static_cast<uint8_t>(m);
                    et.tok_w[et.count]   = topw[k];
                    et.count++;
                }
            }

            // Batched shared expert across all 4 cores
            std::vector<float> sh_g(mc * I), sh_u(mc * I), sh_out(mc * H);
            cpu_be->q4_0_gemm_prequant(lw.shared_gate_proj.view, q_x, mc, sh_g.data(), I, true);
            cpu_be->q4_0_gemm_prequant(lw.shared_up_proj.view,   q_x, mc, sh_u.data(), I, true);
            Q8Vec q_sh[4];
            for (uint32_t m = 0; m < mc; ++m) {
                silu_mul_vec(sh_g.data() + m * I, sh_u.data() + m * I, sh_g.data() + m * I, I);
                CpuNeonBackend::quantize_q8_0(sh_g.data() + m * I, I, q_sh[m]);
            }
            cpu_be->q4_0_gemm_prequant(lw.shared_down_proj.view, q_sh, mc, sh_out.data(), H, true);
            for (uint32_t m = 0; m < mc; ++m) {
                float sg = 0.0f;
                const float* xm = mixed_flat.data() + m * H;
                for (uint32_t d = 0; d < H; ++d) sg += lw.shared_gate_w[d] * xm[d];
                sg = sigmoid_f(sg);
                float* dm = delta_flat.data() + m * H;
                const float* so = sh_out.data() + m * H;
                for (uint32_t d = 0; d < H; ++d) dm[d] = sg * so[d];
            }

            // Parallel union-deduplicated routed experts (each shared expert loaded ONCE for all tokens using it!)
            std::vector<std::vector<float>> task_outs(exp_tasks.size());
            double max_io_ms = 0.0;
            const Q8Vec* qx_ptr = q_x;
            #pragma omp parallel for schedule(dynamic, 1) reduction(max:max_io_ms)
            for (int ti = 0; ti < static_cast<int>(exp_tasks.size()); ++ti) {
                const auto& et = exp_tasks[ti];
                const uint32_t e = et.eid;
                const uint32_t ntok = et.count;
                const int32_t slot = lw.exp_gu_slot[e];
                std::shared_ptr<const ColdExpertBlob> cblob;
                if (slot < 0) {
                    auto io0 = std::chrono::steady_clock::now();
                    cblob = cold_store_->get(lw.layer_idx, static_cast<int>(e));
                    auto io1 = std::chrono::steady_clock::now();
                    double dt = std::chrono::duration<double, std::milli>(io1 - io0).count();
                    if (dt > max_io_ms) max_io_ms = dt;
                }

                PackedMatrixView gu_v{}, dn_v{};
                gu_v.fmt = QuantFmt::Q4_0; gu_v.rows = 2 * I; gu_v.cols = H;
                dn_v.fmt = QuantFmt::Q4_0; dn_v.rows = H;     dn_v.cols = I;
                if (slot >= 0) {
                    const auto& gs = lw.gu_slabs.at(static_cast<uint8_t>(QuantFmt::Q4_0));
                    const auto& ds = lw.dn_slabs.at(static_cast<uint8_t>(QuantFmt::Q4_0));
                    int32_t dslot = lw.exp_dn_slot[e];
                    gu_v.codes = gs.codes + static_cast<size_t>(slot) * gs.codes_expert_stride;
                    gu_v.scales_f16 = gs.scales_f16 + static_cast<size_t>(slot) * gs.scales_expert_stride;
                    if (gs.q4_8x4_ptr) {
                        gu_v.q4_8x4 = gs.q4_8x4_ptr + static_cast<size_t>(slot) * gs.q4_8x4_expert_stride;
                    }
                    dn_v.codes = ds.codes + static_cast<size_t>(dslot) * ds.codes_expert_stride;
                    dn_v.scales_f16 = ds.scales_f16 + static_cast<size_t>(dslot) * ds.scales_expert_stride;
                    if (ds.q4_8x4_ptr) {
                        dn_v.q4_8x4 = ds.q4_8x4_ptr + static_cast<size_t>(dslot) * ds.q4_8x4_expert_stride;
                    }
                } else {
                    gu_v.codes = cblob->ptr("gu", "codes");
                    gu_v.scales_f16 = reinterpret_cast<const uint16_t*>(cblob->ptr("gu", "block_scales"));
                    gu_v.q4_8x4 = cblob->gu_q4_8x4;
                    dn_v.codes = cblob->ptr("dn", "codes");
                    dn_v.scales_f16 = reinterpret_cast<const uint16_t*>(cblob->ptr("dn", "block_scales"));
                    dn_v.q4_8x4 = cblob->dn_q4_8x4;
                }

                thread_local Q8Vec local_qx[4];
                for (uint32_t j = 0; j < ntok; ++j) {
                    const auto& src = qx_ptr[et.tok_idx[j]];
                    local_qx[j].cols = src.cols;
                    local_qx[j].q.assign(src.q.begin(), src.q.end());
                    local_qx[j].s.assign(src.s.begin(), src.s.end());
                    local_qx[j].sum8.assign(src.sum8.begin(), src.sum8.end());
                }
                thread_local std::vector<float> gu_buf, mid_buf;
                gu_buf.resize(ntok * 2 * I);
                mid_buf.resize(ntok * I);
                cpu_be->q4_0_gemm_prequant(gu_v, local_qx, ntok, gu_buf.data(), 2 * I, false);

                thread_local Q8Vec local_qmid[4];
                for (uint32_t j = 0; j < ntok; ++j) {
                    const float* gj = gu_buf.data() + j * 2 * I;
                    float* mj = mid_buf.data() + j * I;
                    silu_mul_vec(gj, gj + I, mj, I);
                    CpuNeonBackend::quantize_q8_0(mj, I, local_qmid[j]);
                }
                task_outs[ti].resize(ntok * H);
                cpu_be->q4_0_gemm_prequant(dn_v, local_qmid, ntok, task_outs[ti].data(), H, false);
            }
            prof_.io_ms += max_io_ms;

            for (size_t ti = 0; ti < exp_tasks.size(); ++ti) {
                const auto& et = exp_tasks[ti];
                for (uint32_t j = 0; j < et.count; ++j) {
                    float w = et.tok_w[j];
                    float* dm = delta_flat.data() + static_cast<size_t>(et.tok_idx[j]) * H;
                    const float* src = task_outs[ti].data() + static_cast<size_t>(j) * H;
                    for (uint32_t d = 0; d < H; ++d) dm[d] += w * src[d];
                }
            }
            auto th5 = std::chrono::steady_clock::now();
            prof_.moe_ms += std::chrono::duration<double, std::milli>(th5 - th4).count();

            for (uint32_t m = 0; m < mc; ++m) {
                const float* dm = delta_flat.data() + m * H;
                for (uint32_t c = 0; c < C; ++c) {
                    float w = inj[m][c];
                    float* hc = h[m].data() + c * H;
                    for (uint32_t d = 0; d < H; ++d) hc[d] += w * dm[d];
                }
            }
        }

        state_.pos = p0 + mc;

        // 3. Final HC mixer + Batched LM Head
        const bool is_last_tile = (t0 + mc == M);
        if (compute_all_logits || is_last_tile) {
            auto thd0 = std::chrono::steady_clock::now();
            uint32_t m_start = compute_all_logits ? 0u : (mc - 1u);
            uint32_t m_cnt   = mc - m_start;
            Q8Vec q_hf[4];
            std::vector<float> h_norm(CH), mix_w(cfg_.hc_lowrank), up_out(CH), h_final(H);
            for (uint32_t j = 0; j < m_cnt; ++j) {
                uint32_t m = m_start + j;
                cpu_be->rmsnorm_1plus(h[m].data(), final_hc_norm_.data(), h_norm.data(), CH, cfg_.rms_norm_eps, H);
                cpu_be->dense_gemv_f32(final_hc_down_.data(), cfg_.hc_lowrank, CH, h_norm.data(), mix_w.data());
                for (float& v : mix_w) v = silu_f(v * inv_c);
                cpu_be->dense_gemv_f32(final_hc_up_.data(), CH, cfg_.hc_lowrank, mix_w.data(), up_out.data());
                std::fill(h_final.begin(), h_final.end(), 0.0f);
                for (uint32_t c = 0; c < C; ++c) {
                    for (uint32_t d = 0; d < H; ++d) h_final[d] += sigmoid_f(up_out[c * H + d]) * h_norm[c * H + d];
                }
                for (uint32_t d = 0; d < H; ++d) h_final[d] *= inv_c;
                CpuNeonBackend::quantize_q8_0(h_final.data(), H, q_hf[j]);
            }

            for (size_t b = 0; b < head_buckets_.size(); ++b) {
                const auto& hb = head_buckets_[b];
                uint32_t nr = static_cast<uint32_t>(hb.rows.size());
                std::vector<float> b_out(m_cnt * nr);
                if (hb.lin.view.fmt == QuantFmt::Q4_0 && !hb.lin.view.s_in && !hb.lin.view.s_out && !hb.lin.view.lora_rank && !hb.lin.view.row_scale) {
                    cpu_be->q4_0_gemm_prequant(hb.lin.view, q_hf, m_cnt, b_out.data(), nr, true);
                } else {
                    for (uint32_t j = 0; j < m_cnt; ++j) {
                        // Fallback if head is non-Q4_0
                        compute_lm_head(h_final);
                    }
                }
                for (uint32_t j = 0; j < m_cnt; ++j) {
                    float* dst = (compute_all_logits && out_logits)
                        ? (out_logits->data() + static_cast<size_t>(t0 + m_start + j) * cfg_.vocab_size)
                        : logits_.data();
                    const float* src = b_out.data() + static_cast<size_t>(j) * nr;
                    for (uint32_t i = 0; i < nr; ++i) dst[static_cast<size_t>(hb.rows[i])] = src[i];
                }
            }
            if (compute_all_logits && out_logits && is_last_tile) {
                std::memcpy(logits_.data(),
                            out_logits->data() + static_cast<size_t>(M - 1) * cfg_.vocab_size,
                            cfg_.vocab_size * sizeof(float));
            }
            auto thd1 = std::chrono::steady_clock::now();
            prof_.head_ms += std::chrono::duration<double, std::milli>(thd1 - thd0).count();
        }
        prof_.tokens += mc;
    }
}

int64_t Qwen4Model::sample_from_logits(const float* logits, size_t vocab,
                                       float temperature, float top_p,
                                       const std::vector<int64_t>* recent_tokens,
                                       float rep_penalty) {
    thread_local std::vector<float> work;
    const float* src = logits;
    if (recent_tokens && !recent_tokens->empty() && rep_penalty > 1.0001f) {
        work.assign(logits, logits + vocab);
        size_t start = recent_tokens->size() > 64 ? (recent_tokens->size() - 64) : 0;
        std::vector<int64_t> uniq(recent_tokens->begin() + start, recent_tokens->end());
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        for (int64_t id : uniq) {
            if (id >= 0 && static_cast<size_t>(id) < vocab) {
                float& v = work[static_cast<size_t>(id)];
                v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
            }
        }
        src = work.data();
    }

    if (temperature <= 1e-5f) {
        auto it = std::max_element(src, src + vocab);
        return static_cast<int64_t>(it - src);
    }

    float max_l = *std::max_element(src, src + vocab);
    // Fast top-K (K=64) pre-filter before top-p softmax (avoids sorting all 248,320 logits!)
    const size_t topk = std::min<size_t>(64, vocab);
    std::vector<std::pair<float, int64_t>> cand;
    cand.reserve(vocab);
    for (size_t i = 0; i < vocab; ++i) {
        if (src[i] >= max_l - 15.0f * temperature) {
            cand.emplace_back(src[i], static_cast<int64_t>(i));
        }
    }
    if (cand.empty()) return static_cast<int64_t>(std::max_element(src, src + vocab) - src);
    if (cand.size() > topk) {
        std::partial_sort(cand.begin(), cand.begin() + topk, cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(topk);
    } else {
        std::sort(cand.begin(), cand.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    float sum = 0.0f;
    for (auto& p : cand) {
        p.first = std::exp((p.first - max_l) / temperature);
        sum += p.first;
    }
    float cum = 0.0f;
    size_t cutoff = cand.size();
    for (size_t i = 0; i < cand.size(); ++i) {
        cum += cand[i].first / sum;
        if (cum >= top_p) { cutoff = i + 1; break; }
    }

    static std::mt19937 rng(42);
    float sub_sum = 0.0f;
    for (size_t i = 0; i < cutoff; ++i) sub_sum += cand[i].first;
    std::uniform_real_distribution<float> dist(0.0f, sub_sum);
    float r = dist(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < cutoff; ++i) {
        acc += cand[i].first;
        if (r <= acc) return cand[i].second;
    }
    return cand[0].second;
}

int64_t Qwen4Model::verify_draft_token(const float* logits, size_t vocab, int64_t draft_id,
                                       float temperature, float top_p,
                                       const std::vector<int64_t>* recent_tokens,
                                       float rep_penalty, bool& accepted) {
    if (temperature <= 1e-5f) {
        int64_t best = sample_from_logits(logits, vocab, 0.0f, top_p, recent_tokens, rep_penalty);
        accepted = (best == draft_id);
        return best;
    }

    // Exact lossless Leviathan rejection sampling for deterministic N-gram draft token:
    // Accept draft_id with probability p_target(draft_id); else sample from normalized residual p_target \ {draft_id}!
    thread_local std::vector<float> work;
    const float* src = logits;
    if (recent_tokens && !recent_tokens->empty() && rep_penalty > 1.0001f) {
        work.assign(logits, logits + vocab);
        size_t start = recent_tokens->size() > 64 ? (recent_tokens->size() - 64) : 0;
        std::vector<int64_t> uniq(recent_tokens->begin() + start, recent_tokens->end());
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        for (int64_t id : uniq) {
            if (id >= 0 && static_cast<size_t>(id) < vocab) {
                float& v = work[static_cast<size_t>(id)];
                v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
            }
        }
        src = work.data();
    }

    float max_l = *std::max_element(src, src + vocab);
    const size_t topk = std::min<size_t>(64, vocab);
    std::vector<std::pair<float, int64_t>> cand;
    cand.reserve(256);
    for (size_t i = 0; i < vocab; ++i) {
        if (src[i] >= max_l - 15.0f * temperature) cand.emplace_back(src[i], static_cast<int64_t>(i));
    }
    if (cand.empty()) {
        int64_t best = static_cast<int64_t>(std::max_element(src, src + vocab) - src);
        accepted = (best == draft_id);
        return best;
    }
    if (cand.size() > topk) {
        std::partial_sort(cand.begin(), cand.begin() + topk, cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(topk);
    } else {
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    float sum = 0.0f;
    for (auto& p : cand) { p.first = std::exp((p.first - max_l) / temperature); sum += p.first; }
    float cum = 0.0f;
    size_t cutoff = cand.size();
    for (size_t i = 0; i < cand.size(); ++i) {
        cum += cand[i].first / sum;
        if (cum >= top_p) { cutoff = i + 1; break; }
    }
    float sub_sum = 0.0f;
    float p_draft = 0.0f;
    for (size_t i = 0; i < cutoff; ++i) {
        sub_sum += cand[i].first;
        if (cand[i].second == draft_id) p_draft = cand[i].first;
    }
    p_draft /= std::max(sub_sum, 1e-20f);

    static std::mt19937 rng(42);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    if (u01(rng) < p_draft) {
        accepted = true;
        return draft_id;
    }

    // Rejected: sample from residual distribution excluding draft_id
    accepted = false;
    float res_sum = 0.0f;
    for (size_t i = 0; i < cutoff; ++i) {
        if (cand[i].second != draft_id) res_sum += cand[i].first;
    }
    if (res_sum <= 1e-20f) return cand[0].second;
    float r = u01(rng) * res_sum;
    float acc = 0.0f;
    for (size_t i = 0; i < cutoff; ++i) {
        if (cand[i].second == draft_id) continue;
        acc += cand[i].first;
        if (r <= acc) return cand[i].second;
    }
    return cand[0].second;
}

int64_t Qwen4Model::sample_next_token(float temperature, float top_p,
                                      const std::vector<int64_t>* recent_tokens,
                                      float rep_penalty) const {
    return sample_from_logits(logits_.data(), logits_.size(), temperature, top_p, recent_tokens, rep_penalty);
}

} // namespace lamq
