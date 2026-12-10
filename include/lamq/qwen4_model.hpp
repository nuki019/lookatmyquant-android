#pragma once

#include "lamq/backend.hpp"
#include "lamq/codecs.hpp"
#include "lamq/safetensors.hpp"
#include "lamq/storage.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace lamq {

struct Qwen4Config {
    uint32_t vocab_size = 248320;
    uint32_t hidden_size = 2048;
    uint32_t num_hidden_layers = 40;
    uint32_t num_attention_heads = 16;
    uint32_t num_key_value_heads = 2;
    uint32_t head_dim = 256;
    uint32_t hc_count = 4;
    uint32_t hc_lowrank = 256;

    // Gated DeltaNet (linear_attention)
    uint32_t linear_conv_kernel_dim = 4;
    uint32_t linear_num_key_heads = 16;
    uint32_t linear_num_value_heads = 32;
    uint32_t linear_key_head_dim = 128;
    uint32_t linear_value_head_dim = 128;
    std::string output_gate_type = "sigmoid";

    // MoE
    uint32_t num_experts = 256;
    uint32_t num_experts_per_tok = 8;
    uint32_t moe_intermediate_size = 512;
    uint32_t shared_expert_intermediate_size = 512;
    bool norm_topk_prob = true;

    // Norms & RoPE
    float rms_norm_eps = 1e-6f;
    float partial_rotary_factor = 0.25f;
    float rope_theta = 10000000.0f;

    // QSA Sparse Attention
    uint32_t indexer_budget = 2048;
    uint32_t indexer_compress_ratio = 4;
    uint32_t indexer_head_dim = 128;
    uint32_t indexer_kv_heads = 1;
    uint32_t indexer_n_heads = 4;

    // PLE Layer-1 n-gram table
    std::vector<int> ple_layer_ids = {2}; // 1-based => layer_idx == 1
    uint32_t ple_embed_dim = 2048;
    uint32_t ple_conv_kernel_size = 4;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int64_t eos_token_id = 248044;

    // Layer types: true = full_attention (QSA), false = linear_attention (GDN)
    std::vector<bool> is_full_attn;

    static Qwen4Config load_from_dir(const std::string& model_dir);
    bool has_ple(int layer_idx) const;
};

struct LoadOptions {
    std::string router_mode = "stock";   // "stock", "balanced", "fast"
    std::string backend_mode = "auto";   // "auto", "vulkan", "cpu"
    std::string shader_dir = "./shaders";
    size_t cold_lru_mb = 256;
    uint32_t max_context = 4096;
    uint32_t top_k_override = 0;         // 0 = model default (8); 4 or 6 = Turbo MoE mode
    bool kv_q8 = true;                   // Quantize QSA KV cache to int8 to save mobile RAM
};

struct GenerationStats {
    size_t prompt_tokens = 0;
    size_t generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    uint64_t cold_bytes_read = 0;
    uint64_t cold_cache_hits = 0;
    uint64_t cold_cache_misses = 0;
    uint64_t ple_bytes_read = 0;
};

struct PackedLinear {
    PackedMatrixView view;
    // Owned decoded small metadata (scales / signs / adapters)
    std::vector<float> scales_owned;
    std::vector<float> s_in_owned;
    std::vector<float> s_out_owned;
    std::vector<float> s_blk_owned;
    std::vector<float> row_scale_owned;
    std::vector<float> lora_A_owned;
    std::vector<float> lora_B_owned;
    std::vector<float> lut_owned;
    std::vector<uint8_t> q4_8x4_owned;
};

struct ExpertSlab {
    QuantFmt fmt = QuantFmt::UNKNOWN;
    bool out_rot = true;
    const uint8_t* codes = nullptr;
    const uint16_t* scales_f16 = nullptr;
    const float* scales_f32 = nullptr;
    const uint8_t* block_scales = nullptr;
    const float* outer = nullptr;
    const float* s_blk = nullptr;
    const uint8_t* s_in_bits = nullptr;
    const uint8_t* s_out_bits = nullptr;
    const float* lut = nullptr;
    size_t codes_row_stride = 0;
    size_t codes_expert_stride = 0;
    size_t scales_expert_stride = 0;
    size_t bscales_expert_stride = 0;
    size_t sin_bits_stride = 0;
    size_t sout_bits_stride = 0;
    std::vector<uint8_t> q4_8x4_owned;
    const uint8_t* q4_8x4_ptr = nullptr;
    size_t q4_8x4_expert_stride = 0;
};

struct LayerWeights {
    int layer_idx = 0;
    bool is_full_attn = false;
    bool has_ple = false;
    bool is_split = false;

    SafetensorsFile packed_st;

    // Hyper-Connections
    std::vector<float> attn_hc_norm;      // [8192]
    std::vector<float> attn_hc_inject;    // [4, 8192]
    PackedLinear attn_hc_down;            // [256, 8192]
    PackedLinear attn_hc_up;              // [8192, 256]

    std::vector<float> mlp_hc_norm;       // [8192]
    std::vector<float> mlp_hc_inject;     // [4, 8192]
    PackedLinear mlp_hc_down;             // [256, 8192]
    PackedLinear mlp_hc_up;               // [8192, 256]

    // PLE (only when has_ple == true)
    std::vector<float> ple_norm_key;      // [8192]
    std::vector<float> ple_norm_query;    // [8192]
    std::vector<float> ple_norm_conv;     // [8192]
    std::vector<float> ple_conv_w;        // [4, 8192] (transposed from [8192, 1, 4])
    PackedLinear ple_key_proj;            // [8192, 2048]
    PackedLinear ple_val_proj;            // [2048, 2048]
    std::vector<int64_t> ple_multipliers;
    std::vector<int64_t> ple_vocab_sizes;
    std::vector<int64_t> ple_offsets;

    // GDN weights
    PackedLinear gdn_in_qkv;              // [8192, 2048]
    PackedLinear gdn_in_z;                // [4096, 2048]
    PackedLinear gdn_out_proj;            // [2048, 4096]
    std::vector<float> gdn_in_a;          // [32, 2048]
    std::vector<float> gdn_in_b;          // [32, 2048]
    std::vector<float> gdn_conv_w;        // [4, 8192]
    std::vector<float> gdn_A_log;         // [32]
    std::vector<float> gdn_dt_bias;       // [32]
    std::vector<float> gdn_norm_w;        // [128]

    // QSA weights
    PackedLinear qsa_q_proj;              // [8192, 2048]
    PackedLinear qsa_k_proj;              // [512, 2048]
    PackedLinear qsa_v_proj;              // [512, 2048]
    PackedLinear qsa_o_proj;              // [2048, 4096]
    std::vector<float> qsa_q_norm;        // [256]
    std::vector<float> qsa_k_norm;        // [256]
    std::vector<float> qsa_idx_qk_w;      // [640, 2048]
    std::vector<float> qsa_idx_q_norm;    // [128]
    std::vector<float> qsa_idx_k_norm;    // [128]

    // MoE weights
    std::vector<float> router_w;          // [256, 2048] (active mode)
    std::vector<int8_t> router_q8;        // [256, 2048] Q8_0 quantized router (4x less DRAM!)
    std::vector<float>  router_q8_sc;     // [256, 64] block-32 scales for router_q8
    std::vector<float> shared_gate_w;     // [2048]
    PackedLinear shared_gate_proj;        // [512, 2048]
    PackedLinear shared_up_proj;          // [512, 2048]
    PackedLinear shared_down_proj;        // [2048, 512]

    std::vector<float> exp_gu_s_in;       // [2048]
    std::vector<uint8_t> exp_gu_fmt;      // [256]
    std::vector<uint8_t> exp_dn_fmt;      // [256]
    std::vector<int32_t> exp_gu_slot;     // [256] (-1 => cold)
    std::vector<int32_t> exp_dn_slot;     // [256] (-1 => cold)
    std::unordered_map<uint8_t, ExpertSlab> gu_slabs;
    std::unordered_map<uint8_t, ExpertSlab> dn_slabs;
    std::unordered_map<uint8_t, bool> gu_out_rot;
    std::unordered_map<uint8_t, bool> dn_out_rot;
    std::unordered_map<uint8_t, std::vector<float>> lut_overrides_gu;
    std::unordered_map<uint8_t, std::vector<float>> lut_overrides_dn;
};

struct RuntimeState {
    uint32_t pos = 0;
    std::vector<int64_t> ple_prev_ctx; // [ngram_size - 1]
    // PLE dilated conv state: [9, 8192]
    std::vector<float> ple_conv_state;
    // Per-layer GDN state (for linear_attention layers) — FP16 storage halves DRAM traffic!
    std::vector<std::vector<float>>    gdn_conv_state; // [3 * 8192]
    std::vector<std::vector<uint16_t>> gdn_rec_state;  // [32 * 128 * 128] FP16
    // Per-layer QSA KV cache & indexer state (for full_attention layers)
    std::vector<std::vector<int8_t>>  qsa_k_q8;     // [2, max_ctx, 256]
    std::vector<std::vector<int8_t>>  qsa_v_q8;     // [2, max_ctx, 256]
    std::vector<std::vector<float>>   qsa_k_sc;     // [2, max_ctx, 8]
    std::vector<std::vector<float>>   qsa_v_sc;     // [2, max_ctx, 8]
    std::vector<std::vector<uint16_t>> qsa_k_bf16;  // when !kv_q8
    std::vector<std::vector<uint16_t>> qsa_v_bf16;
    std::vector<std::vector<float>>   qsa_k_raw;    // [8, 128]
    std::vector<std::vector<float>>   qsa_k_cmp;    // [max_ctx/4, 128]
};

struct TokenProfile {
    double hc_ms = 0.0;
    double gdn_ms = 0.0;
    double qsa_ms = 0.0;
    double moe_ms = 0.0;
    double io_ms = 0.0;
    double head_ms = 0.0;
    size_t tokens = 0;
    void reset() { hc_ms = gdn_ms = qsa_ms = moe_ms = io_ms = head_ms = 0.0; tokens = 0; }
};

class Qwen4Model {
public:
    Qwen4Model() = default;
    ~Qwen4Model();
    Qwen4Model(const Qwen4Model&) = delete;
    Qwen4Model& operator=(const Qwen4Model&) = delete;

    static void pin_omp_threads_to_big_cores();

    bool load(const std::string& model_dir, const LoadOptions& opts);
    void reset_state();

    // Advance one token and return logits[vocab_size]
    const std::vector<float>& forward_token(int64_t token_id);

    // Advance M tokens in one batched pass (3x+ faster Prefill & Speculative Verify on CPU Q4_0!)
    // - If compute_all_logits == false (Prefill): computes logits_ only for the last token (M-1).
    // - If compute_all_logits == true  (Speculative Verify): writes M * vocab_size logits into out_logits
    //   and (if save_after_first != nullptr) snapshots RuntimeState right after token 0 for zero-cost rollback!
    void forward_tokens_batch(const int64_t* token_ids, uint32_t M,
                              std::vector<float>* out_logits = nullptr,
                              bool compute_all_logits = false,
                              RuntimeState* save_after_first = nullptr);

    // Restore RuntimeState from a snapshot (used on speculative draft rejection)
    void restore_state(const RuntimeState& snap);
    bool supports_cpu_batch() const;
    const std::vector<float>& last_logits() const { return logits_; }

    // Zero-cost N-gram Lookahead drafter (matches longest 3..4-gram suffix in prompt+output history)
    static void propose_ngram_draft(const std::vector<int64_t>& history,
                                    std::vector<int64_t>& draft, int max_draft = 3) {
        draft.clear();
        const size_t n = history.size();
        if (n < 4) return;
        for (size_t gram = std::min<size_t>(4, n - 1); gram >= 3; --gram) {
            for (size_t i = n - gram; i > 0; --i) {
                size_t start = i - 1;
                if (start + gram >= n) continue;
                bool match = true;
                for (size_t j = 0; j < gram; ++j) {
                    if (history[start + j] != history[n - gram + j]) { match = false; break; }
                }
                if (match) {
                    size_t avail = std::min<size_t>(static_cast<size_t>(max_draft), n - (start + gram));
                    for (size_t k = 0; k < avail; ++k) draft.push_back(history[start + gram + k]);
                    return;
                }
            }
        }
    }

    // Greedy / top-p sampling helper (with optional repetition penalty over recent_tokens)
    int64_t sample_next_token(float temperature = 0.0f, float top_p = 0.95f,
                              const std::vector<int64_t>* recent_tokens = nullptr,
                              float rep_penalty = 1.0f) const;
    static int64_t sample_from_logits(const float* logits, size_t vocab,
                                      float temperature = 0.0f, float top_p = 0.95f,
                                      const std::vector<int64_t>* recent_tokens = nullptr,
                                      float rep_penalty = 1.0f);
    // Exact lossless speculative verification for both greedy (temp==0) and stochastic (temp>0) sampling!
    static int64_t verify_draft_token(const float* logits, size_t vocab, int64_t draft_id,
                                      float temperature, float top_p,
                                      const std::vector<int64_t>* recent_tokens,
                                      float rep_penalty, bool& accepted);

    const Qwen4Config& config() const { return cfg_; }
    const IComputeBackend& backend() const { return *backend_; }
    const ColdExpertLRUStore& cold_store() const { return *cold_store_; }
    const PLETableReader& ple_reader() const { return ple_reader_; }
    const std::vector<std::string>& available_router_modes() const { return router_modes_; }
    const TokenProfile& profile() const { return prof_; }
    void reset_profile() { prof_.reset(); }
    uint32_t seq_pos() const { return state_.pos; }
    uint32_t max_context() const { return opts_.max_context; }

private:
    Qwen4Config cfg_;
    LoadOptions opts_;
    std::unique_ptr<IComputeBackend> backend_;

    std::unordered_map<std::string, std::vector<float>> global_luts_;
    SafetensorsFile steering_st_;
    SafetensorsFile head_st_;

    StreamingEmbedding embedding_;
    PLETableReader ple_reader_;
    std::unique_ptr<ColdExpertLRUStore> cold_store_;

    std::vector<LayerWeights> layers_;
    std::vector<std::string> router_modes_;

    // Final HC mixer (use_combine = false)
    std::vector<float> final_hc_norm_;
    std::vector<float> final_hc_down_; // [256, 8192]
    std::vector<float> final_hc_up_;   // [8192, 256]

    // Bucketed LM head
    struct HeadBucket {
        std::vector<int32_t> rows;
        PackedLinear lin;
    };
    std::vector<HeadBucket> head_buckets_;

    // Offline zero-copy mmap cache for Q4_0_8x4 hot weights (0 MB anonymous heap!)
    const uint8_t* hot_8x4_mmap_ = nullptr;
    size_t hot_8x4_mmap_size_ = 0;
    size_t hot_8x4_cursor_ = 0;
    uint32_t hot_8x4_entries_ = 0;
    FILE* hot_8x4_build_fp_ = nullptr;
    struct Hot8x4Binding {
        const uint8_t** target_ptr = nullptr;
        size_t offset = 0;
    };
    std::vector<Hot8x4Binding> hot_8x4_bindings_;
    void close_hot_8x4_mmap();

    // Precomputed RoPE tables [max_ctx, rot_dim]
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;

    RuntimeState state_;
    std::vector<float> logits_;
    TokenProfile prof_;

    // GPU-resident Vulkan 1.3 OpSDot forward graph offsets (in floats/uint32 into buf_param & state buffers)
    struct GpuLayerOffsets {
        uint32_t attn_hc_norm = 0, attn_hc_inject = 0;
        uint32_t mlp_hc_norm = 0,  mlp_hc_inject = 0;
        uint32_t shared_gate_w = 0;
        uint32_t gdn_conv_w = 0, gdn_prm = 0, gdn_cstate = 0, gdn_rec = 0;
        uint32_t qsa_qnorm = 0, qsa_knorm = 0, qsa_kc = 0, qsa_vc = 0;
    };
    bool use_gpu_graph_ = false;
    std::vector<GpuLayerOffsets> gpu_layers_;
    uint32_t gpu_rope_base_ = 0; // offset in floats in buf_param: [max_ctx * 2 * rot_dim]

    void init_gpu_graph();
    const std::vector<float>& forward_token_vulkan_graph(int64_t token_id);

    void load_packed_linear(const SafetensorsFile& st, const std::string& prefix,
                            const JsonValue& lin_meta, int layer_idx, const std::string& sub,
                            PackedLinear& out);
    void apply_hc_pre(const std::vector<float>& h, const std::vector<float>& hc_norm,
                      const PackedLinear& down, const PackedLinear& up,
                      const std::vector<float>& inject_w,
                      std::vector<float>& mixed_out, float inj_out[4]);
    void apply_ple(const LayerWeights& lw, int64_t token_id, std::vector<float>& h);
    void apply_gdn(const LayerWeights& lw, const std::vector<float>& x, std::vector<float>& out);
    void apply_qsa(const LayerWeights& lw, const std::vector<float>& x, std::vector<float>& out);
    void apply_moe(const LayerWeights& lw, const std::vector<float>& x, std::vector<float>& out);
    void compute_lm_head(const std::vector<float>& h_final);
};

} // namespace lamq
