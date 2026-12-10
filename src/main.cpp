#include "lamq/qwen4_model.hpp"
#include "lamq/tokenizer.hpp"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::cout
        << "lamq-android — LookAtMyQuant Qwen4-35B-A3B Android Engine (C++20 + ARM NEON + Vulkan 1.1)\n\n"
        << "Usage:\n"
        << "  " << prog << " --model <dir> --prompt <text> [options]\n\n"
        << "Options:\n"
        << "  --model <dir>          Path to qwen4-packed-1 or qwen4-packed-1-split directory\n"
        << "  --prompt <text>        User prompt text\n"
        << "  --token-ids <csv>      Raw comma-separated token IDs (bypasses tokenizer, useful for parity tests)\n"
        << "  --router-mode <mode>   Split router mode: stock | balanced | fast (default: stock)\n"
        << "  --backend <mode>       Compute backend: auto | vulkan | cpu (default: auto)\n"
        << "  --shader-dir <dir>     Directory containing *.comp.spv shaders (default: ./shaders)\n"
        << "  --max-tokens <N>       Maximum tokens to generate (default: 128)\n"
        << "  --max-context <N>      Maximum KV cache length (default: 4096)\n"
        << "  --lru-mb <MB>          Cold-expert LRU cache size in MB (default: 256)\n"
        << "  --temperature <T>      Sampling temperature; 0 = greedy (default: 0.0)\n"
        << "  --thinking             Enable Qwen4 <think> mode\n"
        << "  --dump-logits          Print top-5 logits after prefill (for numerical parity verification)\n"
        << "  --stats                Print timing and flash I/O statistics\n";
}

std::vector<int64_t> parse_csv_ids(const std::string& csv) {
    std::vector<int64_t> ids;
    size_t start = 0;
    while (start < csv.size()) {
        size_t comma = csv.find(',', start);
        if (comma == std::string::npos) comma = csv.size();
        std::string part = csv.substr(start, comma - start);
        if (!part.empty()) ids.push_back(std::stoll(part));
        start = comma + 1;
    }
    return ids;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string prompt;
    std::string token_ids_csv;
    lamq::LoadOptions opts;
    int max_tokens = 128;
    float temperature = 0.0f;
    bool enable_thinking = false;
    bool dump_logits = false;
    bool show_stats = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << arg << "\n"; std::exit(1); }
            return argv[++i];
        };
        if (arg == "--model")            model_dir = next();
        else if (arg == "--prompt")      prompt = next();
        else if (arg == "--token-ids")   token_ids_csv = next();
        else if (arg == "--router-mode") opts.router_mode = next();
        else if (arg == "--backend")     opts.backend_mode = next();
        else if (arg == "--shader-dir")  opts.shader_dir = next();
        else if (arg == "--max-tokens")  max_tokens = std::stoi(next());
        else if (arg == "--max-context") opts.max_context = static_cast<uint32_t>(std::stoul(next()));
        else if (arg == "--top-k")       opts.top_k_override = static_cast<uint32_t>(std::stoul(next()));
        else if (arg == "--lru-mb")      opts.cold_lru_mb = static_cast<size_t>(std::stoull(next()));
        else if (arg == "--temperature") temperature = std::stof(next());
        else if (arg == "--thinking")    enable_thinking = true;
        else if (arg == "--dump-logits") dump_logits = true;
        else if (arg == "--stats")       show_stats = true;
        else if (arg == "-h" || arg == "--help") { print_usage(argv[0]); return 0; }
        else { std::cerr << "Unknown option: " << arg << "\n"; print_usage(argv[0]); return 1; }
    }

    if (model_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    try {
        auto t0 = std::chrono::steady_clock::now();
        lamq::Qwen4Model model;
        model.load(model_dir, opts);
        auto t1 = std::chrono::steady_clock::now();
        double load_s = std::chrono::duration<double>(t1 - t0).count();

        std::cerr << "[lamq-android] Loaded model in " << std::fixed << std::setprecision(2) << load_s << " s\n"
                  << "[lamq-android] Backend: " << model.backend().name() << "\n"
                  << "[lamq-android] Router mode: " << opts.router_mode
                  << " | Cold LRU: " << opts.cold_lru_mb << " MB\n";

        lamq::Qwen4Tokenizer tok;
        std::vector<int64_t> prompt_ids;
        if (!token_ids_csv.empty()) {
            prompt_ids = parse_csv_ids(token_ids_csv);
        } else {
            if (!tok.load(model_dir)) {
                std::cerr << "[ERROR] Failed to load tokenizer.json from " << model_dir << "\n";
                return 1;
            }
            if (prompt.empty()) prompt = "What is 17 times 23? Show the steps.";
            prompt_ids = tok.encode_chat_prompt(prompt, enable_thinking);
        }

        if (prompt_ids.empty()) {
            std::cerr << "[ERROR] Prompt encoded to 0 tokens.\n";
            return 1;
        }

        // Batched Prefill (3x+ faster on CPU Q4_0!)
        auto tp0 = std::chrono::steady_clock::now();
        model.forward_tokens_batch(prompt_ids.data(), static_cast<uint32_t>(prompt_ids.size()));
        const std::vector<float>* logits = &model.last_logits();
        auto tp1 = std::chrono::steady_clock::now();
        double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        if (dump_logits && logits) {
            std::vector<std::pair<float, int64_t>> top;
            top.reserve(logits->size());
            for (size_t i = 0; i < logits->size(); ++i) top.emplace_back((*logits)[i], static_cast<int64_t>(i));
            size_t k = std::min<size_t>(5, top.size());
            std::partial_sort(top.begin(), top.begin() + k, top.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
            std::cerr << "[dump-logits] top-5:";
            for (size_t i = 0; i < k; ++i) {
                std::cerr << " (" << top[i].second << ": " << std::setprecision(5) << top[i].first << ")";
            }
            std::cerr << "\n";
        }

        // Decode loop with Lossless N-gram Lookahead Speculative Verification (M=4 batched GEMM!)
        auto td0 = std::chrono::steady_clock::now();
        int generated = 0;
        int spec_drafted = 0, spec_accepted = 0;
        std::vector<int64_t> all_tokens = prompt_ids;
        std::vector<int64_t> recent_tokens;
        std::vector<int64_t> draft, batch_ids;
        std::vector<float> batch_logits;
        lamq::RuntimeState snap;
        const bool use_spec = model.supports_cpu_batch();
        const size_t V = model.config().vocab_size;

        auto is_eos = [&](int64_t id) {
            return id == model.config().eos_token_id || (tok.is_loaded() && id == tok.im_end_id());
        };
        auto emit_tok = [&](int64_t id) {
            if (tok.is_loaded()) std::cout << tok.decode_token(id) << std::flush;
            else                 std::cout << id << " " << std::flush;
        };

        int64_t next_id = model.sample_next_token(temperature, 0.9f, &recent_tokens, 1.0f);
        while (generated < max_tokens) {
            if (is_eos(next_id)) { ++generated; break; }
            emit_tok(next_id);
            all_tokens.push_back(next_id);
            recent_tokens.push_back(next_id);
            ++generated;
            if (generated >= max_tokens) break;

            if (use_spec) {
                lamq::Qwen4Model::propose_ngram_draft(all_tokens, draft, std::min(3, max_tokens - generated));
            } else {
                draft.clear();
            }

            if (draft.empty()) {
                model.forward_token(next_id);
                next_id = model.sample_next_token(temperature, 0.9f, &recent_tokens, 1.0f);
            } else {
                batch_ids.clear();
                batch_ids.push_back(next_id);
                for (int64_t d : draft) batch_ids.push_back(d);
                const uint32_t M = static_cast<uint32_t>(batch_ids.size());
                spec_drafted += static_cast<int>(draft.size());

                model.forward_tokens_batch(batch_ids.data(), M, &batch_logits, true, &snap);

                int accepted = 0;
                int64_t verified = -1;
                bool hit_eos = false;
                for (size_t k = 0; k < draft.size(); ++k) {
                    bool ok = false;
                    verified = lamq::Qwen4Model::verify_draft_token(
                        batch_logits.data() + k * V, V, draft[k], temperature, 0.9f, &recent_tokens, 1.0f, ok);
                    if (ok) {
                        ++accepted;
                        ++spec_accepted;
                        if (is_eos(verified)) { ++generated; hit_eos = true; break; }
                        emit_tok(verified);
                        all_tokens.push_back(verified);
                        recent_tokens.push_back(verified);
                        ++generated;
                        if (generated >= max_tokens) break;
                    } else {
                        break;
                    }
                }
                if (hit_eos || generated >= max_tokens) break;

                if (accepted == static_cast<int>(draft.size())) {
                    // All draft tokens accepted! Sample bonus token from M-1 logits (zero rollback!)
                    next_id = lamq::Qwen4Model::sample_from_logits(
                        batch_logits.data() + (M - 1) * V, V, temperature, 0.9f, &recent_tokens, 1.0f);
                } else {
                    model.restore_state(snap);
                    if (accepted > 0) {
                        model.forward_tokens_batch(batch_ids.data() + 1, static_cast<uint32_t>(accepted));
                    }
                    next_id = verified;
                }
            }
        }
        std::cout << "\n";
        auto td1 = std::chrono::steady_clock::now();
        double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

        if (show_stats) {
            double prefill_tps = prompt_ids.size() / std::max(prefill_ms / 1000.0, 1e-6);
            double decode_tps  = generated / std::max(decode_ms / 1000.0, 1e-6);
            double cold_mb = static_cast<double>(model.cold_store().bytes_read_total()) / (1024.0 * 1024.0);
            double ple_mb  = static_cast<double>(model.ple_reader().bytes_read_total()) / (1024.0 * 1024.0);
            const auto& pr = model.profile();
            double nt = static_cast<double>(std::max<uint64_t>(pr.tokens, 1));
            std::cerr << "\n=== Stats ===\n"
                      << "Prefill: " << prompt_ids.size() << " tok in " << prefill_ms << " ms (" << prefill_tps << " tok/s)\n"
                      << "Decode : " << generated << " tok in " << decode_ms << " ms (" << decode_tps << " tok/s)";
            if (spec_drafted > 0) {
                std::cerr << " [Spec: " << spec_accepted << "/" << spec_drafted << " accepted]";
            }
            std::cerr << "\n"
                      << "Stages (ms/tok): HC=" << (pr.hc_ms / nt)
                      << " GDN=" << (pr.gdn_ms / nt)
                      << " QSA=" << (pr.qsa_ms / nt)
                      << " MoE=" << (pr.moe_ms / nt)
                      << " (IO=" << (pr.io_ms / nt) << ")"
                      << " Hd=" << (pr.head_ms / nt) << "\n"
                      << "Cold Flash I/O: " << cold_mb << " MB (hits=" << model.cold_store().cache_hits()
                      << ", misses=" << model.cold_store().cache_misses() << ")\n"
                      << "PLE N-gram I/O: " << ple_mb << " MB\n";
        }
    } catch (const std::exception& ex) {
        std::cerr << "[FATAL] " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
