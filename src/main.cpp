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

        // Prefill
        auto tp0 = std::chrono::steady_clock::now();
        const std::vector<float>* logits = nullptr;
        for (int64_t tid : prompt_ids) {
            logits = &model.forward_token(tid);
        }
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

        // Decode loop
        auto td0 = std::chrono::steady_clock::now();
        int generated = 0;
        for (int step = 0; step < max_tokens; ++step) {
            int64_t next_id = model.sample_next_token(temperature);
            ++generated;
            if (next_id == model.config().eos_token_id || (tok.is_loaded() && next_id == tok.im_end_id())) {
                break;
            }
            if (tok.is_loaded()) {
                std::cout << tok.decode_token(next_id) << std::flush;
            } else {
                std::cout << next_id << " " << std::flush;
            }
            model.forward_token(next_id);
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
                      << "Decode : " << generated << " tok in " << decode_ms << " ms (" << decode_tps << " tok/s)\n"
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
