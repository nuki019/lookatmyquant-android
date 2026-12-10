#include <jni.h>
#include "lamq/qwen4_model.hpp"
#include "lamq/tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>

namespace {

std::mutex g_model_mu;
std::unique_ptr<lamq::Qwen4Model> g_model;
std::unique_ptr<lamq::Qwen4Tokenizer> g_tok;
std::atomic<bool> g_stop_flag{false};
bool g_in_conversation = false;
int64_t g_pending_tail_tok = -1;
std::vector<int64_t> g_history_tokens;

std::string jstr_to_std(JNIEnv* env, jstring js) {
    if (!js) return "";
    const char* chars = env->GetStringUTFChars(js, nullptr);
    std::string out(chars ? chars : "");
    if (chars) env->ReleaseStringUTFChars(js, chars);
    return out;
}

} // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_lamq_qwen4_LamqEngine_nativeLoadModel(
    JNIEnv* env, jobject /*thiz*/,
    jstring jModelDir, jstring jShaderDir,
    jstring jRouterMode, jstring jBackendMode,
    jint lruMb, jint maxContext)
{
    std::lock_guard<std::mutex> lk(g_model_mu);
    try {
        std::string model_dir   = jstr_to_std(env, jModelDir);
        std::string shader_dir  = jstr_to_std(env, jShaderDir);
        std::string router_mode = jstr_to_std(env, jRouterMode);
        std::string backend     = jstr_to_std(env, jBackendMode);

        lamq::LoadOptions opts;
        opts.router_mode  = router_mode.empty() ? "fast" : router_mode;
        opts.backend_mode = backend.empty() ? "auto" : backend;
        opts.shader_dir   = shader_dir;
        opts.cold_lru_mb  = static_cast<size_t>(lruMb > 0 ? lruMb : 256);
        opts.max_context  = static_cast<uint32_t>(maxContext > 0 ? maxContext : 4096);
        opts.kv_q8        = true;

        auto t0 = std::chrono::steady_clock::now();
        auto model = std::make_unique<lamq::Qwen4Model>();
        model->load(model_dir, opts);
        auto tok = std::make_unique<lamq::Qwen4Tokenizer>();
        if (!tok->load(model_dir)) {
            return env->NewStringUTF("ERR: Failed to load tokenizer.json");
        }
        auto t1 = std::chrono::steady_clock::now();
        double secs = std::chrono::duration<double>(t1 - t0).count();

        std::ostringstream ss;
        ss << "OK|" << model->backend().name() << "|" << std::fixed << std::setprecision(2) << secs << "s";
        g_model = std::move(model);
        g_tok   = std::move(tok);
        g_in_conversation = false;
        g_pending_tail_tok = -1;
        g_history_tokens.clear();
        return env->NewStringUTF(ss.str().c_str());
    } catch (const std::exception& ex) {
        std::string msg = std::string("ERR: ") + ex.what();
        return env->NewStringUTF(msg.c_str());
    }
}

JNIEXPORT jstring JNICALL
Java_com_lamq_qwen4_LamqEngine_nativeGenerate(
    JNIEnv* env, jobject /*thiz*/,
    jstring jPrompt, jint maxTokens, jfloat temperature, jboolean enableThinking,
    jobject callback)
{
    std::lock_guard<std::mutex> lk(g_model_mu);
    if (!g_model || !g_tok) {
        return env->NewStringUTF("ERR: Model not loaded");
    }

    g_stop_flag.store(false);
    try {
        // Guarantee the calling Kotlin IO thread AND all OpenMP workers are pinned to the 4x Cortex-X big cores!
        lamq::Qwen4Model::pin_omp_threads_to_big_cores();
        std::string prompt = jstr_to_std(env, jPrompt);
        auto turn_ids = g_tok->encode_chat_prompt(prompt, enableThinking == JNI_TRUE);
        if (turn_ids.empty()) {
            return env->NewStringUTF("ERR: Empty prompt tokens");
        }

        // Incremental multi-turn KV + GDN state reuse!
        std::vector<int64_t> prompt_ids;
        bool ctx_reset = false;
        if (g_in_conversation) {
            if (g_pending_tail_tok >= 0) {
                prompt_ids.push_back(g_pending_tail_tok);
            }
            if (g_tok->im_end_id() >= 0) {
                prompt_ids.push_back(g_tok->im_end_id());
            }
            auto nl = g_tok->encode("\n");
            prompt_ids.insert(prompt_ids.end(), nl.begin(), nl.end());
            prompt_ids.insert(prompt_ids.end(), turn_ids.begin(), turn_ids.end());

            // Auto-reset cleanly if approaching max_context so KV cache never overflows
            if (g_model->seq_pos() + prompt_ids.size() + 64 >= g_model->max_context()) {
                g_model->reset_state();
                g_history_tokens.clear();
                prompt_ids = std::move(turn_ids);
                ctx_reset = true;
            }
        } else {
            g_model->reset_state();
            g_history_tokens.clear();
            prompt_ids = std::move(turn_ids);
        }
        g_pending_tail_tok = -1;
        g_model->reset_profile();

        jclass cb_cls = callback ? env->GetObjectClass(callback) : nullptr;
        jmethodID on_token_bytes = cb_cls ? env->GetMethodID(cb_cls, "onTokenBytes", "([B)V") : nullptr;

        auto tp0 = std::chrono::steady_clock::now();
        if (!g_stop_flag.load()) {
            g_model->forward_tokens_batch(prompt_ids.data(), static_cast<uint32_t>(prompt_ids.size()));
        }
        auto tp1 = std::chrono::steady_clock::now();
        double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        g_in_conversation = true;
        g_history_tokens.insert(g_history_tokens.end(), prompt_ids.begin(), prompt_ids.end());

        const int remaining_ctx = std::max<int>(1, static_cast<int>(g_model->max_context() - g_model->seq_pos()) - 8);
        const int eff_max_tokens = std::min<int>(maxTokens > 0 ? maxTokens : 2048, remaining_ctx);

        auto td0 = std::chrono::steady_clock::now();
        int generated = 0;
        int spec_accepted = 0;
        std::vector<int64_t> recent_tokens;
        recent_tokens.reserve(static_cast<size_t>(eff_max_tokens));
        std::vector<int64_t> draft, batch_ids;
        std::vector<float> batch_logits;
        lamq::RuntimeState snap;
        const bool use_spec = g_model->supports_cpu_batch();
        const size_t V = g_model->config().vocab_size;

        auto emit_piece = [&](int64_t tid) {
            std::string piece = g_tok->decode_token(tid);
            if (!piece.empty() && on_token_bytes) {
                jbyteArray jarr = env->NewByteArray(static_cast<jsize>(piece.size()));
                if (jarr) {
                    env->SetByteArrayRegion(jarr, 0, static_cast<jsize>(piece.size()),
                                            reinterpret_cast<const jbyte*>(piece.data()));
                    env->CallVoidMethod(callback, on_token_bytes, jarr);
                    env->DeleteLocalRef(jarr);
                }
            }
        };
        auto is_eos = [&](int64_t id) {
            return id == g_model->config().eos_token_id || id == g_tok->im_end_id();
        };

        int64_t next_id = g_model->sample_next_token(temperature, 0.9f, &recent_tokens, 1.12f);
        while (generated < eff_max_tokens && !g_stop_flag.load()) {
            if (is_eos(next_id)) { ++generated; break; }
            emit_piece(next_id);
            g_history_tokens.push_back(next_id);
            recent_tokens.push_back(next_id);
            ++generated;
            if (generated >= eff_max_tokens || g_stop_flag.load()) {
                g_pending_tail_tok = next_id;
                break;
            }

            if (use_spec) {
                lamq::Qwen4Model::propose_ngram_draft(g_history_tokens, draft, std::min(3, eff_max_tokens - generated));
            } else {
                draft.clear();
            }

            if (draft.empty()) {
                g_model->forward_token(next_id);
                next_id = g_model->sample_next_token(temperature, 0.9f, &recent_tokens, 1.12f);
            } else {
                batch_ids.clear();
                batch_ids.push_back(next_id);
                for (int64_t d : draft) batch_ids.push_back(d);
                const uint32_t M = static_cast<uint32_t>(batch_ids.size());
                g_model->forward_tokens_batch(batch_ids.data(), M, &batch_logits, true, &snap);

                int accepted = 0;
                int64_t verified = -1;
                bool hit_eos = false;
                for (size_t k = 0; k < draft.size(); ++k) {
                    bool ok = false;
                    verified = lamq::Qwen4Model::verify_draft_token(
                        batch_logits.data() + k * V, V, draft[k], temperature, 0.9f, &recent_tokens, 1.12f, ok);
                    if (ok) {
                        if (is_eos(verified)) { ++generated; hit_eos = true; break; }
                        ++accepted;
                        ++spec_accepted;
                        emit_piece(verified);
                        g_history_tokens.push_back(verified);
                        recent_tokens.push_back(verified);
                        ++generated;
                        if (generated >= eff_max_tokens || g_stop_flag.load()) break;
                    } else {
                        break;
                    }
                }
                if (hit_eos || generated >= eff_max_tokens || g_stop_flag.load()) {
                    if (accepted < static_cast<int>(draft.size())) {
                        g_model->restore_state(snap);
                        if (accepted > 0) {
                            g_model->forward_tokens_batch(batch_ids.data() + 1, static_cast<uint32_t>(accepted));
                        }
                    }
                    break;
                }

                if (accepted == static_cast<int>(draft.size())) {
                    next_id = lamq::Qwen4Model::sample_from_logits(
                        batch_logits.data() + (M - 1) * V, V, temperature, 0.9f, &recent_tokens, 1.12f);
                } else {
                    g_model->restore_state(snap);
                    if (accepted > 0) {
                        g_model->forward_tokens_batch(batch_ids.data() + 1, static_cast<uint32_t>(accepted));
                    }
                    next_id = verified;
                }
            }
        }
        auto td1 = std::chrono::steady_clock::now();
        double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

        double prefill_tps = prompt_ids.size() / std::max(prefill_ms / 1000.0, 1e-6);
        double decode_tps  = generated / std::max(decode_ms / 1000.0, 1e-6);
        const auto& pr = g_model->profile();
        double inv_t = pr.tokens > 0 ? (1.0 / static_cast<double>(pr.tokens)) : 0.0;
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(1)
           << "Ctx " << g_model->seq_pos() << "/" << g_model->max_context()
           << (ctx_reset ? "(已重置)" : "")
           << " | Pre " << prefill_tps << " | Dec " << decode_tps << " tok/s"
           << (spec_accepted > 0 ? (" (Spec+" + std::to_string(spec_accepted) + ")") : "")
           << " | HC:" << (pr.hc_ms * inv_t) << " GDN:" << (pr.gdn_ms * inv_t)
           << " MoE:" << ((pr.moe_ms - pr.io_ms) * inv_t)
           << " IO:" << (pr.io_ms * inv_t) << " Hd:" << (pr.head_ms * inv_t) << "ms";
        return env->NewStringUTF(ss.str().c_str());
    } catch (const std::exception& ex) {
        std::string msg = std::string("ERR: ") + ex.what();
        return env->NewStringUTF(msg.c_str());
    }
}

JNIEXPORT void JNICALL
Java_com_lamq_qwen4_LamqEngine_nativeStop(JNIEnv* /*env*/, jobject /*thiz*/) {
    g_stop_flag.store(true);
}

JNIEXPORT void JNICALL
Java_com_lamq_qwen4_LamqEngine_nativeResetChat(JNIEnv* /*env*/, jobject /*thiz*/) {
    std::lock_guard<std::mutex> lk(g_model_mu);
    if (g_model) g_model->reset_state();
    g_in_conversation = false;
    g_pending_tail_tok = -1;
    g_history_tokens.clear();
}

JNIEXPORT void JNICALL
Java_com_lamq_qwen4_LamqEngine_nativeUnload(JNIEnv* /*env*/, jobject /*thiz*/) {
    std::lock_guard<std::mutex> lk(g_model_mu);
    g_stop_flag.store(true);
    g_model.reset();
    g_tok.reset();
    g_in_conversation = false;
    g_pending_tail_tok = -1;
    g_history_tokens.clear();
}

} // extern "C"
