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
        std::string prompt = jstr_to_std(env, jPrompt);
        g_model->reset_state();
        auto prompt_ids = g_tok->encode_chat_prompt(prompt, enableThinking == JNI_TRUE);
        if (prompt_ids.empty()) {
            return env->NewStringUTF("ERR: Empty prompt tokens");
        }

        jclass cb_cls = callback ? env->GetObjectClass(callback) : nullptr;
        jmethodID on_token_bytes = cb_cls ? env->GetMethodID(cb_cls, "onTokenBytes", "([B)V") : nullptr;

        auto tp0 = std::chrono::steady_clock::now();
        for (int64_t tid : prompt_ids) {
            if (g_stop_flag.load()) break;
            g_model->forward_token(tid);
        }
        auto tp1 = std::chrono::steady_clock::now();
        double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        auto td0 = std::chrono::steady_clock::now();
        int generated = 0;
        for (int step = 0; step < maxTokens; ++step) {
            if (g_stop_flag.load()) break;
            int64_t next_id = g_model->sample_next_token(temperature);
            ++generated;
            if (next_id == g_model->config().eos_token_id || next_id == g_tok->im_end_id()) {
                break;
            }
            std::string piece = g_tok->decode_token(next_id);
            if (!piece.empty() && on_token_bytes) {
                jbyteArray jarr = env->NewByteArray(static_cast<jsize>(piece.size()));
                if (jarr) {
                    env->SetByteArrayRegion(jarr, 0, static_cast<jsize>(piece.size()),
                                            reinterpret_cast<const jbyte*>(piece.data()));
                    env->CallVoidMethod(callback, on_token_bytes, jarr);
                    env->DeleteLocalRef(jarr);
                }
            }
            g_model->forward_token(next_id);
        }
        auto td1 = std::chrono::steady_clock::now();
        double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

        double prefill_tps = prompt_ids.size() / std::max(prefill_ms / 1000.0, 1e-6);
        double decode_tps  = generated / std::max(decode_ms / 1000.0, 1e-6);
        double cold_mb = static_cast<double>(g_model->cold_store().bytes_read_total()) / (1024.0 * 1024.0);
        double ple_mb  = static_cast<double>(g_model->ple_reader().bytes_read_total()) / (1024.0 * 1024.0);

        const auto& pr = g_model->profile();
        double inv_t = pr.tokens > 0 ? (1.0 / static_cast<double>(pr.tokens)) : 0.0;
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(1)
           << "Dec " << decode_tps << " tok/s | "
           << "HC:" << (pr.hc_ms * inv_t) << " GDN:" << (pr.gdn_ms * inv_t)
           << " QSA:" << (pr.qsa_ms * inv_t) << " MoE:" << ((pr.moe_ms - pr.io_ms) * inv_t)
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
Java_com_lamq_qwen4_LamqEngine_nativeUnload(JNIEnv* /*env*/, jobject /*thiz*/) {
    std::lock_guard<std::mutex> lk(g_model_mu);
    g_stop_flag.store(true);
    g_model.reset();
    g_tok.reset();
}

} // extern "C"
