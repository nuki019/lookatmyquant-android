#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace lamq {

// Minimal byte-level BPE tokenizer loader for HuggingFace Qwen4 tokenizer.json
class Qwen4Tokenizer {
public:
    bool load(const std::string& model_dir);
    bool is_loaded() const { return !id_to_token_.empty(); }

    std::vector<int64_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int64_t>& ids) const;
    std::string decode_token(int64_t id) const;

    // Formats a single user prompt with Qwen4 chatml template
    std::vector<int64_t> encode_chat_prompt(const std::string& user_prompt, bool enable_thinking = false) const;

    int64_t eos_id() const { return eos_id_; }
    int64_t im_end_id() const { return im_end_id_; }

private:
    std::unordered_map<std::string, int64_t> token_to_id_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int> merge_ranks_;
    std::unordered_map<std::string, int64_t> special_tokens_;

    // GPT-2 / Qwen byte-level unicode bijection
    std::string byte_to_unicode_[256];
    std::unordered_map<std::string, uint8_t> unicode_to_byte_;

    int64_t eos_id_ = 248044;
    int64_t im_start_id_ = -1;
    int64_t im_end_id_ = -1;

    void init_byte_encoder();
    std::vector<std::string> bpe(const std::string& piece) const;
};

} // namespace lamq
