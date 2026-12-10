#include "lamq/tokenizer.hpp"
#include "lamq/json.hpp"

#include <algorithm>
#include <climits>

namespace lamq {

namespace {

std::string utf8_from_cp(uint32_t cp) {
    std::string s;
    if (cp <= 0x7F) {
        s.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

std::vector<std::string> split_utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > s.size()) len = 1;
        out.push_back(s.substr(i, len));
        i += len;
    }
    return out;
}

} // namespace

void Qwen4Tokenizer::init_byte_encoder() {
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    uint32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : next_cp++;
        byte_to_unicode_[b] = utf8_from_cp(cp);
        unicode_to_byte_[byte_to_unicode_[b]] = static_cast<uint8_t>(b);
    }
}

bool Qwen4Tokenizer::load(const std::string& model_dir) {
    init_byte_encoder();
    JsonValue tok;
    try {
        tok = JsonParser::parse_file(model_dir + "/tokenizer.json");
    } catch (...) {
        return false;
    }

    const auto& model = tok.at("model");
    const auto& vocab = model.at("vocab").as_object();
    int64_t max_id = 0;
    for (const auto& [k, v] : vocab) {
        int64_t id = v.as_int();
        if (id > max_id) max_id = id;
    }
    if (tok.contains("added_tokens")) {
        for (const auto& at : tok.at("added_tokens").as_array()) {
            int64_t id = at.at("id").as_int();
            if (id > max_id) max_id = id;
        }
    }

    id_to_token_.assign(static_cast<size_t>(max_id + 1), "");
    for (const auto& [k, v] : vocab) {
        int64_t id = v.as_int();
        token_to_id_[k] = id;
        id_to_token_[static_cast<size_t>(id)] = k;
    }

    if (tok.contains("added_tokens")) {
        for (const auto& at : tok.at("added_tokens").as_array()) {
            std::string content = at.at("content").as_string();
            int64_t id = at.at("id").as_int();
            special_tokens_[content] = id;
            token_to_id_[content] = id;
            id_to_token_[static_cast<size_t>(id)] = content;
            if (content == "<|im_start|>") im_start_id_ = id;
            if (content == "<|im_end|>") { im_end_id_ = id; eos_id_ = id; }
        }
    }

    if (model.contains("merges")) {
        int rank = 0;
        for (const auto& m : model.at("merges").as_array()) {
            if (m.is_string()) {
                merge_ranks_[m.as_string()] = rank++;
            } else if (m.is_array() && m.as_array().size() == 2) {
                merge_ranks_[m.as_array()[0].as_string() + " " + m.as_array()[1].as_string()] = rank++;
            }
        }
    }
    return true;
}

std::vector<std::string> Qwen4Tokenizer::bpe(const std::string& piece) const {
    auto word = split_utf8_chars(piece);
    if (word.size() <= 1) return word;

    while (word.size() > 1) {
        int best_rank = INT_MAX;
        size_t best_idx = 0;
        for (size_t i = 0; i + 1 < word.size(); ++i) {
            auto it = merge_ranks_.find(word[i] + " " + word[i + 1]);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_rank == INT_MAX) break;

        std::string merged = word[best_idx] + word[best_idx + 1];
        std::vector<std::string> next;
        next.reserve(word.size() - 1);
        for (size_t i = 0; i < word.size(); ++i) {
            if (i + 1 < word.size() && word[i] == word[best_idx] && word[i + 1] == word[best_idx + 1]) {
                next.push_back(merged);
                ++i;
            } else {
                next.push_back(word[i]);
            }
        }
        word.swap(next);
    }
    return word;
}

std::vector<int64_t> Qwen4Tokenizer::encode(const std::string& text) const {
    std::vector<int64_t> ids;
    // Simple whitespace-preserving chunking + byte-level BPE
    std::string chunk;
    auto flush_chunk = [&]() {
        if (chunk.empty()) return;
        std::string encoded_bytes;
        encoded_bytes.reserve(chunk.size() * 2);
        for (unsigned char b : chunk) encoded_bytes += byte_to_unicode_[b];
        for (const auto& tok : bpe(encoded_bytes)) {
            auto it = token_to_id_.find(tok);
            if (it != token_to_id_.end()) ids.push_back(it->second);
        }
        chunk.clear();
    };

    for (size_t i = 0; i < text.size(); ++i) {
        char c = text[i];
        if ((c == ' ' || c == '\n' || c == '\t') && !chunk.empty()) {
            flush_chunk();
        }
        chunk.push_back(c);
        if (c == '\n') flush_chunk();
    }
    flush_chunk();
    return ids;
}

std::vector<int64_t> Qwen4Tokenizer::encode_chat_prompt(const std::string& user_prompt, bool enable_thinking) const {
    std::vector<int64_t> ids;
    auto push_special = [&](const std::string& s) {
        auto it = special_tokens_.find(s);
        if (it != special_tokens_.end()) ids.push_back(it->second);
    };
    auto append = [&](const std::vector<int64_t>& v) {
        ids.insert(ids.end(), v.begin(), v.end());
    };

    push_special("<|im_start|>");
    append(encode("user\n" + user_prompt));
    push_special("<|im_end|>");
    append(encode("\n"));
    push_special("<|im_start|>");
    append(encode("assistant\n"));
    if (enable_thinking) {
        push_special("<think>");
        append(encode("\n"));
    } else {
        // Official Qwen3/Qwen4 non-thinking template: prefill empty <think>\n\n</think>\n\n
        push_special("<think>");
        append(encode("\n\n"));
        push_special("</think>");
        append(encode("\n\n"));
    }
    return ids;
}

std::string Qwen4Tokenizer::decode_token(int64_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return "";
    const std::string& tok = id_to_token_[static_cast<size_t>(id)];
    if (tok == "<think>")  return "\n【思考】\n";
    if (tok == "</think>") return "\n\n【回答】\n";
    if (special_tokens_.find(tok) != special_tokens_.end()) return "";

    std::string out;
    for (const auto& ch : split_utf8_chars(tok)) {
        auto it = unicode_to_byte_.find(ch);
        if (it != unicode_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out += ch;
        }
    }
    return out;
}

std::string Qwen4Tokenizer::decode(const std::vector<int64_t>& ids) const {
    std::string out;
    for (int64_t id : ids) out += decode_token(id);
    return out;
}

} // namespace lamq
