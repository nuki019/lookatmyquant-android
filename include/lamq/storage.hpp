#pragma once

#include "lamq/codecs.hpp"
#include "lamq/json.hpp"
#include "lamq/safetensors.hpp"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace lamq {

struct ColdExpertPart {
    std::string side;  // "gu" or "dn"
    std::string name;  // "codes", "scales", "s_in_bits", "s_out_bits", "block_scales", "outer", "s_blk"
    DType dtype = DType::U8;
    std::vector<int64_t> shape;
    size_t offset_in_blob = 0;
    size_t nbytes = 0;
};

struct ColdExpertEntry {
    uint64_t file_offset = 0;
    size_t nbytes = 0;
    QuantFmt gu_fmt = QuantFmt::UNKNOWN;
    QuantFmt dn_fmt = QuantFmt::UNKNOWN;
    std::vector<ColdExpertPart> parts;
    std::unordered_map<std::string, ColdExpertPart> part_map; // prebuilt once at load time
};

struct ColdExpertBlob {
    QuantFmt gu_fmt = QuantFmt::UNKNOWN;
    QuantFmt dn_fmt = QuantFmt::UNKNOWN;
    const ColdExpertEntry* entry = nullptr;
    std::unique_ptr<uint8_t[]> raw;
    size_t raw_size = 0;
    const uint8_t* gu_q4_8x4 = nullptr;
    const uint8_t* dn_q4_8x4 = nullptr;

    const uint8_t* ptr(const std::string& side, const std::string& name) const {
        if (!entry) return nullptr;
        auto it = entry->part_map.find(side + "." + name);
        if (it == entry->part_map.end()) return nullptr;
        return raw.get() + it->second.offset_in_blob;
    }
    const ColdExpertPart* part(const std::string& side, const std::string& name) const {
        if (!entry) return nullptr;
        auto it = entry->part_map.find(side + "." + name);
        return it == entry->part_map.end() ? nullptr : &it->second;
    }
};

// Shared LRU cache across all 40 layers' cold experts (keyed by (layer_idx << 16) | expert_id)
class ColdExpertLRUStore {
public:
    explicit ColdExpertLRUStore(size_t max_bytes = 256ULL * 1024 * 1024);
    ~ColdExpertLRUStore();

    void register_layer(int layer_idx, const std::string& cold_bin_path, const JsonValue& cold_index_json);
    bool has_cold_expert(int layer_idx, int expert_id) const;
    bool is_cached(int layer_idx, int expert_id) const;
    void prefetch_async(int layer_idx, const int* expert_ids, size_t count);

    // Thread-safe lookup; streams via pread on cache miss and evicts LRU entries above max_bytes
    std::shared_ptr<const ColdExpertBlob> get(int layer_idx, int expert_id);

    uint64_t bytes_read_total() const { return bytes_read_; }
    uint64_t cache_hits() const { return hits_; }
    uint64_t cache_misses() const { return misses_; }
    void reset_stats() { bytes_read_ = 0; hits_ = 0; misses_ = 0; }
    void set_max_bytes(size_t max_bytes) { std::lock_guard<std::mutex> lk(mu_); max_bytes_ = max_bytes; }
    void set_repack_q4_8x4(bool enable) { repack_q4_8x4_ = enable; }

private:
    struct LayerStore {
        RandomAccessFile file;
        std::unordered_map<int, ColdExpertEntry> entries;
    };

    size_t max_bytes_;
    bool repack_q4_8x4_ = false;
    size_t current_bytes_ = 0;
    uint64_t bytes_read_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;

    std::unordered_map<int, std::unique_ptr<LayerStore>> layers_;

    using Key = uint64_t;
    std::list<Key> lru_list_;
    struct CacheItem {
        std::shared_ptr<const ColdExpertBlob> blob;
        std::list<Key>::iterator lru_it;
    };
    std::unordered_map<Key, CacheItem> cache_;
    std::unordered_map<size_t, std::vector<std::unique_ptr<uint8_t[]>>> free_bufs_;
    std::unordered_set<Key> inflight_;
    std::condition_variable inflight_cv_;
    mutable std::mutex mu_;

    // Lightweight background prefetchers pinned to efficiency cores (zero contention with big X-cores!)
    std::mutex pf_mu_;
    std::condition_variable pf_cv_;
    std::deque<std::pair<int, int>> pf_queue_;
    bool pf_stop_ = false;
    std::vector<std::thread> pf_threads_;
    void start_prefetch_worker();
    void prefetch_loop();

    static Key make_key(int layer, int expert) {
        return (static_cast<uint64_t>(layer) << 16) | static_cast<uint64_t>(expert);
    }
};

// Zero-RAM Layer-1 n-gram table reader (supports both compressed bucketed v2 and bf16_sharded)
class PLETableReader {
public:
    PLETableReader() = default;
    ~PLETableReader();

    bool open(const std::string& table_dir,
              const std::unordered_map<std::string, std::vector<float>>& global_luts);
    void close();
    bool is_open() const { return is_open_; }

    uint32_t dim() const { return dim_; }
    uint64_t num_rows() const { return num_rows_; }

    // Lookup `count` n-gram row IDs and average them into out_mean[dim] (or return individual rows)
    void lookup_rows(const int64_t* row_ids, size_t count, float* out_rows) const;
    // Lookup heads_count rows for a single token and return their mean in out_vec[dim]
    void lookup_token_mean(const int64_t* head_row_ids, size_t heads_count, float* out_vec) const;

    uint64_t bytes_read_total() const { return bytes_read_; }

private:
    struct BucketInfo {
        QuantFmt fmt = QuantFmt::UNKNOWN;
        uint32_t row_bytes = 0;
        uint64_t byte_offset = 0;
        std::vector<float> s_in;
        std::vector<float> mean;
        const float* lut = nullptr;
    };

    bool is_open_ = false;
    bool is_bf16_sharded_ = false;
    uint64_t num_rows_ = 0;
    uint32_t dim_ = 0;
    uint32_t block_rows_ = 4096;
    uint32_t n_buckets_ = 0;

    // Mode A: compressed bucketed
    RandomAccessFile data_file_;
    const uint8_t* index_mapped_ = nullptr;
    size_t index_size_ = 0;
#ifdef _WIN32
    void* win_idx_file_ = nullptr;
    void* win_idx_map_ = nullptr;
#endif
    const uint8_t* bucket_ids_ = nullptr;
    const uint32_t* block_prefix_ = nullptr;
    std::vector<BucketInfo> buckets_;

    // Mode B: bf16_sharded
    uint64_t rows_per_shard_ = 0;
    std::vector<RandomAccessFile> shard_files_;

    mutable uint64_t bytes_read_ = 0;
};

// Streaming or bucketed input embedding lookup (0-RAM for dense BF16/F16)
class StreamingEmbedding {
public:
    bool open(const std::string& model_dir,
              const std::unordered_map<std::string, std::vector<float>>& global_luts);
    void lookup(int64_t token_id, float* out_f32) const;
    uint32_t dim() const { return dim_; }
    uint32_t vocab_size() const { return vocab_size_; }

private:
    bool dense_streaming_ = false;
    uint32_t vocab_size_ = 0;
    uint32_t dim_ = 0;
    DType dense_dtype_ = DType::BF16;
    uint64_t dense_base_offset_ = 0;
    std::vector<int32_t> local_rows_; // empty => identity mapping

    SafetensorsFile st_file_;

    // Fallback: bucketed quantized embedding
    struct EmbBucket {
        QuantFmt fmt = QuantFmt::UNKNOWN;
        std::string prefix;
        const float* lut = nullptr;
        std::vector<float> s_in;
        std::vector<float> scales;
    };
    std::vector<int32_t> row_to_bucket_;
    std::vector<int32_t> row_to_local_;
    std::vector<EmbBucket> buckets_;
};

} // namespace lamq
