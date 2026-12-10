#include "lamq/storage.hpp"
#include "lamq/backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace lamq {

// ==================== ColdExpertLRUStore ====================

ColdExpertLRUStore::ColdExpertLRUStore(size_t max_bytes) : max_bytes_(max_bytes) {}

ColdExpertLRUStore::~ColdExpertLRUStore() {
    {
        std::lock_guard<std::mutex> lk(pf_mu_);
        pf_stop_ = true;
    }
    pf_cv_.notify_all();
    for (auto& t : pf_threads_) {
        if (t.joinable()) t.join();
    }
}

bool ColdExpertLRUStore::is_cached(int layer_idx, int expert_id) const {
    const Key key = make_key(layer_idx, expert_id);
    std::lock_guard<std::mutex> lk(mu_);
    return cache_.find(key) != cache_.end() || inflight_.count(key) > 0;
}

void ColdExpertLRUStore::start_prefetch_worker() {
    if (!pf_threads_.empty()) return;
    // 2 lightweight A720 workers overlap parallel UFS 4.0 reads + NEON repacks with 4xX compute
    for (int i = 0; i < 2; ++i) {
        pf_threads_.emplace_back([this]() { prefetch_loop(); });
    }
}

void ColdExpertLRUStore::prefetch_async(int layer_idx, const int* expert_ids, size_t count) {
    // Disabled on Android FUSE: background FUSE preads wake MediaProvider on big X-cores and preempt HC/GDN/Hd!
    (void)layer_idx; (void)expert_ids; (void)count;
    return;
    {
        std::lock_guard<std::mutex> lk(pf_mu_);
        if (pf_threads_.empty()) start_prefetch_worker();
        if (pf_queue_.size() > 16) pf_queue_.clear();
        for (size_t i = 0; i < count; ++i) {
            pf_queue_.emplace_back(layer_idx, expert_ids[i]);
        }
    }
    pf_cv_.notify_all();
}

void ColdExpertLRUStore::prefetch_loop() {
#if defined(__ANDROID__)
    // Pin background I/O + repack prefetcher to efficiency cores (lowest-freq 4 cores)
    // so it NEVER contends with the 4 Cortex-X compute cores!
    long ncpus = sysconf(_SC_NPROCESSORS_CONF);
    if (ncpus > 4 && ncpus <= 64) {
        std::vector<std::pair<long, int>> freqs;
        for (int c = 0; c < static_cast<int>(ncpus); ++c) {
            std::ifstream ifs("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq/cpuinfo_max_freq");
            long f = 0;
            if (ifs >> f) freqs.emplace_back(f, c);
        }
        if (freqs.size() >= 4) {
            std::sort(freqs.begin(), freqs.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            cpu_set_t mask;
            CPU_ZERO(&mask);
            for (int i = 0; i < 4; ++i) CPU_SET(freqs[static_cast<size_t>(i)].second, &mask);
            ::sched_setaffinity(0, sizeof(mask), &mask);
        }
    }
#endif
    while (true) {
        std::pair<int, int> job;
        {
            std::unique_lock<std::mutex> lk(pf_mu_);
            pf_cv_.wait(lk, [this]() { return pf_stop_ || !pf_queue_.empty(); });
            if (pf_stop_) return;
            job = pf_queue_.front();
            pf_queue_.pop_front();
        }
        if (!is_cached(job.first, job.second) && has_cold_expert(job.first, job.second)) {
            (void)get(job.first, job.second);
        }
    }
}

void ColdExpertLRUStore::register_layer(
    int layer_idx, const std::string& cold_bin_path, const JsonValue& cold_index_json)
{
    auto ls = std::make_unique<LayerStore>();
    if (!ls->file.open(cold_bin_path)) {
        throw std::runtime_error("Cannot open cold expert bin: " + cold_bin_path);
    }
    for (const auto& [exp_str, entry_val] : cold_index_json.as_object()) {
        int exp_id = std::stoi(exp_str);
        ColdExpertEntry e;
        e.file_offset = static_cast<uint64_t>(entry_val.at("offset").as_int());
        e.nbytes      = static_cast<size_t>(entry_val.at("nbytes").as_int());
        e.gu_fmt      = parse_quant_fmt(entry_val.at("gu_fmt").as_string());
        e.dn_fmt      = parse_quant_fmt(entry_val.at("dn_fmt").as_string());

        size_t pos = 0;
        for (const auto& pval : entry_val.at("parts").as_array()) {
            ColdExpertPart p;
            p.side = pval.at("side").as_string();
            p.name = pval.at("name").as_string();
            std::string dt = pval.at("dtype").as_string();
            if (dt == "uint8") p.dtype = DType::U8;
            else if (dt == "int8") p.dtype = DType::I8;
            else if (dt == "uint32") p.dtype = DType::U32;
            else if (dt == "int32") p.dtype = DType::I32;
            else if (dt == "float16") p.dtype = DType::F16;
            else if (dt == "bfloat16") p.dtype = DType::BF16;
            else if (dt == "float32") p.dtype = DType::F32;
            else p.dtype = parse_dtype(dt);
            for (const auto& d : pval.at("shape").as_array()) p.shape.push_back(d.as_int());
            p.nbytes = static_cast<size_t>(pval.at("nbytes").as_int());
            p.offset_in_blob = pos;
            pos += p.nbytes;
            e.part_map.emplace(p.side + "." + p.name, p);
            e.parts.push_back(std::move(p));
        }
        ls->entries.emplace(exp_id, std::move(e));
    }
    layers_.emplace(layer_idx, std::move(ls));
}

bool ColdExpertLRUStore::has_cold_expert(int layer_idx, int expert_id) const {
    auto it = layers_.find(layer_idx);
    if (it == layers_.end()) return false;
    return it->second->entries.find(expert_id) != it->second->entries.end();
}

std::shared_ptr<const ColdExpertBlob> ColdExpertLRUStore::get(int layer_idx, int expert_id) {
    const Key key = make_key(layer_idx, expert_id);
    std::unique_ptr<uint8_t[]> buf;
    const auto& ls = layers_.at(layer_idx);
    const auto& entry = ls->entries.at(expert_id);
    {
        std::unique_lock<std::mutex> lk(mu_);
        while (true) {
            auto it = cache_.find(key);
            if (it != cache_.end()) {
                lru_list_.splice(lru_list_.begin(), lru_list_, it->second.lru_it);
                ++hits_;
                return it->second.blob;
            }
            if (inflight_.count(key)) {
                inflight_cv_.wait(lk);
                continue;
            }
            inflight_.insert(key);
            break;
        }
        auto fit = free_bufs_.find(entry.nbytes);
        if (fit != free_bufs_.end() && !fit->second.empty()) {
            buf = std::move(fit->second.back());
            fit->second.pop_back();
        }
    }

    auto blob = std::make_shared<ColdExpertBlob>();
    blob->gu_fmt = entry.gu_fmt;
    blob->dn_fmt = entry.dn_fmt;
    blob->entry = &entry;
    blob->raw = buf ? std::move(buf) : std::unique_ptr<uint8_t[]>(new uint8_t[entry.nbytes]);
    blob->raw_size = entry.nbytes;

    bool did_repack = false;
    if (repack_q4_8x4_ && entry.gu_fmt == QuantFmt::Q4_0 && entry.dn_fmt == QuantFmt::Q4_0) {
        auto it_gc = entry.part_map.find("gu.codes");
        auto it_gs = entry.part_map.find("gu.block_scales");
        auto it_dc = entry.part_map.find("dn.codes");
        auto it_ds = entry.part_map.find("dn.block_scales");
        if (it_gc != entry.part_map.end() && it_gs != entry.part_map.end() &&
            it_dc != entry.part_map.end() && it_ds != entry.part_map.end() &&
            it_gs->second.shape.size() == 2 && it_ds->second.shape.size() == 2) {
            uint32_t gu_rows = static_cast<uint32_t>(it_gs->second.shape[0]);
            uint32_t gu_cols = static_cast<uint32_t>(it_gs->second.shape[1]) * 32u;
            uint32_t dn_rows = static_cast<uint32_t>(it_ds->second.shape[0]);
            uint32_t dn_cols = static_cast<uint32_t>(it_ds->second.shape[1]) * 32u;
            size_t gu_8x4_bytes = static_cast<size_t>((gu_rows + 7u) / 8u) * (gu_cols / 32u) * 144u;
            size_t dn_8x4_bytes = static_cast<size_t>((dn_rows + 7u) / 8u) * (dn_cols / 32u) * 144u;
            if (gu_8x4_bytes + dn_8x4_bytes <= entry.nbytes) {
                thread_local std::vector<uint8_t> tmp_read;
                tmp_read.resize(entry.nbytes);
                ls->file.pread_exact(tmp_read.data(), entry.nbytes, entry.file_offset);
                ls->file.advise_dontneed(entry.file_offset, entry.nbytes);
                CpuNeonBackend::repack_q4_0_to_8x4(
                    tmp_read.data() + it_gc->second.offset_in_blob,
                    reinterpret_cast<const uint16_t*>(tmp_read.data() + it_gs->second.offset_in_blob),
                    gu_rows, gu_cols, blob->raw.get(), false);
                CpuNeonBackend::repack_q4_0_to_8x4(
                    tmp_read.data() + it_dc->second.offset_in_blob,
                    reinterpret_cast<const uint16_t*>(tmp_read.data() + it_ds->second.offset_in_blob),
                    dn_rows, dn_cols, blob->raw.get() + gu_8x4_bytes, false);
                blob->gu_q4_8x4 = blob->raw.get();
                blob->dn_q4_8x4 = blob->raw.get() + gu_8x4_bytes;
                did_repack = true;
            }
        }
    }
    if (!did_repack) {
        ls->file.pread_exact(blob->raw.get(), entry.nbytes, entry.file_offset);
        ls->file.advise_dontneed(entry.file_offset, entry.nbytes);
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        ++misses_;
        bytes_read_ += entry.nbytes;
        if (max_bytes_ > 0) {
            auto it = cache_.find(key);
            if (it == cache_.end()) {
                lru_list_.push_front(key);
                cache_.emplace(key, CacheItem{blob, lru_list_.begin()});
                current_bytes_ += entry.nbytes;
                while (current_bytes_ > max_bytes_ && !lru_list_.empty()) {
                    Key victim = lru_list_.back();
                    lru_list_.pop_back();
                    auto vit = cache_.find(victim);
                    if (vit != cache_.end()) {
                        current_bytes_ -= vit->second.blob->raw_size;
                        if (vit->second.blob.use_count() == 1) {
                            auto* mut_blob = const_cast<ColdExpertBlob*>(vit->second.blob.get());
                            auto& pool = free_bufs_[mut_blob->raw_size];
                            if (pool.size() < 16) {
                                pool.push_back(std::move(mut_blob->raw));
                            }
                        }
                        cache_.erase(vit);
                    }
                }
            }
        }
        inflight_.erase(key);
    }
    inflight_cv_.notify_all();
    return blob;
}

// ==================== PLETableReader ====================

PLETableReader::~PLETableReader() { close(); }

void PLETableReader::close() {
#ifdef _WIN32
    if (index_mapped_) { UnmapViewOfFile(index_mapped_); index_mapped_ = nullptr; }
    if (win_idx_map_)  { CloseHandle(win_idx_map_); win_idx_map_ = nullptr; }
    if (win_idx_file_) { CloseHandle(win_idx_file_); win_idx_file_ = nullptr; }
#else
    if (index_mapped_) {
        ::munmap(const_cast<uint8_t*>(index_mapped_), index_size_);
        index_mapped_ = nullptr;
    }
#endif
    index_size_ = 0;
    bucket_ids_ = nullptr;
    block_prefix_ = nullptr;
    data_file_.close();
    shard_files_.clear();
    buckets_.clear();
    is_open_ = false;
}

bool PLETableReader::open(
    const std::string& table_dir,
    const std::unordered_map<std::string, std::vector<float>>& global_luts)
{
    close();
    std::string meta_path = table_dir + "/ple_ngram_meta.json";
    JsonValue meta;
    try {
        meta = JsonParser::parse_file(meta_path);
    } catch (...) {
        return false;
    }

    num_rows_ = static_cast<uint64_t>(meta.at("num_rows").as_int());
    dim_      = static_cast<uint32_t>(meta.at("dim").as_int());

    if (meta.contains("format") && meta.at("format").as_string() == "bf16_sharded") {
        is_bf16_sharded_ = true;
        rows_per_shard_ = static_cast<uint64_t>(meta.at("rows_per_shard").as_int());
        for (const auto& s : meta.at("shards").as_array()) {
            RandomAccessFile f;
            if (!f.open(table_dir + "/" + s.as_string())) {
                close();
                return false;
            }
            shard_files_.push_back(std::move(f));
        }
        is_open_ = true;
        return true;
    }

    is_bf16_sharded_ = false;
    block_rows_ = static_cast<uint32_t>(meta.contains("block_rows") ? meta.at("block_rows").as_int() : 4096);
    n_buckets_  = static_cast<uint32_t>(meta.at("n_buckets").as_int());

    if (!data_file_.open(table_dir + "/ple_ngram.bin")) {
        close();
        return false;
    }

    // mmap ple_ngram_index.bin
    std::string idx_path = table_dir + "/ple_ngram_index.bin";
#ifdef _WIN32
    HANDLE hf = CreateFileA(idx_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) { close(); return false; }
    LARGE_INTEGER li{};
    GetFileSizeEx(hf, &li);
    index_size_ = static_cast<size_t>(li.QuadPart);
    HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) { CloseHandle(hf); close(); return false; }
    void* ptr = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!ptr) { CloseHandle(hm); CloseHandle(hf); close(); return false; }
    win_idx_file_ = hf;
    win_idx_map_ = hm;
    index_mapped_ = static_cast<const uint8_t*>(ptr);
#else
    int fd = ::open(idx_path.c_str(), O_RDONLY);
    if (fd < 0) { close(); return false; }
    struct stat st{};
    ::fstat(fd, &st);
    index_size_ = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, index_size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (ptr == MAP_FAILED) { close(); return false; }
    index_mapped_ = static_cast<const uint8_t*>(ptr);
#endif
    bucket_ids_   = index_mapped_;
    block_prefix_ = reinterpret_cast<const uint32_t*>(index_mapped_ + num_rows_);

    SafetensorsFile meta_st;
    meta_st.open(table_dir + "/ple_ngram_meta.safetensors", true);

    const auto& barr = meta.at("buckets").as_array();
    buckets_.resize(barr.size());
    for (size_t kb = 0; kb < barr.size(); ++kb) {
        const auto& b = barr[kb];
        auto& bi = buckets_[kb];
        std::string fmt_str = b.at("fmt").as_string();
        bi.fmt = parse_quant_fmt(fmt_str);
        bi.row_bytes   = static_cast<uint32_t>(b.contains("row_bytes") ? b.at("row_bytes").as_int() : 0);
        bi.byte_offset = static_cast<uint64_t>(b.contains("byte_offset") ? b.at("byte_offset").as_int() : 0);

        std::string s_key = "b" + std::to_string(kb) + ".s_in";
        std::string m_key = "b" + std::to_string(kb) + ".mean";
        if (meta_st.contains(s_key)) bi.s_in = meta_st.read_f32(s_key);
        if (meta_st.contains(m_key)) bi.mean = meta_st.read_f32(m_key);

        auto lit = global_luts.find(fmt_str);
        if (lit != global_luts.end()) bi.lut = lit->second.data();
    }

    is_open_ = true;
    return true;
}

void PLETableReader::lookup_rows(const int64_t* row_ids, size_t count, float* out_rows) const {
    if (!is_open_) {
        std::memset(out_rows, 0, count * dim_ * sizeof(float));
        return;
    }

    if (is_bf16_sharded_) {
        std::vector<uint16_t> tmp(dim_);
        const size_t row_bytes = static_cast<size_t>(dim_) * 2;
        for (size_t i = 0; i < count; ++i) {
            uint64_t r = static_cast<uint64_t>(row_ids[i]);
            uint64_t shard = r / rows_per_shard_;
            uint64_t local = r % rows_per_shard_;
            shard_files_[shard].pread_exact(tmp.data(), row_bytes, local * row_bytes);
            bytes_read_ += row_bytes;
            float* dst = out_rows + i * dim_;
            for (uint32_t d = 0; d < dim_; ++d) dst[d] = bf16_to_f32(tmp[d]);
        }
        return;
    }

    // Compressed bucketed table (parallelizable across rows via OpenMP)
    #pragma omp parallel for schedule(static) if(count >= 8)
    for (int64_t i = 0; i < static_cast<int64_t>(count); ++i) {
        const uint64_t r = static_cast<uint64_t>(row_ids[i]);
        float* dst = out_rows + static_cast<size_t>(i) * dim_;
        const uint8_t kb = bucket_ids_[r];
        const auto& b = buckets_[kb];

        if (b.fmt == QuantFmt::ZERO) {
            std::memset(dst, 0, dim_ * sizeof(float));
            continue;
        }
        if (b.fmt == QuantFmt::MEAN) {
            std::memcpy(dst, b.mean.data(), dim_ * sizeof(float));
            continue;
        }

        const uint64_t bi = r / block_rows_;
        const uint64_t blk_start = bi * block_rows_;
        uint32_t prev = 0;
        for (uint64_t j = blk_start; j < r; ++j) {
            prev += (bucket_ids_[j] == kb) ? 1u : 0u;
        }
        const uint64_t loc = static_cast<uint64_t>(block_prefix_[bi * n_buckets_ + kb]) + prev;
        const uint64_t off = b.byte_offset + loc * b.row_bytes;

        std::vector<uint8_t> buf(b.row_bytes);
        data_file_.pread_exact(buf.data(), b.row_bytes, off);
        #pragma omp atomic
        bytes_read_ += b.row_bytes;

        if (b.fmt == QuantFmt::FP16) {
            // Stored as little-endian BF16
            const auto* p = reinterpret_cast<const uint16_t*>(buf.data());
            for (uint32_t d = 0; d < dim_; ++d) dst[d] = bf16_to_f32(p[d]);
        } else {
            uint16_t scale_h = 0;
            std::memcpy(&scale_h, buf.data() + (b.row_bytes - 2), 2);
            float scale = fp16_to_f32(scale_h);
            if (is_rtr_fmt(b.fmt)) {
                uint32_t wpr = rtr_wpr(dim_, b.fmt);
                decode_rtr_row(reinterpret_cast<const uint32_t*>(buf.data()), wpr, scale, b.lut, b.fmt, dim_, dst);
            } else if (is_lm_fmt(b.fmt)) {
                decode_lm_row(buf.data(), scale, b.lut, b.fmt, dim_, dst);
            } else {
                std::memset(dst, 0, dim_ * sizeof(float));
                continue;
            }
            // Inverse FWHT + sign multiplication
            fwht_pow2_inplace(dst, dim_);
            if (!b.s_in.empty()) {
                for (uint32_t d = 0; d < dim_; ++d) dst[d] *= b.s_in[d];
            }
        }
    }
}

void PLETableReader::lookup_token_mean(const int64_t* head_row_ids, size_t heads_count, float* out_vec) const {
    std::vector<float> rows(heads_count * dim_);
    lookup_rows(head_row_ids, heads_count, rows.data());
    std::memset(out_vec, 0, dim_ * sizeof(float));
    const float inv = 1.0f / static_cast<float>(heads_count);
    for (size_t h = 0; h < heads_count; ++h) {
        const float* src = rows.data() + h * dim_;
        for (uint32_t d = 0; d < dim_; ++d) out_vec[d] += src[d];
    }
    for (uint32_t d = 0; d < dim_; ++d) out_vec[d] *= inv;
}

// ==================== StreamingEmbedding ====================

bool StreamingEmbedding::open(
    const std::string& model_dir,
    const std::unordered_map<std::string, std::vector<float>>& global_luts)
{
    JsonValue meta = JsonParser::parse_file(model_dir + "/embed_meta.json");
    vocab_size_ = static_cast<uint32_t>(meta.at("shape").as_array().at(0).as_int());
    dim_        = static_cast<uint32_t>(meta.at("shape").as_array().at(1).as_int());
    const auto& barr = meta.at("buckets").as_array();

    std::string st_path = model_dir + "/embed_packed.safetensors";

    // Check 0-RAM dense streaming path
    if (barr.size() == 1 && barr[0].at("fmt").as_string() == "fp16") {
        if (!st_file_.open(st_path, /*map_all=*/false)) return false;
        int kb = static_cast<int>(barr[0].contains("bucket") ? barr[0].at("bucket").as_int() : 0);
        std::string dense_key = "b" + std::to_string(kb) + ".dense";
        if (st_file_.contains(dense_key)) {
            const auto& tm = st_file_.meta(dense_key);
            if (tm.dtype == DType::BF16 || tm.dtype == DType::F16) {
                dense_streaming_ = true;
                dense_dtype_ = tm.dtype;
                dense_base_offset_ = tm.data_offset;
                if (st_file_.contains("row_to_local")) {
                    local_rows_ = st_file_.read_i32("row_to_local");
                } else if (st_file_.contains("b" + std::to_string(kb) + ".rows")) {
                    auto rows = st_file_.read_i32("b" + std::to_string(kb) + ".rows");
                    local_rows_.resize(vocab_size_);
                    for (size_t i = 0; i < rows.size(); ++i) local_rows_[rows[i]] = static_cast<int32_t>(i);
                }
                return true;
            }
        }
    }

    // Fallback: mmap bucketed quantized embedding
    dense_streaming_ = false;
    if (!st_file_.open(st_path, /*map_all=*/true)) return false;
    buckets_.resize(barr.size());
    if (st_file_.contains("row_to_bucket") && st_file_.contains("row_to_local")) {
        row_to_bucket_ = st_file_.read_i32("row_to_bucket");
        row_to_local_  = st_file_.read_i32("row_to_local");
    } else {
        row_to_bucket_.assign(vocab_size_, 0);
        row_to_local_.assign(vocab_size_, 0);
        for (size_t kb = 0; kb < barr.size(); ++kb) {
            int b_id = static_cast<int>(barr[kb].contains("bucket") ? barr[kb].at("bucket").as_int() : kb);
            std::string rkey = "b" + std::to_string(b_id) + ".rows";
            if (st_file_.contains(rkey)) {
                auto rows = st_file_.read_i32(rkey);
                for (size_t loc = 0; loc < rows.size(); ++loc) {
                    int32_t tok = rows[loc];
                    if (tok >= 0 && static_cast<uint32_t>(tok) < vocab_size_) {
                        row_to_bucket_[static_cast<size_t>(tok)] = static_cast<int32_t>(kb);
                        row_to_local_[static_cast<size_t>(tok)]  = static_cast<int32_t>(loc);
                    }
                }
            }
        }
    }
    for (size_t kb = 0; kb < barr.size(); ++kb) {
        int b_id = static_cast<int>(barr[kb].contains("bucket") ? barr[kb].at("bucket").as_int() : kb);
        std::string fmt_str = barr[kb].at("fmt").as_string();
        buckets_[kb].fmt = parse_quant_fmt(fmt_str);
        buckets_[kb].prefix = "b" + std::to_string(b_id) + ".";
        if (st_file_.contains(buckets_[kb].prefix + "s_in")) {
            buckets_[kb].s_in = st_file_.read_f32(buckets_[kb].prefix + "s_in");
        }
        if (st_file_.contains(buckets_[kb].prefix + "scales")) {
            buckets_[kb].scales = st_file_.read_f32(buckets_[kb].prefix + "scales");
        }
        auto it = global_luts.find(fmt_str);
        if (it != global_luts.end()) buckets_[kb].lut = it->second.data();
    }
    return true;
}

void StreamingEmbedding::lookup(int64_t token_id, float* out_f32) const {
    if (token_id < 0 || token_id >= vocab_size_) {
        throw std::runtime_error("Token ID out of vocab range");
    }

    if (dense_streaming_) {
        uint64_t local = local_rows_.empty()
            ? static_cast<uint64_t>(token_id)
            : static_cast<uint64_t>(local_rows_[static_cast<size_t>(token_id)]);
        std::vector<uint16_t> raw(dim_);
        st_file_.raw_file().pread_exact(raw.data(), dim_ * 2, dense_base_offset_ + local * dim_ * 2);
        if (dense_dtype_ == DType::BF16) {
            for (uint32_t d = 0; d < dim_; ++d) out_f32[d] = bf16_to_f32(raw[d]);
        } else {
            for (uint32_t d = 0; d < dim_; ++d) out_f32[d] = fp16_to_f32(raw[d]);
        }
        return;
    }

    int32_t kb = row_to_bucket_[static_cast<size_t>(token_id)];
    int32_t loc = row_to_local_[static_cast<size_t>(token_id)];
    const auto& b = buckets_[static_cast<size_t>(kb)];

    if (b.fmt == QuantFmt::FP16) {
        const auto& tm = st_file_.meta(b.prefix + "dense");
        const auto* ptr = reinterpret_cast<const uint16_t*>(st_file_.data_ptr(b.prefix + "dense")) + static_cast<size_t>(loc) * dim_;
        if (tm.dtype == DType::BF16) {
            for (uint32_t d = 0; d < dim_; ++d) out_f32[d] = bf16_to_f32(ptr[d]);
        } else {
            for (uint32_t d = 0; d < dim_; ++d) out_f32[d] = fp16_to_f32(ptr[d]);
        }
        return;
    }

    const uint8_t* codes = st_file_.data_ptr(b.prefix + "codes");
    float scale = b.scales[static_cast<size_t>(loc)];
    if (is_rtr_fmt(b.fmt)) {
        uint32_t wpr = rtr_wpr(dim_, b.fmt);
        const auto* row_words = reinterpret_cast<const uint32_t*>(codes) + static_cast<size_t>(loc) * wpr;
        decode_rtr_row(row_words, wpr, scale, b.lut, b.fmt, dim_, out_f32);
    } else if (is_lm_fmt(b.fmt)) {
        size_t row_bytes = 0;
        if (b.fmt == QuantFmt::LM8) row_bytes = dim_;
        else if (b.fmt == QuantFmt::LM4) row_bytes = dim_ / 2;
        else if (b.fmt == QuantFmt::LM6) row_bytes = (3 * dim_) / 4;
        else if (b.fmt == QuantFmt::LM5) row_bytes = (5 * dim_) / 8;
        decode_lm_row(codes + static_cast<size_t>(loc) * row_bytes, scale, b.lut, b.fmt, dim_, out_f32);
    }
    fwht_pow2_inplace(out_f32, dim_);
    if (!b.s_in.empty()) {
        for (uint32_t d = 0; d < dim_; ++d) out_f32[d] *= b.s_in[d];
    }
}

} // namespace lamq
