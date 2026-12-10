#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace lamq {

enum class DType : uint8_t {
    U8, I8, U16, I16, U32, I32, U64, I64, F16, BF16, F32, UNKNOWN
};

DType parse_dtype(const std::string& s);
size_t dtype_size(DType dt);

struct TensorMeta {
    std::string name;
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
    uint64_t data_offset = 0; // Absolute byte offset in file
    uint64_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

// Cross-platform pread helper (POSIX pread on Android/Linux/macOS, fallback on Windows)
class RandomAccessFile {
public:
    RandomAccessFile() = default;
    ~RandomAccessFile();
    RandomAccessFile(const RandomAccessFile&) = delete;
    RandomAccessFile& operator=(const RandomAccessFile&) = delete;
    RandomAccessFile(RandomAccessFile&& other) noexcept;
    RandomAccessFile& operator=(RandomAccessFile&& other) noexcept;

    bool open(const std::string& path);
    void close();
    bool is_open() const;
    uint64_t size() const { return size_; }

    // Thread-safe exact positional read
    void pread_exact(void* dst, size_t nbytes, uint64_t offset) const;
    // Drop OS page cache for a range we already copied into our own LRU (prevents double-caching & hot-mmap eviction!)
    void advise_dontneed(uint64_t offset, size_t nbytes) const;

private:
    int fd_ = -1;
    uint64_t size_ = 0;
};

// Zero-copy mmap Safetensors file reader
class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile();
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;
    SafetensorsFile(SafetensorsFile&& other) noexcept;
    SafetensorsFile& operator=(SafetensorsFile&& other) noexcept;

    // If map_all == false, only parses header and keeps RandomAccessFile for streaming pread.
    bool open(const std::string& path, bool map_all = true);
    void close();
    bool is_open() const { return !tensors_.empty() || file_.is_open(); }

    bool contains(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }
    const TensorMeta& meta(const std::string& name) const {
        return tensors_.at(name);
    }
    const std::unordered_map<std::string, TensorMeta>& all_tensors() const {
        return tensors_;
    }

    // Zero-copy pointer (valid when map_all == true)
    const uint8_t* data_ptr(const std::string& name) const;

    // Copy tensor bytes (works for both mmap and streaming modes)
    std::vector<uint8_t> read_bytes(const std::string& name) const;

    // Convenience: decode F32 / F16 / BF16 tensor to float32 vector
    std::vector<float> read_f32(const std::string& name) const;
    std::vector<int32_t> read_i32(const std::string& name) const;
    std::vector<int64_t> read_i64(const std::string& name) const;
    std::vector<uint8_t> read_u8(const std::string& name) const;

    const RandomAccessFile& raw_file() const { return file_; }

private:
    std::string path_;
    RandomAccessFile file_;
    const uint8_t* mapped_ = nullptr;
    size_t mapped_size_ = 0;
#ifdef _WIN32
    void* win_file_ = nullptr;
    void* win_mapping_ = nullptr;
#endif
    std::unordered_map<std::string, TensorMeta> tensors_;
};

} // namespace lamq
