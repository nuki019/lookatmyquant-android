#include "lamq/safetensors.hpp"
#include "lamq/codecs.hpp"
#include "lamq/json.hpp"

#include <cstring>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <mutex>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace lamq {

DType parse_dtype(const std::string& s) {
    if (s == "U8")   return DType::U8;
    if (s == "I8")   return DType::I8;
    if (s == "U16")  return DType::U16;
    if (s == "I16")  return DType::I16;
    if (s == "U32")  return DType::U32;
    if (s == "I32")  return DType::I32;
    if (s == "U64")  return DType::U64;
    if (s == "I64")  return DType::I64;
    if (s == "F16")  return DType::F16;
    if (s == "BF16") return DType::BF16;
    if (s == "F32")  return DType::F32;
    return DType::UNKNOWN;
}

size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::U8:  case DType::I8:  return 1;
        case DType::U16: case DType::I16: case DType::F16: case DType::BF16: return 2;
        case DType::U32: case DType::I32: case DType::F32: return 4;
        case DType::U64: case DType::I64: return 8;
        default: return 0;
    }
}

// ---------------- RandomAccessFile ----------------

RandomAccessFile::~RandomAccessFile() { close(); }

RandomAccessFile::RandomAccessFile(RandomAccessFile&& other) noexcept
    : fd_(other.fd_), size_(other.size_) {
    other.fd_ = -1;
    other.size_ = 0;
}

RandomAccessFile& RandomAccessFile::operator=(RandomAccessFile&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = other.fd_;
        size_ = other.size_;
        other.fd_ = -1;
        other.size_ = 0;
    }
    return *this;
}

bool RandomAccessFile::open(const std::string& path) {
    close();
#ifdef _WIN32
    fd_ = _open(path.c_str(), _O_RDONLY | _O_BINARY);
    if (fd_ < 0) return false;
    __int64 sz = _filelengthi64(fd_);
    if (sz < 0) { close(); return false; }
    size_ = static_cast<uint64_t>(sz);
    return true;
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return false;
    struct stat st{};
    if (::fstat(fd_, &st) != 0) { close(); return false; }
    size_ = static_cast<uint64_t>(st.st_size);
    return true;
#endif
}

void RandomAccessFile::close() {
    if (fd_ >= 0) {
#ifdef _WIN32
        _close(fd_);
#else
        ::close(fd_);
#endif
        fd_ = -1;
        size_ = 0;
    }
}

bool RandomAccessFile::is_open() const { return fd_ >= 0; }

void RandomAccessFile::pread_exact(void* dst, size_t nbytes, uint64_t offset) const {
    if (fd_ < 0) throw std::runtime_error("RandomAccessFile not open");
    if (offset + nbytes > size_) {
        throw std::runtime_error("pread_exact out of range");
    }
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
#ifdef _WIN32
    static std::mutex win_io_mu;
    std::lock_guard<std::mutex> lk(win_io_mu);
    if (_lseeki64(fd_, static_cast<__int64>(offset), SEEK_SET) < 0) {
        throw std::runtime_error("_lseeki64 failed");
    }
    while (done < nbytes) {
        unsigned int chunk = static_cast<unsigned int>(std::min<size_t>(nbytes - done, 1u << 30));
        int r = _read(fd_, out + done, chunk);
        if (r <= 0) throw std::runtime_error("Short read on Windows file");
        done += static_cast<size_t>(r);
    }
#else
    while (done < nbytes) {
        ssize_t r = ::pread(fd_, out + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r <= 0) throw std::runtime_error("Short pread on POSIX file");
        done += static_cast<size_t>(r);
    }
#endif
}

void RandomAccessFile::advise_dontneed(uint64_t offset, size_t nbytes) const {
#if !defined(_WIN32) && defined(POSIX_FADV_DONTNEED)
    if (fd_ >= 0 && nbytes > 0) {
        ::posix_fadvise(fd_, static_cast<off_t>(offset), static_cast<off_t>(nbytes), POSIX_FADV_DONTNEED);
    }
#else
    (void)offset; (void)nbytes;
#endif
}

// ---------------- SafetensorsFile ----------------

SafetensorsFile::~SafetensorsFile() { close(); }

SafetensorsFile::SafetensorsFile(SafetensorsFile&& other) noexcept
    : path_(std::move(other.path_)),
      file_(std::move(other.file_)),
      mapped_(other.mapped_),
      mapped_size_(other.mapped_size_),
#ifdef _WIN32
      win_file_(other.win_file_),
      win_mapping_(other.win_mapping_),
#endif
      tensors_(std::move(other.tensors_)) {
    other.mapped_ = nullptr;
    other.mapped_size_ = 0;
#ifdef _WIN32
    other.win_file_ = nullptr;
    other.win_mapping_ = nullptr;
#endif
}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        file_ = std::move(other.file_);
        mapped_ = other.mapped_;
        mapped_size_ = other.mapped_size_;
#ifdef _WIN32
        win_file_ = other.win_file_;
        win_mapping_ = other.win_mapping_;
        other.win_file_ = nullptr;
        other.win_mapping_ = nullptr;
#endif
        tensors_ = std::move(other.tensors_);
        other.mapped_ = nullptr;
        other.mapped_size_ = 0;
    }
    return *this;
}

void SafetensorsFile::close() {
#ifdef _WIN32
    if (mapped_) { UnmapViewOfFile(mapped_); mapped_ = nullptr; }
    if (win_mapping_) { CloseHandle(win_mapping_); win_mapping_ = nullptr; }
    if (win_file_) { CloseHandle(win_file_); win_file_ = nullptr; }
#else
    if (mapped_) {
        ::munmap(const_cast<uint8_t*>(mapped_), mapped_size_);
        mapped_ = nullptr;
    }
#endif
    mapped_size_ = 0;
    file_.close();
    tensors_.clear();
}

bool SafetensorsFile::open(const std::string& path, bool map_all) {
    close();
    path_ = path;
    if (!file_.open(path)) return false;
    if (file_.size() < 8) { close(); return false; }

    uint64_t header_len = 0;
    file_.pread_exact(&header_len, 8, 0);
    uint64_t data_start = 8 + header_len;
    if (header_len > 200'000'000ULL || data_start > file_.size()) {
        close();
        throw std::runtime_error("Invalid safetensors header length in " + path);
    }

    std::string header_str(static_cast<size_t>(header_len), '\0');
    file_.pread_exact(header_str.data(), static_cast<size_t>(header_len), 8);
    JsonValue header = JsonParser::parse(header_str);

    for (const auto& [key, val] : header.as_object()) {
        if (key == "__metadata__") continue;
        TensorMeta tm;
        tm.name = key;
        tm.dtype = parse_dtype(val.at("dtype").as_string());
        for (const auto& d : val.at("shape").as_array()) {
            tm.shape.push_back(d.as_int());
        }
        const auto& offs = val.at("data_offsets").as_array();
        uint64_t s = static_cast<uint64_t>(offs.at(0).as_int());
        uint64_t e = static_cast<uint64_t>(offs.at(1).as_int());
        tm.data_offset = data_start + s;
        tm.nbytes = e - s;
        tensors_.emplace(key, std::move(tm));
    }

    if (map_all && file_.size() > 0) {
        mapped_size_ = static_cast<size_t>(file_.size());
#ifdef _WIN32
        HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) { close(); return false; }
        HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hm) { CloseHandle(hf); close(); return false; }
        void* ptr = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        if (!ptr) { CloseHandle(hm); CloseHandle(hf); close(); return false; }
        win_file_ = hf;
        win_mapping_ = hm;
        mapped_ = static_cast<const uint8_t*>(ptr);
#else
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { close(); return false; }
        void* ptr = ::mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (ptr == MAP_FAILED) { close(); return false; }
        mapped_ = static_cast<const uint8_t*>(ptr);
#endif
    }
    return true;
}

const uint8_t* SafetensorsFile::data_ptr(const std::string& name) const {
    if (!mapped_) throw std::runtime_error("SafetensorsFile not memory-mapped: " + path_);
    const auto& tm = tensors_.at(name);
    return mapped_ + tm.data_offset;
}

std::vector<uint8_t> SafetensorsFile::read_bytes(const std::string& name) const {
    const auto& tm = tensors_.at(name);
    std::vector<uint8_t> buf(static_cast<size_t>(tm.nbytes));
    if (mapped_) {
        std::memcpy(buf.data(), mapped_ + tm.data_offset, buf.size());
    } else {
        file_.pread_exact(buf.data(), buf.size(), tm.data_offset);
    }
    return buf;
}

std::vector<float> SafetensorsFile::read_f32(const std::string& name) const {
    const auto& tm = tensors_.at(name);
    const size_t n = static_cast<size_t>(tm.numel());
    std::vector<float> out(n);
    std::vector<uint8_t> raw_storage;
    const uint8_t* src = nullptr;
    if (mapped_) {
        src = mapped_ + tm.data_offset;
    } else {
        raw_storage = read_bytes(name);
        src = raw_storage.data();
    }

    if (tm.dtype == DType::F32) {
        std::memcpy(out.data(), src, n * sizeof(float));
    } else if (tm.dtype == DType::F16) {
        const auto* p = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = fp16_to_f32(p[i]);
    } else if (tm.dtype == DType::BF16) {
        const auto* p = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
    } else if (tm.dtype == DType::I8) {
        const auto* p = reinterpret_cast<const int8_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
    } else if (tm.dtype == DType::U8) {
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(src[i]);
    } else {
        throw std::runtime_error("Unsupported float dtype for tensor: " + name);
    }
    return out;
}

std::vector<int32_t> SafetensorsFile::read_i32(const std::string& name) const {
    const auto& tm = tensors_.at(name);
    const size_t n = static_cast<size_t>(tm.numel());
    auto raw = read_bytes(name);
    std::vector<int32_t> out(n);
    if (tm.dtype == DType::I32) {
        std::memcpy(out.data(), raw.data(), n * sizeof(int32_t));
    } else if (tm.dtype == DType::I64) {
        const auto* p = reinterpret_cast<const int64_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(p[i]);
    } else if (tm.dtype == DType::U8) {
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(raw[i]);
    } else {
        throw std::runtime_error("Unsupported i32 conversion for tensor: " + name);
    }
    return out;
}

std::vector<int64_t> SafetensorsFile::read_i64(const std::string& name) const {
    const auto& tm = tensors_.at(name);
    const size_t n = static_cast<size_t>(tm.numel());
    auto raw = read_bytes(name);
    std::vector<int64_t> out(n);
    if (tm.dtype == DType::I64) {
        std::memcpy(out.data(), raw.data(), n * sizeof(int64_t));
    } else if (tm.dtype == DType::I32) {
        const auto* p = reinterpret_cast<const int32_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(p[i]);
    } else {
        throw std::runtime_error("Unsupported i64 conversion for tensor: " + name);
    }
    return out;
}

std::vector<uint8_t> SafetensorsFile::read_u8(const std::string& name) const {
    return read_bytes(name);
}

} // namespace lamq
