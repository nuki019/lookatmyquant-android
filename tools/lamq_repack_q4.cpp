#include "lamq/backend.hpp"
#include "lamq/codecs.hpp"
#include "lamq/json.hpp"
#include "lamq/safetensors.hpp"
#include "lamq/storage.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace lamq;

namespace {

std::string pad2(int i) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "%02d", i);
    return std::string(buf);
}

struct TensorOut {
    std::string name;
    std::string dtype; // "U8", "F16", "I32"
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

void write_safetensors(const std::string& path, const std::vector<TensorOut>& tensors) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        uint64_t end = offset + t.data.size();
        if (i > 0) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << t.shape[d];
        }
        hdr << "],\"data_offsets\":[" << offset << "," << end << "]}";
        offset = end;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while ((hstr.size() % 8) != 0) hstr.push_back(' ');
    uint64_t hlen = hstr.size();

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot open for write: " + path);
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& t : tensors) {
        if (!t.data.empty()) {
            ofs.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
        }
    }
    if (!ofs) throw std::runtime_error("Write failed: " + path);
}

// Decode any LAMQ PackedMatrixView into spatial-domain float32[rows, cols],
// unrotating s_in / s_blk / s_out and fusing row_scale & LoRA!
void decode_to_spatial_f32(const PackedMatrixView& W, std::vector<float>& out) {
    const uint32_t R = W.rows;
    const uint32_t C = W.cols;
    out.resize(static_cast<size_t>(R) * C);

    // 1. Decode quantized weights row-by-row in parallel + unrotate input (s_in / s_blk)
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < static_cast<int64_t>(R); ++r) {
        float* row = out.data() + static_cast<size_t>(r) * C;
        if (W.fmt == QuantFmt::FP16) {
            const uint16_t* src = W.dense_u16 + static_cast<size_t>(r) * C;
            if (W.dense_dtype == DType::BF16) {
                for (uint32_t c = 0; c < C; ++c) row[c] = bf16_to_f32(src[c]);
            } else {
                for (uint32_t c = 0; c < C; ++c) row[c] = fp16_to_f32(src[c]);
            }
        } else if (is_rtr_fmt(W.fmt)) {
            uint32_t wpr = rtr_wpr(C, W.fmt);
            const auto* rw = reinterpret_cast<const uint32_t*>(W.codes) + static_cast<size_t>(r) * wpr;
            float sc = W.scales_f32 ? W.scales_f32[r] : fp16_to_f32(W.scales_f16[r]);
            decode_rtr_row(rw, wpr, sc, W.lut, W.fmt, C, row);
        } else if (is_lm_fmt(W.fmt)) {
            size_t stride = (W.fmt == QuantFmt::LM8) ? C
                          : (W.fmt == QuantFmt::LM6) ? ((3 * C) / 4)
                          : (W.fmt == QuantFmt::LM5) ? ((5 * C) / 8)
                          : (C / 2);
            const uint8_t* rb = W.codes + static_cast<size_t>(r) * stride;
            float sc = W.scales_f32 ? W.scales_f32[r] : fp16_to_f32(W.scales_f16[r]);
            decode_lm_row(rb, sc, W.lut, W.fmt, C, row);
        } else if (W.fmt == QuantFmt::NVFP4R) {
            const auto& e2m1 = e2m1_table();
            const auto& e4m3 = e4m3_table();
            uint32_t n_blocks = C / 16;
            const uint8_t* rc = W.codes + static_cast<size_t>(r) * (C / 2);
            const uint8_t* rs = W.block_scales + static_cast<size_t>(r) * n_blocks;
            for (uint32_t blk = 0; blk < n_blocks; ++blk) {
                float bs = e4m3[rs[blk]] * W.outer;
                const uint8_t* cp = rc + blk * 8;
                float* dp = row + blk * 16;
                for (int i = 0; i < 8; ++i) {
                    uint8_t b = cp[i];
                    dp[2 * i]     = e2m1[b & 0xFu] * bs;
                    dp[2 * i + 1] = e2m1[(b >> 4) & 0xFu] * bs;
                }
            }
            if (W.s_blk) {
                for (uint32_t base = 0; base < C; base += 16) {
                    fwht_pow2_inplace(row + base, 16);
                    for (int i = 0; i < 16; ++i) row[base + i] *= W.s_blk[i];
                }
            }
        } else if (W.fmt == QuantFmt::Q4_0) {
            decode_q4_0_row(W.codes + static_cast<size_t>(r) * (C / 2),
                            W.scales_f16 + static_cast<size_t>(r) * (C / 32), C, row);
        } else {
            throw std::runtime_error("Unsupported fmt in decode_to_spatial_f32");
        }

        // Unrotate input s_in (H_C is symmetric orthogonal: (W_q * H_C * diag(s_in)) = (H_C * W_q^T)^T * diag(s_in))
        if (W.s_in && W.fmt != QuantFmt::NVFP4R) {
            fwht_pow2_inplace(row, C);
            for (uint32_t c = 0; c < C; ++c) row[c] *= W.s_in[c];
        }
    }

    // 2. Unrotate output s_out column-wise (diag(s_out) * H_R * W)
    if (W.s_out && W.fmt != QuantFmt::NVFP4R) {
        #pragma omp parallel for schedule(static)
        for (int64_t c = 0; c < static_cast<int64_t>(C); ++c) {
            std::vector<float> col(R);
            for (uint32_t r = 0; r < R; ++r) col[r] = out[static_cast<size_t>(r) * C + static_cast<size_t>(c)];
            fwht_pow2_inplace(col.data(), R);
            for (uint32_t r = 0; r < R; ++r) out[static_cast<size_t>(r) * C + static_cast<size_t>(c)] = col[r] * W.s_out[r];
        }
    }

    // 3. Fuse Stage-4 row_scale & LoRA (B @ A)
    if (W.row_scale || (W.lora_rank > 0 && W.lora_A && W.lora_B)) {
        #pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < static_cast<int64_t>(R); ++r) {
            float* row = out.data() + static_cast<size_t>(r) * C;
            if (W.row_scale) {
                float rs = W.row_scale[r];
                for (uint32_t c = 0; c < C; ++c) row[c] *= rs;
            }
            if (W.lora_rank > 0 && W.lora_A && W.lora_B) {
                const float* br = W.lora_B + static_cast<size_t>(r) * W.lora_rank;
                for (uint32_t k = 0; k < W.lora_rank; ++k) {
                    float bval = br[k];
                    const float* ak = W.lora_A + static_cast<size_t>(k) * C;
                    for (uint32_t c = 0; c < C; ++c) row[c] += bval * ak[c];
                }
            }
        }
    }
}

void quantize_matrix_q4_0(const std::vector<float>& W, uint32_t R, uint32_t C,
                          std::vector<uint8_t>& out_codes, std::vector<uint8_t>& out_scales) {
    out_codes.resize(static_cast<size_t>(R) * (C / 2));
    out_scales.resize(static_cast<size_t>(R) * (C / 32) * sizeof(uint16_t));
    auto* sc16 = reinterpret_cast<uint16_t*>(out_scales.data());
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < static_cast<int64_t>(R); ++r) {
        quantize_row_q4_0(W.data() + static_cast<size_t>(r) * C, C,
                          out_codes.data() + static_cast<size_t>(r) * (C / 2),
                          sc16 + static_cast<size_t>(r) * (C / 32));
    }
}

double verify_cosine(const PackedMatrixView& orig, const std::vector<uint8_t>& q_codes,
                     const std::vector<uint8_t>& q_scales) {
    CpuNeonBackend cpu;
    std::vector<float> x(orig.cols), y_orig(orig.rows), y_q4(orig.rows);
    for (uint32_t i = 0; i < orig.cols; ++i) x[i] = std::sin(static_cast<float>(i) * 0.137f) * 0.5f;
    cpu.packed_gemv(orig, x.data(), y_orig.data());

    PackedMatrixView qv{};
    qv.fmt = QuantFmt::Q4_0; qv.rows = orig.rows; qv.cols = orig.cols;
    qv.codes = q_codes.data();
    qv.scales_f16 = reinterpret_cast<const uint16_t*>(q_scales.data());
    cpu.packed_gemv(qv, x.data(), y_q4.data());

    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (uint32_t r = 0; r < orig.rows; ++r) {
        dot += static_cast<double>(y_orig[r]) * y_q4[r];
        n0  += static_cast<double>(y_orig[r]) * y_orig[r];
        n1  += static_cast<double>(y_q4[r])   * y_q4[r];
    }
    return dot / (std::sqrt(n0 * n1) + 1e-12);
}

size_t format_row_stride(QuantFmt fmt, uint32_t cols) {
    if (is_rtr_fmt(fmt)) return static_cast<size_t>(rtr_wpr(cols, fmt)) * sizeof(uint32_t);
    if (fmt == QuantFmt::LM8) return cols;
    if (fmt == QuantFmt::LM4 || fmt == QuantFmt::NVFP4R || fmt == QuantFmt::Q4_0) return cols / 2;
    if (fmt == QuantFmt::LM6) return (3 * cols) / 4;
    if (fmt == QuantFmt::LM5) return (5 * cols) / 8;
    if (fmt == QuantFmt::FP16) return cols * 2;
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: lamq-repack-q4 <src_model_dir> <dst_q4_dir>\n";
        return 1;
    }
    const std::string src_dir = argv[1];
    const std::string dst_dir = argv[2];
    fs::create_directories(dst_dir);

    auto t_start = std::chrono::steady_clock::now();

    // 1. Copy / hard-link unchanged metadata & tables
    const std::vector<std::string> passthrough = {
        "config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
        "luts.safetensors", "steering.safetensors",
        "embed_packed.safetensors", "embed_meta.json",
        "ple_ngram_meta.json", "ple_ngram_meta.safetensors",
        "ple_ngram_index.bin", "ple_ngram.bin"
    };
    for (const auto& f : passthrough) {
        fs::path sp = fs::path(src_dir) / f;
        fs::path dp = fs::path(dst_dir) / f;
        if (!fs::exists(sp)) continue;
        if (fs::exists(dp)) fs::remove(dp);
        std::error_code ec;
        fs::create_hard_link(sp, dp, ec);
        if (ec) {
            fs::copy_file(sp, dp, fs::copy_options::overwrite_existing);
        }
    }
    std::cout << "[repack] Linked/copied static tables & configs.\n";

    // 2. Load global LUTs & steering
    std::unordered_map<std::string, std::vector<float>> global_luts;
    SafetensorsFile luts_st;
    if (!luts_st.open(src_dir + "/luts.safetensors", true)) throw std::runtime_error("Cannot open luts.safetensors");
    for (const auto& [k, _] : luts_st.all_tensors()) global_luts[k] = luts_st.read_f32(k);

    SafetensorsFile steering_st;
    if (!steering_st.open(src_dir + "/steering.safetensors", true)) throw std::runtime_error("Cannot open steering.safetensors");

    JsonValue cfg = JsonParser::parse_file(src_dir + "/config.json");
    const auto& tc = cfg.contains("text_config") ? cfg.at("text_config") : cfg;
    const uint32_t num_layers = static_cast<uint32_t>(tc.at("num_hidden_layers").as_int());
    const uint32_t H = static_cast<uint32_t>(tc.at("hidden_size").as_int());
    const uint32_t I = static_cast<uint32_t>(tc.at("moe_intermediate_size").as_int());
    const uint32_t E = static_cast<uint32_t>(tc.at("num_experts").as_int());

    // 3. Repack all 40 layers
    for (uint32_t li = 0; li < num_layers; ++li) {
        auto tl0 = std::chrono::steady_clock::now();
        std::string idx2 = pad2(static_cast<int>(li));
        JsonValue meta = JsonParser::parse_file(src_dir + "/layer_" + idx2 + "_meta.json");
        SafetensorsFile st;
        if (!st.open(src_dir + "/layer_" + idx2 + "_packed.safetensors", true)) {
            throw std::runtime_error("Cannot open layer_" + idx2 + "_packed.safetensors");
        }

        std::vector<TensorOut> out_tensors;
        std::ostringstream meta_json;
        meta_json << "{\n  \"layer_idx\": " << li << ",\n  \"is_split\": "
                  << (meta.contains("is_split") && meta.at("is_split").as_bool(false) ? "true" : "false")
                  << ",\n  \"linears\": {\n";

        // 3a. Dense linears (HC, GDN/QSA, Shared Expert, PLE)
        const auto& lins = meta.at("linears").as_object();
        size_t lin_i = 0;
        for (const auto& [sub, lmeta] : lins) {
            std::string pfx = "lin." + sub + ".";
            std::string fstr = lmeta.at("fmt").as_string();
            QuantFmt fmt = parse_quant_fmt(fstr);
            uint32_t R = static_cast<uint32_t>(lmeta.at("shape").as_array().at(0).as_int());
            uint32_t C = static_cast<uint32_t>(lmeta.at("shape").as_array().at(1).as_int());

            PackedMatrixView W{};
            W.fmt = fmt; W.rows = R; W.cols = C;
            std::vector<float> sc_o, sin_o, sout_o, sblk_o, lut_o, rs_o, la_o, lb_o;
            if (fmt == QuantFmt::FP16) {
                W.dense_u16 = reinterpret_cast<const uint16_t*>(st.data_ptr(pfx + "dense"));
                W.dense_dtype = st.meta(pfx + "dense").dtype;
            } else if (fmt == QuantFmt::NVFP4R) {
                W.codes = st.data_ptr(pfx + "codes");
                W.block_scales = st.data_ptr(pfx + "block_scales");
                auto ov = st.read_f32(pfx + "outer");
                W.outer = ov.empty() ? 1.0f : ov[0];
                if (st.contains(pfx + "s_blk")) { sblk_o = st.read_f32(pfx + "s_blk"); W.s_blk = sblk_o.data(); }
            } else {
                W.codes = st.data_ptr(pfx + "codes");
                sc_o = st.read_f32(pfx + "scales"); W.scales_f32 = sc_o.data();
                if (st.contains(pfx + "s_in"))  { sin_o  = st.read_f32(pfx + "s_in");  W.s_in  = sin_o.data(); }
                if (st.contains(pfx + "s_out")) { sout_o = st.read_f32(pfx + "s_out"); W.s_out = sout_o.data(); }
                if (st.contains(pfx + "lut")) { lut_o = st.read_f32(pfx + "lut"); W.lut = lut_o.data(); }
                else if (global_luts.count(fstr)) W.lut = global_luts.at(fstr).data();
            }
            std::string rs_key = "stage4_row_scale." + std::to_string(li) + "." + sub;
            if (steering_st.contains(rs_key)) { rs_o = steering_st.read_f32(rs_key); W.row_scale = rs_o.data(); }
            std::string la_key = "lora." + std::to_string(li) + "." + sub + ".A";
            std::string lb_key = "lora." + std::to_string(li) + "." + sub + ".B";
            if (steering_st.contains(la_key) && steering_st.contains(lb_key)) {
                la_o = steering_st.read_f32(la_key);
                lb_o = steering_st.read_f32(lb_key);
                W.lora_rank = static_cast<uint32_t>(steering_st.meta(la_key).shape.at(0));
                W.lora_A = la_o.data(); W.lora_B = lb_o.data();
            }

            std::vector<float> spatial;
            decode_to_spatial_f32(W, spatial);
            std::vector<uint8_t> qc, qs;
            quantize_matrix_q4_0(spatial, R, C, qc, qs);

            if (li == 0 && lin_i < 3) {
                double cos = verify_cosine(W, qc, qs);
                std::cout << "  [verify] L0." << sub << " (" << fstr << "->q4_0) cos=" << std::fixed << std::setprecision(5) << cos << "\n";
                if (cos < 0.98) throw std::runtime_error("Cosine parity too low on L0." + sub);
            }

            out_tensors.push_back({pfx + "codes", "U8", {R, C / 2}, std::move(qc)});
            out_tensors.push_back({pfx + "block_scales", "F16", {R, C / 32}, std::move(qs)});

            if (lin_i++ > 0) meta_json << ",\n";
            meta_json << "    \"" << sub << "\": {\"fmt\": \"q4_0\", \"shape\": [" << R << ", " << C
                      << "], \"out_rot\": false, \"fused_adapters\": true}";
        }
        meta_json << "\n  },\n";

        // 3b. Experts (Hot slabs + Cold bin)
        auto exp_gu_s_in = st.read_f32("exp.gu.s_in");
        auto exp_gu_fmt  = st.read_u8("exp.gu.fmt");
        auto exp_dn_fmt  = st.read_u8("exp.dn.fmt");
        auto exp_gu_slot = st.read_i32(st.contains("exp.gu.hot_slot") ? "exp.gu.hot_slot" : "exp.gu.slot");
        auto exp_dn_slot = st.read_i32(st.contains("exp.dn.hot_slot") ? "exp.dn.hot_slot" : "exp.dn.slot");

        // Count hot experts and assign contiguous slots 0..n_hot-1 in the unified q4_0 hot slab
        std::vector<int32_t> new_gu_slot(E, -1), new_dn_slot(E, -1);
        std::vector<uint8_t> new_fmt(E, static_cast<uint8_t>(QuantFmt::Q4_0));
        int32_t n_hot = 0;
        for (uint32_t e = 0; e < E; ++e) {
            if (exp_gu_slot[e] >= 0) {
                new_gu_slot[e] = n_hot;
                new_dn_slot[e] = n_hot;
                ++n_hot;
            }
        }

        const auto& exp_meta = meta.at("experts");
        struct OrigSlab {
            QuantFmt fmt;
            bool out_rot = true;
            const uint8_t* codes = nullptr;
            size_t codes_stride = 0;
            const uint16_t* scales_f16 = nullptr;
            const float* scales_f32 = nullptr;
            const uint8_t* block_scales = nullptr;
            const float* outer = nullptr;
            const float* s_blk = nullptr;
            const uint8_t* s_in_bits = nullptr;
            const uint8_t* s_out_bits = nullptr;
            const float* lut = nullptr;
            std::vector<float> lut_owned;
        };
        std::unordered_map<uint8_t, OrigSlab> gu_slabs, dn_slabs;
        std::unordered_map<uint8_t, bool> gu_or, dn_or;
        std::unordered_map<uint8_t, std::vector<float>> gu_lut_ov, dn_lut_ov;

        auto load_orig_slabs = [&](const std::string& side, const JsonValue& fmts_json, uint32_t R, uint32_t C,
                                   auto& slabs, auto& or_map, auto& lut_ov) {
            for (const auto& [fstr, fmeta] : fmts_json.as_object()) {
                QuantFmt fmt = parse_quant_fmt(fstr);
                uint8_t fid = static_cast<uint8_t>(fmt);
                bool out_rot = fmeta.is_object() && fmeta.contains("out_rot") ? fmeta.at("out_rot").as_bool(true) : true;
                or_map[fid] = (fmt != QuantFmt::NVFP4R) && out_rot;
                std::string lk = (fmeta.is_object() && fmeta.contains("lut_key")) ? fmeta.at("lut_key").as_string() : "";
                std::string pfx = "exp." + side + "." + fstr + ".";
                const float* lptr = nullptr;
                if (!lk.empty() && st.contains(lk)) { lut_ov[fid] = st.read_f32(lk); lptr = lut_ov[fid].data(); }
                else if (!lk.empty() && global_luts.count(lk)) lptr = global_luts.at(lk).data();
                else if (st.contains(pfx + "lut")) { lut_ov[fid] = st.read_f32(pfx + "lut"); lptr = lut_ov[fid].data(); }
                else if (global_luts.count(fstr)) lptr = global_luts.at(fstr).data();

                if (!st.contains(pfx + "codes")) continue;
                OrigSlab sl;
                sl.fmt = fmt; sl.out_rot = or_map[fid]; sl.lut = lptr;
                sl.codes = st.data_ptr(pfx + "codes");
                sl.codes_stride = format_row_stride(fmt, C) * R;
                if (fmt == QuantFmt::NVFP4R) {
                    sl.block_scales = st.data_ptr(pfx + "block_scales");
                    sl.outer = reinterpret_cast<const float*>(st.data_ptr(pfx + "outer"));
                    if (st.contains(pfx + "s_blk")) sl.s_blk = reinterpret_cast<const float*>(st.data_ptr(pfx + "s_blk"));
                } else {
                    const auto& sm = st.meta(pfx + "scales");
                    if (sm.dtype == DType::F16) sl.scales_f16 = reinterpret_cast<const uint16_t*>(st.data_ptr(pfx + "scales"));
                    else sl.scales_f32 = reinterpret_cast<const float*>(st.data_ptr(pfx + "scales"));
                    if (st.contains(pfx + "s_in_bits")) sl.s_in_bits = st.data_ptr(pfx + "s_in_bits");
                    if (sl.out_rot && st.contains(pfx + "s_out_bits")) sl.s_out_bits = st.data_ptr(pfx + "s_out_bits");
                }
                slabs.emplace(fid, std::move(sl));
            }
        };
        load_orig_slabs("gu", exp_meta.at("gu_formats"), 2 * I, H, gu_slabs, gu_or, gu_lut_ov);
        load_orig_slabs("dn", exp_meta.at("dn_formats"), H, I, dn_slabs, dn_or, dn_lut_ov);

        // Allocate unified Q4_0 hot slabs
        const size_t gu_c_sz = static_cast<size_t>(2 * I) * (H / 2);
        const size_t gu_s_sz = static_cast<size_t>(2 * I) * (H / 32) * 2;
        const size_t dn_c_sz = static_cast<size_t>(H) * (I / 2);
        const size_t dn_s_sz = static_cast<size_t>(H) * (I / 32) * 2;

        std::vector<uint8_t> hot_gu_c(static_cast<size_t>(n_hot) * gu_c_sz);
        std::vector<uint8_t> hot_gu_s(static_cast<size_t>(n_hot) * gu_s_sz);
        std::vector<uint8_t> hot_dn_c(static_cast<size_t>(n_hot) * dn_c_sz);
        std::vector<uint8_t> hot_dn_s(static_cast<size_t>(n_hot) * dn_s_sz);

        // Cold store reader & writer
        ColdExpertLRUStore cold_reader(0);
        bool has_cold = meta.contains("is_split") && meta.at("is_split").as_bool(false) &&
                        exp_meta.contains("cold_file") && exp_meta.contains("cold_index");
        if (has_cold) {
            cold_reader.register_layer(static_cast<int>(li),
                src_dir + "/" + exp_meta.at("cold_file").as_string(),
                exp_meta.at("cold_index"));
        }

        std::ofstream cold_ofs;
        std::string cold_fname = "layer_" + idx2 + "_cold.bin";
        if (has_cold) {
            cold_ofs.open(dst_dir + "/" + cold_fname, std::ios::binary | std::ios::trunc);
        }

        std::ostringstream cold_idx_json;
        cold_idx_json << "{";
        size_t cold_written = 0;
        uint64_t cold_off = 0;

        auto resolve_lut = [&](const auto& ov, QuantFmt fmt) -> const float* {
            auto it = ov.find(static_cast<uint8_t>(fmt));
            if (it != ov.end()) return it->second.data();
            auto git = global_luts.find(quant_fmt_name(fmt));
            return (git != global_luts.end()) ? git->second.data() : nullptr;
        };

        for (uint32_t e = 0; e < E; ++e) {
            int32_t old_slot = exp_gu_slot[e];
            QuantFmt gu_fmt = static_cast<QuantFmt>(exp_gu_fmt[e]);
            QuantFmt dn_fmt = static_cast<QuantFmt>(exp_dn_fmt[e]);

            PackedMatrixView gu_v{}, dn_v{};
            gu_v.fmt = gu_fmt; gu_v.rows = 2 * I; gu_v.cols = H;
            dn_v.fmt = dn_fmt; dn_v.rows = H; dn_v.cols = I;
            std::vector<float> gu_sout, dn_sin, dn_sout;
            std::shared_ptr<const ColdExpertBlob> cblob;

            if (old_slot >= 0) {
                const auto& gs = gu_slabs.at(static_cast<uint8_t>(gu_fmt));
                gu_v.codes = gs.codes + static_cast<size_t>(old_slot) * gs.codes_stride;
                gu_v.lut = gs.lut;
                if (gu_fmt == QuantFmt::NVFP4R) {
                    gu_v.block_scales = gs.block_scales + static_cast<size_t>(old_slot) * (2 * I) * (H / 16);
                    gu_v.outer = gs.outer[old_slot];
                    gu_v.s_blk = gs.s_blk ? (gs.s_blk + static_cast<size_t>(old_slot) * 16) : nullptr;
                } else {
                    gu_v.scales_f16 = gs.scales_f16 ? (gs.scales_f16 + static_cast<size_t>(old_slot) * (2 * I)) : nullptr;
                    gu_v.scales_f32 = gs.scales_f32 ? (gs.scales_f32 + static_cast<size_t>(old_slot) * (2 * I)) : nullptr;
                    gu_v.s_in = exp_gu_s_in.data();
                    if (gs.out_rot && gs.s_out_bits) {
                        gu_sout.resize(2 * I);
                        unpack_signs(gs.s_out_bits + static_cast<size_t>(old_slot) * ((2 * I + 7) / 8), gu_sout.data(), 2 * I);
                        gu_v.s_out = gu_sout.data();
                    }
                }

                int32_t dslot = exp_dn_slot[e];
                const auto& ds = dn_slabs.at(static_cast<uint8_t>(dn_fmt));
                dn_v.codes = ds.codes + static_cast<size_t>(dslot) * ds.codes_stride;
                dn_v.lut = ds.lut;
                if (dn_fmt == QuantFmt::NVFP4R) {
                    dn_v.block_scales = ds.block_scales + static_cast<size_t>(dslot) * H * (I / 16);
                    dn_v.outer = ds.outer[dslot];
                    dn_v.s_blk = ds.s_blk ? (ds.s_blk + static_cast<size_t>(dslot) * 16) : nullptr;
                } else {
                    dn_v.scales_f16 = ds.scales_f16 ? (ds.scales_f16 + static_cast<size_t>(dslot) * H) : nullptr;
                    dn_v.scales_f32 = ds.scales_f32 ? (ds.scales_f32 + static_cast<size_t>(dslot) * H) : nullptr;
                    if (ds.s_in_bits) {
                        dn_sin.resize(I);
                        unpack_signs(ds.s_in_bits + static_cast<size_t>(dslot) * ((I + 7) / 8), dn_sin.data(), I);
                        dn_v.s_in = dn_sin.data();
                    }
                    if (ds.out_rot && ds.s_out_bits) {
                        dn_sout.resize(H);
                        unpack_signs(ds.s_out_bits + static_cast<size_t>(dslot) * ((H + 7) / 8), dn_sout.data(), H);
                        dn_v.s_out = dn_sout.data();
                    }
                }
            } else {
                cblob = cold_reader.get(static_cast<int>(li), static_cast<int>(e));
                gu_v.codes = cblob->ptr("gu", "codes");
                gu_v.lut = resolve_lut(gu_lut_ov, gu_fmt);
                if (gu_fmt == QuantFmt::NVFP4R) {
                    gu_v.block_scales = cblob->ptr("gu", "block_scales");
                    gu_v.outer = *reinterpret_cast<const float*>(cblob->ptr("gu", "outer"));
                    gu_v.s_blk = reinterpret_cast<const float*>(cblob->ptr("gu", "s_blk"));
                } else {
                    const auto* sp = cblob->part("gu", "scales");
                    if (sp->dtype == DType::F16) gu_v.scales_f16 = reinterpret_cast<const uint16_t*>(cblob->ptr("gu", "scales"));
                    else gu_v.scales_f32 = reinterpret_cast<const float*>(cblob->ptr("gu", "scales"));
                    gu_v.s_in = exp_gu_s_in.data();
                    bool do_or = gu_or.count(static_cast<uint8_t>(gu_fmt)) ? gu_or.at(static_cast<uint8_t>(gu_fmt)) : true;
                    if (do_or && cblob->ptr("gu", "s_out_bits")) {
                        gu_sout.resize(2 * I);
                        unpack_signs(cblob->ptr("gu", "s_out_bits"), gu_sout.data(), 2 * I);
                        gu_v.s_out = gu_sout.data();
                    }
                }

                dn_v.codes = cblob->ptr("dn", "codes");
                dn_v.lut = resolve_lut(dn_lut_ov, dn_fmt);
                if (dn_fmt == QuantFmt::NVFP4R) {
                    dn_v.block_scales = cblob->ptr("dn", "block_scales");
                    dn_v.outer = *reinterpret_cast<const float*>(cblob->ptr("dn", "outer"));
                    dn_v.s_blk = reinterpret_cast<const float*>(cblob->ptr("dn", "s_blk"));
                } else {
                    const auto* sp = cblob->part("dn", "scales");
                    if (sp->dtype == DType::F16) dn_v.scales_f16 = reinterpret_cast<const uint16_t*>(cblob->ptr("dn", "scales"));
                    else dn_v.scales_f32 = reinterpret_cast<const float*>(cblob->ptr("dn", "scales"));
                    if (cblob->ptr("dn", "s_in_bits")) {
                        dn_sin.resize(I);
                        unpack_signs(cblob->ptr("dn", "s_in_bits"), dn_sin.data(), I);
                        dn_v.s_in = dn_sin.data();
                    }
                    bool do_or = dn_or.count(static_cast<uint8_t>(dn_fmt)) ? dn_or.at(static_cast<uint8_t>(dn_fmt)) : true;
                    if (do_or && cblob->ptr("dn", "s_out_bits")) {
                        dn_sout.resize(H);
                        unpack_signs(cblob->ptr("dn", "s_out_bits"), dn_sout.data(), H);
                        dn_v.s_out = dn_sout.data();
                    }
                }
            }

            std::vector<float> sp_gu, sp_dn;
            decode_to_spatial_f32(gu_v, sp_gu);
            decode_to_spatial_f32(dn_v, sp_dn);
            std::vector<uint8_t> qc_gu, qs_gu, qc_dn, qs_dn;
            quantize_matrix_q4_0(sp_gu, 2 * I, H, qc_gu, qs_gu);
            quantize_matrix_q4_0(sp_dn, H, I, qc_dn, qs_dn);

            if (li == 0 && e == 0) {
                double c_gu = verify_cosine(gu_v, qc_gu, qs_gu);
                double c_dn = verify_cosine(dn_v, qc_dn, qs_dn);
                std::cout << "  [verify] L0.exp0 gu_cos=" << c_gu << " dn_cos=" << c_dn << "\n";
                if (c_gu < 0.98 || c_dn < 0.98) throw std::runtime_error("Expert cosine parity too low!");
            }

            if (old_slot >= 0) {
                size_t ns = static_cast<size_t>(new_gu_slot[e]);
                std::memcpy(hot_gu_c.data() + ns * gu_c_sz, qc_gu.data(), gu_c_sz);
                std::memcpy(hot_gu_s.data() + ns * gu_s_sz, qs_gu.data(), gu_s_sz);
                std::memcpy(hot_dn_c.data() + ns * dn_c_sz, qc_dn.data(), dn_c_sz);
                std::memcpy(hot_dn_s.data() + ns * dn_s_sz, qs_dn.data(), dn_s_sz);
            } else {
                // Align to 4096 bytes
                uint64_t pad = (4096 - (cold_off & 4095)) & 4095;
                if (pad > 0) {
                    std::vector<uint8_t> zeros(pad, 0);
                    cold_ofs.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(pad));
                    cold_off += pad;
                }
                uint64_t entry_off = cold_off;
                size_t total_b = qc_gu.size() + qs_gu.size() + qc_dn.size() + qs_dn.size();
                cold_ofs.write(reinterpret_cast<const char*>(qc_gu.data()), static_cast<std::streamsize>(qc_gu.size()));
                cold_ofs.write(reinterpret_cast<const char*>(qs_gu.data()), static_cast<std::streamsize>(qs_gu.size()));
                cold_ofs.write(reinterpret_cast<const char*>(qc_dn.data()), static_cast<std::streamsize>(qc_dn.size()));
                cold_ofs.write(reinterpret_cast<const char*>(qs_dn.data()), static_cast<std::streamsize>(qs_dn.size()));
                cold_off += total_b;

                if (cold_written++ > 0) cold_idx_json << ",";
                cold_idx_json << "\"" << e << "\":{\"offset\":" << entry_off << ",\"nbytes\":" << total_b
                              << ",\"gu_fmt\":\"q4_0\",\"dn_fmt\":\"q4_0\",\"parts\":["
                              << "{\"side\":\"gu\",\"name\":\"codes\",\"dtype\":\"uint8\",\"shape\":[" << (2 * I) << "," << (H / 2) << "],\"nbytes\":" << qc_gu.size() << "},"
                              << "{\"side\":\"gu\",\"name\":\"block_scales\",\"dtype\":\"float16\",\"shape\":[" << (2 * I) << "," << (H / 32) << "],\"nbytes\":" << qs_gu.size() << "},"
                              << "{\"side\":\"dn\",\"name\":\"codes\",\"dtype\":\"uint8\",\"shape\":[" << H << "," << (I / 2) << "],\"nbytes\":" << qc_dn.size() << "},"
                              << "{\"side\":\"dn\",\"name\":\"block_scales\",\"dtype\":\"float16\",\"shape\":[" << H << "," << (I / 32) << "],\"nbytes\":" << qs_dn.size() << "}"
                              << "]}";
            }
        }
        cold_idx_json << "}";

        auto push_vec_u8 = [&](const std::string& name, const std::vector<uint8_t>& v, std::vector<int64_t> shp) {
            out_tensors.push_back({name, "U8", std::move(shp), v});
        };
        auto push_vec_i32 = [&](const std::string& name, const std::vector<int32_t>& v, std::vector<int64_t> shp) {
            std::vector<uint8_t> b(v.size() * 4);
            std::memcpy(b.data(), v.data(), b.size());
            out_tensors.push_back({name, "I32", std::move(shp), std::move(b)});
        };
        push_vec_u8("exp.gu.fmt", new_fmt, {E});
        push_vec_u8("exp.dn.fmt", new_fmt, {E});
        push_vec_i32("exp.gu.hot_slot", new_gu_slot, {E});
        push_vec_i32("exp.dn.hot_slot", new_dn_slot, {E});
        if (n_hot > 0) {
            out_tensors.push_back({"exp.gu.q4_0.codes", "U8", {n_hot, 2 * I, H / 2}, std::move(hot_gu_c)});
            out_tensors.push_back({"exp.gu.q4_0.block_scales", "F16", {n_hot, 2 * I, H / 32}, std::move(hot_gu_s)});
            out_tensors.push_back({"exp.dn.q4_0.codes", "U8", {n_hot, H, I / 2}, std::move(hot_dn_c)});
            out_tensors.push_back({"exp.dn.q4_0.block_scales", "F16", {n_hot, H, I / 32}, std::move(hot_dn_s)});
        }

        write_safetensors(dst_dir + "/layer_" + idx2 + "_packed.safetensors", out_tensors);

        meta_json << "  \"experts\": {\n"
                  << "    \"gu_formats\": {\"q4_0\": {\"out_rot\": false}},\n"
                  << "    \"dn_formats\": {\"q4_0\": {\"out_rot\": false}}";
        if (has_cold) {
            meta_json << ",\n    \"cold_file\": \"" << cold_fname << "\",\n"
                      << "    \"cold_index\": " << cold_idx_json.str();
        }
        meta_json << "\n  }\n}\n";
        std::ofstream mofs(dst_dir + "/layer_" + idx2 + "_meta.json", std::ios::binary | std::ios::trunc);
        mofs << meta_json.str();

        auto tl1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(tl1 - tl0).count();
        std::cout << "[repack] Layer " << idx2 << "/" << (num_layers - 1)
                  << " done in " << std::fixed << std::setprecision(2) << dt
                  << "s (hot=" << n_hot << ", cold=" << cold_written << ")\n" << std::flush;
    }

    // 4. Repack LM Head
    {
        auto th0 = std::chrono::steady_clock::now();
        JsonValue hmeta = JsonParser::parse_file(src_dir + "/head_meta.json");
        SafetensorsFile hst;
        if (!hst.open(src_dir + "/head_packed.safetensors", true)) throw std::runtime_error("Cannot open head_packed.safetensors");
        const auto& hbuckets = hmeta.at("buckets").as_array();
        std::vector<TensorOut> h_out;
        std::ostringstream hm_json;
        hm_json << "{\"shape\": [" << hmeta.at("shape").as_array().at(0).as_int() << ", " << H << "], \"buckets\": [\n";

        for (size_t kb = 0; kb < hbuckets.size(); ++kb) {
            std::string pfx = "b" + std::to_string(kb) + ".";
            std::string fstr = hbuckets[kb].at("fmt").as_string();
            QuantFmt fmt = parse_quant_fmt(fstr);
            uint32_t R = static_cast<uint32_t>(hbuckets[kb].at("rows").as_int());
            auto rows_i32 = hst.read_i32(pfx + "rows");

            PackedMatrixView W{};
            W.fmt = fmt; W.rows = R; W.cols = H;
            std::vector<float> sc_o, sin_o, sout_o, sblk_o, lut_o;
            if (fmt == QuantFmt::FP16) {
                W.dense_u16 = reinterpret_cast<const uint16_t*>(hst.data_ptr(pfx + "dense"));
                W.dense_dtype = hst.meta(pfx + "dense").dtype;
            } else if (fmt == QuantFmt::NVFP4R) {
                W.codes = hst.data_ptr(pfx + "codes");
                W.block_scales = hst.data_ptr(pfx + "block_scales");
                auto ov = hst.read_f32(pfx + "outer");
                W.outer = ov.empty() ? 1.0f : ov[0];
                if (hst.contains(pfx + "s_blk")) { sblk_o = hst.read_f32(pfx + "s_blk"); W.s_blk = sblk_o.data(); }
            } else {
                W.codes = hst.data_ptr(pfx + "codes");
                sc_o = hst.read_f32(pfx + "scales"); W.scales_f32 = sc_o.data();
                if (hst.contains(pfx + "s_in"))  { sin_o  = hst.read_f32(pfx + "s_in");  W.s_in  = sin_o.data(); }
                if (hst.contains(pfx + "s_out")) { sout_o = hst.read_f32(pfx + "s_out"); W.s_out = sout_o.data(); }
                if (hst.contains(pfx + "lut")) { lut_o = hst.read_f32(pfx + "lut"); W.lut = lut_o.data(); }
                else if (global_luts.count(fstr)) W.lut = global_luts.at(fstr).data();
            }

            std::vector<float> spatial;
            decode_to_spatial_f32(W, spatial);
            std::vector<uint8_t> qc, qs;
            quantize_matrix_q4_0(spatial, R, H, qc, qs);

            std::vector<uint8_t> rb(rows_i32.size() * 4);
            std::memcpy(rb.data(), rows_i32.data(), rb.size());
            h_out.push_back({pfx + "rows", "I32", {static_cast<int64_t>(rows_i32.size())}, std::move(rb)});
            h_out.push_back({pfx + "codes", "U8", {R, H / 2}, std::move(qc)});
            h_out.push_back({pfx + "block_scales", "F16", {R, H / 32}, std::move(qs)});

            if (kb > 0) hm_json << ",\n";
            hm_json << "  {\"bucket\": " << kb << ", \"fmt\": \"q4_0\", \"rows\": " << R << "}";
        }
        hm_json << "\n]}\n";
        write_safetensors(dst_dir + "/head_packed.safetensors", h_out);
        std::ofstream hmofs(dst_dir + "/head_meta.json", std::ios::binary | std::ios::trunc);
        hmofs << hm_json.str();

        auto th1 = std::chrono::steady_clock::now();
        std::cout << "[repack] LM Head done in " << std::chrono::duration<double>(th1 - th0).count() << "s.\n";
    }

    auto t_end = std::chrono::steady_clock::now();
    std::cout << "[repack] ALL DONE in " << std::chrono::duration<double>(t_end - t_start).count() << "s!\n";
    return 0;
}
