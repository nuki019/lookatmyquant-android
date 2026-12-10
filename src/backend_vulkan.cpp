#include "lamq/backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <list>
#include <stdexcept>
#include <unordered_map>

#if LAMQ_HAS_VULKAN
#include <vulkan/vulkan.h>
#endif

#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace lamq {

#if LAMQ_HAS_VULKAN

namespace {

std::vector<uint32_t> load_spv_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    size_t sz = static_cast<size_t>(ifs.tellg());
    if (sz == 0 || (sz % 4) != 0) return {};
    ifs.seekg(0);
    std::vector<uint32_t> data(sz / 4);
    ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(sz));
    return data;
}

struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize capacity = 0;

    void destroy(VkDevice dev) {
        if (mapped) { vkUnmapMemory(dev, memory); mapped = nullptr; }
        if (buffer) { vkDestroyBuffer(dev, buffer, nullptr); buffer = VK_NULL_HANDLE; }
        if (memory) { vkFreeMemory(dev, memory, nullptr); memory = VK_NULL_HANDLE; }
        capacity = 0;
    }
};

uint32_t find_memory_type(VkPhysicalDevice phys, uint32_t type_filter, VkMemoryPropertyFlags props, bool* found = nullptr) {
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & props) == props)) {
            if (found) *found = true;
            return i;
        }
    }
    if (found) *found = false;
    return 0;
}

void create_host_buffer(VkDevice dev, VkPhysicalDevice phys, GpuBuffer& hb, VkDeviceSize size, VkBufferUsageFlags usage) {
    if (size == 0) size = 16;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev, &bci, nullptr, &hb.buffer) != VK_SUCCESS) {
        throw std::runtime_error("vkCreateBuffer failed");
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev, hb.buffer, &req);

    bool ok = false;
    // Prefer HOST_CACHED for fast CPU readback from buf_arena (avoids uncached WC read stalls!)
    uint32_t mem_idx = find_memory_type(
        phys, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        &ok);
    if (!ok) {
        mem_idx = find_memory_type(
            phys, req.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &ok);
    }
    if (!ok) {
        mem_idx = find_memory_type(
            phys, req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &ok);
    }
    if (!ok) throw std::runtime_error("No suitable Vulkan HOST_VISIBLE memory type");

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_idx;
    if (vkAllocateMemory(dev, &mai, nullptr, &hb.memory) != VK_SUCCESS) {
        throw std::runtime_error("vkAllocateMemory failed");
    }
    vkBindBufferMemory(dev, hb.buffer, hb.memory, 0);
    vkMapMemory(dev, hb.memory, 0, size, 0, &hb.mapped);
    hb.capacity = size;
}

void ensure_staging(VkDevice dev, VkPhysicalDevice phys, GpuBuffer& hb, VkDeviceSize needed) {
    if (needed == 0) needed = 16;
    if (hb.capacity >= needed) return;
    hb.destroy(dev);
    VkDeviceSize alloc_sz = ((needed + 65535ULL) / 65536ULL) * 65536ULL;
    create_host_buffer(dev, phys, hb, alloc_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
}

struct BufCacheKey {
    const void* ptr;
    size_t nbytes;
    bool operator==(const BufCacheKey& o) const { return ptr == o.ptr && nbytes == o.nbytes; }
};

struct BufCacheKeyHash {
    size_t operator()(const BufCacheKey& k) const {
        return std::hash<const void*>{}(k.ptr) ^ (std::hash<size_t>{}(k.nbytes) << 1);
    }
};

struct DsCacheKey {
    VkBuffer b0, b1, b2;
    bool operator==(const DsCacheKey& o) const { return b0 == o.b0 && b1 == o.b1 && b2 == o.b2; }
};

struct DsCacheKeyHash {
    size_t operator()(const DsCacheKey& k) const {
        size_t h0 = std::hash<uint64_t>{}(reinterpret_cast<uint64_t>(k.b0));
        size_t h1 = std::hash<uint64_t>{}(reinterpret_cast<uint64_t>(k.b1));
        size_t h2 = std::hash<uint64_t>{}(reinterpret_cast<uint64_t>(k.b2));
        return h0 ^ (h1 << 1) ^ (h2 << 2);
    }
};

struct PendingReadback {
    float* y_dst = nullptr;
    uint32_t y_off = 0;
    uint32_t rows = 0;
    QuantFmt fmt = QuantFmt::UNKNOWN;
    const float* s_out = nullptr;
    const float* row_scale = nullptr;
    const float* lora_A = nullptr;
    const float* lora_B = nullptr;
    uint32_t lora_rank = 0;
    uint32_t cols = 0;
    const float* x_orig = nullptr;
};

} // namespace

struct VulkanBackend::Impl {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    uint32_t min_ssbo_align = 256;

    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf = VK_NULL_HANDLE;
    VkCommandBuffer upload_cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkFence upload_fence = VK_NULL_HANDLE;

    VkDescriptorSetLayout ds_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout fwht_ds_layout = VK_NULL_HANDLE;
    VkPipelineLayout fwht_pipe_layout = VK_NULL_HANDLE;
    VkDescriptorPool ds_pool = VK_NULL_HANDLE;

    VkPipeline pipe_rtr   = VK_NULL_HANDLE;
    VkPipeline pipe_lm    = VK_NULL_HANDLE;
    VkPipeline pipe_nvfp4 = VK_NULL_HANDLE;
    VkPipeline pipe_fp16  = VK_NULL_HANDLE;
    VkPipeline pipe_q4_0          = VK_NULL_HANDLE;
    VkPipeline pipe_q4_0_dp4a     = VK_NULL_HANDLE;
    VkPipeline pipe_router_q8_dp4a = VK_NULL_HANDLE;
    VkPipeline pipe_fwht          = VK_NULL_HANDLE;
    bool has_dp4a = false;

    // GPU-resident graph pipelines & layouts
    VkDescriptorSetLayout graph_ds2_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout graph_ds3_layout = VK_NULL_HANDLE;
    VkPipelineLayout graph_pl2 = VK_NULL_HANDLE;
    VkPipelineLayout graph_pl3 = VK_NULL_HANDLE;
    VkPipeline pipe_quant_q8   = VK_NULL_HANDLE;
    VkPipeline pipe_rmsnorm    = VK_NULL_HANDLE;
    VkPipeline pipe_hc_mix     = VK_NULL_HANDLE;
    VkPipeline pipe_swiglu     = VK_NULL_HANDLE;
    VkPipeline pipe_gdn_conv1d = VK_NULL_HANDLE;
    VkPipeline pipe_gdn_step   = VK_NULL_HANDLE;
    VkPipeline pipe_qsa_kv     = VK_NULL_HANDLE;
    VkPipeline pipe_qsa_attn   = VK_NULL_HANDLE;

    VkDescriptorSet ds_quant_q8  = VK_NULL_HANDLE;
    VkDescriptorSet ds_act_param = VK_NULL_HANDLE;
    VkDescriptorSet ds_gdn_conv  = VK_NULL_HANDLE;
    VkDescriptorSet ds_gdn_step  = VK_NULL_HANDLE;
    VkDescriptorSet ds_qsa       = VK_NULL_HANDLE;
    GpuBuffer buf_param;
    GpuBuffer buf_conv_state;
    GpuBuffer buf_rec_state;
    GpuBuffer buf_kv_cache;
    bool graph_ready = false;

    // Zero-copy GPU-resident LRU cache for cold Q4_0 MoE experts (1 VkBuffer + 2 DS per expert, recycled on eviction!)
    struct ColdGpuEntry {
        GpuBuffer buf;
        VkDescriptorSet ds_gu = VK_NULL_HANDLE;
        VkDescriptorSet ds_dn = VK_NULL_HANDLE;
        std::list<uint64_t>::iterator lru_it;
    };
    size_t cold_gpu_max_bytes = 3072ULL * 1024 * 1024;
    size_t cold_gpu_bytes = 0;
    std::list<uint64_t> cold_gpu_lru;
    std::unordered_map<uint64_t, ColdGpuEntry> cold_gpu_cache;

    // Persistent device-resident LRU cache (4.2 GB fits entire 3.58 GB Q4_0 hot weights with zero thrashing;
    // madvise(MADV_DONTNEED) reclaims duplicate mmap pages on Android so total RAM stays ~3.6 GB)
    static constexpr size_t MAX_CACHE_BYTES = 4200ULL * 1024 * 1024;
    static constexpr uint32_t MAX_DS_SETS   = 16384;
    static constexpr VkDeviceSize ARENA_BYTES     = 16ULL * 1024 * 1024;
    static constexpr VkDeviceSize TRANSIENT_BYTES = 32ULL * 1024 * 1024; // 32 MB unified-memory ring for cold experts on GPU!
    static constexpr VkDeviceSize X_BIND_RANGE    = 64ULL * 1024;
    static constexpr VkDeviceSize Y_BIND_RANGE    = 1024ULL * 1024;

    size_t cached_bytes = 0;
    std::list<BufCacheKey> cache_lru;
    struct CacheEntry {
        GpuBuffer buf;
        std::list<BufCacheKey>::iterator lru_it;
    };
    std::unordered_map<BufCacheKey, CacheEntry, BufCacheKeyHash> buf_cache;
    std::unordered_map<DsCacheKey, VkDescriptorSet, DsCacheKeyHash> ds_cache;
    std::unordered_map<VkBuffer, VkDescriptorSet> fwht_ds_cache;
    std::vector<VkDescriptorSet> ds_ring;
    uint32_t ds_ring_cursor = 0;

    // Vector arena, cold-expert transient GPU ring, & batching state
    GpuBuffer buf_arena;
    GpuBuffer buf_transient;
    GpuBuffer buf_e4m3;
    GpuBuffer buf_staging;
    GpuBuffer buf_dummy;

    bool in_batch = false;
    bool cmd_recording = false;
    uint32_t arena_cursor = 0;
    uint32_t transient_cursor = 0;
    uint32_t dispatches_in_batch = 0;
    std::vector<PendingReadback> pending;

    // Internal micro-profiler counters
    uint64_t prof_submits = 0;
    uint64_t prof_dispatches = 0;
    double prof_wait_ms = 0.0;
    double prof_readback_ms = 0.0;
    double prof_transient_ms = 0.0;

    ~Impl() { cleanup(); }

    void cleanup() {
        if (prof_submits > 0 && std::getenv("LAMQ_VK_PROF")) {
            std::cerr << "[VulkanProf] submits=" << prof_submits
                      << " dispatches=" << prof_dispatches
                      << " wait_ms=" << prof_wait_ms
                      << " readback_ms=" << prof_readback_ms
                      << " transient_ms=" << prof_transient_ms << "\n";
        }
        if (device) {
            vkDeviceWaitIdle(device);
            for (auto& [_, e] : buf_cache) e.buf.destroy(device);
            buf_cache.clear();
            cache_lru.clear();
            ds_cache.clear();
            cached_bytes = 0;

            buf_arena.destroy(device);
            buf_transient.destroy(device);
            buf_e4m3.destroy(device);
            buf_staging.destroy(device);
            buf_dummy.destroy(device);
            buf_param.destroy(device);
            buf_conv_state.destroy(device);
            buf_rec_state.destroy(device);
            buf_kv_cache.destroy(device);
            for (auto& [_, ce] : cold_gpu_cache) ce.buf.destroy(device);
            cold_gpu_cache.clear();
            cold_gpu_lru.clear();
            cold_gpu_bytes = 0;

            if (pipe_rtr)            vkDestroyPipeline(device, pipe_rtr, nullptr);
            if (pipe_lm)             vkDestroyPipeline(device, pipe_lm, nullptr);
            if (pipe_nvfp4)          vkDestroyPipeline(device, pipe_nvfp4, nullptr);
            if (pipe_fp16)           vkDestroyPipeline(device, pipe_fp16, nullptr);
            if (pipe_q4_0)           vkDestroyPipeline(device, pipe_q4_0, nullptr);
            if (pipe_q4_0_dp4a)      vkDestroyPipeline(device, pipe_q4_0_dp4a, nullptr);
            if (pipe_router_q8_dp4a) vkDestroyPipeline(device, pipe_router_q8_dp4a, nullptr);
            if (pipe_fwht)           vkDestroyPipeline(device, pipe_fwht, nullptr);
            if (pipe_quant_q8)       vkDestroyPipeline(device, pipe_quant_q8, nullptr);
            if (pipe_rmsnorm)        vkDestroyPipeline(device, pipe_rmsnorm, nullptr);
            if (pipe_hc_mix)         vkDestroyPipeline(device, pipe_hc_mix, nullptr);
            if (pipe_swiglu)         vkDestroyPipeline(device, pipe_swiglu, nullptr);
            if (pipe_gdn_conv1d)     vkDestroyPipeline(device, pipe_gdn_conv1d, nullptr);
            if (pipe_gdn_step)       vkDestroyPipeline(device, pipe_gdn_step, nullptr);
            if (pipe_qsa_kv)         vkDestroyPipeline(device, pipe_qsa_kv, nullptr);
            if (pipe_qsa_attn)       vkDestroyPipeline(device, pipe_qsa_attn, nullptr);
            if (ds_pool)             vkDestroyDescriptorPool(device, ds_pool, nullptr);
            if (pipe_layout)         vkDestroyPipelineLayout(device, pipe_layout, nullptr);
            if (ds_layout)           vkDestroyDescriptorSetLayout(device, ds_layout, nullptr);
            if (fwht_pipe_layout)    vkDestroyPipelineLayout(device, fwht_pipe_layout, nullptr);
            if (fwht_ds_layout)      vkDestroyDescriptorSetLayout(device, fwht_ds_layout, nullptr);
            if (graph_pl2)           vkDestroyPipelineLayout(device, graph_pl2, nullptr);
            if (graph_pl3)           vkDestroyPipelineLayout(device, graph_pl3, nullptr);
            if (graph_ds2_layout)    vkDestroyDescriptorSetLayout(device, graph_ds2_layout, nullptr);
            if (graph_ds3_layout)    vkDestroyDescriptorSetLayout(device, graph_ds3_layout, nullptr);
            if (fence)       vkDestroyFence(device, fence, nullptr);
            if (upload_fence) vkDestroyFence(device, upload_fence, nullptr);
            if (cmd_pool)    vkDestroyCommandPool(device, cmd_pool, nullptr);
            vkDestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        if (instance) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
    }

    uint32_t align_up(uint32_t v) const {
        return (v + min_ssbo_align - 1u) & ~(min_ssbo_align - 1u);
    }

    void ensure_recording() {
        if (cmd_recording) return;
        vkResetFences(device, 1, &fence);
        vkResetCommandBuffer(cmd_buf, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd_buf, &bi);
        cmd_recording = true;
    }

    // Allocate a transient descriptor set from the ring binding (b0@off0, b1@off1, b2@0)
    VkDescriptorSet bind_transient_ds(VkBuffer b0, VkDeviceSize off0, VkDeviceSize sz0,
                                      VkBuffer b1, VkDeviceSize off1, VkDeviceSize sz1,
                                      VkBuffer b2) {
        VkDescriptorSet ds = ds_ring[ds_ring_cursor++ % ds_ring.size()];
        VkDescriptorBufferInfo infos[5] = {
            {b0, off0, sz0},
            {b1, off1, sz1},
            {b2, 0, VK_WHOLE_SIZE},
            {buf_arena.buffer, 0, X_BIND_RANGE},
            {buf_arena.buffer, 0, Y_BIND_RANGE},
        };
        VkWriteDescriptorSet writes[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = (i >= 3)
                ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
                : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(device, 5, writes, 0, nullptr);
        return ds;
    }

    uint32_t alloc_transient(const void* src, size_t nbytes, bool convert_f16_to_f32 = false) {
        size_t gpu_bytes = convert_f16_to_f32 ? (nbytes * 2) : nbytes;
        uint32_t aligned = align_up(static_cast<uint32_t>(gpu_bytes));
        uint32_t off = transient_cursor;
        transient_cursor += aligned;
        uint8_t* dst = static_cast<uint8_t*>(buf_transient.mapped) + off;
        if (convert_f16_to_f32) {
            const auto* h = static_cast<const uint16_t*>(src);
            auto* f = reinterpret_cast<float*>(dst);
            for (size_t i = 0; i < nbytes / 2; ++i) f[i] = fp16_to_f32(h[i]);
        } else {
            std::memcpy(dst, src, gpu_bytes);
        }
        return off;
    }

    VkDescriptorSet get_or_create_ds(VkBuffer b0, VkBuffer b1, VkBuffer b2) {
        DsCacheKey key{b0, b1, b2};
        auto it = ds_cache.find(key);
        if (it != ds_cache.end()) return it->second;

        VkDescriptorSet ds = VK_NULL_HANDLE;
        if (ds_cache.size() < MAX_DS_SETS - 64) {
            VkDescriptorSetAllocateInfo dsai{};
            dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = ds_pool;
            dsai.descriptorSetCount = 1;
            dsai.pSetLayouts = &ds_layout;
            if (vkAllocateDescriptorSets(device, &dsai, &ds) == VK_SUCCESS) {
                ds_cache.emplace(key, ds);
            }
        }
        if (ds == VK_NULL_HANDLE) {
            ds = ds_ring[ds_ring_cursor++ % ds_ring.size()];
        }

        VkDescriptorBufferInfo infos[5] = {
            {b0, 0, VK_WHOLE_SIZE},
            {b1, 0, VK_WHOLE_SIZE},
            {b2, 0, VK_WHOLE_SIZE},
            {buf_arena.buffer, 0, X_BIND_RANGE},
            {buf_arena.buffer, 0, Y_BIND_RANGE},
        };
        VkWriteDescriptorSet writes[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = (i >= 3)
                ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
                : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(device, 5, writes, 0, nullptr);
        return ds;
    }

    VkBuffer get_or_upload_cached(const void* src, size_t nbytes, bool convert_f16_to_f32 = false) {
        const size_t gpu_bytes = convert_f16_to_f32 ? (nbytes * 2) : nbytes;
        BufCacheKey key{src, gpu_bytes};
        auto it = buf_cache.find(key);
        if (it != buf_cache.end()) {
            cache_lru.splice(cache_lru.begin(), cache_lru, it->second.lru_it);
            return it->second.buf.buffer;
        }

        while (cached_bytes + gpu_bytes > MAX_CACHE_BYTES && !cache_lru.empty()) {
            BufCacheKey victim = cache_lru.back();
            cache_lru.pop_back();
            auto vit = buf_cache.find(victim);
            if (vit != buf_cache.end()) {
                // Ensure no in-flight batch references evicted buffer
                if (cmd_recording) {
                    vkEndCommandBuffer(cmd_buf);
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    si.commandBufferCount = 1;
                    si.pCommandBuffers = &cmd_buf;
                    vkQueueSubmit(queue, 1, &si, fence);
                    vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
                    cmd_recording = false;
                }
                VkBuffer dead = vit->second.buf.buffer;
                for (auto dit = ds_cache.begin(); dit != ds_cache.end(); ) {
                    if (dit->first.b0 == dead || dit->first.b1 == dead || dit->first.b2 == dead) {
                        dit = ds_cache.erase(dit);
                    } else {
                        ++dit;
                    }
                }
                cached_bytes -= static_cast<size_t>(vit->second.buf.capacity);
                vit->second.buf.destroy(device);
                buf_cache.erase(vit);
            }
        }

        GpuBuffer gb;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = gpu_bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        // Fast path for Mobile Unified Memory (Adreno / Mali):
        // DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT -> direct zero-staging memcpy, ZERO vkQueueSubmit!
        bool uploaded = false;
        if (vkCreateBuffer(device, &bci, nullptr, &gb.buffer) == VK_SUCCESS) {
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(device, gb.buffer, &req);
            bool has_unified = false;
            uint32_t u_idx = find_memory_type(
                phys, req.memoryTypeBits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                &has_unified);
            if (has_unified) {
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                mai.allocationSize = req.size;
                mai.memoryTypeIndex = u_idx;
                if (vkAllocateMemory(device, &mai, nullptr, &gb.memory) == VK_SUCCESS) {
                    vkBindBufferMemory(device, gb.buffer, gb.memory, 0);
                    gb.capacity = gpu_bytes;
                    void* ptr = nullptr;
                    if (vkMapMemory(device, gb.memory, 0, gpu_bytes, 0, &ptr) == VK_SUCCESS && ptr) {
                        if (convert_f16_to_f32) {
                            const auto* h = static_cast<const uint16_t*>(src);
                            auto* f = static_cast<float*>(ptr);
                            for (size_t i = 0; i < nbytes / 2; ++i) f[i] = fp16_to_f32(h[i]);
                        } else {
                            std::memcpy(ptr, src, gpu_bytes);
                        }
                        vkUnmapMemory(device, gb.memory);
                        uploaded = true;
                    }
                }
            }
            if (!uploaded) {
                // Discrete GPU fallback: pure DEVICE_LOCAL + staging copy
                bool has_dl = false;
                uint32_t dl_idx = find_memory_type(phys, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &has_dl);
                if (has_dl) {
                    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                    mai.allocationSize = req.size;
                    mai.memoryTypeIndex = dl_idx;
                    if (vkAllocateMemory(device, &mai, nullptr, &gb.memory) == VK_SUCCESS) {
                        vkBindBufferMemory(device, gb.buffer, gb.memory, 0);
                        gb.capacity = gpu_bytes;
                        ensure_staging(device, phys, buf_staging, gpu_bytes);
                        if (convert_f16_to_f32) {
                            const auto* h = static_cast<const uint16_t*>(src);
                            auto* f = static_cast<float*>(buf_staging.mapped);
                            for (size_t i = 0; i < nbytes / 2; ++i) f[i] = fp16_to_f32(h[i]);
                        } else {
                            std::memcpy(buf_staging.mapped, src, gpu_bytes);
                        }
                        vkResetFences(device, 1, &upload_fence);
                        vkResetCommandBuffer(upload_cmd, 0);
                        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                        vkBeginCommandBuffer(upload_cmd, &bi);
                        VkBufferCopy region{0, 0, gpu_bytes};
                        vkCmdCopyBuffer(upload_cmd, buf_staging.buffer, gb.buffer, 1, &region);
                        vkEndCommandBuffer(upload_cmd);
                        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                        si.commandBufferCount = 1;
                        si.pCommandBuffers = &upload_cmd;
                        vkQueueSubmit(queue, 1, &si, upload_fence);
                        vkWaitForFences(device, 1, &upload_fence, VK_TRUE, UINT64_MAX);
                        uploaded = true;
                    }
                }
            }
            if (!uploaded) {
                vkDestroyBuffer(device, gb.buffer, nullptr);
                gb.buffer = VK_NULL_HANDLE;
            }
        }

        if (!uploaded) {
            create_host_buffer(device, phys, gb, gpu_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            if (convert_f16_to_f32) {
                const auto* h = static_cast<const uint16_t*>(src);
                auto* f = static_cast<float*>(gb.mapped);
                for (size_t i = 0; i < nbytes / 2; ++i) f[i] = fp16_to_f32(h[i]);
            } else {
                std::memcpy(gb.mapped, src, gpu_bytes);
            }
        }

#if defined(__linux__) || defined(__ANDROID__)
        // Release duplicate mmap page cache back to Android OS so RAM footprint does NOT double!
        if (!convert_f16_to_f32 && nbytes >= 65536) {
            static const size_t ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
            uintptr_t start = (reinterpret_cast<uintptr_t>(src) + ps - 1) & ~(ps - 1);
            uintptr_t end   = (reinterpret_cast<uintptr_t>(src) + nbytes) & ~(ps - 1);
            if (end > start) {
                ::madvise(reinterpret_cast<void*>(start), end - start, MADV_DONTNEED);
            }
        }
#endif

        cache_lru.push_front(key);
        VkBuffer ret = gb.buffer;
        cached_bytes += static_cast<size_t>(gb.capacity);
        buf_cache.emplace(key, CacheEntry{gb, cache_lru.begin()});
        return ret;
    }

    VkDescriptorSet get_or_create_fwht_ds(VkBuffer b_signs) {
        auto it = fwht_ds_cache.find(b_signs);
        if (it != fwht_ds_cache.end()) return it->second;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = ds_pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &fwht_ds_layout;
        if (vkAllocateDescriptorSets(device, &dsai, &ds) != VK_SUCCESS) return VK_NULL_HANDLE;
        VkDescriptorBufferInfo infos[3] = {
            {buf_arena.buffer, 0, X_BIND_RANGE},
            {b_signs, 0, VK_WHOLE_SIZE},
            {buf_arena.buffer, 0, X_BIND_RANGE},
        };
        VkWriteDescriptorSet writes[3]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = ds; writes[0].dstBinding = 0; writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC; writes[0].pBufferInfo = &infos[0];
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = ds; writes[1].dstBinding = 1; writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[1].pBufferInfo = &infos[1];
        writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2].dstSet = ds; writes[2].dstBinding = 2; writes[2].descriptorCount = 1;
        writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC; writes[2].pBufferInfo = &infos[2];
        vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
        fwht_ds_cache.emplace(b_signs, ds);
        return ds;
    }

    void record_fwht(uint32_t in_off, uint32_t out_off, uint32_t n, uint32_t mode, VkBuffer b_signs) {
        VkDescriptorSet ds = get_or_create_fwht_ds(b_signs);
        if (!ds) return;
        uint32_t dyn[2] = {in_off, out_off};
        uint32_t pc[4] = {n, mode, 1u, 0u};
        vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_fwht);
        vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, fwht_pipe_layout, 0, 1, &ds, 2, dyn);
        vkCmdPushConstants(cmd_buf, fwht_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        vkCmdDispatch(cmd_buf, 1, 1, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    VkPipeline create_compute_pipeline(const std::string& spv_path, VkPipelineLayout layout = VK_NULL_HANDLE) {
        auto code = load_spv_file(spv_path);
        if (code.empty()) return VK_NULL_HANDLE;

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = code.size() * sizeof(uint32_t);
        smci.pCode = code.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device, &smci, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;

        VkComputePipelineCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pci.stage.module = mod;
        pci.stage.pName = "main";
        pci.layout = layout ? layout : pipe_layout;

        VkPipeline pipe = VK_NULL_HANDLE;
        VkResult r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe);
        vkDestroyShaderModule(device, mod, nullptr);
        return (r == VK_SUCCESS) ? pipe : VK_NULL_HANDLE;
    }

    void submit_and_readback(CpuNeonBackend& cpu_fallback) {
        if (!cmd_recording || dispatches_in_batch == 0) {
            arena_cursor = 0;
            pending.clear();
            return;
        }
        auto tw0 = std::chrono::steady_clock::now();
        vkEndCommandBuffer(cmd_buf);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_buf;
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        auto tw1 = std::chrono::steady_clock::now();
        prof_submits += 1;
        prof_dispatches += dispatches_in_batch;
        prof_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
        cmd_recording = false;
        dispatches_in_batch = 0;

        const uint8_t* base = static_cast<const uint8_t*>(buf_arena.mapped);
        const int64_t np = static_cast<int64_t>(pending.size());
        #pragma omp parallel for schedule(guided) if(np >= 4)
        for (int64_t i = 0; i < np; ++i) {
            const auto& pr = pending[static_cast<size_t>(i)];
            std::memcpy(pr.y_dst, base + pr.y_off, pr.rows * sizeof(float));
            if (pr.s_out && pr.fmt != QuantFmt::NVFP4R) {
                fwht_pow2_inplace(pr.y_dst, pr.rows);
                for (uint32_t r = 0; r < pr.rows; ++r) pr.y_dst[r] *= pr.s_out[r];
            }
            if (pr.row_scale) {
                for (uint32_t r = 0; r < pr.rows; ++r) pr.y_dst[r] *= pr.row_scale[r];
            }
            if (pr.lora_rank > 0 && pr.lora_A && pr.lora_B && pr.x_orig) {
                thread_local std::vector<float> tmp, delta;
                tmp.resize(pr.lora_rank);
                delta.resize(pr.rows);
                cpu_fallback.dense_gemv_f32(pr.lora_A, pr.lora_rank, pr.cols, pr.x_orig, tmp.data());
                cpu_fallback.dense_gemv_f32(pr.lora_B, pr.rows, pr.lora_rank, tmp.data(), delta.data());
                for (uint32_t r = 0; r < pr.rows; ++r) pr.y_dst[r] += delta[r];
            }
        }
        auto tw2 = std::chrono::steady_clock::now();
        prof_readback_ms += std::chrono::duration<double, std::milli>(tw2 - tw1).count();
        pending.clear();
        arena_cursor = 0;
        transient_cursor = 0;
        ds_ring_cursor = 0;
    }
};

VulkanBackend::VulkanBackend() : impl_(std::make_unique<Impl>()) {}
VulkanBackend::~VulkanBackend() = default;

bool VulkanBackend::init(const std::string& shader_dir) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "lamq-android";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &impl_->instance) != VK_SUCCESS) {
        app.apiVersion = VK_API_VERSION_1_1;
        if (vkCreateInstance(&ici, nullptr, &impl_->instance) != VK_SUCCESS) return false;
    }

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(impl_->instance, &dev_count, nullptr);
    if (dev_count == 0) return false;
    std::vector<VkPhysicalDevice> devs(dev_count);
    vkEnumeratePhysicalDevices(impl_->instance, &dev_count, devs.data());

    impl_->phys = devs[0];
    for (auto d : devs) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(d, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
            props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            impl_->phys = d;
            device_name_ = props.deviceName;
            impl_->min_ssbo_align = std::max<uint32_t>(256u, static_cast<uint32_t>(props.limits.minStorageBufferOffsetAlignment));
            break;
        }
    }
    if (device_name_.empty()) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(impl_->phys, &props);
        device_name_ = props.deviceName;
        impl_->min_ssbo_align = std::max<uint32_t>(256u, static_cast<uint32_t>(props.limits.minStorageBufferOffsetAlignment));
    }

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(impl_->phys, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(impl_->phys, &qf_count, qfs.data());

    bool found_q = false;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            impl_->queue_family = i;
            found_q = true;
            break;
        }
    }
    if (!found_q) return false;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = impl_->queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    // Enable VK_KHR_shader_integer_dot_product (hardware DP4A for Q4_0 x Q8_0 on Vulkan 1.3 mobile GPUs!)
    uint32_t ext_cnt = 0;
    vkEnumerateDeviceExtensionProperties(impl_->phys, nullptr, &ext_cnt, nullptr);
    std::vector<VkExtensionProperties> exts(ext_cnt);
    vkEnumerateDeviceExtensionProperties(impl_->phys, nullptr, &ext_cnt, exts.data());
    bool has_dp4a_ext = false;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME) == 0) {
            has_dp4a_ext = true;
            break;
        }
    }
    VkPhysicalDeviceProperties dev_props{};
    vkGetPhysicalDeviceProperties(impl_->phys, &dev_props);
    const char* dev_exts[1] = { VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME };
    VkPhysicalDeviceShaderIntegerDotProductFeatures dp4a_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
    if (has_dp4a_ext && dev_props.apiVersion >= VK_API_VERSION_1_3) {
        dp4a_feat.shaderIntegerDotProduct = VK_TRUE;
        dci.pNext = &dp4a_feat;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = dev_exts;
        impl_->has_dp4a = true;
    }
    if (vkCreateDevice(impl_->phys, &dci, nullptr, &impl_->device) != VK_SUCCESS) {
        impl_->has_dp4a = false;
        dci.pNext = nullptr;
        dci.enabledExtensionCount = 0;
        dci.ppEnabledExtensionNames = nullptr;
        if (vkCreateDevice(impl_->phys, &dci, nullptr, &impl_->device) != VK_SUCCESS) return false;
    }
    vkGetDeviceQueue(impl_->device, impl_->queue_family, 0, &impl_->queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = impl_->queue_family;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(impl_->device, &cpci, nullptr, &impl_->cmd_pool) != VK_SUCCESS) return false;

    VkCommandBuffer cbs[2];
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = impl_->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 2;
    if (vkAllocateCommandBuffers(impl_->device, &cbai, cbs) != VK_SUCCESS) return false;
    impl_->cmd_buf = cbs[0];
    impl_->upload_cmd = cbs[1];

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateFence(impl_->device, &fci, nullptr, &impl_->fence) != VK_SUCCESS) return false;
    if (vkCreateFence(impl_->device, &fci, nullptr, &impl_->upload_fence) != VK_SUCCESS) return false;

    VkDescriptorSetLayoutBinding bindings[5]{};
    for (uint32_t i = 0; i < 5; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = (i >= 3)
            ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
            : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 5;
    dslci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(impl_->device, &dslci, nullptr, &impl_->ds_layout) != VK_SUCCESS) return false;

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 64;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &impl_->ds_layout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(impl_->device, &plci, nullptr, &impl_->pipe_layout) != VK_SUCCESS) return false;

    // FWHT GPU shader descriptor & pipeline layout (binding 0: in dyn, binding 1: signs, binding 2: out dyn)
    VkDescriptorSetLayoutBinding fbindings[3]{};
    fbindings[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    fbindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    fbindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo fdslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    fdslci.bindingCount = 3;
    fdslci.pBindings = fbindings;
    if (vkCreateDescriptorSetLayout(impl_->device, &fdslci, nullptr, &impl_->fwht_ds_layout) != VK_SUCCESS) return false;
    VkPipelineLayoutCreateInfo fplci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    fplci.setLayoutCount = 1;
    fplci.pSetLayouts = &impl_->fwht_ds_layout;
    fplci.pushConstantRangeCount = 1;
    fplci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(impl_->device, &fplci, nullptr, &impl_->fwht_pipe_layout) != VK_SUCCESS) return false;

    VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, Impl::MAX_DS_SETS * 3},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, Impl::MAX_DS_SETS * 2},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = Impl::MAX_DS_SETS;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = pool_sizes;
    if (vkCreateDescriptorPool(impl_->device, &dpci, nullptr, &impl_->ds_pool) != VK_SUCCESS) return false;

    // Reserve 64 ring fallback sets
    impl_->ds_ring.resize(64);
    std::vector<VkDescriptorSetLayout> layouts(64, impl_->ds_layout);
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = impl_->ds_pool;
    dsai.descriptorSetCount = 64;
    dsai.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(impl_->device, &dsai, impl_->ds_ring.data()) != VK_SUCCESS) return false;

    impl_->pipe_rtr   = impl_->create_compute_pipeline(shader_dir + "/fused_gemv_rtr.comp.spv");
    impl_->pipe_lm    = impl_->create_compute_pipeline(shader_dir + "/fused_gemv_lm.comp.spv");
    impl_->pipe_nvfp4 = impl_->create_compute_pipeline(shader_dir + "/fused_gemv_nvfp4.comp.spv");
    impl_->pipe_fp16  = impl_->create_compute_pipeline(shader_dir + "/fused_gemv_fp16.comp.spv");
    impl_->pipe_q4_0  = impl_->create_compute_pipeline(shader_dir + "/fused_gemv_q4_0.comp.spv");
    if (impl_->has_dp4a) {
        impl_->pipe_q4_0_dp4a      = impl_->create_compute_pipeline(shader_dir + "/fused_gemv_q4_0_dp4a.comp.spv");
        impl_->pipe_router_q8_dp4a = impl_->create_compute_pipeline(shader_dir + "/gpu_router_q8_dp4a.comp.spv");
    }
    impl_->pipe_fwht  = impl_->create_compute_pipeline(shader_dir + "/fwht_rht.comp.spv", impl_->fwht_pipe_layout);
    if (!impl_->pipe_rtr && !impl_->pipe_lm && !impl_->pipe_nvfp4 && !impl_->pipe_fp16 && !impl_->pipe_q4_0 && !impl_->pipe_q4_0_dp4a) return false;

    // GPU-resident graph descriptor layouts (2-SSBO & 3-SSBO) and pipelines
    {
        VkDescriptorSetLayoutBinding b2[2] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo ci2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci2.bindingCount = 2; ci2.pBindings = b2;
        vkCreateDescriptorSetLayout(impl_->device, &ci2, nullptr, &impl_->graph_ds2_layout);

        VkDescriptorSetLayoutBinding b3[3] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo ci3{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci3.bindingCount = 3; ci3.pBindings = b3;
        vkCreateDescriptorSetLayout(impl_->device, &ci3, nullptr, &impl_->graph_ds3_layout);

        VkPushConstantRange gpcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
        VkPipelineLayoutCreateInfo pl2{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl2.setLayoutCount = 1; pl2.pSetLayouts = &impl_->graph_ds2_layout;
        pl2.pushConstantRangeCount = 1; pl2.pPushConstantRanges = &gpcr;
        vkCreatePipelineLayout(impl_->device, &pl2, nullptr, &impl_->graph_pl2);

        VkPipelineLayoutCreateInfo pl3{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl3.setLayoutCount = 1; pl3.pSetLayouts = &impl_->graph_ds3_layout;
        pl3.pushConstantRangeCount = 1; pl3.pPushConstantRanges = &gpcr;
        vkCreatePipelineLayout(impl_->device, &pl3, nullptr, &impl_->graph_pl3);

        impl_->pipe_quant_q8   = impl_->create_compute_pipeline(shader_dir + "/gpu_quantize_q8_0.comp.spv", impl_->graph_pl2);
        impl_->pipe_rmsnorm    = impl_->create_compute_pipeline(shader_dir + "/gpu_rmsnorm_1plus.comp.spv", impl_->graph_pl2);
        impl_->pipe_hc_mix     = impl_->create_compute_pipeline(shader_dir + "/gpu_hc_mix.comp.spv",        impl_->graph_pl2);
        impl_->pipe_swiglu     = impl_->create_compute_pipeline(shader_dir + "/gpu_swiglu_mul.comp.spv",    impl_->graph_pl2);
        impl_->pipe_gdn_conv1d = impl_->create_compute_pipeline(shader_dir + "/gpu_gdn_conv1d.comp.spv",    impl_->graph_pl3);
        impl_->pipe_gdn_step   = impl_->create_compute_pipeline(shader_dir + "/gpu_gdn_step.comp.spv",      impl_->graph_pl3);
        impl_->pipe_qsa_kv     = impl_->create_compute_pipeline(shader_dir + "/gpu_qsa_kv_store.comp.spv",  impl_->graph_pl3);
        impl_->pipe_qsa_attn   = impl_->create_compute_pipeline(shader_dir + "/gpu_qsa_attn.comp.spv",      impl_->graph_pl3);

        impl_->graph_ready = (impl_->pipe_q4_0_dp4a && impl_->pipe_router_q8_dp4a &&
                              impl_->pipe_quant_q8 && impl_->pipe_rmsnorm && impl_->pipe_hc_mix &&
                              impl_->pipe_swiglu && impl_->pipe_gdn_conv1d && impl_->pipe_gdn_step &&
                              impl_->pipe_qsa_kv && impl_->pipe_qsa_attn);
    }

    create_host_buffer(impl_->device, impl_->phys, impl_->buf_arena, Impl::ARENA_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    create_host_buffer(impl_->device, impl_->phys, impl_->buf_transient, Impl::TRANSIENT_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    create_host_buffer(impl_->device, impl_->phys, impl_->buf_e4m3, 256 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::memcpy(impl_->buf_e4m3.mapped, e4m3_table().data(), 256 * sizeof(float));
    create_host_buffer(impl_->device, impl_->phys, impl_->buf_dummy, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    ready_ = true;
    name_str_ = std::string("Vulkan ") + (impl_->pipe_q4_0_dp4a ? "1.3 DP4A" : "1.1") + " Compute [Batched + Cached VRAM] (" + device_name_ + ")";
    return true;
}

void VulkanBackend::begin_batch() {
    if (!ready_) return;
    impl_->in_batch = true;
}

void VulkanBackend::batch_barrier() {
    if (!ready_ || !impl_->cmd_recording) return;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(impl_->cmd_buf,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VulkanBackend::flush_batch() {
    if (!ready_) return;
    impl_->submit_and_readback(cpu_fallback_);
    impl_->in_batch = false;
}

void VulkanBackend::packed_gemv(const PackedMatrixView& W, const float* x, float* y) {
    // Route large batched matrices onto GPU; keep narrow matrices (HC) and solo unbatched
    // medium matrices (gdn_out_proj / qsa_o_proj) on ARM NEON CPU to eliminate 200+ mobile GPU submits/token!
    const uint64_t elems = static_cast<uint64_t>(W.rows) * W.cols;
    if (!ready_ || W.rows < 512 || W.cols < 512 || elems < 262144ULL ||
        (!impl_->in_batch && elems < 16ULL * 1024 * 1024)) {
        cpu_fallback_.packed_gemv(W, x, y);
        return;
    }

    uint32_t x_bytes = impl_->align_up(W.cols * sizeof(float));
    uint32_t y_bytes = impl_->align_up(W.rows * sizeof(float));
    // Flush if arena or transient ring is near capacity
    if (impl_->arena_cursor + x_bytes + y_bytes > Impl::ARENA_BYTES ||
        (W.is_transient && (impl_->transient_cursor + 2ULL * 1024 * 1024 > Impl::TRANSIENT_BYTES ||
                            impl_->ds_ring_cursor + 1 >= impl_->ds_ring.size()))) {
        impl_->submit_and_readback(cpu_fallback_);
    }

    uint32_t x_off = impl_->arena_cursor;
    impl_->arena_cursor += x_bytes;
    uint32_t y_off = impl_->arena_cursor;
    impl_->arena_cursor += y_bytes;

    // Keep batches 100% barrier-free for maximum GPU SM concurrency; FWHT runs in L1 cache / parallel OpenMP readback
    bool gpu_sin = false;
    bool gpu_sout = false;

    if (gpu_sin) {
        std::memcpy(static_cast<uint8_t*>(impl_->buf_arena.mapped) + x_off, x, W.cols * sizeof(float));
    } else {
        thread_local std::vector<float> xr_tmp;
        const float* xr_src = x;
        if (!W.x_is_prerotated) {
            if (W.fmt == QuantFmt::NVFP4R && W.s_blk) {
                xr_tmp.resize(W.cols);
                block16_rht_in(x, W.s_blk, xr_tmp.data(), W.cols);
                xr_src = xr_tmp.data();
            } else if (W.s_in) {
                xr_tmp.resize(W.cols);
                for (uint32_t c = 0; c < W.cols; ++c) xr_tmp[c] = x[c] * W.s_in[c];
                fwht_pow2_inplace(xr_tmp.data(), W.cols);
                xr_src = xr_tmp.data();
            }
        }
        if (W.fmt == QuantFmt::Q4_0 && impl_->pipe_q4_0_dp4a) {
            thread_local Q8Vec qx;
            CpuNeonBackend::quantize_q8_0(xr_src, W.cols, qx);
            const uint32_t nb = W.cols / 32;
            struct GpuQ8Block { int8_t q[32]; float scale; int32_t sum8; uint32_t p0, p1; };
            auto* dst = reinterpret_cast<GpuQ8Block*>(static_cast<uint8_t*>(impl_->buf_arena.mapped) + x_off);
            for (uint32_t b = 0; b < nb; ++b) {
                std::memcpy(dst[b].q, qx.q.data() + static_cast<size_t>(b) * 32, 32);
                dst[b].scale = qx.s[b];
                dst[b].sum8  = qx.sum8[b];
                dst[b].p0 = 0; dst[b].p1 = 0;
            }
        } else {
            std::memcpy(static_cast<uint8_t*>(impl_->buf_arena.mapped) + x_off, xr_src, W.cols * sizeof(float));
        }
    }

    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    uint32_t push_buf[16] = {};
    uint32_t push_sz = 0;

    if (is_rtr_fmt(W.fmt) && impl_->pipe_rtr) {
        RtrSchedule s = get_rtr_schedule(W.fmt);
        uint32_t wpr = rtr_wpr(W.cols, W.fmt);
        size_t codes_sz = static_cast<size_t>(W.rows) * wpr * sizeof(uint32_t);
        VkBuffer b2 = impl_->get_or_upload_cached(W.lut, 4096 * sizeof(float), false);
        if (W.is_transient) {
            uint32_t off0 = impl_->alloc_transient(W.codes, codes_sz, false);
            uint32_t off1 = W.scales_f32
                ? impl_->alloc_transient(W.scales_f32, W.rows * sizeof(float), false)
                : impl_->alloc_transient(W.scales_f16, W.rows * sizeof(uint16_t), true);
            ds = impl_->bind_transient_ds(impl_->buf_transient.buffer, off0, codes_sz,
                                          impl_->buf_transient.buffer, off1, W.rows * sizeof(float), b2);
        } else {
            VkBuffer b0 = impl_->get_or_upload_cached(W.codes, codes_sz, false);
            VkBuffer b1 = W.scales_f32
                ? impl_->get_or_upload_cached(W.scales_f32, W.rows * sizeof(float), false)
                : impl_->get_or_upload_cached(W.scales_f16, W.rows * sizeof(uint16_t), true);
            ds = impl_->get_or_create_ds(b0, b1, b2);
        }
        pipe = impl_->pipe_rtr;
        uint32_t pc[9] = {W.rows, W.cols, wpr, s.period, s.bits_per_period,
                          s.offsets[0], s.offsets[1], s.offsets[2], s.offsets[3]};
        std::memcpy(push_buf, pc, sizeof(pc));
        push_sz = sizeof(pc);
    } else if (is_lm_fmt(W.fmt) && impl_->pipe_lm) {
        uint32_t mode = 8, stride = W.cols, lut_n = 256;
        if (W.fmt == QuantFmt::LM4) { mode = 4; stride = W.cols / 2; lut_n = 16; }
        else if (W.fmt == QuantFmt::LM5) { mode = 5; stride = (5 * W.cols) / 8; lut_n = 32; }
        else if (W.fmt == QuantFmt::LM6) { mode = 6; stride = (3 * W.cols) / 4; lut_n = 64; }
        size_t codes_sz = static_cast<size_t>(W.rows) * stride;
        VkBuffer b2 = impl_->get_or_upload_cached(W.lut, lut_n * sizeof(float), false);
        if (W.is_transient) {
            uint32_t off0 = impl_->alloc_transient(W.codes, codes_sz, false);
            uint32_t off1 = W.scales_f32
                ? impl_->alloc_transient(W.scales_f32, W.rows * sizeof(float), false)
                : impl_->alloc_transient(W.scales_f16, W.rows * sizeof(uint16_t), true);
            ds = impl_->bind_transient_ds(impl_->buf_transient.buffer, off0, codes_sz,
                                          impl_->buf_transient.buffer, off1, W.rows * sizeof(float), b2);
        } else {
            VkBuffer b0 = impl_->get_or_upload_cached(W.codes, codes_sz, false);
            VkBuffer b1 = W.scales_f32
                ? impl_->get_or_upload_cached(W.scales_f32, W.rows * sizeof(float), false)
                : impl_->get_or_upload_cached(W.scales_f16, W.rows * sizeof(uint16_t), true);
            ds = impl_->get_or_create_ds(b0, b1, b2);
        }
        pipe = impl_->pipe_lm;
        uint32_t pc[4] = {W.rows, W.cols, mode, stride};
        std::memcpy(push_buf, pc, sizeof(pc));
        push_sz = sizeof(pc);
    } else if (W.fmt == QuantFmt::NVFP4R && impl_->pipe_nvfp4) {
        size_t codes_sz = static_cast<size_t>(W.rows) * (W.cols / 2);
        size_t sc_sz    = static_cast<size_t>(W.rows) * (W.cols / 16);
        VkBuffer b2 = impl_->buf_e4m3.buffer;
        if (W.is_transient) {
            uint32_t off0 = impl_->alloc_transient(W.codes, codes_sz, false);
            uint32_t off1 = impl_->alloc_transient(W.block_scales, sc_sz, false);
            ds = impl_->bind_transient_ds(impl_->buf_transient.buffer, off0, codes_sz,
                                          impl_->buf_transient.buffer, off1, sc_sz, b2);
        } else {
            VkBuffer b0 = impl_->get_or_upload_cached(W.codes, codes_sz, false);
            VkBuffer b1 = impl_->get_or_upload_cached(W.block_scales, sc_sz, false);
            ds = impl_->get_or_create_ds(b0, b1, b2);
        }
        pipe = impl_->pipe_nvfp4;
        struct { uint32_t rows, cols; float outer; uint32_t pad; } pc{W.rows, W.cols, W.outer, 0};
        std::memcpy(push_buf, &pc, sizeof(pc));
        push_sz = sizeof(pc);
    } else if (W.fmt == QuantFmt::Q4_0 && (impl_->pipe_q4_0_dp4a || impl_->pipe_q4_0)) {
        size_t codes_sz = static_cast<size_t>(W.rows) * (W.cols / 2);
        size_t sc_sz    = static_cast<size_t>(W.rows) * (W.cols / 32) * sizeof(uint16_t);
        if (W.is_transient) {
            uint32_t off0 = impl_->alloc_transient(W.codes, codes_sz, false);
            uint32_t off1 = impl_->alloc_transient(W.scales_f16, sc_sz, false);
            ds = impl_->bind_transient_ds(impl_->buf_transient.buffer, off0, codes_sz,
                                          impl_->buf_transient.buffer, off1, sc_sz, impl_->buf_dummy.buffer);
        } else {
            VkBuffer b0 = impl_->get_or_upload_cached(W.codes, codes_sz, false);
            VkBuffer b1 = impl_->get_or_upload_cached(W.scales_f16, sc_sz, false);
            ds = impl_->get_or_create_ds(b0, b1, impl_->buf_dummy.buffer);
        }
        pipe = impl_->pipe_q4_0_dp4a ? impl_->pipe_q4_0_dp4a : impl_->pipe_q4_0;
        uint32_t pc[4] = {W.rows, W.cols, 0u, 0u};
        std::memcpy(push_buf, pc, sizeof(pc));
        push_sz = sizeof(pc);
    } else if (W.fmt == QuantFmt::FP16 && impl_->pipe_fp16) {
        size_t w_sz = static_cast<size_t>(W.rows) * W.cols * sizeof(uint16_t);
        VkBuffer b0 = impl_->get_or_upload_cached(W.dense_u16, w_sz, false);
        ds = impl_->get_or_create_ds(b0, impl_->buf_dummy.buffer, impl_->buf_dummy.buffer);
        pipe = impl_->pipe_fp16;
        uint32_t pc[4] = {W.rows, W.cols, (W.dense_dtype == DType::F16 ? 1u : 0u), 0u};
        std::memcpy(push_buf, pc, sizeof(pc));
        push_sz = sizeof(pc);
    }

    if (!pipe || !ds) {
        cpu_fallback_.packed_gemv(W, x, y);
        return;
    }

    impl_->ensure_recording();
    if (gpu_sin) {
        VkBuffer b_sin = impl_->get_or_upload_cached(W.s_in, W.cols * sizeof(float), false);
        impl_->record_fwht(x_off, x_off, W.cols, 0u, b_sin);
    }

    uint32_t dyn_offs[2] = {x_off, y_off};

    uint32_t groups_x = (is_lm_fmt(W.fmt) || W.fmt == QuantFmt::Q4_0) ? ((W.rows + 3u) / 4u) : W.rows;
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_layout,
                            0, 1, &ds, 2, dyn_offs);
    vkCmdPushConstants(impl_->cmd_buf, impl_->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_sz, push_buf);
    vkCmdDispatch(impl_->cmd_buf, groups_x, 1, 1);
    impl_->dispatches_in_batch += 1;

    if (gpu_sout) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(impl_->cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        VkBuffer b_sout = impl_->get_or_upload_cached(W.s_out, W.rows * sizeof(float), false);
        impl_->record_fwht(y_off, y_off, W.rows, 1u, b_sout);
    }

    impl_->pending.push_back(PendingReadback{
        y, y_off, W.rows, W.fmt, gpu_sout ? nullptr : W.s_out, W.row_scale,
        W.lora_A, W.lora_B, W.lora_rank, W.cols, x
    });

    if (!impl_->in_batch) {
        impl_->submit_and_readback(cpu_fallback_);
    }
}

void VulkanBackend::dense_gemv_f32(const float* W, uint32_t rows, uint32_t cols, const float* x, float* y) {
    cpu_fallback_.dense_gemv_f32(W, rows, cols, x, y);
}

void VulkanBackend::rmsnorm_1plus(const float* x, const float* w, float* y,
                                  uint32_t dim, float eps, uint32_t group_size) {
    cpu_fallback_.rmsnorm_1plus(x, w, y, dim, eps, group_size);
}

void VulkanBackend::rmsnorm_gated(const float* x, const float* gate, const float* w, float* y,
                                  uint32_t dim, float eps, bool use_silu) {
    cpu_fallback_.rmsnorm_gated(x, gate, w, y, dim, eps, use_silu);
}

// ==================== GPU-Resident Vulkan 1.3 OpSDot Graph API ====================

bool VulkanBackend::has_gpu_graph() const {
    return ready_ && impl_ && impl_->graph_ready;
}

uint32_t VulkanBackend::graph_align(uint32_t bytes) const {
    return impl_->align_up(bytes);
}

float* VulkanBackend::graph_act_ptr() {
    return static_cast<float*>(impl_->buf_arena.mapped);
}

float* VulkanBackend::graph_param_ptr() {
    return static_cast<float*>(impl_->buf_param.mapped);
}

void VulkanBackend::graph_init_buffers(size_t param_bytes, size_t conv_state_bytes,
                                       size_t rec_state_bytes, size_t kv_cache_bytes) {
    if (!impl_->graph_ready) return;
    impl_->buf_param.destroy(impl_->device);
    impl_->buf_conv_state.destroy(impl_->device);
    impl_->buf_rec_state.destroy(impl_->device);
    impl_->buf_kv_cache.destroy(impl_->device);

    create_host_buffer(impl_->device, impl_->phys, impl_->buf_param,      std::max<size_t>(param_bytes, 64),      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    create_host_buffer(impl_->device, impl_->phys, impl_->buf_conv_state, std::max<size_t>(conv_state_bytes, 64), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    create_host_buffer(impl_->device, impl_->phys, impl_->buf_rec_state,  std::max<size_t>(rec_state_bytes, 64),  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    create_host_buffer(impl_->device, impl_->phys, impl_->buf_kv_cache,   std::max<size_t>(kv_cache_bytes, 64),   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    auto alloc_ds = [&](VkDescriptorSetLayout layout) -> VkDescriptorSet {
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = impl_->ds_pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        vkAllocateDescriptorSets(impl_->device, &ai, &ds);
        return ds;
    };
    auto bind2 = [&](VkDescriptorSet ds, VkBuffer b0, VkBuffer b1) {
        VkDescriptorBufferInfo bi[2] = {{b0, 0, VK_WHOLE_SIZE}, {b1, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet w[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = ds; w[i].dstBinding = i;
            w[i].descriptorCount = 1; w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(impl_->device, 2, w, 0, nullptr);
    };
    auto bind3 = [&](VkDescriptorSet ds, VkBuffer b0, VkBuffer b1, VkBuffer b2) {
        VkDescriptorBufferInfo bi[3] = {{b0, 0, VK_WHOLE_SIZE}, {b1, 0, VK_WHOLE_SIZE}, {b2, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet w[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = ds; w[i].dstBinding = i;
            w[i].descriptorCount = 1; w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(impl_->device, 3, w, 0, nullptr);
    };

    if (!impl_->ds_quant_q8)  impl_->ds_quant_q8  = alloc_ds(impl_->graph_ds2_layout);
    if (!impl_->ds_act_param) impl_->ds_act_param = alloc_ds(impl_->graph_ds2_layout);
    if (!impl_->ds_gdn_conv)  impl_->ds_gdn_conv  = alloc_ds(impl_->graph_ds3_layout);
    if (!impl_->ds_gdn_step)  impl_->ds_gdn_step  = alloc_ds(impl_->graph_ds3_layout);
    if (!impl_->ds_qsa)       impl_->ds_qsa       = alloc_ds(impl_->graph_ds3_layout);

    bind2(impl_->ds_quant_q8,  impl_->buf_arena.buffer, impl_->buf_arena.buffer);
    bind2(impl_->ds_act_param, impl_->buf_arena.buffer, impl_->buf_param.buffer);
    bind3(impl_->ds_gdn_conv,  impl_->buf_arena.buffer, impl_->buf_param.buffer, impl_->buf_conv_state.buffer);
    bind3(impl_->ds_gdn_step,  impl_->buf_arena.buffer, impl_->buf_param.buffer, impl_->buf_rec_state.buffer);
    bind3(impl_->ds_qsa,       impl_->buf_arena.buffer, impl_->buf_param.buffer, impl_->buf_kv_cache.buffer);
    graph_reset_state();
}

void VulkanBackend::graph_reset_state() {
    if (!impl_->graph_ready) return;
    if (impl_->buf_conv_state.mapped) std::memset(impl_->buf_conv_state.mapped, 0, static_cast<size_t>(impl_->buf_conv_state.capacity));
    if (impl_->buf_rec_state.mapped)  std::memset(impl_->buf_rec_state.mapped,  0, static_cast<size_t>(impl_->buf_rec_state.capacity));
    if (impl_->buf_kv_cache.mapped)   std::memset(impl_->buf_kv_cache.mapped,   0, static_cast<size_t>(impl_->buf_kv_cache.capacity));
}

void VulkanBackend::graph_begin() {
    impl_->ensure_recording();
}

void VulkanBackend::graph_barrier() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(impl_->cmd_buf,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VulkanBackend::graph_submit_and_wait() {
    if (!impl_->cmd_recording) return;
    vkEndCommandBuffer(impl_->cmd_buf);
    impl_->cmd_recording = false;

    auto tw0 = std::chrono::steady_clock::now();
    vkResetFences(impl_->device, 1, &impl_->fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &impl_->cmd_buf;
    if (vkQueueSubmit(impl_->queue, 1, &si, impl_->fence) != VK_SUCCESS) {
        throw std::runtime_error("vkQueueSubmit failed in graph_submit_and_wait");
    }
    vkWaitForFences(impl_->device, 1, &impl_->fence, VK_TRUE, UINT64_MAX);
    auto tw1 = std::chrono::steady_clock::now();
    impl_->prof_submits += 1;
    impl_->prof_dispatches += impl_->dispatches_in_batch;
    impl_->prof_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    impl_->dispatches_in_batch = 0;
    impl_->transient_cursor = 0;
    impl_->ds_ring_cursor = 0;
}

void VulkanBackend::graph_quantize_q8(uint32_t src_f32_off, uint32_t dst_blk_off, uint32_t cols) {
    uint32_t nb = cols / 32u;
    uint32_t pc[4] = {src_f32_off, dst_blk_off, nb, 0u};
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_quant_q8);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->graph_pl2, 0, 1, &impl_->ds_quant_q8, 0, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->graph_pl2, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(impl_->cmd_buf, nb, 1, 1);
    impl_->dispatches_in_batch += 1;
}

void VulkanBackend::graph_rmsnorm(uint32_t src_off, uint32_t dst_off, uint32_t w_off, uint32_t groups,
                                  uint32_t group_size, float eps, bool w_broadcast) {
    struct { uint32_t s, d, w, gs; float eps; uint32_t bc; } pc{src_off, dst_off, w_off, group_size, eps, w_broadcast ? 1u : 0u};
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_rmsnorm);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->graph_pl2, 0, 1, &impl_->ds_act_param, 0, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->graph_pl2, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(impl_->cmd_buf, groups, 1, 1);
    impl_->dispatches_in_batch += 1;
}

void VulkanBackend::graph_hc_mix(uint32_t h_off, uint32_t up_off, uint32_t vec_off, uint32_t inj_off,
                                 uint32_t H, uint32_t mode) {
    uint32_t pc[6] = {h_off, up_off, vec_off, inj_off, H, mode};
    uint32_t gx = (mode == 0u) ? 5u : ((H + 63u) / 64u);
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_hc_mix);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->graph_pl2, 0, 1, &impl_->ds_act_param, 0, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->graph_pl2, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(impl_->cmd_buf, gx, 1, 1);
    impl_->dispatches_in_batch += 1;
}

void VulkanBackend::graph_swiglu(uint32_t a_off, uint32_t b_off, uint32_t dst_off, uint32_t count) {
    uint32_t pc[9] = {a_off, b_off, dst_off, 0u, count, 0u, 0u, 0u, 0u};
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_swiglu);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->graph_pl2, 0, 1, &impl_->ds_act_param, 0, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->graph_pl2, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(impl_->cmd_buf, (count + 63u) / 64u, 1, 1);
    impl_->dispatches_in_batch += 1;
}

void VulkanBackend::graph_moe_combine(uint32_t sh_out_off, uint32_t exp_dn_off, uint32_t dst_off,
                                      uint32_t x_off, uint32_t sh_gate_w_off, uint32_t H, uint32_t K, uint32_t topw_off) {
    uint32_t pc[9] = {sh_out_off, exp_dn_off, dst_off, x_off, H, 1u, K, topw_off, sh_gate_w_off};
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_swiglu);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->graph_pl2, 0, 1, &impl_->ds_act_param, 0, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->graph_pl2, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(impl_->cmd_buf, (H + 63u) / 64u, 1, 1);
    impl_->dispatches_in_batch += 1;
}

void VulkanBackend::graph_gdn_conv1d(uint32_t qkv_off, uint32_t y_off, uint32_t w_off, uint32_t st_off, uint32_t qkv_dim) {
    uint32_t pc[5] = {qkv_off, y_off, w_off, st_off, qkv_dim};
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_gdn_conv1d);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->graph_pl3, 0, 1, &impl_->ds_gdn_conv, 0, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->graph_pl3, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(impl_->cmd_buf, (qkv_dim + 63u) / 64u, 1, 1);
    impl_->dispatches_in_batch += 1;
}

void VulkanBackend::graph_gdn_step(uint32_t x_off, uint32_t y_off, uint32_t z_off, uint32_t core_off,
                                   uint32_t prm_off, uint32_t rec_off, uint32_t H, uint32_t flags, float eps) {
    struct { uint32_t x, y, z, c, p, r, H, f; float eps; } pc{x_off, y_off, z_off, core_off, prm_off, rec_off, H, flags, eps};
    uint32_t n_vh = (flags >> 16u) & 0xFFu;
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_gdn_step);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->graph_pl3, 0, 1, &impl_->ds_gdn_step, 0, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->graph_pl3, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(impl_->cmd_buf, n_vh, 1, 1);
    impl_->dispatches_in_batch += 1;
}

void VulkanBackend::graph_qsa_kv_store(uint32_t k_off, uint32_t v_off, uint32_t knorm_off, uint32_t rope_off,
                                       uint32_t kc_off, uint32_t vc_off, uint32_t pos, uint32_t max_ctx,
                                       uint32_t rot_dim, float eps, uint32_t Hkv) {
    struct { uint32_t k, v, kn, rp, kc, vc, pos, mc, rd; float eps; } pc{k_off, v_off, knorm_off, rope_off, kc_off, vc_off, pos, max_ctx, rot_dim, eps};
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_qsa_kv);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->graph_pl3, 0, 1, &impl_->ds_qsa, 0, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->graph_pl3, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(impl_->cmd_buf, Hkv, 1, 1);
    impl_->dispatches_in_batch += 1;
}

void VulkanBackend::graph_qsa_attn(uint32_t q_off, uint32_t out_off, uint32_t qnorm_off, uint32_t rope_off,
                                   uint32_t kc_off, uint32_t vc_off, uint32_t seq_len, uint32_t max_ctx,
                                   uint32_t rep, uint32_t rot_dim, float eps, uint32_t Hq) {
    struct { uint32_t q, o, qn, rp, kc, vc, sl, mc, rr; float eps; } pc{q_off, out_off, qnorm_off, rope_off, kc_off, vc_off, seq_len, max_ctx, (rot_dim << 16u) | (rep & 0xFFFFu), eps};
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_qsa_attn);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->graph_pl3, 0, 1, &impl_->ds_qsa, 0, nullptr);
    vkCmdPushConstants(impl_->cmd_buf, impl_->graph_pl3, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(impl_->cmd_buf, Hq, 1, 1);
    impl_->dispatches_in_batch += 1;
}

void VulkanBackend::graph_q4_0_gemv(const PackedMatrixView& W, uint32_t q8_byte_off, uint32_t y_byte_off) {
    size_t codes_sz = static_cast<size_t>(W.rows) * (W.cols / 2);
    size_t sc_sz    = static_cast<size_t>(W.rows) * (W.cols / 32) * sizeof(uint16_t);
    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (W.is_transient) {
        uint32_t off0 = impl_->alloc_transient(W.codes, codes_sz, false);
        uint32_t off1 = impl_->alloc_transient(W.scales_f16, sc_sz, false);
        ds = impl_->bind_transient_ds(impl_->buf_transient.buffer, off0, codes_sz,
                                      impl_->buf_transient.buffer, off1, sc_sz, impl_->buf_dummy.buffer);
    } else {
        VkBuffer b0 = impl_->get_or_upload_cached(W.codes, codes_sz, false);
        VkBuffer b1 = impl_->get_or_upload_cached(W.scales_f16, sc_sz, false);
        ds = impl_->get_or_create_ds(b0, b1, impl_->buf_dummy.buffer);
    }
    uint32_t dyn_offs[2] = {q8_byte_off, y_byte_off};
    uint32_t pc[4] = {W.rows, W.cols, 0u, 0u};
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_q4_0_dp4a);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_layout, 0, 1, &ds, 2, dyn_offs);
    vkCmdPushConstants(impl_->cmd_buf, impl_->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(impl_->cmd_buf, (W.rows + 3u) / 4u, 1, 1);
    impl_->dispatches_in_batch += 1;
}

void VulkanBackend::graph_q8_0_router(const int8_t* wq, const float* ws, uint32_t rows, uint32_t cols,
                                      uint32_t q8_byte_off, uint32_t y_byte_off) {
    size_t wq_sz = static_cast<size_t>(rows) * cols;
    size_t ws_sz = static_cast<size_t>(rows) * (cols / 32) * sizeof(float);
    VkBuffer b0 = impl_->get_or_upload_cached(wq, wq_sz, false);
    VkBuffer b1 = impl_->get_or_upload_cached(ws, ws_sz, false);
    VkDescriptorSet ds = impl_->get_or_create_ds(b0, b1, impl_->buf_dummy.buffer);
    uint32_t dyn_offs[2] = {q8_byte_off, y_byte_off};
    uint32_t pc[4] = {rows, cols, 0u, 0u};
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_router_q8_dp4a);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_layout, 0, 1, &ds, 2, dyn_offs);
    vkCmdPushConstants(impl_->cmd_buf, impl_->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(impl_->cmd_buf, (rows + 3u) / 4u, 1, 1);
    impl_->dispatches_in_batch += 1;
}

void VulkanBackend::graph_set_cold_cache_bytes(size_t max_bytes) {
    impl_->cold_gpu_max_bytes = max_bytes;
}

bool VulkanBackend::graph_has_cold_expert(uint64_t key) const {
    return impl_->cold_gpu_cache.find(key) != impl_->cold_gpu_cache.end();
}

void VulkanBackend::graph_upload_cold_expert(uint64_t key,
                                             const uint8_t* gu_codes, size_t gu_codes_sz,
                                             const uint16_t* gu_sc,   size_t gu_sc_sz,
                                             const uint8_t* dn_codes, size_t dn_codes_sz,
                                             const uint16_t* dn_sc,   size_t dn_sc_sz) {
    auto it = impl_->cold_gpu_cache.find(key);
    if (it != impl_->cold_gpu_cache.end()) {
        impl_->cold_gpu_lru.splice(impl_->cold_gpu_lru.begin(), impl_->cold_gpu_lru, it->second.lru_it);
        return;
    }

    uint32_t off_gu_c = 0;
    uint32_t off_gu_s = impl_->align_up(static_cast<uint32_t>(gu_codes_sz));
    uint32_t off_dn_c = impl_->align_up(off_gu_s + static_cast<uint32_t>(gu_sc_sz));
    uint32_t off_dn_s = impl_->align_up(off_dn_c + static_cast<uint32_t>(dn_codes_sz));
    size_t total_sz   = impl_->align_up(off_dn_s + static_cast<uint32_t>(dn_sc_sz));

    Impl::ColdGpuEntry entry;
    bool reused = false;
    // Recycle oldest victim's VkBuffer & descriptor sets in-place when cache is full!
    if (impl_->cold_gpu_bytes + total_sz > impl_->cold_gpu_max_bytes && !impl_->cold_gpu_lru.empty()) {
        uint64_t victim = impl_->cold_gpu_lru.back();
        impl_->cold_gpu_lru.pop_back();
        auto vit = impl_->cold_gpu_cache.find(victim);
        if (vit != impl_->cold_gpu_cache.end()) {
            if (vit->second.buf.capacity == total_sz && vit->second.buf.mapped) {
                entry = std::move(vit->second);
                reused = true;
            } else {
                impl_->cold_gpu_bytes -= static_cast<size_t>(vit->second.buf.capacity);
                vit->second.buf.destroy(impl_->device);
            }
            impl_->cold_gpu_cache.erase(vit);
        }
    }

    if (!reused) {
        create_host_buffer(impl_->device, impl_->phys, entry.buf, total_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        impl_->cold_gpu_bytes += total_sz;
        VkDescriptorSetLayout layouts[2] = {impl_->ds_layout, impl_->ds_layout};
        VkDescriptorSet dss[2] = {};
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = impl_->ds_pool;
        ai.descriptorSetCount = 2;
        ai.pSetLayouts = layouts;
        if (vkAllocateDescriptorSets(impl_->device, &ai, dss) != VK_SUCCESS) {
            throw std::runtime_error("cold_gpu_cache descriptor pool exhausted");
        }
        entry.ds_gu = dss[0];
        entry.ds_dn = dss[1];

        auto write_ds = [&](VkDescriptorSet ds, uint32_t oc, size_t sc, uint32_t os, size_t ss) {
            VkDescriptorBufferInfo bi[5] = {
                {entry.buf.buffer, oc, sc},
                {entry.buf.buffer, os, ss},
                {impl_->buf_dummy.buffer, 0, 64},
                {impl_->buf_arena.buffer, 0, Impl::X_BIND_RANGE},
                {impl_->buf_arena.buffer, 0, Impl::Y_BIND_RANGE},
            };
            VkWriteDescriptorSet w[5]{};
            for (uint32_t i = 0; i < 5; ++i) {
                w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[i].dstSet = ds; w[i].dstBinding = i; w[i].descriptorCount = 1;
                w[i].descriptorType = (i >= 3) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w[i].pBufferInfo = &bi[i];
            }
            vkUpdateDescriptorSets(impl_->device, 5, w, 0, nullptr);
        };
        write_ds(entry.ds_gu, off_gu_c, gu_codes_sz, off_gu_s, gu_sc_sz);
        write_ds(entry.ds_dn, off_dn_c, dn_codes_sz, off_dn_s, dn_sc_sz);
    }

    auto* base = static_cast<uint8_t*>(entry.buf.mapped);
    std::memcpy(base + off_gu_c, gu_codes, gu_codes_sz);
    std::memcpy(base + off_gu_s, gu_sc,    gu_sc_sz);
    std::memcpy(base + off_dn_c, dn_codes, dn_codes_sz);
    std::memcpy(base + off_dn_s, dn_sc,    dn_sc_sz);

    impl_->cold_gpu_lru.push_front(key);
    entry.lru_it = impl_->cold_gpu_lru.begin();
    impl_->cold_gpu_cache.emplace(key, std::move(entry));
}

void VulkanBackend::graph_dispatch_cold_expert(uint64_t key, bool is_dn, uint32_t rows, uint32_t cols,
                                               uint32_t q8_byte_off, uint32_t y_byte_off) {
    auto& entry = impl_->cold_gpu_cache.at(key);
    impl_->cold_gpu_lru.splice(impl_->cold_gpu_lru.begin(), impl_->cold_gpu_lru, entry.lru_it);
    VkDescriptorSet ds = is_dn ? entry.ds_dn : entry.ds_gu;
    uint32_t dyn_offs[2] = {q8_byte_off, y_byte_off};
    uint32_t pc[4] = {rows, cols, 0u, 0u};
    vkCmdBindPipeline(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_q4_0_dp4a);
    vkCmdBindDescriptorSets(impl_->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_layout, 0, 1, &ds, 2, dyn_offs);
    vkCmdPushConstants(impl_->cmd_buf, impl_->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(impl_->cmd_buf, (rows + 3u) / 4u, 1, 1);
    impl_->dispatches_in_batch += 1;
}

#else // !LAMQ_HAS_VULKAN

struct VulkanBackend::Impl {};
VulkanBackend::VulkanBackend() : impl_(std::make_unique<Impl>()) {}
VulkanBackend::~VulkanBackend() = default;
bool VulkanBackend::init(const std::string&) { ready_ = false; return false; }
void VulkanBackend::begin_batch() {}
void VulkanBackend::batch_barrier() {}
void VulkanBackend::flush_batch() {}
void VulkanBackend::packed_gemv(const PackedMatrixView& W, const float* x, float* y) { cpu_fallback_.packed_gemv(W, x, y); }
void VulkanBackend::dense_gemv_f32(const float* W, uint32_t rows, uint32_t cols, const float* x, float* y) { cpu_fallback_.dense_gemv_f32(W, rows, cols, x, y); }
void VulkanBackend::rmsnorm_1plus(const float* x, const float* w, float* y, uint32_t dim, float eps, uint32_t group_size) { cpu_fallback_.rmsnorm_1plus(x, w, y, dim, eps, group_size); }
void VulkanBackend::rmsnorm_gated(const float* x, const float* gate, const float* w, float* y, uint32_t dim, float eps, bool use_silu) { cpu_fallback_.rmsnorm_gated(x, gate, w, y, dim, eps, use_silu); }
bool VulkanBackend::has_gpu_graph() const { return false; }
void VulkanBackend::graph_init_buffers(size_t, size_t, size_t, size_t) {}
void VulkanBackend::graph_reset_state() {}
float* VulkanBackend::graph_act_ptr() { return nullptr; }
float* VulkanBackend::graph_param_ptr() { return nullptr; }
uint32_t VulkanBackend::graph_align(uint32_t b) const { return b; }
void VulkanBackend::graph_begin() {}
void VulkanBackend::graph_barrier() {}
void VulkanBackend::graph_submit_and_wait() {}
void VulkanBackend::graph_quantize_q8(uint32_t, uint32_t, uint32_t) {}
void VulkanBackend::graph_rmsnorm(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, bool) {}
void VulkanBackend::graph_hc_mix(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}
void VulkanBackend::graph_swiglu(uint32_t, uint32_t, uint32_t, uint32_t) {}
void VulkanBackend::graph_moe_combine(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}
void VulkanBackend::graph_gdn_conv1d(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}
void VulkanBackend::graph_gdn_step(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float) {}
void VulkanBackend::graph_qsa_kv_store(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t) {}
void VulkanBackend::graph_qsa_attn(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t) {}
void VulkanBackend::graph_q4_0_gemv(const PackedMatrixView&, uint32_t, uint32_t) {}
void VulkanBackend::graph_q8_0_router(const int8_t*, const float*, uint32_t, uint32_t, uint32_t, uint32_t) {}
void VulkanBackend::graph_set_cold_cache_bytes(size_t) {}
bool VulkanBackend::graph_has_cold_expert(uint64_t) const { return false; }
void VulkanBackend::graph_upload_cold_expert(uint64_t, const uint8_t*, size_t, const uint16_t*, size_t, const uint8_t*, size_t, const uint16_t*, size_t) {}
void VulkanBackend::graph_dispatch_cold_expert(uint64_t, bool, uint32_t, uint32_t, uint32_t, uint32_t) {}

#endif

std::unique_ptr<IComputeBackend> create_backend(const std::string& mode, const std::string& shader_dir) {
    if (mode == "vulkan" || mode == "auto") {
        auto vk = std::make_unique<VulkanBackend>();
        if (vk->init(shader_dir)) {
            // In "auto" mode, Mali/Immortalis GPUs have high per-submit fence latency (~5-7ms)
            // making 4-core ARM NEON big-core CPU 2x+ faster; keep Adreno & desktop GPUs on Vulkan.
            if (mode == "auto" && std::string(vk->name()).find("Mali") != std::string::npos) {
                return std::make_unique<CpuNeonBackend>();
            }
            return vk;
        }
        if (mode == "vulkan") {
            std::cerr << "[WARN] Vulkan requested but unavailable (or .spv missing in '"
                      << shader_dir << "'); falling back to CPU NEON backend.\n";
        }
    }
    return std::make_unique<CpuNeonBackend>();
}

} // namespace lamq
