#include "lamq/backend.hpp"
#include "lamq/codecs.hpp"
#include <chrono>
#include <cstdio>
#include <vector>
#include <vulkan/vulkan.h>

using namespace lamq;

int main(int argc, char** argv) {
    const char* sdir = (argc > 1) ? argv[1] : "/data/local/tmp/lamq/shaders";

    // Print Vulkan memory types & subgroup size
    VkInstance inst{};
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &inst) == VK_SUCCESS) {
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> devs(n);
        vkEnumeratePhysicalDevices(inst, &n, devs.data());
        if (n > 0) {
            VkPhysicalDeviceSubgroupProperties sp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sp};
            vkGetPhysicalDeviceProperties2(devs[0], &p2);
            printf("GPU: %s | API: %u.%u | SubgroupSize: %u | SupportedOps: 0x%x\n",
                   p2.properties.deviceName,
                   VK_VERSION_MAJOR(p2.properties.apiVersion),
                   VK_VERSION_MINOR(p2.properties.apiVersion),
                   sp.subgroupSize, sp.supportedOperations);
            VkPhysicalDeviceMemoryProperties mp{};
            vkGetPhysicalDeviceMemoryProperties(devs[0], &mp);
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
                printf("  MemType[%u]: heap=%u flags=0x%x (DL=%d HV=%d HC=%d CACHED=%d)\n",
                       i, mp.memoryTypes[i].heapIndex, mp.memoryTypes[i].propertyFlags,
                       !!(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
                       !!(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
                       !!(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
                       !!(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
            }
            uint32_t ext_cnt = 0;
            vkEnumerateDeviceExtensionProperties(devs[0], nullptr, &ext_cnt, nullptr);
            std::vector<VkExtensionProperties> exts(ext_cnt);
            vkEnumerateDeviceExtensionProperties(devs[0], nullptr, &ext_cnt, exts.data());
            for (const auto& e : exts) {
                std::string nm(e.extensionName);
                if (nm.find("dot_product") != std::string::npos ||
                    nm.find("float16") != std::string::npos ||
                    nm.find("16bit") != std::string::npos ||
                    nm.find("8bit") != std::string::npos ||
                    nm.find("cooperative") != std::string::npos) {
                    printf("  Ext: %s (v%u)\n", e.extensionName, e.specVersion);
                }
            }
        }
        vkDestroyInstance(inst, nullptr);
    }

    auto vk = create_backend("vulkan", sdir);
    auto cpu = create_backend("cpu", sdir);

    // Prepare 1 RTR3 matrix (4096 x 2048), 1 LM8 matrix (4096 x 2048), and 1 Q4_0 matrix (4096 x 2048)
    const uint32_t R = 4096, C = 2048;
    uint32_t wpr = rtr_wpr(C, QuantFmt::RTR3);
    std::vector<uint32_t> rtr_codes(static_cast<size_t>(R) * wpr, 0x12345678u);
    std::vector<uint8_t>  lm8_codes(static_cast<size_t>(R) * C, 42);
    std::vector<uint8_t>  q4_codes(static_cast<size_t>(R) * (C / 2), 0x35);
    std::vector<uint16_t> q4_scales(static_cast<size_t>(R) * (C / 32), f32_to_fp16(0.01f));
    std::vector<float> scales(R, 1.0f), lut_rtr(4096, 0.01f), lut_lm(256, 0.01f);
    std::vector<float> x(C, 0.1f), y(R, 0.0f);

    PackedMatrixView W_rtr{};
    W_rtr.fmt = QuantFmt::RTR3; W_rtr.rows = R; W_rtr.cols = C;
    W_rtr.codes = reinterpret_cast<const uint8_t*>(rtr_codes.data());
    W_rtr.scales_f32 = scales.data(); W_rtr.lut = lut_rtr.data();

    PackedMatrixView W_lm8{};
    W_lm8.fmt = QuantFmt::LM8; W_lm8.rows = R; W_lm8.cols = C;
    W_lm8.codes = lm8_codes.data();
    W_lm8.scales_f32 = scales.data(); W_lm8.lut = lut_lm.data();

    PackedMatrixView W_q4{};
    W_q4.fmt = QuantFmt::Q4_0; W_q4.rows = R; W_q4.cols = C;
    W_q4.codes = q4_codes.data();
    W_q4.scales_f16 = q4_scales.data();

    // Warmup
    vk->packed_gemv(W_rtr, x.data(), y.data());
    vk->packed_gemv(W_lm8, x.data(), y.data());
    vk->packed_gemv(W_q4,  x.data(), y.data());

    auto bench = [&](const char* name, IComputeBackend* b, const PackedMatrixView& W, int iters, bool batched, double bytes_mb) {
        auto t0 = std::chrono::steady_clock::now();
        if (batched) {
            b->begin_batch();
            for (int i = 0; i < iters; ++i) b->packed_gemv(W, x.data(), y.data());
            b->flush_batch();
        } else {
            for (int i = 0; i < iters; ++i) b->packed_gemv(W, x.data(), y.data());
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        double gbs = (bytes_mb / 1024.0) / (ms / 1000.0);
        printf("%-32s: %6.3f ms/call | %5.1f GB/s\n", name, ms, gbs);
    };

    double rtr_mb = static_cast<double>(rtr_codes.size() * 4) / (1024.0 * 1024.0);
    double lm8_mb = static_cast<double>(lm8_codes.size()) / (1024.0 * 1024.0);
    double q4_mb  = static_cast<double>(q4_codes.size() + q4_scales.size() * 2) / (1024.0 * 1024.0);

    bench("Vulkan Q4_0 (1 submit/call)",   vk.get(),  W_q4,  50, false, q4_mb);
    bench("Vulkan Q4_0 (batched 50x)",     vk.get(),  W_q4,  50, true,  q4_mb);
    bench("Vulkan LM8  (batched 50x)",     vk.get(),  W_lm8, 50, true,  lm8_mb);
    bench("Vulkan RTR3 (batched 50x)",     vk.get(),  W_rtr, 50, true,  rtr_mb);
    bench("CPU    Q4_0 (4096x2048)",       cpu.get(), W_q4,  20, false, q4_mb);
    bench("CPU    LM8  (4096x2048)",       cpu.get(), W_lm8, 20, false, lm8_mb);
    return 0;
}
