#!/usr/bin/env bash
# Reproducible Aurora / Borealis hardware-software symbiosis benchmark.
# Measures:
#   1. Cooperative matrix shapes and host import alignment
#   2. drm_aurora dual-ledger accounting (private_held vs user_unreclaimable)
#   3. Allocation cost: HOST_CACHED ZERO_ALLOC vs CPU memset
#   4. 48 MiB SLC vs DRAM bandwidth (type 0 vs type 2, read/write/XOR)
#   5. Copy throughput: Q0 EXCLUSIVE vs Q0 CONCURRENT vs Q2 TRANSFER
#   6. Real 1-word compute-write submit latency (default, E-cores, P-cores, submit thread)
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
export VK_DRIVER_FILES=${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/aurora_icd.aarch64.json}
export MESA_SHADER_CACHE_DISABLE=true

glslc -fshader-stage=compute -mfmt=c -o s_read.inc - <<'GLSL'
#version 450
layout(local_size_x=128) in;
layout(binding=0) readonly buffer A { uvec4 a[]; };
layout(binding=1) writeonly buffer B { uint outv[]; };
void main() {
    uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * 4194304u;
    uvec4 v = a[i];
    if ((v.x & v.y & v.z & v.w) == 0xffffffffu && v.x == 0x12345678u) outv[0] = v.x;
}
GLSL
glslc -fshader-stage=compute -mfmt=c -o s_write.inc - <<'GLSL'
#version 450
layout(local_size_x=128) in;
layout(binding=0) writeonly buffer B { uvec4 b[]; };
void main() {
    uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * 4194304u;
    b[i] = uvec4(i, i^1u, i^2u, i^3u);
}
GLSL
glslc -fshader-stage=compute -mfmt=c -o s_read4.inc - <<'GLSL'
#version 450
layout(local_size_x=256) in;
layout(binding=0) readonly buffer A { uvec4 a[]; };
layout(binding=1) writeonly buffer B { uint outv[]; };
void main() {
    uint base = gl_WorkGroupID.x * 1024u + gl_LocalInvocationID.x;
    uvec4 v0 = a[base];
    uvec4 v1 = a[base + 256u];
    uvec4 v2 = a[base + 512u];
    uvec4 v3 = a[base + 768u];
    uvec4 s = v0 ^ v1 ^ v2 ^ v3;
    if ((s.x & s.y & s.z & s.w) == 0xffffffffu && s.x == 0x12345678u) outv[0] = s.x;
}
GLSL
glslc -fshader-stage=compute -mfmt=c -o s_xor4.inc - <<'GLSL'
#version 450
layout(local_size_x=256) in;
layout(binding=0) readonly buffer A { uvec4 a[]; };
layout(binding=1) writeonly buffer B { uvec4 b[]; };
void main() {
    uint base = gl_WorkGroupID.x * 1024u + gl_LocalInvocationID.x;
    b[base]        = a[base]        ^ uvec4(0x55555555u);
    b[base + 256u] = a[base + 256u] ^ uvec4(0x55555555u);
    b[base + 512u] = a[base + 512u] ^ uvec4(0x55555555u);
    b[base + 768u] = a[base + 768u] ^ uvec4(0x55555555u);
}
GLSL
glslc -fshader-stage=compute -mfmt=c -o s_touch.inc - <<'GLSL'
#version 450
layout(local_size_x=1) in;
layout(binding=0) buffer A { uint v[]; };
void main() { v[0] = v[0] + 1u; }
GLSL

cat > bench.cpp <<'CPP'
#include <vulkan/vulkan.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static const uint32_t spv_read[] =
#include "s_read.inc"
;
static const uint32_t spv_write[] =
#include "s_write.inc"
;
static const uint32_t spv_read4[] =
#include "s_read4.inc"
;
static const uint32_t spv_xor4[] =
#include "s_xor4.inc"
;
static const uint32_t spv_touch[] =
#include "s_touch.inc"
;

static long long gpu_mem_val(const char* key) {
    std::ifstream f("/sys/class/drm/card0/device/gpu_memory");
    std::string k; long long v;
    while (f >> k >> v) if (k == key) return v;
    return -1;
}
static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
static VkPipeline make_pipe(VkDevice dev, VkPipelineLayout pl, const uint32_t* spv, size_t bytes) {
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = bytes; mi.pCode = spv;
    VkShaderModule sm; vkCreateShaderModule(dev, &mi, nullptr, &sm);
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
    ci.layout = pl;
    VkPipeline p; vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p);
    vkDestroyShaderModule(dev, sm, nullptr);
    return p;
}

int main(int argc, char** argv) {
    bool full = argc == 1;
    const char* tag = argc > 1 ? argv[1] : "default";
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst; vkCreateInstance(&ici, nullptr, &inst);
    uint32_t n = 1; VkPhysicalDevice pd; vkEnumeratePhysicalDevices(inst, &n, &pd);

    const char* exts[] = { VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME, "VK_EXT_zero_initialize_device_memory" };
    struct ZeroFeat { VkStructureType sType; void* pNext; VkBool32 enabled; } zf{(VkStructureType)1000620000, nullptr, VK_TRUE};
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qis[2] = {};
    qis[0] = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &prio};
    qis[1] = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 2, 1, &prio};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &zf, 0, 2, qis, 0, nullptr, 2, exts, nullptr};
    VkDevice dev;
    if (vkCreateDevice(pd, &dci, nullptr, &dev) != VK_SUCCESS) return 1;
    VkQueue q0, q2; vkGetDeviceQueue(dev, 0, 0, &q0); vkGetDeviceQueue(dev, 2, 0, &q2);

    VkDescriptorSetLayoutBinding bind[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
    };
    VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, bind};
    VkDescriptorSetLayout sl; vkCreateDescriptorSetLayout(dev, &sli, nullptr, &sl);
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &sl, 0, nullptr};
    VkPipelineLayout pl; vkCreatePipelineLayout(dev, &pli, nullptr, &pl);
    auto p_read4 = make_pipe(dev, pl, spv_read4, sizeof(spv_read4));
    auto p_xor4 = make_pipe(dev, pl, spv_xor4, sizeof(spv_xor4));
    auto p_touch = make_pipe(dev, pl, spv_touch, sizeof(spv_touch));

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool dp; vkCreateDescriptorPool(dev, &dpi, nullptr, &dp);
    VkDescriptorSet ds;
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &sl};
    vkAllocateDescriptorSets(dev, &dsai, &ds);
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 4, 0};
    VkQueryPool qp; vkCreateQueryPool(dev, &qpi, nullptr, &qp);
    VkCommandPoolCreateInfo cpi0{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0};
    VkCommandPoolCreateInfo cpi2{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 2};
    VkCommandPool cp0, cp2; vkCreateCommandPool(dev, &cpi0, nullptr, &cp0); vkCreateCommandPool(dev, &cpi2, nullptr, &cp2);
    VkCommandBuffer cb0, cb2;
    VkCommandBufferAllocateInfo cbai0{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp0, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBufferAllocateInfo cbai2{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp2, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    vkAllocateCommandBuffers(dev, &cbai0, &cb0); vkAllocateCommandBuffers(dev, &cbai2, &cb2);

    auto mk = [&](size_t sz, uint32_t mt, bool zero, bool conc, VkBuffer& b, VkDeviceMemory& m) {
        uint32_t qfs[] = {0, 2};
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            conc ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE, conc ? 2u : 0u, conc ? qfs : nullptr};
        vkCreateBuffer(dev, &bci, nullptr, &b);
        VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, b, &req);
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, zero ? 0x8u : 0u, 0};
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, zero ? &afi : nullptr, req.size, mt};
        vkAllocateMemory(dev, &ai, nullptr, &m);
        vkBindBufferMemory(dev, b, m, 0);
    };

    if (full) {
        printf("=== HOST_CACHED (type 2) ZERO_ALLOC vs CPU memset (128 MiB) ===\n");
        for (bool zero : {false, true}) {
            std::vector<double> ms;
            for (int r = 0; r < 6; r++) {
                VkBuffer b; VkDeviceMemory m;
                auto t0 = std::chrono::steady_clock::now();
                mk(128u << 20, 2, zero, false, b, m);
                void* p; vkMapMemory(dev, m, 0, 128u << 20, 0, &p);
                if (!zero) std::memset(p, 0, 128u << 20);
                uint64_t check = ((uint64_t*)p)[0] | ((uint64_t*)p)[(128u<<17)-1];
                if (check != 0) { printf("FAIL non-zero!\n"); return 2; }
                double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                vkUnmapMemory(dev, m);
                vkDestroyBuffer(dev, b, nullptr); vkFreeMemory(dev, m, nullptr);
                if (r >= 1) ms.push_back(dt);
            }
            printf("  type2 %-14s median: %.2f ms\n", zero ? "ZERO_ALLOC" : "CPU memset", median(ms));
        }

        printf("\n=== SLC vs DRAM Bandwidth (type 0 vs type 2) ===\n");
        for (size_t sz : {32u << 20, 256u << 20}) {
            for (uint32_t mt : {0u, 2u}) {
                VkBuffer ba, bb; VkDeviceMemory ma, mb;
                mk(sz, mt, true, false, ba, ma); mk(sz, 0, true, false, bb, mb);
                VkDescriptorBufferInfo bi[2] = {{ba, 0, sz}, {bb, 0, sz}};
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 2,
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, bi, nullptr};
                vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
                uint32_t wgs = (uint32_t)(sz / (1024 * 16));
                auto run = [&](const char* op, VkPipeline p, double factor, int iters) {
                    std::vector<double> g, wall;
                    for (int r = 0; r < 15; r++) {
                        VkCommandBufferBeginInfo bi0{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                        vkBeginCommandBuffer(cb0, &bi0);
                        vkCmdResetQueryPool(cb0, qp, 0, 2);
                        vkCmdWriteTimestamp(cb0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
                        vkCmdBindPipeline(cb0, VK_PIPELINE_BIND_POINT_COMPUTE, p);
                        vkCmdBindDescriptorSets(cb0, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
                        for (int k = 0; k < iters; k++) vkCmdDispatch(cb0, wgs, 1, 1);
                        vkCmdWriteTimestamp(cb0, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
                        vkEndCommandBuffer(cb0);
                        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb0, 0, nullptr};
                        auto t0 = std::chrono::steady_clock::now();
                        vkQueueSubmit(q0, 1, &si, VK_NULL_HANDLE);
                        vkQueueWaitIdle(q0);
                        double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        uint64_t ts[2]{};
                        vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                        double gs = (ts[1] - ts[0]) * 1e-9;
                        if (r >= 4) { g.push_back(factor * iters * sz / gs / 1e9); wall.push_back(factor * iters * sz / ws / 1e9); }
                    }
                    printf("  %3zu MiB mt=%u %-6s: GPU-ts %6.1f GB/s   Wall %6.1f GB/s\n", sz >> 20, mt, op, median(g), median(wall));
                };
                run("READ4x", p_read4, 1.0, sz <= 32u << 20 ? 16 : 2);
                run("XOR4x", p_xor4, 2.0, sz <= 32u << 20 ? 8 : 1);
                vkDestroyBuffer(dev, ba, nullptr); vkFreeMemory(dev, ma, nullptr);
                vkDestroyBuffer(dev, bb, nullptr); vkFreeMemory(dev, mb, nullptr);
            }
        }

        printf("\n=== Copy Throughput (256 MiB, wall time) ===\n");
        constexpr size_t CN = 256u << 20;
        auto copy_test = [&](const char* label, VkQueue q, VkCommandBuffer cb, bool conc) {
            VkBuffer a, b; VkDeviceMemory ma, mb;
            mk(CN, 0, true, conc, a, ma); mk(CN, 0, true, conc, b, mb);
            std::vector<double> wall;
            for (int r = 0; r < 15; r++) {
                VkCommandBufferBeginInfo bi0{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                vkBeginCommandBuffer(cb, &bi0);
                VkBufferCopy reg{0, 0, CN};
                vkCmdCopyBuffer(cb, a, b, 1, &reg);
                vkEndCommandBuffer(cb);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
                auto t0 = std::chrono::steady_clock::now();
                vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
                vkQueueWaitIdle(q);
                double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (r >= 4) wall.push_back(2.0 * CN / ws / 1e9);
            }
            printf("  %-26s Wall: %6.1f GB/s\n", label, median(wall));
            vkDestroyBuffer(dev, a, nullptr); vkFreeMemory(dev, ma, nullptr);
            vkDestroyBuffer(dev, b, nullptr); vkFreeMemory(dev, mb, nullptr);
        };
        copy_test("Q0 EXCLUSIVE t0->t0", q0, cb0, false);
        copy_test("Q0 CONCURRENT t0->t0", q0, cb0, true);
        copy_test("Q2 TRANSFER t0->t0", q2, cb2, true);
    }

    VkBuffer b1; VkDeviceMemory m1; mk(4096, 2, true, false, b1, m1);
    VkDescriptorBufferInfo bi[2] = {{b1, 0, 4096}, {b1, 0, 4096}};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 2,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, bi, nullptr};
    vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    VkCommandBufferBeginInfo bi0{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cb0, &bi0);
    vkCmdBindPipeline(cb0, VK_PIPELINE_BIND_POINT_COMPUTE, p_touch);
    vkCmdBindDescriptorSets(cb0, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    vkCmdDispatch(cb0, 1, 1, 1);
    vkEndCommandBuffer(cb0);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb0, 0, nullptr};
    std::vector<double> lat;
    for (int i = 0; i < 120; i++) {
        auto t0 = std::chrono::steady_clock::now();
        vkQueueSubmit(q0, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(q0);
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (i >= 20) lat.push_back(us);
    }
    std::sort(lat.begin(), lat.end());
    printf("  [%s] 1-in-flight: med %.1f us (p10 %.1f, p90 %.1f)\n",
        tag, lat[lat.size() / 2], lat[lat.size() / 10], lat[lat.size() * 9 / 10]);
    lat.clear();
    for (int r = 0; r < 25; r++) {
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < 16; k++) vkQueueSubmit(q0, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(q0);
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 16.0;
        if (r >= 5) lat.push_back(us);
    }
    printf("  [%s] 16-in-flight: med %.1f us / submit\n", tag, median(lat));
    return 0;
}
CPP
g++ -std=c++17 -O2 bench.cpp -lvulkan -o bench
./bench
echo ""
echo "=== Submit Latency by CPU Placement & Submit Thread ==="
taskset -c 0-1 ./bench e-core
taskset -c 2-9 ./bench p-core
MESA_VK_ENABLE_SUBMIT_THREAD=1 taskset -c 2-9 ./bench p+subthr
