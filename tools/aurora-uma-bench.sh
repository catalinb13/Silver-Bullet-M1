#!/usr/bin/env bash
# M1 Max / Borealis. One GPU queue, five 128 MiB buffers. No persistent build.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json
export MESA_SHADER_CACHE_DISABLE=true
glslc -fshader-stage=compute -mfmt=c -o shader.inc - <<'GLSL'
#version 450
layout(local_size_x=128) in;
layout(binding=0) readonly buffer Source { uvec4 src[]; };
layout(binding=1) writeonly buffer Dest { uvec4 dst[]; };
void main() {
    uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * 4194304u;
    dst[i] = src[i] ^ uvec4(0x55555555);
}
GLSL
g++ -std=c++17 -O2 -x c++ - -lvulkan -o bench <<'CPP'
#include <vulkan/vulkan.hpp>
#include <chrono>
#include <iostream>
#include <numeric>
using namespace vk;
constexpr uint32_t shader[] =
#include "shader.inc"
;
constexpr size_t n = 128u << 20;
int main() {
    auto instance = createInstanceUnique({});
    auto gpu = instance->enumeratePhysicalDevices().at(0);
    auto m = gpu.getMemoryProperties();
    auto qf = gpu.getQueueFamilyProperties().at(0);
    if (!(qf.queueFlags & QueueFlagBits::eCompute) || m.memoryTypeCount != 3 ||
        m.memoryTypes[0].propertyFlags != MemoryPropertyFlags(1) ||
        m.memoryTypes[1].propertyFlags != MemoryPropertyFlags(7) ||
        m.memoryTypes[2].propertyFlags != MemoryPropertyFlags(15) ||
        gpu.getProperties().limits.maxStorageBufferRange < n) return 1;
    float priority = 1;
    DeviceQueueCreateInfo qi({},0,1,&priority);
    auto d = gpu.createDeviceUnique(DeviceCreateInfo({},1,&qi));
    auto queue = d->getQueue(0,0);
    std::array<UniqueDeviceMemory,5> mem;
    std::array<UniqueBuffer,5> buf;
    std::vector<uint32_t> input(n/4);
    std::iota(input.begin(),input.end(),0u);
    for (unsigned i=0;i<5;i++) {
        unsigned type = i==3 ? 0 : i==4 ? 2 : i;
        buf[i] = d->createBufferUnique({{},n,BufferUsageFlagBits::eStorageBuffer});
        auto req = d->getBufferMemoryRequirements(*buf[i]);
        if (!(req.memoryTypeBits & (1u<<type))) return 2;
        mem[i] = d->allocateMemoryUnique({req.size,type});
        d->bindBufferMemory(*buf[i],*mem[i],0);
        if (type) {
            void* p = d->mapMemory(*mem[i],0,n);
            std::memcpy(p,input.data(),n);
            d->unmapMemory(*mem[i]);
        }
    }
    auto module = d->createShaderModuleUnique({{},sizeof(shader),shader});
    constexpr auto storage = DescriptorType::eStorageBuffer;
    constexpr auto compute = ShaderStageFlagBits::eCompute;
    DescriptorSetLayoutBinding bindings[]={{0,storage,1,compute},{1,storage,1,compute}};
    auto sl = d->createDescriptorSetLayoutUnique({{},2,bindings});
    auto layout = d->createPipelineLayoutUnique({{},1,&*sl});
    auto pipe = d->createComputePipelineUnique({},{{},{{},compute,*module,"main"},*layout}).value;
    DescriptorPoolSize ps(storage,2);
    auto pool = d->createDescriptorPoolUnique({{},1,1,&ps});
    auto set = d->allocateDescriptorSets({*pool,1,&*sl})[0];
    auto cp = d->createCommandPoolUnique({CommandPoolCreateFlagBits::eResetCommandBuffer,0});
    auto cb = d->allocateCommandBuffers({*cp,CommandBufferLevel::ePrimary,1})[0];
    auto run = [&](int a,int b) {
        DescriptorBufferInfo bi[]={{*buf[a],0,n},{*buf[b],0,n}};
        WriteDescriptorSet w(set,0,0,2,storage,nullptr,bi);
        d->updateDescriptorSets(w,{});
        cb.begin(CommandBufferBeginInfo{});
        cb.bindPipeline(PipelineBindPoint::eCompute,*pipe);
        cb.bindDescriptorSets(PipelineBindPoint::eCompute,*layout,0,set,{});
        cb.dispatch(n/16/128/2,2,1);
        MemoryBarrier barrier(AccessFlagBits::eShaderWrite,AccessFlagBits::eHostRead |
            AccessFlagBits::eShaderRead | AccessFlagBits::eShaderWrite);
        cb.pipelineBarrier(PipelineStageFlagBits::eComputeShader,
            PipelineStageFlagBits::eHost | PipelineStageFlagBits::eComputeShader,{},barrier,{},{});
        cb.end();
        auto start=std::chrono::steady_clock::now();
        queue.submit(SubmitInfo(0,nullptr,nullptr,1,&cb));
        queue.waitIdle();
        return 2*n/std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()/1e9;
    };
    // Two XOR passes restore the original data. Check every word after timing.
    auto check = [&](int i) {
        auto p = static_cast<uint32_t*>(d->mapMemory(*mem[i],0,n));
        bool ok = std::equal(input.begin(),input.end(),p);
        d->unmapMemory(*mem[i]);
        if (!ok) throw std::runtime_error("round trip failed");
    };
    // 3 is a second private buffer and 4 is a second cached one.
    std::pair<int,int> paths[]={{1,0},{0,1},{2,0},{0,2},{2,4},{4,2},{2,0},{0,3},{3,0},{0,2}};
    std::vector<double> samples[10];
    for (int r=0;r<20;r++) {
        for (int j=0;j<10;j++) {
            auto [a,b]=paths[j];
            double t=run(a,b);
            if (r>=5) samples[j].push_back(t);
        }
        if (r==0) { check(1); check(2); }
    }
    check(1); check(2);
    auto report=[](std::vector<double>& s) {
        std::sort(s.begin(),s.end());
        std::cout << " median GB/s " << s[7] << " [min " << s.front() << ", max " << s.back() << "]\n";
    };
    for (int j : {0,1,2,3,4,7}) {
        auto [a,b]=paths[j];
        std::cout << a << " -> " << (b==3 ? 0 : b==4 ? 2 : b);
        report(samples[j]);
    }
    std::vector<uint32_t> output(n/4);
    for (int i : {1,2}) {
        auto p = d->mapMemory(*mem[i],0,n);
        for (bool read : {false,true}) {
            std::vector<double> times;
            for (int j=0;j<16;j++) {
                auto start=std::chrono::steady_clock::now();
                if (read) std::memcpy(output.data(),p,n);
                else std::memcpy(p,input.data(),n);
                asm volatile("" ::: "memory");
                if (j) times.push_back(n/std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()/1e9);
            }
            std::cout << "CPU " << (read ? "read " : "write ") << i;
            report(times);
        }
        d->unmapMemory(*mem[i]);
        if (input!=output) return 3;
    }
}
CPP
./bench
