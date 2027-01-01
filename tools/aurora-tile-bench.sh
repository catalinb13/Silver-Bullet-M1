#!/usr/bin/env bash
# Headless Aurora test. Measure the cost of storing a disposable second color
# attachment while keeping the first one identical and checking its pixels.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json
export MESA_SHADER_CACHE_DISABLE=true
glslc -fshader-stage=vert -mfmt=c -o vert.inc - <<'GLSL'
#version 450
void main() {
    vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0, 1);
}
GLSL
glslc -fshader-stage=frag -mfmt=c -o frag.inc - <<'GLSL'
#version 450
layout(location=0) out vec4 visible;
layout(location=1) out vec4 scratch;
void main() {
    uvec2 p = uvec2(gl_FragCoord.xy);
    visible = vec4(vec2(p & 255u) / 255.0, 0, 1);
    uint h = (p.x + 1920u*p.y) * 2654435761u;
    scratch = unpackUnorm4x8(h ^ (h >> 16));
}
GLSL
g++ -std=c++17 -O1 -x c++ - -lvulkan -o bench <<'CPP'
#include <vulkan/vulkan.hpp>
#include <chrono>
#include <iostream>
using namespace vk;
constexpr uint32_t vert[] =
#include "vert.inc"
;
constexpr uint32_t frag[] =
#include "frag.inc"
;
int main() {
    constexpr uint32_t w=1920, h=1080;
    auto instance=createInstanceUnique({});
    auto gpu=instance->enumeratePhysicalDevices().at(0);
    if (!(gpu.getQueueFamilyProperties().at(0).queueFlags & QueueFlagBits::eGraphics)) return 1;
    float prio=1;
    DeviceQueueCreateInfo qi({},0,1,&prio);
    auto d=gpu.createDeviceUnique(DeviceCreateInfo({},1,&qi));
    auto q=d->getQueue(0,0);
    auto m=gpu.getMemoryProperties();
    auto allocate=[&](MemoryRequirements req, MemoryPropertyFlags flags) {
        for (unsigned i=0;i<m.memoryTypeCount;i++)
            if ((req.memoryTypeBits & (1u<<i)) && (m.memoryTypes[i].propertyFlags & flags)==flags)
                return d->allocateMemoryUnique({req.size,i});
        throw std::runtime_error("missing memory type");
    };
    constexpr auto fmt=Format::eR8G8B8A8Unorm;
    constexpr auto color=ImageAspectFlagBits::eColor;
    constexpr auto layout=ImageLayout::eColorAttachmentOptimal;
    constexpr auto one=SampleCountFlagBits::e1;
    std::array<UniqueDeviceMemory,2> mem;
    std::array<UniqueImage,2> images;
    std::array<UniqueImageView,2> views;
    for (unsigned i=0;i<2;i++) {
        images[i]=d->createImageUnique({{},ImageType::e2D,fmt,{w,h,1},1,1,one,ImageTiling::eOptimal,
            ImageUsageFlagBits::eColorAttachment | ImageUsageFlagBits::eTransferSrc});
        mem[i]=allocate(d->getImageMemoryRequirements(*images[i]),MemoryPropertyFlagBits::eDeviceLocal);
        d->bindImageMemory(*images[i],*mem[i],0);
        views[i]=d->createImageViewUnique({{},*images[i],ImageViewType::e2D,fmt,{}, {color,0,1,0,1}});
    }
    UniqueDeviceMemory host;
    auto buf=d->createBufferUnique({{},w*h*4,BufferUsageFlagBits::eTransferDst});
    host=allocate(d->getBufferMemoryRequirements(*buf),MemoryPropertyFlags(14));
    d->bindBufferMemory(*buf,*host,0);
    AttachmentReference refs[]={{0,layout},{1,layout}};
    SubpassDescription sub({},PipelineBindPoint::eGraphics,0,nullptr,2,refs);
    std::array<UniqueRenderPass,2> passes;
    for (int i=0;i<2;i++) {
        AttachmentDescription a[2];
        for (auto& x : a) {
            x.format=fmt; x.samples=one; x.loadOp=AttachmentLoadOp::eDontCare;
            x.storeOp=AttachmentStoreOp::eStore; x.finalLayout=layout;
        }
        if (i) a[1].storeOp=AttachmentStoreOp::eDontCare;
        passes[i]=d->createRenderPassUnique({{},2,a,1,&sub});
    }
    ImageView handles[]={*views[0],*views[1]};
    auto fb=d->createFramebufferUnique({{},*passes[0],2,handles,w,h,1});
    auto vs=d->createShaderModuleUnique({{},sizeof(vert),vert});
    auto fs=d->createShaderModuleUnique({{},sizeof(frag),frag});
    PipelineShaderStageCreateInfo stages[]={
        {{},ShaderStageFlagBits::eVertex,*vs,"main"},{{},ShaderStageFlagBits::eFragment,*fs,"main"}};
    PipelineVertexInputStateCreateInfo vi;
    PipelineInputAssemblyStateCreateInfo ia({},PrimitiveTopology::eTriangleList);
    Viewport vp(0,0,w,h,0,1);
    Rect2D rect({0,0},{w,h});
    PipelineViewportStateCreateInfo viewport({},1,&vp,1,&rect);
    PipelineRasterizationStateCreateInfo raster;
    raster.lineWidth=1;
    PipelineMultisampleStateCreateInfo ms;
    PipelineColorBlendAttachmentState blends[2];
    for (auto& b : blends) b.colorWriteMask=ColorComponentFlags(15);
    PipelineColorBlendStateCreateInfo blend({},false,LogicOp::eCopy,2,blends);
    auto pl=d->createPipelineLayoutUnique({});
    auto pipe=d->createGraphicsPipelineUnique({},{{},2,stages,&vi,&ia,nullptr,&viewport,&raster,&ms,
        nullptr,&blend,nullptr,*pl,*passes[0]}).value;
    auto pool=d->createCommandPoolUnique({CommandPoolCreateFlagBits::eResetCommandBuffer,0});
    auto cb=d->allocateCommandBuffers({*pool,CommandBufferLevel::ePrimary,1})[0];
    std::vector<double> samples[2];
    for (int r=0;r<26;r++) for (int i : {r%2,1-r%2}) {
        cb.begin(CommandBufferBeginInfo{});
        cb.beginRenderPass({*passes[i],*fb,rect},SubpassContents::eInline);
        cb.bindPipeline(PipelineBindPoint::eGraphics,*pipe);
        cb.draw(3,1,0,0);
        cb.endRenderPass();
        bool check=r==25;
        if (check) {
            ImageMemoryBarrier image(AccessFlagBits::eColorAttachmentWrite,AccessFlagBits::eTransferRead,
                layout,ImageLayout::eTransferSrcOptimal,VK_QUEUE_FAMILY_IGNORED,VK_QUEUE_FAMILY_IGNORED,
                *images[0],{color,0,1,0,1});
            cb.pipelineBarrier(PipelineStageFlagBits::eColorAttachmentOutput,PipelineStageFlagBits::eTransfer,{}, {},{},image);
            BufferImageCopy region(0,0,0,{color,0,0,1},{0,0,0},{w,h,1});
            cb.copyImageToBuffer(*images[0],ImageLayout::eTransferSrcOptimal,*buf,region);
            MemoryBarrier barrier(AccessFlagBits::eTransferWrite,AccessFlagBits::eHostRead);
            cb.pipelineBarrier(PipelineStageFlagBits::eTransfer,PipelineStageFlagBits::eHost,{},barrier,{},{});
        }
        cb.end();
        auto start=std::chrono::steady_clock::now();
        q.submit(SubmitInfo(0,nullptr,nullptr,1,&cb));
        q.waitIdle();
        if (r>=4 && !check)
            samples[i].push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count());
        if (check) {
            auto pixels=static_cast<uint8_t*>(d->mapMemory(*host,0,w*h*4));
            bool ok=true;
            for (unsigned j=0;j<w*h;j++) {
                auto p=pixels+4*j;
                if (p[0]!=(j%w)%256 || p[1]!=(j/w)%256 || p[2]!=0 || p[3]!=255) { ok=false; break; }
            }
            d->unmapMemory(*host);
            if (!ok) throw std::runtime_error("pixel mismatch");
        }
    }
    for (int i : {0,1}) {
        auto& s=samples[i];
        std::sort(s.begin(),s.end());
        std::cout << (i ? "discard" : "store") << " median us " << s[10] << " (pixels verified)\n";
    }
}
CPP
./bench
