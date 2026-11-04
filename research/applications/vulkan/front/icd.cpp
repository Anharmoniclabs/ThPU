// Experimental Vulkan 1.0 loader protocol endpoint for the ThPU offscreen drawing subset.
// Deliberately not a conformant Vulkan implementation. No swapchain or native draw fallback.
#include <vulkan/vk_icd.h>
#include "lower.h"
#include "thpu_raster.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <sstream>
#include <vector>

struct Dispatch {
    VK_LOADER_DATA loader;
    Dispatch() { set_loader_magic_value(this); }
};
struct VkPhysicalDevice_T : Dispatch {};
struct VkInstance_T : Dispatch { VkPhysicalDevice_T physical; };
struct VkQueue_T : Dispatch {};
struct VkDevice_T : Dispatch {
    VkQueue_T queue;
    std::array<uint8_t,4> map{0,1,2,3};
#ifdef THPU_VK180
    void *fabric180=nullptr;
    ~VkDevice_T() { thpu_vk180_destroy(fabric180); }
#endif
};
struct VkDeviceMemory_T { std::vector<uint8_t> bytes; bool mapped=false; };
struct Storage { VkDeviceMemory memory=nullptr; VkDeviceSize offset=0, size=0; };
struct VkBuffer_T : Storage { VkBufferUsageFlags usage=0; };
struct VkImage_T : Storage { uint32_t w=0,h=0; VkImageLayout layout=VK_IMAGE_LAYOUT_UNDEFINED; };
struct VkImageView_T { VkImage image; };
struct VkFramebuffer_T { VkImage image; };
struct VkRenderPass_T { VkImageLayout initial,final; };
struct VkPipelineLayout_T {};
struct VkPipeline_T { uint32_t stride,pos,color,w,h; std::array<float,3> gain; };
struct VkShaderModule_T { std::vector<uint32_t> words; };
struct VkFence_T { bool signaled; };
struct VkCommandBuffer_T : Dispatch {
    VkDevice device=nullptr;
    bool recording=false, ready=false, inside=false;
    VkResult error=VK_SUCCESS;
    VkRenderPass pass=nullptr;
    VkImage target=nullptr;
    VkPipeline pipeline=nullptr;
    VkBuffer vertices=nullptr;
    VkDeviceSize start=0;
    std::vector<std::function<VkResult()>> commands;
};
struct VkCommandPool_T { std::vector<VkCommandBuffer> buffers; };

namespace {
constexpr VkResult unsupported=VK_ERROR_FEATURE_NOT_PRESENT;
constexpr uint32_t max_side=1024;
constexpr uint64_t memory_cap=128ull<<20;
static bool usingUio() { return std::getenv("THPU_FABRIC_UIO") != nullptr; }
static bool requested180() {
    const char *s=std::getenv("THPU_VK_LAYOUT");return s && std::strcmp(s,"180")==0;
}

template<typename P> VkResult alloc(P *out) {
    *out=new(std::nothrow) std::remove_pointer_t<P>();
    return *out ? VK_SUCCESS : VK_ERROR_OUT_OF_HOST_MEMORY;
}
static VkResult createInstance(const VkInstanceCreateInfo *i,const VkAllocationCallbacks *a,VkInstance *o) {
    if (a || i->enabledExtensionCount) return VK_ERROR_EXTENSION_NOT_PRESENT;
    if (i->flags || (i->pApplicationInfo && i->pApplicationInfo->apiVersion >= VK_API_VERSION_1_1)) return VK_ERROR_INCOMPATIBLE_DRIVER;
    return alloc(o);
}
static void destroyInstance(VkInstance p,const VkAllocationCallbacks*) {delete p;}
static VkResult version(uint32_t*v){*v=VK_API_VERSION_1_0;return VK_SUCCESS;}
static VkResult instanceExtensions(const char*layer,uint32_t*n,VkExtensionProperties*){*n=0;return layer?VK_ERROR_LAYER_NOT_PRESENT:VK_SUCCESS;}
static VkResult deviceExtensions(VkPhysicalDevice,const char*layer,uint32_t*n,VkExtensionProperties*p){return instanceExtensions(layer,n,p);}
static VkResult deviceLayers(VkPhysicalDevice,uint32_t*n,VkLayerProperties*){*n=0;return VK_SUCCESS;}
static VkResult physicalDevices(VkInstance i,uint32_t*n,VkPhysicalDevice*out) {
    if(!out){*n=1;return VK_SUCCESS;}
    if(!*n)return VK_INCOMPLETE;
    *out=&i->physical; *n=1;return VK_SUCCESS;
}
static void properties(VkPhysicalDevice,VkPhysicalDeviceProperties*p) {
    *p={};p->apiVersion=VK_API_VERSION_1_0;p->driverVersion=VK_MAKE_VERSION(0,1,0);
    p->deviceType=usingUio() ? VK_PHYSICAL_DEVICE_TYPE_OTHER : VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU;
    std::strcpy(p->deviceName, usingUio() ? "AnharmonicLabs ThPU UIO target (experimental offscreen subset)" :
               "AnharmonicLabs ThPU four-tile emulator (experimental offscreen subset)");
#ifdef THPU_VK180
    std::strcpy(p->deviceName,requested180() ? "AnharmonicLabs ThPU 180 CPU fabric (experimental offscreen subset)"
                                            : "AnharmonicLabs ThPU four-tile CPU fabric (experimental offscreen subset)");
#endif
    auto& l=p->limits;l.maxImageDimension2D=max_side;l.maxFramebufferWidth=l.maxFramebufferHeight=max_side;
    l.maxColorAttachments=l.maxFramebufferLayers=l.maxViewports=1;
    l.maxVertexInputAttributes=2;l.maxVertexInputBindings=1;l.maxVertexInputBindingStride=2048;
    l.maxViewportDimensions[0]=l.maxViewportDimensions[1]=max_side;
    l.maxMemoryAllocationCount=4096;l.nonCoherentAtomSize=1;l.minMemoryMapAlignment=16;
    l.framebufferColorSampleCounts=VK_SAMPLE_COUNT_1_BIT;l.bufferImageGranularity=1;
}
static void features(VkPhysicalDevice,VkPhysicalDeviceFeatures*p){*p={};}
static void memoryProps(VkPhysicalDevice,VkPhysicalDeviceMemoryProperties*p) {
    *p={};p->memoryTypeCount=p->memoryHeapCount=1;
    p->memoryHeaps[0]={memory_cap,VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
    p->memoryTypes[0]={VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,0};
}
static void queues(VkPhysicalDevice,uint32_t*c,VkQueueFamilyProperties*p){
    if(!p){*c=1;return;} if(*c){p[0]={VK_QUEUE_GRAPHICS_BIT|VK_QUEUE_TRANSFER_BIT,1,0,{1,1,1}};*c=1;}
}
static void formatProps(VkPhysicalDevice,VkFormat fmt,VkFormatProperties*p){
    *p={};
    if(fmt==VK_FORMAT_R8G8B8A8_UNORM) p->optimalTilingFeatures=VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT|VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
    if(fmt==VK_FORMAT_R32G32_SFLOAT || fmt==VK_FORMAT_R32G32B32_SFLOAT) p->bufferFeatures=VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
}
static bool supportedImage(VkFormat f,VkImageType t,VkImageTiling til,VkImageUsageFlags u,VkImageCreateFlags flags){
    return f==VK_FORMAT_R8G8B8A8_UNORM && t==VK_IMAGE_TYPE_2D && til==VK_IMAGE_TILING_OPTIMAL && !flags &&
            u && !(u & ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT));
}
static VkResult imageProps(VkPhysicalDevice,VkFormat f,VkImageType t,VkImageTiling til,VkImageUsageFlags u,VkImageCreateFlags flags,VkImageFormatProperties*p){
    if(!supportedImage(f,t,til,u,flags))return VK_ERROR_FORMAT_NOT_SUPPORTED;
    *p={{max_side,max_side,1},1,1,VK_SAMPLE_COUNT_1_BIT,max_side*max_side*4};return VK_SUCCESS;
}
static void sparseProps(VkPhysicalDevice,VkFormat,VkImageType,VkSampleCountFlagBits,VkImageUsageFlags,VkImageTiling,uint32_t*n,VkSparseImageFormatProperties*){*n=0;}
static VkResult createDevice(VkPhysicalDevice,const VkDeviceCreateInfo*i,const VkAllocationCallbacks*a,VkDevice*out){
    const char *layout=std::getenv("THPU_VK_LAYOUT");
    if(layout && std::strcmp(layout,"4") && !requested180())return unsupported;
#ifndef THPU_VK180
    if(requested180())return unsupported;
#else
    if(usingUio() || (requested180() && std::getenv("THPU_TILE_MAP")))return unsupported;
#endif
    if(a||i->flags||i->enabledExtensionCount||i->queueCreateInfoCount!=1||
       i->pQueueCreateInfos[0].queueFamilyIndex || i->pQueueCreateInfos[0].queueCount!=1 || i->pQueueCreateInfos[0].flags) return unsupported;
    const VkPhysicalDeviceFeatures none{};
    if(i->pEnabledFeatures && std::memcmp(&none,i->pEnabledFeatures,sizeof(none))) return unsupported;
    if(i->pNext) {
        for(auto*p=reinterpret_cast<const VkBaseInStructure*>(i->pNext);p;p=p->pNext)
            if(p->sType!=VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO) return unsupported;
    }
    std::array<uint8_t,4> map{0,1,2,3};const char*s=std::getenv("THPU_TILE_MAP");
    if(s){
        unsigned mask=0;
        if(std::strlen(s)!=7) return VK_ERROR_INITIALIZATION_FAILED;
        for(unsigned k=0;k<4;++k){
            if(s[2*k]<'0'||s[2*k]>'3'||(k<3&&s[2*k+1]!=','))return VK_ERROR_INITIALIZATION_FAILED;
            map[k]=s[2*k]-'0';mask|=1u<<map[k];
        }
        if(mask!=15)return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto r=alloc(out);
    if(r==VK_SUCCESS) {
        (*out)->map=map;
#ifdef THPU_VK180
        if(requested180() && !((*out)->fabric180=thpu_vk180_create())) {
            delete *out;*out=nullptr;return VK_ERROR_INITIALIZATION_FAILED;
        }
#endif
    }
    return r;
}
static void destroyDevice(VkDevice d,const VkAllocationCallbacks*){delete d;}
static void getQueue(VkDevice d,uint32_t f,uint32_t n,VkQueue*q){*q=(!f&&!n)?&d->queue:nullptr;}
static VkResult idleQueue(VkQueue){return VK_SUCCESS;}
static VkResult idleDev(VkDevice){return VK_SUCCESS;}

static VkResult newMem(VkDevice,const VkMemoryAllocateInfo*i,const VkAllocationCallbacks*a,VkDeviceMemory*out){
    if(a||i->pNext||i->memoryTypeIndex||!i->allocationSize||i->allocationSize>memory_cap)return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    try{auto v=std::make_unique<VkDeviceMemory_T>();v->bytes.resize(i->allocationSize);*out=v.release();return VK_SUCCESS;}
    catch(const std::bad_alloc&){return VK_ERROR_OUT_OF_HOST_MEMORY;}
}
static void freeMem(VkDevice,VkDeviceMemory m,const VkAllocationCallbacks*){delete m;}
static bool range(uint64_t offset,uint64_t count,uint64_t size){return offset<=size&&count<=size-offset;}
static VkResult mapMem(VkDevice,VkDeviceMemory m,VkDeviceSize o,VkDeviceSize n,VkMemoryMapFlags f,void**ptr){
    if(m->mapped||f||o>=m->bytes.size()||(n!=VK_WHOLE_SIZE&&(!n||!range(o,n,m->bytes.size()))))return VK_ERROR_MEMORY_MAP_FAILED;
    *ptr=m->bytes.data()+o;m->mapped=true;return VK_SUCCESS;
}
static void unmap(VkDevice,VkDeviceMemory m){m->mapped=false;}
static VkResult flush(VkDevice,uint32_t n,const VkMappedMemoryRange*r){
    for(uint32_t k=0;k<n;++k)if(!r[k].memory->mapped || r[k].offset>=r[k].memory->bytes.size() ||
       (r[k].size!=VK_WHOLE_SIZE && !range(r[k].offset,r[k].size,r[k].memory->bytes.size())))return VK_ERROR_MEMORY_MAP_FAILED;
    return VK_SUCCESS;
}
static VkResult buffer(VkDevice,const VkBufferCreateInfo*i,const VkAllocationCallbacks*a,VkBuffer*out){
    if(a||i->flags||i->pNext||i->sharingMode!=VK_SHARING_MODE_EXCLUSIVE||!i->size||i->size>memory_cap||
       !i->usage||(i->usage&~(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT)))return unsupported;
    auto r=alloc(out);if(r==VK_SUCCESS){(*out)->usage=i->usage;(*out)->size=i->size;}return r;
}
static VkResult image(VkDevice,const VkImageCreateInfo*i,const VkAllocationCallbacks*a,VkImage*out){
    if(a||i->pNext||!supportedImage(i->format,i->imageType,i->tiling,i->usage,i->flags)||
       i->extent.width>max_side||i->extent.height>max_side||!i->extent.width||!i->extent.height||
       i->extent.depth!=1||i->arrayLayers!=1||i->mipLevels!=1||i->samples!=VK_SAMPLE_COUNT_1_BIT||
       i->initialLayout!=VK_IMAGE_LAYOUT_UNDEFINED||i->sharingMode!=VK_SHARING_MODE_EXCLUSIVE)return VK_ERROR_FORMAT_NOT_SUPPORTED;
    auto r=alloc(out);if(r==VK_SUCCESS){(*out)->w=i->extent.width;(*out)->h=i->extent.height;(*out)->size=uint64_t(i->extent.width)*i->extent.height*4;}return r;
}
template<typename T> static void destroy(VkDevice,T v,const VkAllocationCallbacks*){delete v;}
template<typename T> static void required(VkDevice,T v,VkMemoryRequirements*r){*r={v->size,16,1};}
template<typename T> static VkResult bind(VkDevice,T v,VkDeviceMemory m,VkDeviceSize o){
    if(!m||v->memory||o%16||!range(o,v->size,m->bytes.size()))return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    v->memory=m;v->offset=o;return VK_SUCCESS;
}
static bool colorRange(VkImageSubresourceRange r){ return r.aspectMask==VK_IMAGE_ASPECT_COLOR_BIT&&!r.baseMipLevel&&r.levelCount==1&&!r.baseArrayLayer&&r.layerCount==1;}
static VkResult imageView(VkDevice,const VkImageViewCreateInfo*i,const VkAllocationCallbacks*a,VkImageView*out){
    if(a||i->pNext||i->flags||i->viewType!=VK_IMAGE_VIEW_TYPE_2D||i->format!=VK_FORMAT_R8G8B8A8_UNORM||!colorRange(i->subresourceRange)||
       i->components.r||i->components.g||i->components.b||i->components.a)return unsupported;
    auto r=alloc(out);if(!r)(*out)->image=i->image;return r;
}
static VkResult renderpass(VkDevice,const VkRenderPassCreateInfo*i,const VkAllocationCallbacks*a,VkRenderPass*out){
    if(a||i->flags||i->pNext||i->attachmentCount!=1||i->subpassCount!=1)return unsupported;
    const auto& p=i->pSubpasses[0]; const auto& at=i->pAttachments[0];
    if(p.flags||p.pipelineBindPoint!=VK_PIPELINE_BIND_POINT_GRAPHICS||p.colorAttachmentCount!=1||p.pColorAttachments[0].attachment||
       p.pColorAttachments[0].layout!=VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL||p.inputAttachmentCount||p.pResolveAttachments||p.pDepthStencilAttachment||p.preserveAttachmentCount||
       at.flags||at.format!=VK_FORMAT_R8G8B8A8_UNORM||at.samples!=VK_SAMPLE_COUNT_1_BIT||at.loadOp!=VK_ATTACHMENT_LOAD_OP_CLEAR||at.storeOp!=VK_ATTACHMENT_STORE_OP_STORE||
       (at.finalLayout!=VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL&&at.finalLayout!=VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)||
       (at.initialLayout!=VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL&&at.initialLayout!=VK_IMAGE_LAYOUT_UNDEFINED))return unsupported;
    auto r=alloc(out);if(!r){(*out)->initial=at.initialLayout;(*out)->final=at.finalLayout;}return r;
}
static VkResult framebuffer(VkDevice,const VkFramebufferCreateInfo*i,const VkAllocationCallbacks*a,VkFramebuffer*out){
    if(a||i->pNext||i->flags||i->attachmentCount!=1||i->layers!=1)return unsupported;
    auto img=i->pAttachments[0]->image;if(img->w!=i->width||img->h!=i->height)return unsupported;
    auto r=alloc(out);if(!r)(*out)->image=img;return r;
}
static VkResult layout(VkDevice,const VkPipelineLayoutCreateInfo*i,const VkAllocationCallbacks*a,VkPipelineLayout*out){
    if(a||i->pNext||i->flags||i->setLayoutCount||i->pushConstantRangeCount)return unsupported;
    return alloc(out);
}
static VkResult shader(VkDevice,const VkShaderModuleCreateInfo*i,const VkAllocationCallbacks*a,VkShaderModule*out){
    if(a||i->flags||i->pNext||i->codeSize<20||i->codeSize>4*1024*1024||i->codeSize%4||!i->pCode||i->pCode[0]!=0x07230203)return unsupported;
    try{auto s=std::make_unique<VkShaderModule_T>();s->words.assign(i->pCode,i->pCode+i->codeSize/4);*out=s.release();return VK_SUCCESS;}
    catch(const std::bad_alloc&){return VK_ERROR_OUT_OF_HOST_MEMORY;}
}
static VkResult pipeline(const VkGraphicsPipelineCreateInfo&i,VkPipeline*out){
    if(i.flags||i.pNext||i.stageCount!=2||!i.renderPass||!i.layout||i.subpass||i.pTessellationState||i.pDynamicState||
       !i.pVertexInputState||!i.pInputAssemblyState||!i.pRasterizationState||!i.pViewportState||!i.pColorBlendState||!i.pMultisampleState)return unsupported;
    const auto &v=*i.pVertexInputState;const auto &r=*i.pRasterizationState;const auto &m=*i.pMultisampleState;
    const auto &c=*i.pColorBlendState;const auto &port=*i.pViewportState;const auto &ia=*i.pInputAssemblyState;
    if(v.pNext||r.pNext||m.pNext||c.pNext||port.pNext||ia.pNext||v.flags||r.flags||m.flags||c.flags||port.flags||ia.flags||
       ia.topology!=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST||ia.primitiveRestartEnable||
       v.vertexBindingDescriptionCount!=1||v.vertexAttributeDescriptionCount!=2||v.pVertexBindingDescriptions[0].binding||
       v.pVertexBindingDescriptions[0].inputRate!=VK_VERTEX_INPUT_RATE_VERTEX||m.rasterizationSamples!=VK_SAMPLE_COUNT_1_BIT||
       m.sampleShadingEnable||m.alphaToOneEnable||m.alphaToCoverageEnable||(m.pSampleMask&&!(*m.pSampleMask&1))||
       r.depthClampEnable||r.rasterizerDiscardEnable||r.cullMode!=VK_CULL_MODE_NONE||r.depthBiasEnable||
       r.polygonMode!=VK_POLYGON_MODE_FILL||port.viewportCount!=1||port.scissorCount!=1||c.attachmentCount!=1||
       c.logicOpEnable||c.pAttachments[0].blendEnable||c.pAttachments[0].colorWriteMask!=15)return unsupported;
    if(i.pDepthStencilState && (i.pDepthStencilState->pNext||i.pDepthStencilState->flags||i.pDepthStencilState->depthTestEnable||i.pDepthStencilState->depthWriteEnable||i.pDepthStencilState->stencilTestEnable||i.pDepthStencilState->depthBoundsTestEnable))return unsupported;
    const auto &s=port.pScissors[0];const auto &vp=port.pViewports[0];
    if(vp.x!=0||vp.y!=0||vp.minDepth!=0||vp.maxDepth!=1||s.offset.x||s.offset.y||
       !s.extent.width||!s.extent.height||s.extent.width>max_side||s.extent.height>max_side||vp.width!=s.extent.width||vp.height!=s.extent.height)return unsupported;
    VkPipeline_T result{};result.stride=v.pVertexBindingDescriptions[0].stride;
    if(result.stride>2048||!result.stride)return unsupported;
    unsigned attrs=0,stages=0;
    for(unsigned k=0;k<2;++k){
        auto& at=v.pVertexAttributeDescriptions[k];
        if(at.binding||at.location>1||!range(at.offset,at.location?12:8,result.stride)||
           at.format!=(at.location?VK_FORMAT_R32G32B32_SFLOAT:VK_FORMAT_R32G32_SFLOAT))return unsupported;
        (at.location?result.color:result.pos)=at.offset;attrs|=1u<<at.location;
        const auto &ss=i.pStages[k];
        if(ss.pNext||ss.flags||ss.pSpecializationInfo||!ss.pName||std::strcmp(ss.pName,"main")||!ss.module)return unsupported;
        int stage=ss.stage==VK_SHADER_STAGE_VERTEX_BIT?0:ss.stage==VK_SHADER_STAGE_FRAGMENT_BIT?1:-1;
        if(stage<0)return unsupported;
        char why[256]{};std::array<float,3> gain{};auto &w=ss.module->words;
        if(thpu_lower_shader(w.data(),w.size(),stage,gain.data(),why,sizeof(why))){
            std::fprintf(stderr,"THPU_SHADER_REJECT %s\n",why);return unsupported;
        }
        if(stage)result.gain=gain;
        stages|=1u<<stage;
    }
    if(attrs!=3||stages!=3)return unsupported;
    result.w=s.extent.width;result.h=s.extent.height;
    auto status=alloc(out);if(!status)**out=result;return status;
}
static VkResult graphics(VkDevice,VkPipelineCache cache,uint32_t count,const VkGraphicsPipelineCreateInfo*i,const VkAllocationCallbacks*a,VkPipeline*out){
    std::fill(out,out+count,nullptr);if(a||cache)return unsupported;
    for(uint32_t k=0;k<count;++k){auto r=pipeline(i[k],out+k);if(r!=VK_SUCCESS)return r;}return VK_SUCCESS;
}

static VkResult commandPool(VkDevice,const VkCommandPoolCreateInfo*i,const VkAllocationCallbacks*a,VkCommandPool*out){
    if(a||i->pNext||i->queueFamilyIndex||i->flags)return unsupported;
    return alloc(out);
}
static void destroyPool(VkDevice,VkCommandPool p,const VkAllocationCallbacks*){
    if(!p)return;
    for(auto cb:p->buffers)delete cb;
    delete p;
}
static VkResult buffers(VkDevice d,const VkCommandBufferAllocateInfo*i,VkCommandBuffer*out){
    if(i->pNext||i->level!=VK_COMMAND_BUFFER_LEVEL_PRIMARY)return unsupported;
    auto& list=i->commandPool->buffers;
    size_t old=list.size();
    try {
        list.reserve(old+i->commandBufferCount);
        for(uint32_t k=0;k<i->commandBufferCount;++k){out[k]=new VkCommandBuffer_T();out[k]->device=d;list.push_back(out[k]);}
    } catch (const std::bad_alloc&) {
        while(list.size()>old){delete list.back();list.pop_back();}
        std::fill(out,out+i->commandBufferCount,nullptr);return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    return VK_SUCCESS;
}
static void freeBuffers(VkDevice,VkCommandPool p,uint32_t n,const VkCommandBuffer*b){
    for(uint32_t i=0;i<n;++i){auto it=std::find(p->buffers.begin(),p->buffers.end(),b[i]);if(it!=p->buffers.end()){p->buffers.erase(it);delete b[i];}}
}
static VkResult begin(VkCommandBuffer c,const VkCommandBufferBeginInfo*i){
    if(c->recording||i->pNext||i->pInheritanceInfo||(i->flags & ~VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))return unsupported;
    c->commands.clear();c->error=VK_SUCCESS;c->pipeline=nullptr;c->vertices=nullptr;c->pass=nullptr;c->target=nullptr;
    c->recording=true;c->ready=false;c->inside=false;return VK_SUCCESS;
}
static VkResult end(VkCommandBuffer c){
    if(c->inside||!c->recording)c->error=unsupported;
    c->recording=false;c->ready=c->error==VK_SUCCESS;return c->error;
}
template<typename Fn> static void record(VkCommandBuffer c,Fn f){
    if(!c->recording){c->error=unsupported;return;}
    if(c->error!=VK_SUCCESS)return;
    try{c->commands.emplace_back(f);}catch(const std::bad_alloc&){c->error=VK_ERROR_OUT_OF_HOST_MEMORY;}
}
static void beginRP(VkCommandBuffer c,const VkRenderPassBeginInfo*i,VkSubpassContents contents){
    auto img=i->framebuffer->image;auto pass=i->renderPass;
    if(!c->recording||c->inside||i->pNext||contents!=VK_SUBPASS_CONTENTS_INLINE||i->clearValueCount!=1||i->renderArea.offset.x||
       i->renderArea.offset.y||img->w!=i->renderArea.extent.width||img->h!=i->renderArea.extent.height){c->error=unsupported;return;}
    std::array<uint8_t,4> color{};
    for(unsigned k=0;k<4;++k){
        const float v=i->pClearValues[0].color.float32[k]; if(!std::isfinite(v)){c->error=unsupported;return;}
        color[k]=static_cast<uint8_t>(std::nearbyint(std::clamp(v,0.0f,1.0f)*255.0f));
    }
    c->inside=true;c->target=img;c->pass=pass;
    record(c,[img,pass,color](){
        if(!img->memory||(pass->initial!=VK_IMAGE_LAYOUT_UNDEFINED&&img->layout!=pass->initial))return unsupported;
        auto dst=img->memory->bytes.data()+img->offset;
        for(size_t p=0;p<img->size;p+=4)std::memcpy(dst+p,color.data(),4);
        img->layout=VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;return VK_SUCCESS;
    });
}
static void endRP(VkCommandBuffer c){
    if(!c->recording||!c->inside){c->error=unsupported;return;}
    auto img=c->target;auto final=c->pass->final;
    record(c,[img,final](){img->layout=final;return VK_SUCCESS;});
    c->inside=false;c->target=nullptr;c->pass=nullptr;
}
static void bindPipeline(VkCommandBuffer c,VkPipelineBindPoint type,VkPipeline p){
    if(!c->recording||type!=VK_PIPELINE_BIND_POINT_GRAPHICS){c->error=unsupported;return;}c->pipeline=p;
}
static void bindVerts(VkCommandBuffer c,uint32_t first,uint32_t count,const VkBuffer*b,const VkDeviceSize*off){
    if(!c->recording||first||count!=1||!b[0]||!(b[0]->usage&VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)||off[0]>=b[0]->size){c->error=unsupported;return;}
    c->vertices=b[0];c->start=off[0];
}
static void trace(const ThpuRasterStats &s,const std::array<uint8_t,4>&map,uint32_t count){
#ifdef THPU_VK180
    const char *transport="functional-isa-4";
#else
    const char *transport=usingUio() ? "linux-uio" : "rtl-emulator";
#endif
    std::fprintf(stderr,"THPU_TRACE {\"transport\":\"%s\",\"vertices\":%u,\"map\":[%u,%u,%u,%u],\"tiles\":[",transport,count,map[0],map[1],map[2],map[3]);
    for(unsigned k=0;k<4;++k){const auto&t=s.tile[k];
        std::fprintf(stderr,"%s{\"id\":%u,\"candidate_samples\":%llu,\"covered_samples\":%llu,\"edge_qmuls\":%llu,\"shade_qmuls\":%llu,\"mmio_completed\":%llu}",
                     k?",":"",k,(unsigned long long)t.candidate_samples,(unsigned long long)t.covered_samples,(unsigned long long)t.edge_qmuls,
                     (unsigned long long)t.shade_qmuls,(unsigned long long)t.mmio_completed);
    }
    std::fputs("]}\n",stderr);
}
#ifdef THPU_VK180
static void trace180(const ThpuRaster180Stats &s,uint32_t count) {
    std::ostringstream line;
    line<<"THPU_TRACE {\"transport\":\"functional-isa-180\",\"workers\":3,\"command\":"<<s.command
        <<",\"schedule_ns\":"<<s.elapsed_ns<<",\"bin_entries\":"<<s.bin_entries
        <<",\"framebuffer_copy_bytes\":"<<s.framebuffer_copy_bytes
        <<",\"unpacked_vertex_bytes\":"<<std::uint64_t(count)*sizeof(ThpuVertex)
        <<",\"vertices\":"<<count<<",\"groups\":[";
    for(unsigned g=0;g<18;++g)
        line<<(g?",":"")<<"{\"dispatch_id\":"<<144+2*g<<",\"completion_id\":"<<145+2*g
            <<",\"dispatched\":"<<s.dispatched[g]<<",\"completed\":"<<s.completed[g]
            <<",\"published\":"<<s.published[g]<<'}';
    line<<"],\"tiles\":[";
    for(unsigned k=0;k<144;++k) {
        const auto &t=s.tile[k];
        line<<(k?",":"")<<"{\"id\":"<<k<<",\"candidate_samples\":"<<t.candidate_samples
            <<",\"covered_samples\":"<<t.covered_samples<<",\"edge_qmuls\":"<<t.edge_qmuls
            <<",\"shade_qmuls\":"<<t.shade_qmuls<<",\"completed\":"<<t.mmio_completed<<'}';
    }
    line<<"]}\n";std::fputs(line.str().c_str(),stderr);
}
#endif
static void draw(VkCommandBuffer c,uint32_t count,uint32_t instances,uint32_t first,uint32_t baseInstance){
    VkPipeline p=c->pipeline;VkImage img=c->target;VkBuffer v=c->vertices;
    if(!c->recording||!c->inside||!p||!v||instances!=1||baseInstance||count%3||!img||p->w!=img->w||p->h!=img->h){
        c->error=unsupported;return;
    }
    if(!count)return;
    if(uint64_t(first)*p->stride>v->size-c->start){c->error=unsupported;return;}
    auto offset=c->start+uint64_t(first)*p->stride;
    if(!range(offset,uint64_t(count-1)*p->stride+std::max(p->pos+8,p->color+12),v->size)){c->error=unsupported;return;}
    auto map=c->device->map;
#ifdef THPU_VK180
    auto fabric180=c->device->fabric180;
#endif
    record(c,[=](){
        if(!img->memory||!v->memory||img->layout!=VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)return unsupported;
        std::vector<ThpuVertex> vs(count);
        for(uint32_t k=0;k<count;++k){
            auto src=v->memory->bytes.data()+v->offset+offset+uint64_t(k)*p->stride;
            float xy[2],rgb[3];std::memcpy(xy,src+p->pos,8);std::memcpy(rgb,src+p->color,12);
            vs[k]={xy[0],xy[1],rgb[0],rgb[1],rgb[2]};
        }
#ifdef THPU_VK180
        if(fabric180) {
            ThpuRaster180Stats stats{};
            if(thpu_draw_rgba8_180(fabric180,img->memory->bytes.data()+img->offset,img->w,img->h,
                                   vs.data(),count,p->gain.data(),&stats)) {
                std::fprintf(stderr,"THPU_DRAW_REJECT %s\n",thpu_raster_error());return unsupported;
            }
            trace180(stats,count);return VK_SUCCESS;
        }
#endif
        ThpuRasterStats stats{};
        if(thpu_draw_rgba8(img->memory->bytes.data()+img->offset,img->w,img->h,vs.data(),count,p->gain.data(),map.data(),&stats)){
            std::fprintf(stderr,"THPU_DRAW_REJECT %s\n",thpu_raster_error());return unsupported;
        }
        trace(stats,map,count);return VK_SUCCESS;
    });
}
static void copyImage(VkCommandBuffer c,VkImage im,VkImageLayout l,VkBuffer b,uint32_t count,const VkBufferImageCopy*regs){
    if(c->inside||count!=1||l!=VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL||!(b->usage&VK_BUFFER_USAGE_TRANSFER_DST_BIT)){c->error=unsupported;return;}
    const auto&r=*regs;const auto&s=r.imageSubresource;const auto o=r.bufferOffset;
    if(r.imageOffset.x||r.imageOffset.y||r.imageOffset.z||r.imageExtent.width!=im->w||r.imageExtent.height!=im->h||r.imageExtent.depth!=1||
       s.aspectMask!=VK_IMAGE_ASPECT_COLOR_BIT||s.layerCount!=1||s.baseArrayLayer||s.mipLevel||
       (r.bufferRowLength&&r.bufferRowLength!=im->w)||(r.bufferImageHeight&&r.bufferImageHeight!=im->h)||!range(o,im->size,b->size)){
        c->error=unsupported;return;
    }
    record(c,[=](){
        if(!im->memory||!b->memory||im->layout!=l)return unsupported;
        std::memmove(b->memory->bytes.data()+b->offset+o,im->memory->bytes.data()+im->offset,im->size);return VK_SUCCESS;
    });
}
static void barrier(VkCommandBuffer c,VkPipelineStageFlags,VkPipelineStageFlags,VkDependencyFlags d,uint32_t nmem,const VkMemoryBarrier*mem,uint32_t nbuf,const VkBufferMemoryBarrier*buf,uint32_t nimg,const VkImageMemoryBarrier*img){
    if(!c->recording||c->inside||(d&~VK_DEPENDENCY_BY_REGION_BIT)){c->error=unsupported;return;}
    // A single synchronous queue with coherent memory already orders all buffer reads and writes.
    for(uint32_t k=0;k<nmem;++k)if(mem[k].pNext){c->error=unsupported;return;}
    for(uint32_t k=0;k<nbuf;++k)if(buf[k].pNext||buf[k].srcQueueFamilyIndex!=buf[k].dstQueueFamilyIndex){c->error=unsupported;return;}
    for(uint32_t k=0;k<nimg;++k){
        auto r=img[k];if(r.pNext||r.srcQueueFamilyIndex!=r.dstQueueFamilyIndex||!colorRange(r.subresourceRange)||
            (r.newLayout!=VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL&&r.newLayout!=VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)){c->error=unsupported;return;}
        record(c,[r](){if(r.oldLayout!=VK_IMAGE_LAYOUT_UNDEFINED&&r.image->layout!=r.oldLayout)return unsupported;r.image->layout=r.newLayout;return VK_SUCCESS;});
    }
}
static VkResult submit(VkQueue,uint32_t n,const VkSubmitInfo*s,VkFence fence){
    try{
        for(uint32_t k=0;k<n;++k){
            if(s[k].pNext||s[k].waitSemaphoreCount||s[k].signalSemaphoreCount)return unsupported;
            for(uint32_t j=0;j<s[k].commandBufferCount;++j){
                auto c=s[k].pCommandBuffers[j];if(!c||!c->ready)return unsupported;
                for(const auto &f:c->commands){auto r=f();if(r!=VK_SUCCESS)return r;}
            }
        }
    }catch(const std::bad_alloc&){return VK_ERROR_OUT_OF_HOST_MEMORY;}
    if(fence)fence->signaled=true;
    return VK_SUCCESS;
}
static VkResult fence(VkDevice,const VkFenceCreateInfo*i,const VkAllocationCallbacks*a,VkFence*out){
    if(a||i->pNext||(i->flags&~VK_FENCE_CREATE_SIGNALED_BIT))return unsupported;
    auto r=alloc(out);if(!r)(*out)->signaled=i->flags&VK_FENCE_CREATE_SIGNALED_BIT;return r;
}
static VkResult fenceStatus(VkDevice,VkFence f){return f->signaled?VK_SUCCESS:VK_NOT_READY;}
static VkResult resetFences(VkDevice,uint32_t n,const VkFence*f){for(uint32_t k=0;k<n;++k)f[k]->signaled=false;return VK_SUCCESS;}
static PFN_vkVoidFunction lookup(const char*n);
static PFN_vkVoidFunction deviceProc(VkDevice,const char*n){return lookup(n);}
static PFN_vkVoidFunction instanceProc(VkInstance,const char*n){return lookup(n);}
#define ENTRY(name,fn) if(!std::strcmp(n,"vk" #name))return reinterpret_cast<PFN_vkVoidFunction>(fn)
static PFN_vkVoidFunction lookup(const char*n){
    ENTRY(CreateInstance,createInstance); ENTRY(DestroyInstance,destroyInstance); ENTRY(EnumerateInstanceVersion,version);
    ENTRY(EnumerateInstanceExtensionProperties,instanceExtensions); ENTRY(EnumerateDeviceExtensionProperties,deviceExtensions);
    ENTRY(EnumerateDeviceLayerProperties,deviceLayers); ENTRY(EnumeratePhysicalDevices,physicalDevices); ENTRY(GetPhysicalDeviceProperties,properties);
    ENTRY(GetPhysicalDeviceFeatures,features); ENTRY(GetPhysicalDeviceFormatProperties,formatProps); ENTRY(GetPhysicalDeviceImageFormatProperties,imageProps);
    ENTRY(GetPhysicalDeviceQueueFamilyProperties,queues); ENTRY(GetPhysicalDeviceMemoryProperties,memoryProps); ENTRY(GetPhysicalDeviceSparseImageFormatProperties,sparseProps);
    ENTRY(GetInstanceProcAddr,instanceProc); ENTRY(GetDeviceProcAddr,deviceProc); ENTRY(CreateDevice,createDevice); ENTRY(DestroyDevice,destroyDevice);
    ENTRY(GetDeviceQueue,getQueue); ENTRY(QueueSubmit,submit); ENTRY(QueueWaitIdle,idleQueue); ENTRY(DeviceWaitIdle,idleDev);
    ENTRY(AllocateMemory,newMem); ENTRY(FreeMemory,freeMem); ENTRY(MapMemory,mapMem); ENTRY(UnmapMemory,unmap);
    ENTRY(FlushMappedMemoryRanges,flush); ENTRY(InvalidateMappedMemoryRanges,flush); ENTRY(CreateBuffer,buffer); ENTRY(DestroyBuffer,destroy<VkBuffer>);
    ENTRY(BindBufferMemory,bind<VkBuffer>); ENTRY(GetBufferMemoryRequirements,required<VkBuffer>);
    ENTRY(CreateImage,image); ENTRY(DestroyImage,destroy<VkImage>); ENTRY(BindImageMemory,bind<VkImage>); ENTRY(GetImageMemoryRequirements,required<VkImage>);
    ENTRY(CreateImageView,imageView); ENTRY(DestroyImageView,destroy<VkImageView>); ENTRY(CreateFramebuffer,framebuffer); ENTRY(DestroyFramebuffer,destroy<VkFramebuffer>);
    ENTRY(CreateRenderPass,renderpass); ENTRY(DestroyRenderPass,destroy<VkRenderPass>); ENTRY(CreateShaderModule,shader); ENTRY(DestroyShaderModule,destroy<VkShaderModule>);
    ENTRY(CreatePipelineLayout,layout); ENTRY(DestroyPipelineLayout,destroy<VkPipelineLayout>); ENTRY(CreateGraphicsPipelines,graphics); ENTRY(DestroyPipeline,destroy<VkPipeline>);
    ENTRY(CreateCommandPool,commandPool); ENTRY(DestroyCommandPool,destroyPool); ENTRY(AllocateCommandBuffers,buffers); ENTRY(FreeCommandBuffers,freeBuffers);
    ENTRY(BeginCommandBuffer,begin); ENTRY(EndCommandBuffer,end); ENTRY(CmdBeginRenderPass,beginRP); ENTRY(CmdEndRenderPass,endRP); ENTRY(CmdBindPipeline,bindPipeline);
    ENTRY(CmdBindVertexBuffers,bindVerts); ENTRY(CmdDraw,draw); ENTRY(CmdCopyImageToBuffer,copyImage); ENTRY(CmdPipelineBarrier,barrier);
    ENTRY(CreateFence,fence); ENTRY(DestroyFence,destroy<VkFence>); ENTRY(ResetFences,resetFences); ENTRY(GetFenceStatus,fenceStatus);
    return nullptr;
}
} // namespace

extern "C" __attribute__((visibility("default"))) VKAPI_ATTR VkResult VKAPI_CALL vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t*v){
    if(*v<5)return VK_ERROR_INCOMPATIBLE_DRIVER;
    *v=5;return VK_SUCCESS;
}
extern "C" __attribute__((visibility("default"))) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance,const char*n){
    return lookup(n);
}
extern "C" __attribute__((visibility("default"))) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetPhysicalDeviceProcAddr(VkInstance,const char*){
    return nullptr; // no physical-device extensions
}
