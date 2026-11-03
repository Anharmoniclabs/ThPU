// A Vulkan 1.0 offscreen client. The same binary and command stream run
// against an independently selected ICD. No native ThPU functions are linked.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void check(VkResult r, const char *where) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(where)+" returned "+std::to_string(r));
}
#define VK_CHECK(call) check(call, #call)

constexpr uint32_t W = 64, H = 64;
struct Vertex { float x,y,r,g,b; };
struct RGB { float r,g,b; };
using Point = std::array<float,2>;
static std::vector<Vertex> scene() {
    // Several signed windings, a nested silhouette and a closed fan of triangles
    // sharing edges. Coordinates and colors are exactly representable floats.
    RGB dusk{0.125f,0.125f,0.5f}, violet{0.6875f,0.125f,0.75f}, blue{0.125f,0.375f,0.875f},
        teal{0.0625f,0.8125f,0.75f}, pink{0.9375f,0.3125f,0.5625f},
        ice{0.875f,0.9375f,0.9375f}, gold{0.9375f,0.75f,0.25f};
    std::vector<Vertex> v;
    auto vertex=[&](Point p,RGB c){v.push_back({p[0],p[1],c.r,c.g,c.b});};
    auto tri=[&](Point a,RGB ca,Point b,RGB cb,Point c,RGB cc){vertex(a,ca);vertex(b,cb);vertex(c,cc);};
    tri({-0.9375f,0.8125f},dusk,{0.0625f,-0.3125f},blue,{0.6875f,0.8125f},teal);
    tri({0.9375f,0.8125f},violet,{0.4375f,-0.125f},pink,{-0.25f,0.8125f},dusk);
    Point top{0,-0.875f}, right{0.3125f,-0.25f}, bot{0,0.375f}, left{-0.3125f,-0.25f}, mid{0,-0.1875f};
    tri(top,ice,right,pink,mid,gold);
    tri(right,pink,bot,teal,mid,gold);
    tri(bot,teal,left,blue,mid,gold);
    tri(left,blue,top,ice,mid,gold);
    tri({-0.75f,-0.625f},ice,{-0.5625f,-0.625f},gold,{-0.625f,-0.8125f},pink);
    return v;
}

static std::vector<uint32_t> words(const char *path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if (!f) throw std::runtime_error(std::string("Cannot open shader ")+path);
    auto n=f.tellg(); if (n<=0 || size_t(n)%4) throw std::runtime_error("Invalid SPIR-V byte count");
    std::vector<uint32_t> v(size_t(n)/4);
    f.seekg(0); f.read(reinterpret_cast<char*>(v.data()),n);
    if(!f) throw std::runtime_error("Cannot read shader");
    return v;
}
struct Buffer { VkBuffer handle{}; VkDeviceMemory memory{}; };
static uint32_t memtype(VkPhysicalDevice p, uint32_t allowed, VkMemoryPropertyFlags need) {
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(p,&props);
    for(uint32_t i=0;i<props.memoryTypeCount;i++)
        if ((allowed&(1u<<i)) && (props.memoryTypes[i].propertyFlags&need)==need) return i;
    throw std::runtime_error("Required memory type unavailable");
}
static VkDeviceMemory allocate(VkDevice d, VkPhysicalDevice p, VkMemoryRequirements req, VkMemoryPropertyFlags flags) {
    VkMemoryAllocateInfo i{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    i.allocationSize=req.size; i.memoryTypeIndex=memtype(p,req.memoryTypeBits,flags);
    VkDeviceMemory m{};VK_CHECK(vkAllocateMemory(d,&i,nullptr,&m));return m;
}
static Buffer buffer(VkDevice d,VkPhysicalDevice p,VkDeviceSize size,VkBufferUsageFlags usage) {
    VkBufferCreateInfo i{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};i.size=size;i.usage=usage;i.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
    Buffer b; VK_CHECK(vkCreateBuffer(d,&i,nullptr,&b.handle));
    VkMemoryRequirements r{}; vkGetBufferMemoryRequirements(d,b.handle,&r);
    b.memory=allocate(d,p,r,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VK_CHECK(vkBindBufferMemory(d,b.handle,b.memory,0));return b;
}
static std::string quote(const char *s) {
    std::string text="\"";
    for (const unsigned char c : std::string(s)) {
        if(c=='"'||c=='\\') text+='\\';
        if (c>=32) text+=char(c);
    }
    return text+'"';
}

static int draw(const char *vert,const char *frag,const char *path,bool reject) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.pApplicationName="offscreen draw";app.apiVersion=VK_API_VERSION_1_0;
    VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ii.pApplicationInfo=&app;
    VkInstance instance{};VK_CHECK(vkCreateInstance(&ii,nullptr,&instance));
    uint32_t count=0;VK_CHECK(vkEnumeratePhysicalDevices(instance,&count,nullptr));
    if(count!=1) throw std::runtime_error("Expected one explicitly selected Vulkan device, found "+std::to_string(count));
    VkPhysicalDevice physical{};VK_CHECK(vkEnumeratePhysicalDevices(instance,&count,&physical));
    VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(physical,&props);
    uint32_t qcount=0;vkGetPhysicalDeviceQueueFamilyProperties(physical,&qcount,nullptr);
    std::vector<VkQueueFamilyProperties> fam(qcount);vkGetPhysicalDeviceQueueFamilyProperties(physical,&qcount,fam.data());
    uint32_t qi=0;while(qi<qcount && !(fam[qi].queueFlags&VK_QUEUE_GRAPHICS_BIT)) ++qi;
    if(qi==qcount) throw std::runtime_error("No graphics queue");
    float priority=1;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qci.queueFamilyIndex=qi;qci.queueCount=1;qci.pQueuePriorities=&priority;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qci;
    VkDevice device{};VK_CHECK(vkCreateDevice(physical,&di,nullptr,&device));
    VkQueue queue{};vkGetDeviceQueue(device,qi,0,&queue);
    auto v=scene();
    Buffer vertices=buffer(device,physical,sizeof(Vertex)*v.size(),VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    Buffer pixels=buffer(device,physical,W*H*4,VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    void *ptr=nullptr;VK_CHECK(vkMapMemory(device,vertices.memory,0,sizeof(Vertex)*v.size(),0,&ptr));
    std::memcpy(ptr,v.data(),sizeof(Vertex)*v.size());vkUnmapMemory(device,vertices.memory);
    VkImageCreateInfo im{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};im.imageType=VK_IMAGE_TYPE_2D;im.format=VK_FORMAT_R8G8B8A8_UNORM;
    im.extent={W,H,1};im.mipLevels=im.arrayLayers=1;im.samples=VK_SAMPLE_COUNT_1_BIT;im.tiling=VK_IMAGE_TILING_OPTIMAL;
    im.usage=VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT;im.sharingMode=VK_SHARING_MODE_EXCLUSIVE;im.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage image{};VK_CHECK(vkCreateImage(device,&im,nullptr,&image));
    VkMemoryRequirements req{};vkGetImageMemoryRequirements(device,image,&req);
    VkDeviceMemory imageMem=allocate(device,physical,req,0);VK_CHECK(vkBindImageMemory(device,image,imageMem,0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};vi.image=image;vi.viewType=VK_IMAGE_VIEW_TYPE_2D;vi.format=im.format;
    vi.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    VkImageView view{};VK_CHECK(vkCreateImageView(device,&vi,nullptr,&view));
    VkAttachmentDescription a{};a.format=im.format;a.samples=VK_SAMPLE_COUNT_1_BIT;a.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR;a.storeOp=VK_ATTACHMENT_STORE_OP_STORE;
    a.stencilLoadOp=VK_ATTACHMENT_LOAD_OP_DONT_CARE;a.stencilStoreOp=VK_ATTACHMENT_STORE_OP_DONT_CARE;a.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;a.finalLayout=VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkAttachmentReference attachment{0,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};sub.pipelineBindPoint=VK_PIPELINE_BIND_POINT_GRAPHICS;sub.colorAttachmentCount=1;sub.pColorAttachments=&attachment;
    VkSubpassDependency dep{};dep.srcSubpass=0;dep.dstSubpass=VK_SUBPASS_EXTERNAL;dep.srcStageMask=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.srcAccessMask=VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;dep.dstStageMask=VK_PIPELINE_STAGE_TRANSFER_BIT;dep.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
    VkRenderPassCreateInfo ri{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};ri.attachmentCount=1;ri.pAttachments=&a;ri.subpassCount=1;ri.pSubpasses=&sub;
    ri.dependencyCount=1;ri.pDependencies=&dep;
    VkRenderPass pass{};VK_CHECK(vkCreateRenderPass(device,&ri,nullptr,&pass));
    VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};fi.renderPass=pass;fi.attachmentCount=1;fi.pAttachments=&view;fi.width=W;fi.height=H;fi.layers=1;
    VkFramebuffer fb{};VK_CHECK(vkCreateFramebuffer(device,&fi,nullptr,&fb));
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};VkPipelineLayout layout{};
    VK_CHECK(vkCreatePipelineLayout(device,&li,nullptr,&layout));
    VkPipelineShaderStageCreateInfo stages[2]{};VkShaderModule sh[2]{};
    const char *shaders[2]={vert,frag};
    for(int j=0;j<2;j++) {
        auto w=words(shaders[j]);VkShaderModuleCreateInfo sci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};sci.codeSize=w.size()*4;sci.pCode=w.data();
        VkResult r=vkCreateShaderModule(device,&sci,nullptr,&sh[j]);
        if (r!=VK_SUCCESS && reject && j==1) {std::cout<<"{\"rejected\":true,\"stage\":\"module\",\"result\":"<<r<<"}\n";return 0;}
        check(r,"vkCreateShaderModule");stages[j].sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[j].stage=j?VK_SHADER_STAGE_FRAGMENT_BIT:VK_SHADER_STAGE_VERTEX_BIT;stages[j].module=sh[j];stages[j].pName="main";
    }
    VkVertexInputBindingDescription binding{0,sizeof(Vertex),VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[]={{0,0,VK_FORMAT_R32G32_SFLOAT,0},{1,0,VK_FORMAT_R32G32B32_SFLOAT,8}};
    VkPipelineVertexInputStateCreateInfo vin{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};vin.vertexBindingDescriptionCount=1;vin.pVertexBindingDescriptions=&binding;
    vin.vertexAttributeDescriptionCount=2;vin.pVertexAttributeDescriptions=attrs;
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};ia.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0,0,float(W),float(H),0,1};VkRect2D sc{{0,0},{W,H}};
    VkPipelineViewportStateCreateInfo vs{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};vs.viewportCount=1;vs.pViewports=&vp;vs.scissorCount=1;vs.pScissors=&sc;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};rs.polygonMode=VK_POLYGON_MODE_FILL;rs.cullMode=VK_CULL_MODE_NONE;
    rs.frontFace=VK_FRONT_FACE_COUNTER_CLOCKWISE;rs.lineWidth=1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};ms.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState blend{};blend.colorWriteMask=15;
    VkPipelineColorBlendStateCreateInfo cs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};cs.attachmentCount=1;cs.pAttachments=&blend;
    VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};pi.stageCount=2;pi.pStages=stages;pi.pVertexInputState=&vin;
    pi.pInputAssemblyState=&ia;pi.pViewportState=&vs;pi.pRasterizationState=&rs;pi.pMultisampleState=&ms;pi.pColorBlendState=&cs;pi.layout=layout;pi.renderPass=pass;
    VkPipeline pipe{};VkResult pr=vkCreateGraphicsPipelines(device,VK_NULL_HANDLE,1,&pi,nullptr,&pipe);
    if(reject) {if(pr==VK_SUCCESS) throw std::runtime_error("Unsupported program unexpectedly accepted");
        std::cout<<"{\"rejected\":true,\"stage\":\"pipeline\",\"result\":"<<pr<<"}\n";return 0;}
    check(pr,"vkCreateGraphicsPipelines");
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};pci.queueFamilyIndex=qi;
    VkCommandPool pool{};VK_CHECK(vkCreateCommandPool(device,&pci,nullptr,&pool));
    VkCommandBufferAllocateInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ci.commandPool=pool;ci.commandBufferCount=1;ci.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    VkCommandBuffer cmd{};VK_CHECK(vkAllocateCommandBuffers(device,&ci,&cmd));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};VK_CHECK(vkBeginCommandBuffer(cmd,&bi));
    VkClearValue clear{}; clear.color.float32[0]=8.0f/255;clear.color.float32[1]=14.0f/255;clear.color.float32[2]=25.0f/255;clear.color.float32[3]=0.0f;
    VkRenderPassBeginInfo rb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};rb.renderPass=pass;rb.framebuffer=fb;rb.renderArea=sc;rb.clearValueCount=1;rb.pClearValues=&clear;
    vkCmdBeginRenderPass(cmd,&rb,VK_SUBPASS_CONTENTS_INLINE);vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,pipe);
    VkDeviceSize off=0;vkCmdBindVertexBuffers(cmd,0,1,&vertices.handle,&off);
    vkCmdDraw(cmd,uint32_t(v.size()),1,0,0);vkCmdEndRenderPass(cmd);
    VkBufferImageCopy copy{};copy.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};copy.imageExtent=im.extent;
    vkCmdCopyImageToBuffer(cmd,image,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,pixels.handle,1,&copy);
    VkBufferMemoryBarrier visible{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};visible.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;visible.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
    visible.srcQueueFamilyIndex=visible.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;visible.buffer=pixels.handle;visible.size=VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,0,nullptr,1,&visible,0,nullptr);
    VK_CHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cmd;
    VK_CHECK(vkQueueSubmit(queue,1,&si,VK_NULL_HANDLE));VK_CHECK(vkQueueWaitIdle(queue));
    VK_CHECK(vkMapMemory(device,pixels.memory,0,W*H*4,0,&ptr));
    std::ofstream file(path,std::ios::binary);file.write(static_cast<const char*>(ptr),W*H*4);file.close();if(!file) throw std::runtime_error("Couldn't save readback");
    vkUnmapMemory(device,pixels.memory);
    vkDestroyCommandPool(device,pool,nullptr);vkDestroyPipeline(device,pipe,nullptr);
    for(auto s:sh)vkDestroyShaderModule(device,s,nullptr);
    vkDestroyPipelineLayout(device,layout,nullptr);vkDestroyFramebuffer(device,fb,nullptr);vkDestroyRenderPass(device,pass,nullptr);vkDestroyImageView(device,view,nullptr);
    vkDestroyImage(device,image,nullptr);vkFreeMemory(device,imageMem,nullptr);
    for(auto b:{vertices,pixels}){vkDestroyBuffer(device,b.handle,nullptr);vkFreeMemory(device,b.memory,nullptr);}
    vkDestroyDevice(device,nullptr);vkDestroyInstance(instance,nullptr);
    std::cout<<"{\"device\":"<<quote(props.deviceName)<<",\"width\":"<<W<<",\"height\":"<<H<<",\"triangles\":"<<v.size()/3<<",\"draw_calls\":1}\n";return 0;
}
int main(int argc,char **argv) {
    if((argc!=4&&argc!=5)||(argc==5&&std::string(argv[4])!="--expect-reject")){
        std::cerr<<"Usage: draw vert.spv frag.spv output.rgba [--expect-reject]\n";return 2;}
    try {return draw(argv[1],argv[2],argv[3],argc==5);}catch(std::exception const &e){std::cerr<<e.what()<<"\n";return 1;}
}
