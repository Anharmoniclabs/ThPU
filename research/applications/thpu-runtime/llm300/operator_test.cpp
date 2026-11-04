// Compare the real pinned GGML CPU RoPE operator with the routed graph.
#define main generation_entry
#include "generate.cpp"
#undef main
#include "ggml-cpu.h"
#include <random>
int main() {
  try {
    mode='L'; limb=std::make_unique<LimbEngine>();
    auto cpu=ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu,4);
    std::mt19937 random(314);
    uint64_t compared=0,different=0;
    double max_error=0;
    for (int heads : {48,8}) {
      auto ctx=ggml_init({4*1024*1024,nullptr,true});
      auto data=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,128,heads,5);
      auto pos=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,5);
      auto rope=ggml_rope_ext(ctx,data,pos,nullptr,128,GGML_ROPE_TYPE_NEOX,8192,10000,1,0,1,8,1);
      ggml_set_name(rope,heads==48 ? "Qcur-0" : "Kcur-0");
      auto graph=ggml_new_graph(ctx); ggml_build_forward_expand(graph,rope);
      auto buffer=ggml_backend_alloc_ctx_tensors(ctx,cpu);
      require(buffer,"No CPU buffer");
      std::vector<float> input(128*heads*5),reference(input.size()),actual(input.size());
      for (auto &x:input) x=std::ldexp(float(int(random()%200001)-100000)/10000.f,int(random()%13)-6);
      const int32_t positions[]={0,1,7,4095,8191};
      ggml_backend_tensor_set(data,input.data(),0,input.size()*4);
      ggml_backend_tensor_set(pos,positions,0,sizeof positions);
      require(ggml_backend_graph_compute(cpu,graph)==GGML_STATUS_SUCCESS,"CPU RoPE failed");
      ggml_backend_tensor_get(rope,reference.data(),0,reference.size()*4);
      require(compute(nullptr,graph)==GGML_STATUS_SUCCESS,"ThPU RoPE failed");
      ggml_backend_tensor_get(rope,actual.data(),0,actual.size()*4);
      for (size_t i=0;i<actual.size();++i) {
        ++compared;
        if(std::memcmp(&actual[i],&reference[i],4)) ++different;
        max_error=std::max(max_error,std::abs(double(actual[i])-reference[i]));
      }
      // Refuse layouts/scaling outside the explicitly ported graph contract.
      rope->op_params[2]=GGML_ROPE_TYPE_NORMAL;
      require(!accepts(nullptr,rope),"Accepted wrong layout");
      rope->op_params[2]=GGML_ROPE_TYPE_NEOX;
      float wrong=2; std::memcpy(rope->op_params+6,&wrong,4);
      require(!accepts(nullptr,rope),"Accepted unsupported scaling");
      ggml_backend_buffer_free(buffer); ggml_free(ctx);
    }
    std::printf("{\"compared_f32\":%llu,\"different_bits\":%llu,\"max_abs_error\":%.12g,\"tile_instructions\":[",
                (unsigned long long)compared,(unsigned long long)different,max_error);
    for(unsigned t=0;t<4;++t) std::printf("%s%llu",t?",":"",(unsigned long long)limb->completed(t));
    std::puts("]}");
    ggml_backend_free(cpu);
    if(std::getenv("THPU_TEST_ZERO_TILE")) require(different>0,"Fault failed to change consumed result");
    else require(different==0,"ThPU and pinned CPU RoPE differ");
    return 0;
  } catch(const std::exception &e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
