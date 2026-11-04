#include "thpu_ltx.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-graph.h"
#include "json.hpp"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using Json=nlohmann::json;
int main(){
    try{
        ggml_cpu_init();Json report=Json::array();
        for(auto type:{GGML_TYPE_Q4_K,GGML_TYPE_Q5_K})for(auto shape:std::vector<std::vector<int>>{{256,32,3},{512,64,17},{4096,128,192}}){
            int k=shape[0],m=shape[1],n=shape[2];auto ctx=ggml_init({2*1024*1024,nullptr,true});
            auto w=ggml_new_tensor_2d(ctx,type,k,m);auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,n);
            ggml_set_name(w,"model.diffusion_model.transformer_blocks.0.attn1.to_q.weight");
            std::mt19937 rng(123);std::uniform_real_distribution<float> dist(-1,1);
            std::vector<float> dense(k*m),input(k*n),native(m*n),actual(m*n),fault(m*n);std::vector<uint8_t> packed(ggml_nbytes(w));
            for(auto &v:dense)v=dist(rng);for(auto &v:input)v=dist(rng);
            ggml_quantize_chunk(type,dense.data(),packed.data(),0,m,k,nullptr);w->data=packed.data();x->data=input.data();
            auto cpu=ggml_backend_cpu_init();ggml_backend_cpu_set_n_threads(cpu,3);
            auto execute=[&](ggml_tensor *result,std::vector<float>& data){result->data=data.data();auto g=ggml_new_graph(ctx);ggml_build_forward_expand(g,result);if(ggml_backend_graph_compute(cpu,g)!=GGML_STATUS_SUCCESS)throw std::runtime_error("Graph failed");};
            execute(ggml_mul_mat(ctx,w,x),native);
            thpu_ltx_begin(("case-"+std::string(ggml_type_name(type))+"-"+std::to_string(k)+".jsonl").c_str());execute(thpu_ltx_mul_mat(ctx,w,x),actual);
            double square=0,norm=0,max_abs=0;uint64_t different=0,total=0;
            for(size_t i=0;i<native.size();++i){double d=double(native[i])-actual[i];square+=d*d;norm+=double(native[i])*native[i];max_abs=std::max(max_abs,std::abs(d));different+=native[i]!=actual[i];}
            for(unsigned i=0;i<8;++i){if(!thpu_ltx_qmuls(i))throw std::runtime_error("Empty tile");total+=thpu_ltx_qmuls(i);}
            if(total!=uint64_t(k)*m*n || !std::isfinite(square) || std::sqrt(square/norm)>1e-5)throw std::runtime_error("Matrix comparison failed");
            setenv("THPU_LTX_FAULT_TILE","0",1);execute(thpu_ltx_mul_mat(ctx,w,x),fault);unsetenv("THPU_LTX_FAULT_TILE");
            uint64_t changed=0;for(size_t i=0;i<fault.size();++i)changed+=fault[i]!=actual[i];
            if(!changed)throw std::runtime_error("Tile-return fault had no effect");
            report.push_back({{"quant",ggml_type_name(type)},{"k",k},{"m",m},{"n",n},{"different",different},{"relative_l2",std::sqrt(square/norm)},{"max_abs",max_abs},{"qmul",total},{"fault_changed",changed}});
            ggml_backend_free(cpu);ggml_free(ctx);
        }
        std::cout<<report.dump(2)<<'\n';std::ofstream("matrix-tests.json")<<report.dump(2)<<'\n';return 0;
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
