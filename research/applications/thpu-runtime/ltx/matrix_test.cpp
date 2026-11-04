#include "thpu_ltx.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-graph.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using Json=nlohmann::json;
using Clock=std::chrono::steady_clock;

static void write_f32(const char *path, const std::vector<float> &values) {
    std::ofstream file(path,std::ios::binary);
    file.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(float));
    if(!file) throw std::runtime_error("Cannot save comparison vector");
}

static Json run_case(ggml_type type, int k, int m, int n, bool probe) {
    const unsigned owners=thpu_ltx_compute_tiles(), workers=thpu_ltx_cpu_workers();
    auto ctx=ggml_init({4*1024*1024,nullptr,true});
    auto w=ggml_new_tensor_2d(ctx,type,k,m);
    auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,n);
    ggml_set_name(w,"model.diffusion_model.transformer_blocks.0.attn1.to_q.weight");
    std::mt19937 rng(123); std::uniform_real_distribution<float> dist(-1,1);
    std::vector<float> dense(k*m),input(k*n),native(m*n),actual(m*n),fault(m*n);
    std::vector<uint8_t> packed(ggml_nbytes(w));
    for(auto &v:dense) v=dist(rng);
    for(auto &v:input) v=dist(rng);
    ggml_quantize_chunk(type,dense.data(),packed.data(),0,m,k,nullptr);
    w->data=packed.data(); x->data=input.data();
    auto cpu=ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(cpu,workers);
    auto graph=[&](ggml_tensor *result,std::vector<float>& data){
        result->data=data.data(); auto g=ggml_new_graph(ctx);
        ggml_build_forward_expand(g,result); return g;
    };
    auto evaluate=[&](ggml_cgraph *g){
        if(ggml_backend_graph_compute(cpu,g)!=GGML_STATUS_SUCCESS) throw std::runtime_error("Graph failed");
    };
    evaluate(graph(ggml_mul_mat(ctx,w,x),native));
    std::string file="case-"+std::string(ggml_type_name(type))+"-"+std::to_string(k);
    if(m==257) file+="-257";
    file+=".jsonl";
    thpu_ltx_begin(file.c_str());
    auto target=thpu_ltx_mul_mat(ctx,w,x);
    auto g=graph(target,actual);
    evaluate(g); // first invocation also audits against native GGML
    double square=0,norm=0,maximum=0;
    uint64_t different=0,total=0;
    unsigned active=0;
    for(size_t i=0;i<native.size();++i) {
        double d=double(native[i])-actual[i]; square+=d*d; norm+=double(native[i])*native[i];
        maximum=std::max(maximum,std::abs(d)); different+=native[i]!=actual[i];
    }
    for(unsigned i=0;i<owners;++i) {
        auto first=uint64_t(m)*i/owners, last=uint64_t(m)*(i+1)/owners;
        uint64_t count=thpu_ltx_qmuls(i);
        if(count!=(last-first)*n*k) throw std::runtime_error("Incorrect per-owner count");
        active+=(count>0); total+=count;
    }
    double relative=std::sqrt(square/norm);
    if(total!=uint64_t(k)*m*n || !std::isfinite(relative) || relative>1e-5)
        throw std::runtime_error("Matrix comparison failed");
    std::vector<uint64_t> wall_ns;
    if(probe) {
        write_f32("native.f32",native); write_f32("actual.f32",actual);
        const auto reference=actual;
        for(int trial=0;trial<11;++trial) {
            auto begin=Clock::now(); evaluate(g);
            wall_ns.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count());
            if(std::memcmp(reference.data(),actual.data(),actual.size()*sizeof(float)))
                throw std::runtime_error("Non-repeatable warmed output");
        }
    }
    // Every selectable tile count gives its last owner at least one output row.
    unsigned fault_tile=owners==8 && !probe ? 0 : owners-1;
    setenv("THPU_LTX_FAULT_TILE",std::to_string(fault_tile).c_str(),1);
    evaluate(graph(thpu_ltx_mul_mat(ctx,w,x),fault)); unsetenv("THPU_LTX_FAULT_TILE");
    uint64_t changed=0;
    for(size_t i=0;i<fault.size();++i) {
        if(fault[i]==actual[i]) continue;
        size_t row=i%m;
        if(row<uint64_t(m)*fault_tile/owners || row>=uint64_t(m)*(fault_tile+1)/owners)
            throw std::runtime_error("Tile fault leaked into another owner's rows");
        ++changed;
    }
    if(!changed) throw std::runtime_error("Tile-return fault had no effect");
    ggml_backend_free(cpu); ggml_free(ctx);
    return {{"quant",ggml_type_name(type)},{"k",k},{"m",m},{"n",n},{"different",different},
            {"relative_l2",relative},{"max_abs",maximum},{"qmul",total},{"fault_changed",changed},
            {"fault_tile",fault_tile},{"active_owners",active},{"owners",owners},{"workers",workers},
            {"trace",file},{"warmed_graph_wall_ns",wall_ns}};
}

int main(int argc,char **argv) {
    try {
        bool probe=argc==2 && std::strcmp(argv[1],"--fabric-probe")==0;
        if(argc!=1 && !probe) throw std::invalid_argument("Usage: thpu-ltx-matrix-test [--fabric-probe]");
        ggml_cpu_init(); Json report=Json::array();
        if(!probe) {
            for(auto type:{GGML_TYPE_Q4_K,GGML_TYPE_Q5_K})
                for(auto shape:std::vector<std::vector<int>>{{256,32,3},{512,64,17},{4096,128,192}})
                    report.push_back(run_case(type,shape[0],shape[1],shape[2],false));
        }
        if(probe || thpu_ltx_compute_tiles()==144)
            report.push_back(run_case(GGML_TYPE_Q5_K,512,257,3,probe));
        std::cout<<report.dump(2)<<'\n';
        std::ofstream("matrix-tests.json")<<report.dump(2)<<'\n';
        return 0;
    } catch(const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
}
