// Real checkpoint matrix slices, synthetic activations, native GGML operator reference.
#define main original_generator_main
#include "generate_matrix.cpp"
#undef main

int main(int argc,char **argv) {
  try {
    require(argc==2,"Usage: matrix-test fixture-directory | --fabric180-probe");
    const bool probe=std::strcmp(argv[1],"--fabric180-probe")==0;
    auto cpu=ggml_backend_cpu_init();ggml_backend_cpu_set_n_threads(cpu,3);
    struct Case {const char *file,*name;ggml_type type;int columns,rows,experts,heads;};
    Case cases[]={
        {"value.q4k","blk.0.attn_v.weight",GGML_TYPE_Q4_K,6144,1024,1,1},
        {"gate.iq2","blk.0.ffn_gate_exps.weight",GGML_TYPE_IQ2_XXS,6144,128,8,1},
        {"down.q2k","blk.0.ffn_down_exps.weight",GGML_TYPE_Q2_K,32768,128,8,2}};
    if(probe) {
        // Uneven ownership across all 144 compute endpoints, including expert row tails.
        for(auto &c:cases) if(c.experts>1) {c.rows=257; c.columns=512;}
    }
    const std::vector<unsigned> layouts=probe ? std::vector<unsigned>{8,144} : std::vector<unsigned>{4,8};
    std::puts("{\"reference\":\"pinned GGML CPU graph, three threads; operator only\",\"cases\":[");
    bool first=true;
    for(auto &c:cases) {
        auto ctx=ggml_init({4*1024*1024,nullptr,true});
        auto w=ggml_new_tensor_3d(ctx,c.type,c.columns,c.rows,c.experts);ggml_set_name(w,c.name);
        const bool moe=c.experts>1;
        auto a=moe?ggml_new_tensor_3d(ctx,GGML_TYPE_F32,c.columns,c.heads,2):ggml_new_tensor_2d(ctx,GGML_TYPE_F32,c.columns,2);
        ggml_tensor *ids=nullptr,*output=nullptr;
        if(moe) {ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,2,2);output=ggml_mul_mat_id(ctx,w,a,ids);}
        else output=ggml_mul_mat(ctx,w,a);
        auto graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,output);
        auto buffer=ggml_backend_alloc_ctx_tensors(ctx,cpu);require(buffer,"Cannot allocate test graph");
        std::vector<uint8_t> data(ggml_nbytes(w));
        if(probe) {
            std::vector<float> dense(ggml_nelements(w)),importance(c.columns,1.0f);
            uint32_t state=919;
            for(auto &v:dense) {state=1664525u*state+1013904223u; v=(int(state>>8)-8388608)/8388608.f;}
            const auto bytes=ggml_quantize_chunk(c.type,dense.data(),data.data(),0,
                                                 int64_t(c.rows)*c.experts,c.columns,importance.data());
            require(bytes==data.size(),"Synthetic tensor quantization failed");
        } else {
            std::ifstream input(std::string(argv[1])+"/"+c.file,std::ios::binary);
            require(bool(input.read(reinterpret_cast<char*>(data.data()),data.size())) && input.peek()==EOF,"Fixture size mismatch");
        }
        ggml_backend_tensor_set(w,data.data(),0,data.size());
        std::vector<float> x(ggml_nelements(a));uint32_t seed=314;
        for(auto &v:x) {seed=1664525u*seed+1013904223u;v=(int(seed>>8)-8388608)/8388608.f;}
        ggml_backend_tensor_set(a,x.data(),0,x.size()*4);
        int32_t choices[]={7,1,1,5};if(moe) ggml_backend_tensor_set(ids,choices,0,sizeof choices);
        auto native_begin=Clock::now();require(ggml_backend_graph_compute(cpu,graph)==GGML_STATUS_SUCCESS,"CPU reference failed");
        double native_ms=elapsed_ns(native_begin)/1e6;
        std::vector<float> reference(ggml_nelements(output));ggml_backend_tensor_get(output,reference.data(),0,reference.size()*4);
        // The live scheduler prefixes copied weights and may reuse copy-buffer addresses.
        ggml_set_name(w,(std::string("ThPU#")+c.name+"#0").c_str());
        std::vector<float> partition_reference;
        for(unsigned tiles:layouts) for(unsigned workers:{1u,3u}) {
            thpu_matrix::Backend backend(tiles,workers,1,true,64*1024*1024,"operator-matrix.tsv");
            require(backend.accepts(output),"Test graph not accepted");
            auto start=Clock::now();backend.compute(output,0);double cold_ms=elapsed_ns(start)/1e6;
            std::vector<float> actual(reference.size());ggml_backend_tensor_get(output,actual.data(),0,actual.size()*4);
            double square=0,norm=0,maxerr=0;uint64_t different=0;
            for(size_t i=0;i<actual.size();++i) {double e=double(actual[i])-reference[i];square+=e*e;norm+=double(reference[i])*reference[i];maxerr=std::max(maxerr,std::abs(e));different+=actual[i]!=reference[i];}
            require(norm>0 && std::sqrt(square/norm)<1e-5,"Matrix relative L2 tolerance exceeded");
            require(!std::memcmp(actual.data(),reference.data(),actual.size()*sizeof(float)),"Pinned native reduction is not bit-exact");
            if(partition_reference.empty()) partition_reference=actual;
            require(actual==partition_reference,"Worker/tile partition changed results");
            if(probe) for(unsigned tile=0;tile<tiles;++tile)
                require(backend.count(tile)>0,"An addressed tile did no QMUL work");
            auto hits=backend.hits,bytes=backend.copied;
            start=Clock::now();backend.compute(output,1);double warm_ms=elapsed_ns(start)/1e6;
            require(backend.hits>hits && backend.copied==bytes,"Cache failed to reuse packed weights");
            backend.compute(output,2,tiles-1);
            std::vector<float> fault(actual.size());ggml_backend_tensor_get(output,fault.data(),0,fault.size()*4);
            size_t changed=0;
            for(size_t i=0;i<fault.size();++i) if(fault[i]!=actual[i]) {
                require(i%c.rows>=size_t(c.rows)*(tiles-1)/tiles,"Matrix fault affected another tile's rows");++changed;
            }
            require(changed>0,"Tile perturbation had no effect");
            if(probe) {
                size_t owned_rows=c.rows-size_t(c.rows)*(tiles-1)/tiles;
                require(changed==owned_rows*(actual.size()/c.rows),"Fault missed a last-tile output");
            }
            std::printf("%s{\"tensor\":\"%s\",\"tiles\":%u,\"workers\":%u,\"values\":%zu,\"native_ms\":%.6f,\"cold_ms\":%.6f,\"warm_ms\":%.6f,\"relative_l2\":%.12g,\"max_abs\":%.12g,\"different_values\":%llu,\"fault_changed\":%zu,\"cache_bytes\":%zu,\"qmuls_per_pass\":%llu}",
                first?"":",\n",c.name,tiles,workers,actual.size(),native_ms,cold_ms,warm_ms,std::sqrt(square/norm),maxerr,(unsigned long long)different,changed,backend.cache_bytes(),(unsigned long long)(actual.size()*c.columns));first=false;
        }
        if(moe) {
            thpu_matrix::Backend limited(4,2,1,true,size_t(c.rows)*w->nb[1],"operator-eviction.tsv");
            limited.compute(output,0);
            require(limited.evictions>=2 && limited.cache_bytes()<=size_t(c.rows)*w->nb[1],"Cache budget/eviction failed");
            int32_t invalid[]={8,1,1,5};ggml_backend_tensor_set(ids,invalid,0,sizeof invalid);
            bool rejected=false;try {limited.compute(output,1);} catch(const std::runtime_error&) {rejected=true;}
            require(rejected,"Invalid expert ID was not rejected");
        }
        ggml_backend_buffer_free(buffer);ggml_free(ctx);
    }
    ggml_backend_free(cpu);std::puts("\n]}");return 0;
  } catch(const std::exception &e) {std::fprintf(stderr,"MATRIX_TEST_ERROR %s\n",e.what());return 1;}
}
