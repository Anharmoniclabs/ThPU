// Read-only bounded projection probe. Reports counterexamples, never rewrites weights.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

int main(int argc,char **argv) {
    if(argc!=8)return 2; // file, offset, type, columns, rows, tokens, threads
    const auto offset=std::stoull(argv[2]);const auto type=ggml_type(std::stoi(argv[3]));
    const int columns=std::stoi(argv[4]),rows=std::stoi(argv[5]),tokens=std::stoi(argv[6]),threads=std::stoi(argv[7]);
    if(columns<2 || columns>32768 || rows<2 || rows>128 || tokens<1 || tokens>192 || threads<1 || threads>3)return 3;
    const auto row_bytes=ggml_row_size(type,columns);
    std::vector<unsigned char> raw(row_bytes*rows);
    std::ifstream file(argv[1],std::ios::binary);file.seekg(offset);
    if(!file.read(reinterpret_cast<char *>(raw.data()),raw.size()))return 4;
    const auto traits=ggml_get_type_traits(type);if(!traits->to_float)return 5;
    std::vector<float> a(columns),b(columns);traits->to_float(raw.data(),a.data(),columns);traits->to_float(raw.data()+row_bytes,b.data(),columns);
    int witness=-1,mismatches=0;
    for(int i=0;i<columns-1;++i)if(a[i]!=b[i+1]){++mismatches;if(witness<0)witness=i;}
    auto backend=ggml_backend_cpu_init();ggml_backend_cpu_set_n_threads(backend,threads);
    auto ctx=ggml_init({4*1024*1024,nullptr,true});
    auto w=ggml_new_tensor_2d(ctx,type,columns,rows);auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,columns,tokens);
    auto y=ggml_mul_mat(ctx,w,x);auto graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,y);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);if(!buffer)return 6;
    ggml_backend_tensor_set(w,raw.data(),0,raw.size());
    std::vector<float> inputs(columns*tokens);for(size_t i=0;i<inputs.size();++i)inputs[i]=float(std::sin(double(i)*.017)*.125);
    ggml_backend_tensor_set(x,inputs.data(),0,inputs.size()*4);
    if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)return 7;
    std::vector<double> timings;
    for(int i=0;i<31;++i){auto start=std::chrono::steady_clock::now();if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)return 8;
        timings.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());}
    std::vector<float> output(rows*tokens);ggml_backend_tensor_get(y,output.data(),0,output.size()*4);
    for(auto value:output)if(!std::isfinite(value))return 9;
    auto sorted=timings;std::sort(sorted.begin(),sorted.end());
    std::cout<<std::setprecision(17)<<"{\"columns\":"<<columns<<",\"profiled_rows\":"<<rows<<",\"tokens\":"<<tokens<<",\"threads\":"<<threads
        <<",\"type\":\""<<ggml_type_name(type)<<"\",\"bytes_read\":"<<raw.size()<<",\"tested_diagonal_equalities\":"<<columns-1
        <<",\"diagonal_mismatches\":"<<mismatches<<",\"exact_toeplitz_rejected\":"<<(witness>=0?"true":"false");
    if(witness>=0)std::cout<<",\"counterexample\":{\"row0_column\":"<<witness<<",\"row1_column\":"<<witness+1<<",\"row0_value\":"<<a[witness]<<",\"row1_value\":"<<b[witness+1]<<"}";
    std::cout<<",\"native_median_ms\":"<<sorted[15]<<",\"trials_ms\":[";
    for(size_t i=0;i<timings.size();++i)std::cout<<(i?",":"")<<timings[i];std::cout<<"]}\n";
    ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_free(backend);
}
