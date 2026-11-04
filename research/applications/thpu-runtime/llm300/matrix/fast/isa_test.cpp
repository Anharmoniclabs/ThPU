#include "fabric.h"
#include "packed_qmul.h"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
static void check(bool ok){if(!ok)throw std::runtime_error("Packed ISA parity failed");}
int main(){try{
    auto ref=thpu_fabric_create(),fast=thpu_fabric_create();check(ref&&fast);
    const unsigned n=65536;std::vector<int8_t>a(n),b(n);std::vector<int16_t>out(n);
    std::vector<tgpu_wire_inputs>wire(n);std::vector<tgpu_wire_outputs>expected(n);
    for(unsigned i=0;i<n;++i){a[i]=int(i/256)-128;b[i]=int(i%256)-128;
        wire[i]={};wire[i].valid=1;wire[i].instruction=3u<<26;wire[i].a=int(a[i])*256;wire[i].b=int(b[i])*128;}
    unsigned long long compared=0;
    for(unsigned tile=0;tile<4;++tile)for(unsigned count:{0u,1u,15u,16u,17u,255u,256u,4097u,n}){
        thpu_packed_receipt receipt{};const auto before=thpu_fabric_completed(fast,tile);
        check(!thpu_fabric_batch(ref,tile,wire.data(),expected.data(),count));
        check(!thpu_fabric_qmul_i8(fast,tile,a.data(),b.data(),out.data(),count,&receipt));
        check(receipt.valid_count==count && !receipt.saturation && !receipt.illegal);
        check(receipt.first_cycle==before+(count?1:0) && receipt.last_cycle==before+count);
        for(unsigned i=0;i<count;++i)check(out[i]==expected[i].result && expected[i].out_valid && !expected[i].illegal && !expected[i].saturation && expected[i].cycle==before+i+1);
        check(thpu_fabric_completed(ref,tile)==thpu_fabric_completed(fast,tile));compared+=count;
    }
    thpu_packed_receipt receipt{};check(thpu_fabric_qmul_i8(nullptr,0,nullptr,nullptr,nullptr,0,&receipt)==-1);
    check(thpu_fabric_qmul_i8(fast,4,nullptr,nullptr,nullptr,0,&receipt)==-1);
    check(thpu_fabric_qmul_i8(fast,0,nullptr,nullptr,nullptr,1,&receipt)==-1);
    check(thpu_fabric_qmul_i8(fast,0,a.data(),b.data(),out.data(),1,nullptr)==-1);
    setenv("THPU_TEST_ZERO_TILE","2",1);
    check(!thpu_fabric_qmul_i8(fast,2,a.data(),b.data(),out.data(),n,&receipt));
    for(auto value:out)check(value==0);unsetenv("THPU_TEST_ZERO_TILE");
    thpu_fabric_destroy(ref);thpu_fabric_destroy(fast);
    std::printf("{\"exhaustive_operand_pairs\":65536,\"compared_results\":%llu,\"addresses\":4,\"tails_counts_flags_cycles\":true,\"fault_control\":true}\n",compared);return 0;
}catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
