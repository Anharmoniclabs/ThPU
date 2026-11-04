// Reuse the released ISA implementation; opt-in fault injection is a causal control.
#include <string>
#define thpu_fabric_batch thpu_unperturbed_fabric_batch
#include "../llm/functional/isa.cpp"
#undef thpu_fabric_batch
extern "C" int thpu_fabric_batch(void *f,unsigned id,const tgpu_wire_inputs *in,
                                  tgpu_wire_outputs *out,uint32_t count) {
    const int status=thpu_unperturbed_fabric_batch(f,id,in,out,count);
    const char *fault=std::getenv("THPU_TEST_ZERO_TILE");
    if (!status && fault && std::string(fault)==std::to_string(id))
        for (uint32_t i=0;i<count;++i) if(out[i].out_valid) out[i].result=0;
    return status;
}
