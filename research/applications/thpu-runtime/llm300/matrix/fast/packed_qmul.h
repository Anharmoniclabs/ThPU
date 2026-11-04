// A compact encoding of uniform, valid QMUL instructions in the packed-matrix domain.
#pragma once
#include <cstdint>
struct thpu_packed_receipt {
    uint64_t first_cycle,last_cycle;
    uint32_t valid_count;
    uint8_t saturation,illegal;
};
extern "C" int thpu_fabric_qmul_i8(void *fabric,unsigned address,const int8_t *a,
    const int8_t *b,int16_t *result,uint32_t count,thpu_packed_receipt *receipt);
