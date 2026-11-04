// Keep the reference ISA and its counters; add a specialized batch encoding.
#include "../../isa.cpp"
#include "packed_qmul.h"
#include <immintrin.h>
extern "C" int thpu_fabric_qmul_i8(void *f,unsigned id,const int8_t *a,
    const int8_t *b,int16_t *result,uint32_t count,thpu_packed_receipt *receipt) {
    if(!f || id>=4 || !receipt || (count && (!a || !b || !result)))return -1;
    auto &completed=static_cast<Fabric*>(f)->completed[id];
    *receipt={completed+(count?1:0),completed+count,count,0,0};
    // For a,b in [-128,127], wire operands a*256 and b*128 are int16.
    // Their QMUL product is exactly a*b: (a*256*b*128)/32768.
    // It is integral and in [-16256,16384], so rounding/saturation are unchanged.
    uint32_t i=0;
    for(;count-i>=16;i+=16){
        auto x=_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a+i)));
        auto y=_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b+i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(result+i),_mm256_mullo_epi16(x,y));
    }
    for(;i<count;++i)result[i]=int16_t(int(a[i])*int(b[i]));
    completed+=count;
    const char *fault=std::getenv("THPU_TEST_ZERO_TILE");
    if(fault && std::string(fault)==std::to_string(id))std::fill_n(result,count,int16_t(0));
    return 0;
}
