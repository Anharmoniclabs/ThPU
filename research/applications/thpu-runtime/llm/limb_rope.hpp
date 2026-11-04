// Binary32 magnitudes have at most 24 significant bits. Four base-128
// limbs fit the Q1.15 QMUL tile ports. Scaling the two positive limbs by
// 2^8 and 2^7 makes the returned tile result their exact integer product.
#include "fabric.h"

struct BinaryFactor {
    uint32_t sig;
    int exp;
    bool negative;
    explicit BinaryFactor(float value) {
        uint32_t bits;
        std::memcpy(&bits,&value,sizeof bits);
        const unsigned field=(bits>>23)&255;
        if(field==255) throw std::runtime_error("Nonfinite limb input");
        sig=(bits&0x7fffff) | (field ? 0x800000 : 0);
        exp=(field ? int(field)-150 : -149);
        negative=(bits>>31)!=0;
        if(sig) { const int zeros=__builtin_ctz(sig); sig>>=zeros; exp+=zeros; }
    }
};

class LimbEngine {
    tgpu_wire_inputs command[16]{};
    tgpu_wire_outputs returned[16];
    unsigned shift[16];
    void *fabric;
public:
    LimbEngine() : fabric(thpu_fabric_create()) {
        if(!fabric) throw std::runtime_error("Unable to initialize four-address functional fabric.");
        for(auto &v:command) { v.instruction=3u<<26; v.valid=1; }
    }
    ~LimbEngine() { thpu_fabric_destroy(fabric); }
    uint64_t completed(unsigned tile) { return thpu_fabric_completed(fabric,tile); }
    double product(const BinaryFactor &a, const BinaryFactor &b, unsigned tile) {
        unsigned count=0;
        for(unsigned x=a.sig, i=0; x; x>>=7,i+=7) {
            if(!(x&127)) continue;
            for(unsigned y=b.sig,j=0; y; y>>=7,j+=7) {
                if(!(y&127)) continue;
                command[count].a=int16_t((x&127)<<8);
                command[count].b=int16_t((y&127)<<7);
                shift[count++]=i+j;
            }
        }
        if(count && thpu_fabric_batch(fabric,tile,command,returned,count))
            throw std::runtime_error("Tile limb batch failed.");
        uint64_t acc=0;
        for(unsigned i=0;i<count;++i) {
            const auto &v=returned[i];
            if(!v.out_valid || v.saturation || v.illegal || v.result<0)
                throw std::runtime_error("Invalid tile limb result.");
            acc+=uint64_t(v.result)<<shift[i];
        }
        // Exact: two FP32 significands generate no more than 48 significant bits.
        const double magnitude=std::ldexp(double(acc),a.exp+b.exp);
        return a.negative!=b.negative ? -magnitude : magnitude;
    }
    void rotate(float *row,const float *trig,int dim,unsigned tile) {
        for(int i=0;i<dim;i+=2) {
            const BinaryFactor lo(row[i]), hi(row[i+1]), c(trig[i]), s(trig[i+1]);
            const double ac=product(lo,c,tile), as=product(lo,s,tile);
            const float bs=float(product(hi,s,tile)), bc=float(product(hi,c,tile));
            // GGML's pinned AVX2 CPU builds fuse the first product with the
            // already-rounded second one. Only recombination/rounding is host work.
            row[i]=float(static_cast<long double>(ac)-bs);
            row[i+1]=float(static_cast<long double>(as)+bc);
        }
    }
};
