// Lower two straight-line SPIR-V shader forms to the ThPU draw plan. The
// program's stores, SSA operands and decorations determine its meaning.
#include "lower.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
enum Op : unsigned {
    Name=5, MemberName=6, ExtImport=11, MemoryModel=14, EntryPoint=15, ExecutionMode=16,
    Capability=17, TypeVoid=19, TypeInt=21, TypeFloat=22, TypeVector=23, TypeStruct=30,
    TypePointer=32, TypeFunction=33, Constant=43, ConstantComposite=44, Function=54,
    FunctionEnd=56, Variable=59, Load=61, Store=62, AccessChain=65, Decorate=71,
    MemberDecorate=72, Construct=80, Extract=81, FMul=133, Label=248, Return=253
};
using Word=uint32_t;
using Args=std::vector<Word>;
struct Node { unsigned op; Args args; };
void need(bool ok,const char *why) { if (!ok) throw std::runtime_error(why); }

class Shader {
    std::map<Word,Node> defs;
    std::map<Word,Word> locations;
    std::set<Word> position_structs, blocks, variables, interfaces;
    std::vector<std::array<Word,2>> stores;
    Word bound, entry=0, function=0, origin_entry=0;
    int stage;
    bool shader_cap=false, memory=false, seen_label=false, returned=false, ended=false;

    const Node& node(Word id) const {
        auto i=defs.find(id);
        need(i!=defs.end(),"undefined SPIR-V ID"); return i->second;
    }
    const Args& args(Word id,unsigned op) const {
        const Node &n=node(id); need(n.op==op,"unsupported SPIR-V data flow"); return n.args;
    }
    bool is_float(Word id) const { const auto &a=args(id,TypeFloat); return a[1]==32; }
    void vector_type(Word id,unsigned lanes) const {
        const auto &a=args(id,TypeVector); need(a[2]==lanes && is_float(a[1]),"expected a float32 vector");
    }
    void binding(Word id,Word storage,Word location,unsigned lanes) const {
        auto i=locations.find(id);
        need(i!=locations.end() && i->second==location,"unexpected shader location");
        const auto &v=args(id,Variable), &p=args(v[0],TypePointer);
        need(v[2]==storage && p[1]==storage,"unexpected storage class"); vector_type(p[2],lanes);
    }
    void load_input(Word id,Word location,unsigned lanes) const {
        const auto &l=args(id,Load); vector_type(l[0],lanes); binding(l[2],1,location,lanes);
        need(l[0]==args(args(l[2],Variable)[0],TypePointer)[2],"load type mismatch");
    }
    float number(Word id) const {
        const auto &a=args(id,Constant); need(is_float(a[0]),"expected a float constant");
        float v; std::memcpy(&v,&a[2],sizeof(v)); need(std::isfinite(v),"nonfinite constant"); return v;
    }
    Word component(Word id,Word lane) const {
        const auto &a=args(id,Extract); need(is_float(a[0]) && a[3]==lane,"unsupported component swizzle");
        return a[2];
    }
    void define(unsigned op,const Args &a,unsigned pos) {
        Word id=a.at(pos); need(id>0 && id<bound,"bad result ID");
        need(defs.emplace(id,Node{op,a}).second,"duplicate result ID");
    }
    void instruction(unsigned op,const Args &a) {
        auto count=[&](size_t n){need(a.size()==n,"unexpected SPIR-V operand count");};
        if (ended) throw std::runtime_error("instruction after end of main");
        if (function && !seen_label) need(op==Label,"expected one basic block");
        if (returned) need(op==FunctionEnd,"instruction after return");
        switch(op) {
        case Name: case MemberName:
            need(!function && a.size()>=(op==Name?2u:3u),"invalid debug instruction"); return;
        case Capability: count(1); need(!function && !shader_cap && a[0]==1,"unsupported capability"); shader_cap=true; return;
        case ExtImport: {
            static constexpr char name[]="GLSL.std.450";
            count(1+(sizeof(name)+3)/4); need(!function && !std::memcmp(a.data()+1,name,sizeof(name)),"unknown extended instruction set");
            define(op,a,0); return;
        }
        case MemoryModel: count(2); need(!function && !memory && a[0]==0 && a[1]==1,"expected Logical GLSL450"); memory=true; return;
        case EntryPoint:
            need(!function && !entry && a.size()>=5 && a[0]==(stage==0?0u:4u) && a[2]==0x6e69616du && a[3]==0,
                 "expected requested execution model and entry point main");
            entry=a[1]; interfaces.insert(a.begin()+4,a.end()); need(interfaces.size()==a.size()-4,"duplicate interface"); return;
        case ExecutionMode: count(2); need(!function && !origin_entry && stage==1 && a[1]==7,"unsupported execution mode"); origin_entry=a[0]; return;
        case Decorate:
            need(!function && a.size()>=2,"invalid decoration");
            if(a[1]==2) {count(2);need(blocks.insert(a[0]).second,"duplicate Block");}
            else {count(3);need(a[1]==30 && locations.emplace(a[0],a[2]).second,"unsupported decoration");}
            return;
        case MemberDecorate: count(4); need(!function && a[1]==0 && a[2]==11 && a[3]==0 &&
            position_structs.insert(a[0]).second,"expected member 0 BuiltIn Position"); return;
        case TypeVoid: case TypeInt: case TypeFloat: case TypeVector: case TypeStruct: case TypePointer: case TypeFunction:
            need(!function,"type in function body");
            if(op==TypeVoid) count(1);
            else if(op==TypeInt || op==TypeVector || op==TypePointer) count(3);
            else count(2);
            define(op,a,0); return;
        case Constant: case ConstantComposite: case Variable:
            need(!function,"unexpected local declaration"); if(op==ConstantComposite) count(5); else count(3);
            define(op,a,1); if(op==Variable) variables.insert(a[1]); return;
        case Function: count(4); need(entry && !function && a[1]==entry && a[2]==0,"expected single main");
            args(a[0],TypeVoid); need(args(a[3],TypeFunction)[1]==a[0],"expected void main()");
            function=a[1]; define(op,a,1); return;
        case Label: count(1); need(function && !seen_label,"unexpected basic block"); seen_label=true; define(op,a,0); return;
        case Load: case AccessChain: case Construct: case Extract: case FMul:
            need(seen_label,"instruction outside main");
            if(op==Load) count(3); else if (op==Construct) count(6); else count(4);
            if(op==FMul) need(stage==1,"vertex arithmetic unsupported");
            define(op,a,1); return;
        case Store: count(2); need(seen_label,"store outside main"); stores.push_back({a[0],a[1]}); return;
        case Return: count(0); need(seen_label,"return outside main"); returned=true; return;
        case FunctionEnd: count(0); need(returned,"missing return"); ended=true; return;
        default: throw std::runtime_error("unsupported SPIR-V opcode "+std::to_string(op));
        }
    }
    void vertex() const {
        need(stores.size()==2 && variables.size()==4 && blocks.size()==1 && blocks==position_structs &&
             locations.size()==3,"unsupported vertex interfaces");
        bool pos=false,color=false;
        for(auto [target,value]:stores) {
            if(node(target).op==Variable) {
                need(!color,"duplicate varying store"); binding(target,3,0,3); load_input(value,1,3); color=true;
            } else {
                const auto &chain=args(target,AccessChain),&ptr=args(chain[0],TypePointer);
                const auto &block=args(chain[2],Variable),&base_ptr=args(block[0],TypePointer);
                const auto &index=args(chain[3],Constant),&int_type=args(index[0],TypeInt);
                need(!pos && block[2]==3 && base_ptr[1]==3 && position_structs.count(base_ptr[2]) &&
                     ptr[1]==3 && args(base_ptr[2],TypeStruct)[1]==ptr[2] && index[2]==0 &&
                     int_type[1]==32 && int_type[2]==1,"expected gl_Position output");
                vector_type(ptr[2],4);
                const auto &v=args(value,Construct); need(v[0]==ptr[2] && number(v[4])==0 && number(v[5])==1,
                    "expected position (x,y,0,1)");
                Word xy=component(v[2],0); need(component(v[3],1)==xy,"position.xy input mismatch");
                load_input(xy,0,2); pos=true;
            }
        }
        need(pos&&color,"missing position or color");
    }
    void fragment(float *gain) const {
        need(stores.size()==1 && variables.size()==2 && blocks.empty() && position_structs.empty() && locations.size()==2,
             "unsupported fragment interfaces");
        auto [target,value]=stores.front(); binding(target,3,0,4);
        const auto &v=args(value,Construct); vector_type(v[0],4);
        need(number(v[5])==1,"only opaque fragment output supported");
        Word m=component(v[2],0);
        need(component(v[3],1)==m && component(v[4],2)==m,"fragment components have different sources");
        const auto &mul=args(m,FMul); vector_type(mul[0],3);
        Word in=mul[2], k=mul[3];
        if(node(in).op==ConstantComposite) std::swap(in,k);
        load_input(in,0,3);
        const auto &c=args(k,ConstantComposite); vector_type(c[0],3);
        need(c[0]==mul[0] && args(in,Load)[0]==mul[0],"multiply type mismatch");
        for(unsigned i=0;i<3;++i) {
            gain[i]=number(c[i+2]); need(gain[i]>=0 && gain[i]<=1,"RGB gains must be in [0,1]");
        }
    }
public:
    explicit Shader(int requested):stage(requested) {}
    void lower(const Word *w,size_t n,float *gain) {
        need(w && n>=5 && n<=16384 && w[0]==0x07230203 && w[1]==0x00010000 && w[4]==0,"expected SPIR-V 1.0 module");
        bound=w[3]; need(bound>=1 && bound<=65536,"unreasonable SPIR-V ID bound");
        for(size_t i=5;i<n;) {
            size_t words=w[i]>>16; need(words && words<=n-i,"truncated SPIR-V instruction");
            instruction(w[i]&65535, Args(w+i+1,w+i+words)); i+=words;
        }
        need(ended && shader_cap && memory && variables==interfaces && (stage==0 || origin_entry==entry),
             "incomplete shader module");
        if(stage==0) vertex(); else fragment(gain);
    }
};
}

extern "C" int thpu_lower_shader(const uint32_t *words,size_t count,int stage,float gain[3],
                                 char *error,size_t error_size) {
    try {
        need(gain && (stage==0 || stage==1),"invalid lowering arguments");
        float result[3]={1,1,1};
        Shader(stage).lower(words,count,result);
        std::copy(result,result+3,gain);
        if(error && error_size) error[0]=0;
        return 0;
    } catch(const std::exception &e) {
        if(error && error_size) std::snprintf(error,error_size,"%s",e.what());
        return -1;
    }
}
