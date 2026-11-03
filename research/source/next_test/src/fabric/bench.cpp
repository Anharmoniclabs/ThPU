#include "Vfabric4.h"
#include <cstdint>
#include <iostream>
#include <iomanip>
static void tick(Vfabric4 &top) {
    top.clk=0;top.eval();top.clk=1;top.eval();top.clk=0;top.eval();
}
int main() {
    Vfabric4 top;
    top.rst_n=0;top.start=0;top.stall_sinks=0;top.pixels=0;tick(top);top.rst_n=1;
    uint64_t input;
    int stall;
    while(std::cin >> std::hex >> input >> stall) {
        top.start=1;top.pixels=input;top.stall_sinks=stall;tick(top);
        top.start=0;top.pixels=~input;
        int cycles=1;
        while(!top.done && cycles<128){tick(top);++cycles;}
        if(!top.done || top.fault) return 3;
        std::cout<<std::hex<<top.result<<" "<<std::dec<<int(top.saturated)<<" "
            <<int(top.injected)<<" "<<int(top.hops)<<" "<<int(top.delivered)<<" "
            <<int(top.blocked)<<" "<<cycles<<"\n";
    }
    top.final();
    return 0;
}
