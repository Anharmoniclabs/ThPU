#include "Vfabric_shared4.h"
#include <cstdint>
#include <iostream>
#include <iomanip>
static void tick(Vfabric_shared4 &top) {
    top.clk=0;top.eval();top.clk=1;top.eval();top.clk=0;top.eval();
}
int main() {
    Vfabric_shared4 top;
    top.rst_n=0;top.start=0;top.pixels=0;tick(top);top.rst_n=1;
    uint64_t input;
    while(std::cin >> std::hex >> input) {
        top.start=1;top.pixels=input;tick(top);top.start=0;top.pixels=~input;
        int cycles=1;
        while(!top.done && cycles<256){tick(top);++cycles;}
        if(!top.done || top.fault) return 3;
        std::cout<<std::hex<<top.result<<" "<<std::dec<<int(top.saturated)<<" "
            <<int(top.shared_reads)<<" "<<int(top.shared_writes)<<" "
            <<int(top.shared_data_bytes)<<" "<<cycles<<"\n";
    }
    top.final();
    return 0;
}
