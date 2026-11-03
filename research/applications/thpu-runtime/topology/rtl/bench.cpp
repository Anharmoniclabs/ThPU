#include "Vmatched_mesh.h"
#include <cstdint>
#include <iostream>
static void tick(Vmatched_mesh &top) {
    top.clk=0; top.eval(); top.clk=1; top.eval(); top.clk=0; top.eval();
}
int main() {
    Vmatched_mesh top;
    top.rst_n=0; top.start=0; tick(top); top.rst_n=1;
    uint64_t pixels;
    int mode, stress;
    while (std::cin >> std::hex >> pixels >> std::dec >> mode >> stress) {
        top.mode=mode; top.stress=stress; top.pixels=pixels; top.start=1; tick(top);
        top.start=0; top.pixels=~pixels;
        int cycles=1;
        while (!top.done && cycles<128) { tick(top); ++cycles; }
        if (!top.done || top.fault) {
            std::cerr << "Clock or handshake failure in mode " << mode << '\n';
            return 1;
        }
        std::cout << std::hex << top.result << std::dec << ' ' << int(top.saturated)
          << ' ' << cycles << ' ' << int(top.halo_cycles) << ' ' << int(top.local_rd)
          << ' ' << int(top.local_wr) << ' ' << int(top.pub_wr) << ' ' << int(top.halo_rd)
          << ' ' << int(top.injects) << ' ' << int(top.hops) << ' ' << int(top.deliveries)
          << ' ' << int(top.blocked) << '\n';
    }
    top.final();
}
