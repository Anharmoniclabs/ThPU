
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#ifdef TILE
#include "tgpu_host.h"
#endif

int term(int d, int w) {
    int64_t p = int64_t(d)*w, q = (std::abs(p)+16384)/32768;
    return int(p < 0 ? -q : q);
}

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    std::string magic;
    int w, h, maxv;
    if (!(in >> magic >> w >> h >> maxv) || magic != "P5" || maxv != 255 ||
        w < 1 || w > 1000000 || h < 1 || in.get() != '\n') return 2;
    out << "P5\n" << w << " " << h << "\n65535\n";

    std::vector<uint8_t> prev(w), cur(w), next(w), encoded(2*w);
    auto readrow = [&](auto& row) { return bool(in.read((char*)row.data(), w)); };
    if (!readrow(cur)) return 3;
    prev = cur;

#ifdef TILE
    if (std::string(tgpu_abi_version()) != "anharmoniclabs.tgpu.host.1") return 4;
    void* tile = tgpu_create();
    if (!tile || tgpu_reset(tile)) return 5;
    std::vector<tgpu_wire_inputs> cmd(w);
    std::vector<tgpu_wire_outputs> ans(w);
    for (auto& a : cmd) {
        a.instruction = 0x12u << 26;  // STENCIL4
        a.valid = 1;
        a.wn = -32768; a.ws = 24576; a.we = 32767; a.ww = -16384;
    }
#endif

    for (int y = 0; y < h; y++) {
        if (y+1 < h) { if (!readrow(next)) return 6; }
        else next = cur;

        auto pack = [&](int x, int v) {
            unsigned u = unsigned(v+32768);
            encoded[2*x] = uint8_t(u >> 8);
            encoded[2*x+1] = uint8_t(u);
        };
        for (int x = 0; x < w; x++) {
            int c = cur[x]*256-32768, n = prev[x]*256-32768, s = next[x]*256-32768;
            int e = cur[std::min(w-1,x+1)]*256-32768;
            int a = cur[std::max(0,x-1)]*256-32768;
#ifdef TILE
            cmd[x].a = c; cmd[x].north = n; cmd[x].south = s;
            cmd[x].east = e; cmd[x].west = a;
#else
            pack(x, std::clamp(term(c-n,-32768) + term(c-s,24576) +
                               term(c-e,32767) + term(c-a,-16384), -32768, 32767));
#endif
        }
#ifdef TILE
        if (tgpu_step_batch(tile, cmd.data(), ans.data(), w)) return 7;
        for (int x = 0; x < w; x++) {
            if (!ans[x].out_valid || ans[x].illegal ||
                ans[x].cycle != uint64_t(y)*w+x+1) return 8;
            pack(x, ans[x].result);
        }
#endif
        out.write((const char*)encoded.data(), encoded.size());
        prev.swap(cur);
        cur.swap(next);
    }
#ifdef TILE
    tgpu_destroy(tile);
#endif
    out.close();
    if (!out) return 9;

    // Measure this executable's peak resident memory, excluding the notebook.
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status,line)) {
        if (line.rfind("VmHWM:",0) == 0) { std::cout << line << '\n'; return 0; }
    }
    return 10;
}
