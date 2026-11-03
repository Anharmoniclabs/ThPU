// Exercise independent AXI4-Lite channels against the original four tile instances.
#include "Vthpu_axi_lite.h"
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

static void expect(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

class TestBus {
public:
    Vthpu_axi_lite dut;
    unsigned reads = 0, writes = 0;

    TestBus() {
        dut.s_axi_aclk = 0; dut.s_axi_aresetn = 0;
        dut.s_axi_awvalid = dut.s_axi_wvalid = dut.s_axi_arvalid = 0;
        dut.s_axi_bready = dut.s_axi_rready = 0;
        dut.s_axi_awprot = dut.s_axi_arprot = 0;
        edge(); edge();
        dut.s_axi_aresetn = 1; edge();
    }
    void edge() {
        dut.s_axi_aclk = 0; dut.eval();
        dut.s_axi_aclk = 1; dut.eval();
        dut.s_axi_aclk = 0; dut.eval();
    }
    void address(uint32_t addr) {
        dut.s_axi_awaddr = addr; dut.s_axi_awvalid = 1; dut.eval();
        expect(dut.s_axi_awready, "address channel not ready");
        edge(); dut.s_axi_awvalid = 0; dut.eval();
    }
    void data(uint32_t value, unsigned strobes = 15) {
        dut.s_axi_wstrb = strobes; dut.s_axi_wdata = value; dut.s_axi_wvalid = 1; dut.eval();
        expect(dut.s_axi_wready, "data channel not ready");
        edge(); dut.s_axi_wvalid = 0; dut.eval();
    }
    void wait_response(unsigned response) {
        for (int i=0; i<5 && !dut.s_axi_bvalid; ++i) edge();
        for (int i=0; i<3; ++i) {
            expect(dut.s_axi_bvalid && dut.s_axi_bresp == response, "lost or incorrect write response");
            expect(!dut.s_axi_awready && !dut.s_axi_wready, "overwrote pending write response");
            edge();
        }
        dut.s_axi_bready = 1; edge(); dut.s_axi_bready = 0; dut.eval();
        expect(!dut.s_axi_bvalid, "write response did not clear");
        ++writes;
    }
    void write(uint32_t addr, uint32_t value, unsigned strobes=15, unsigned response=0) {
        // Alternate split channels, with three idle cycles between them.
        if (writes & 1) {
            data(value, strobes); edge(); edge(); edge();
            expect(!dut.s_axi_bvalid, "write completed before receiving address");
            address(addr);
        } else {
            address(addr); edge(); edge(); edge();
            expect(!dut.s_axi_bvalid, "write completed before receiving data");
            data(value, strobes);
        }
        wait_response(response);
    }
    uint32_t read(uint32_t addr, unsigned response=0) {
        dut.s_axi_arvalid = 1; dut.s_axi_araddr = addr; dut.eval();
        expect(dut.s_axi_arready, "read address channel not ready");
        edge(); dut.s_axi_arvalid = 0; dut.s_axi_araddr = ~addr; dut.eval();
        const uint32_t value = dut.s_axi_rdata;
        for (int i=0; i<3; ++i) {
            expect(dut.s_axi_rvalid && dut.s_axi_rresp == response &&
                   dut.s_axi_rdata == value && !dut.s_axi_arready, "read response unstable");
            edge();
        }
        dut.s_axi_rready = 1; edge(); dut.s_axi_rready = 0; dut.eval();
        expect(!dut.s_axi_rvalid, "read response did not clear");
        ++reads;
        return value;
    }
};

int main() {
    try {
        TestBus b;
        // check.py sets the RTL parameter to this nonzero bus window.
        constexpr uint32_t base = 0x40000000;
        for (unsigned id=0; id<4; ++id) {
            uint32_t bank = base+64*id;
            expect(b.read(bank+0x30)==id, "wrong tile ID");
            expect(b.read(bank+0x34)==0x54485034, "wrong fabric signature");
            expect(b.read(bank+0x38)==1, "wrong fabric version");
            b.write(bank, 1U<<26); // QADD
            b.write(bank+4, ((101+id)<<16)|(7+id));
            b.write(bank+4, 0xFFFFFFFF, 1, 2);  // SLVERR, no operand mutation
            b.write(bank+4, 0xFFFFFFFF, 0);     // acknowledged no-op
            b.write(bank+0x1c, 1, 2, 2);       // no partial doorbell side effect
            b.write(bank+0x1c, 1, 0);
            expect(b.read(bank+0x28)==0,"unexpected command before doorbell");
            b.write(bank+0x1c, 1);
            expect(b.read(bank+0x20)==1,"completed QADD status");
            expect(b.read(bank+0x24)==108+2*id,"QADD readback from wrong operand or tile");
            expect(b.read(bank+0x28)==1 && b.read(bank+0x2c)==0,"wrong completion count");
        }
        b.write(base+0x11c,1,15,3);
        b.write(base+0x1d,1,15,3);
        expect(b.read(base+0x130,3)==0 && b.read(base+0x31,3)==0,"bad read aliased into valid bank");
        for (unsigned id=0; id<4; ++id) expect(b.read(base+id*64+0x28)==1,"unexpected routed command");

        // Simultaneous channel handshakes; an arriving read during the write
        // commit remains pending, then returns even while BREADY stays low.
        auto &d=b.dut;
        d.s_axi_awaddr=base+0x1c; d.s_axi_wdata=1; d.s_axi_wstrb=15;
        d.s_axi_awvalid=d.s_axi_wvalid=1; d.eval();
        expect(d.s_axi_awready && d.s_axi_wready,"simultaneous handshake rejected");
        b.edge(); d.s_axi_awvalid=d.s_axi_wvalid=0;
        d.s_axi_araddr=base+0xf0; d.s_axi_arvalid=1; d.eval();
        expect(!d.s_axi_arready,"shared address collision");
        b.edge();
        expect(d.s_axi_arready && d.s_axi_bvalid,"starved read while holding B");
        b.edge(); d.s_axi_arvalid=0; d.eval();
        expect(d.s_axi_rvalid && d.s_axi_rdata==3 && d.s_axi_bvalid,"concurrent responses lost");
        b.wait_response(0);
        expect(d.s_axi_rvalid && d.s_axi_rdata==3,"R data changed while servicing B");
        d.s_axi_rready=1; b.edge(); d.s_axi_rready=0;
        expect(b.read(base+0x28)==2 && b.read(base+0x68)==1,"same-cycle transaction routed twice");
        std::cout<<"AXI4-Lite test passed, four banks, split/simultaneous channels, stalled B/R, "
                 <<"strobe rejection, address errors, signatures and tile results.\n";
    } catch (const std::exception &e) { std::cerr<<e.what()<<"\n"; return 1; }
}
