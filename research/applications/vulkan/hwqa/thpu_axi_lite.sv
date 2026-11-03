// 32-bit AXI4-Lite peripheral for the four-tile local MMIO fabric.
// Use a 256-byte-aligned BASE_ADDR, matching the addresses presented by
// the interconnect. Allows one write and one read response outstanding.
module thpu_axi_lite #(parameter logic [31:0] BASE_ADDR = 32'h00000000) (
    input logic s_axi_aclk, s_axi_aresetn,
    input logic [31:0] s_axi_awaddr,
    input logic [2:0] s_axi_awprot,
    input logic s_axi_awvalid, output logic s_axi_awready,
    input logic [31:0] s_axi_wdata, input logic [3:0] s_axi_wstrb,
    input logic s_axi_wvalid, output logic s_axi_wready,
    output logic [1:0] s_axi_bresp,
    output logic s_axi_bvalid, input logic s_axi_bready,
    input logic [31:0] s_axi_araddr,
    input logic [2:0] s_axi_arprot,
    input logic s_axi_arvalid, output logic s_axi_arready,
    output logic [31:0] s_axi_rdata, output logic [1:0] s_axi_rresp,
    output logic s_axi_rvalid, input logic s_axi_rready
);
    localparam logic [1:0] OKAY = 2'b00, SLVERR = 2'b10, DECERR = 2'b11;
    logic have_addr, have_data;
    logic [31:0] write_addr, write_data;
    logic [3:0] write_strobes;
    function automatic logic mapped(input logic [31:0] address);
        mapped = address[31:8] == BASE_ADDR[31:8] && address[1:0] == 0;
    endfunction

    wire commit = have_addr && have_data && !s_axi_bvalid;
    wire write_reg = commit && mapped(write_addr) && write_strobes == 4'hf;
    wire [7:0] local_addr = commit ? write_addr[7:0] : s_axi_araddr[7:0];
    logic [31:0] local_result;
    thpu_fabric4 fabric(.clk(s_axi_aclk), .rst_n(s_axi_aresetn),
                        .wr(write_reg), .addr(local_addr), .wdata(write_data),
                        .rdata(local_result));

    assign s_axi_awready = s_axi_aresetn && !have_addr && !s_axi_bvalid;
    assign s_axi_wready  = s_axi_aresetn && !have_data && !s_axi_bvalid;
    // The local bank has one address port. Give a completed write priority.
    assign s_axi_arready = s_axi_aresetn && !s_axi_rvalid && !commit;

    always_ff @(posedge s_axi_aclk or negedge s_axi_aresetn) begin
        if (!s_axi_aresetn) begin
            have_addr <= 0; have_data <= 0;
            write_addr <= 0; write_data <= 0; write_strobes <= 0;
            s_axi_bvalid <= 0; s_axi_bresp <= OKAY;
            s_axi_rvalid <= 0; s_axi_rresp <= OKAY; s_axi_rdata <= 0;
        end else begin
            if (s_axi_awvalid && s_axi_awready) begin
                write_addr <= s_axi_awaddr;
                have_addr <= 1;
            end
            if (s_axi_wvalid && s_axi_wready) begin
                write_data <= s_axi_wdata;
                write_strobes <= s_axi_wstrb;
                have_data <= 1;
            end
            if (s_axi_bvalid && s_axi_bready) s_axi_bvalid <= 0;
            if (commit) begin
                have_addr <= 0; have_data <= 0; s_axi_bvalid <= 1;
                if (!mapped(write_addr)) s_axi_bresp <= DECERR;
                else if (write_strobes == 4'h0 || write_strobes == 4'hf) s_axi_bresp <= OKAY;
                else s_axi_bresp <= SLVERR;  // Write-only operand registers require whole words.
            end
            if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 0;
            if (s_axi_arready && s_axi_arvalid) begin
                s_axi_rvalid <= 1;
                s_axi_rresp <= mapped(s_axi_araddr) ? OKAY : DECERR;
                s_axi_rdata <= mapped(s_axi_araddr) ? local_result : 0;
            end
        end
    end
endmodule
