// Register bank per tile. Byte address[7:6] directly selects physical RTL instance.
// Synchronous writes, combinational reads. Word-aligned, little-endian.
// These local peripheral pins can be attached to a board-specific bus bridge.
module thpu_fabric4(
    input  logic clk, rst_n, wr,
    input  logic [7:0] addr,
    input  logic [31:0] wdata,
    output logic [31:0] rdata
);
    logic [31:0] read_bank [4];
    for (genvar id=0; id<4; id++) begin : tile_bank
        logic [31:0] args [7];
        logic pending, ready_result, saved_sat, saved_illegal, overrun;
        logic signed [15:0] result, saved_result;
        logic out_valid, saturation, illegal;
        logic [63:0] completed;
        wire bank_write = wr && addr[1:0] == 0 && addr[7:6] == 2'(id);
        wire ring = bank_write && addr[5:2] == 4'd7 && wdata[0];
        wire issue = ring && !pending;
        tgpu_compute_tile core(
            .clk, .rst_n, .valid(issue), .instruction(args[0]),
            .a(args[1][15:0]), .b(args[1][31:16]), .acc(args[2][15:0]),
            .north(args[3][15:0]), .south(args[3][31:16]),
            .east(args[4][15:0]), .west(args[4][31:16]),
            .wn(args[5][15:0]), .ws(args[5][31:16]),
            .we(args[6][15:0]), .ww(args[6][31:16]),
            .out_valid, .result, .saturation, .illegal
        );
        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) begin
                for (int i=0; i<7; i++) args[i] <= 0;
                pending <= 0; ready_result <= 0; overrun <= 0;
                saved_sat <= 0; saved_illegal <= 0; saved_result <= 0;
                completed <= 0;
            end else begin
                if (bank_write && addr[5:2] < 7) args[addr[4:2]] <= wdata;
                if (out_valid) begin
                    pending <= 0; ready_result <= 1;
                    saved_sat <= saturation; saved_illegal <= illegal;
                    saved_result <= result; completed <= completed + 1'b1;
                end
                if (issue) begin
                    pending <= 1; ready_result <= 0; overrun <= 0;
                end else if (ring) overrun <= 1;
            end
        end
        always_comb begin
            case (addr[5:2])
                4'd8: read_bank[id] = {27'b0, overrun, pending, saved_illegal, saved_sat, ready_result};
                4'd9: read_bank[id] = {{16{saved_result[15]}}, saved_result};
                4'd10: read_bank[id] = completed[31:0];
                4'd11: read_bank[id] = completed[63:32];
                4'd12: read_bank[id] = 32'(id);
                4'd13: read_bank[id] = 32'h54485034; // THP4 address fabric
                4'd14: read_bank[id] = 32'd1;        // MMIO layout version
                default: read_bank[id] = 0;
            endcase
        end
    end
    assign rdata = addr[1:0] == 0 ? read_bank[addr[7:6]] : 0;
endmodule
