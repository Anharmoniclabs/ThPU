// Experimental standalone TGPU ISA decoder; does not implement RISC-V.
// 32-bit instruction: [31:26] opcode [25:22] rd [21:18] rs1 [17:14] rs2 [13:0] signed imm.
module tgpu_decoder (
    input logic [31:0] instruction,
    output logic [5:0] opcode,
    output logic [3:0] rd, rs1, rs2,
    output logic signed [13:0] imm,
    output logic is_scalar_alu,
    output logic is_graph,
    output logic is_spectral,
    output logic is_braid,
    output logic is_noc,
    output logic is_memory,
    output logic is_reliability
);
    always_comb begin
        opcode=instruction[31:26];
        rd=instruction[25:22];
        rs1=instruction[21:18];
        rs2=instruction[17:14];
        imm=instruction[13:0];
        is_scalar_alu=(opcode == 6'h01 || opcode == 6'h02 || opcode == 6'h03 ||
                       opcode == 6'h04 || opcode == 6'h05);
        is_graph=(opcode == 6'h04 || opcode == 6'h05 || opcode == 6'h06 || opcode == 6'h07 ||
                  opcode == 6'h10 || opcode == 6'h11 || opcode == 6'h12);
        is_spectral=(opcode == 6'h18 || opcode == 6'h19);
        is_braid=(opcode == 6'h20 || opcode == 6'h21);
        is_noc=(opcode == 6'h28 || opcode == 6'h29 || opcode == 6'h2a);
        is_memory=(opcode == 6'h08 || opcode == 6'h09 || opcode == 6'h0a);
        is_reliability=(opcode == 6'h30 || opcode == 6'h31);
    end
endmodule
