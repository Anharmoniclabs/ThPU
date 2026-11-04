// One-cycle compute test vehicle. NOT a complete instruction processor.
// Supports QADD/QSUB/QMUL/GDIFF/GACC and STENCIL4. Other instructions trap.
module tgpu_compute_tile(
 input logic clk,rst_n,valid,input logic [31:0] instruction,
 input logic signed [15:0] a,b,acc,
 input logic signed [15:0] north,south,east,west,wn,ws,we,ww,
 output logic out_valid,
 output logic signed [15:0] result,
 output logic saturation,illegal
);
 logic [5:0] opcode;
 logic [3:0] rd,rs1,rs2;
 logic signed [13:0] imm;
 logic is_scalar_alu,is_graph,is_spectral,is_braid,is_noc,is_memory,is_reliability;
 logic signed [15:0] alu_result,graph_result,candidate_result;
 logic alu_sat,graph_sat,alu_illegal,supported,candidate_sat;
 tgpu_decoder decode(
 .instruction(instruction),.opcode(opcode),.rd(rd),.rs1(rs1),.rs2(rs2),.imm(imm),
 .is_scalar_alu(is_scalar_alu),.is_graph(is_graph),
 .is_spectral(is_spectral),.is_braid(is_braid),
 .is_noc(is_noc),.is_memory(is_memory),.is_reliability(is_reliability)
 );
 tgpu_alu u_alu(.op(opcode[3:0]),.a(a),.b(b),.acc(acc),
 .result(alu_result),.saturation(alu_sat),.illegal_op(alu_illegal));
 tgpu_graph_accum u_graph(
 .center(a),.north(north),.south(south),.east(east),.west(west),
 .wn(wn),.ws(ws),.we(we),.ww(ww),.result(graph_result),.saturation(graph_sat)
 );
 always_comb begin
   supported=((opcode>=6'h01)&&(opcode<=6'h05))||(opcode==6'h12);
   if(opcode==6'h12) begin candidate_result=graph_result;candidate_sat=graph_sat;end
   else begin candidate_result=alu_result;candidate_sat=alu_sat;end
 end
 always_ff @(posedge clk or negedge rst_n) begin
   if(!rst_n) begin result<='0;saturation<=1'b0;illegal<=1'b0;out_valid<=1'b0;end
   else begin
     out_valid<=valid;
     if(valid) begin
       result<=supported?candidate_result:'0;
       saturation<=supported&&candidate_sat;
       illegal<=!supported;
     end
   end
 end
endmodule
