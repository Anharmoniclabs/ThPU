// Registered Q1.15 compute tile with a small in-tile fetch/decode/register-file engine.
// The legacy pin-driven operation remains available when the program engine is idle.
// Program mode fetches one 32-bit word per rising edge and writes back to 16 scalar registers.
module tgpu_compute_tile(
 input logic clk,rst_n,valid,input logic [31:0] instruction,
 input logic signed [15:0] a,b,acc,
 input logic signed [15:0] north,south,east,west,wn,ws,we,ww,
 output logic out_valid,
 output logic signed [15:0] result,
 output logic saturation,illegal,
 // Host program loader. Program memory holds 256 x 32-bit instructions.
 input logic program_load,
 input logic [7:0] program_address,
 input logic [31:0] program_instruction,
 input logic program_start,
 input logic [8:0] program_length,
 output logic program_busy,
 output logic program_done,
 output logic [8:0] program_pc,
 output logic [1:0] program_status,
 // Host register initialization/readback port.
 input logic program_reg_write,
 input logic [3:0] program_reg_address,
 input logic signed [15:0] program_reg_data_in,
 input logic [3:0] program_reg_read_address,
 output logic signed [15:0] program_reg_data_out
);
 logic [5:0] opcode;
 logic [3:0] rd,rs1,rs2;
 logic signed [13:0] imm;
 logic is_scalar_alu,is_graph,is_spectral,is_braid,is_noc,is_memory,is_reliability;
 logic signed [15:0] alu_result,graph_result,candidate_result;
 logic alu_sat,graph_sat,alu_illegal,supported,candidate_sat;

 logic [31:0] program_memory [0:255];
 logic signed [15:0] program_registers [0:15];
 logic [8:0] pc;
 logic [8:0] active_length;
 logic program_active;
 logic [31:0] fetched_instruction;
 logic [5:0] program_opcode;
 logic [3:0] program_rd,program_rs1,program_rs2;
 logic signed [13:0] program_imm;
 logic signed [15:0] program_alu_result;
 logic program_alu_sat,program_alu_illegal;
 logic program_alu_supported;
 logic signed [15:0] program_writeback;
 logic program_writeback_valid;

 assign program_busy = program_active;
 assign program_pc = pc;
 assign fetched_instruction = program_memory[pc[7:0]];
 assign program_opcode = fetched_instruction[31:26];
 assign program_rd = fetched_instruction[25:22];
 assign program_rs1 = fetched_instruction[21:18];
 assign program_rs2 = fetched_instruction[17:14];
 assign program_imm = $signed(fetched_instruction[13:0]);
 assign program_reg_data_out = program_registers[program_reg_read_address];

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
 tgpu_alu u_program_alu(
 .op(program_opcode[3:0]),
 .a(program_registers[program_rs1]),
 .b(program_registers[program_rs2]),
 .acc(program_registers[program_rd]),
 .result(program_alu_result),
 .saturation(program_alu_sat),
 .illegal_op(program_alu_illegal)
 );

 always_comb begin
   supported=((opcode>=6'h01)&&(opcode<=6'h05))||(opcode==6'h0b)||(opcode==6'h12);
   if(opcode==6'h12) begin candidate_result=graph_result;candidate_sat=graph_sat;end
   else begin candidate_result=alu_result;candidate_sat=alu_sat;end

   program_alu_supported=((program_opcode>=6'h01)&&(program_opcode<=6'h05))||(program_opcode==6'h0b);
   program_writeback=program_alu_result;
   program_writeback_valid=program_alu_supported;
   if(program_opcode==6'h0a) begin
     program_writeback={{2{program_imm[13]}},program_imm};
     program_writeback_valid=1'b1;
   end
 end

 always_ff @(posedge clk or negedge rst_n) begin
   if(!rst_n) begin
     result<='0;saturation<=1'b0;illegal<=1'b0;out_valid<=1'b0;
     pc<='0;active_length<='0;program_active<=1'b0;
     program_done<=1'b0;program_status<=2'd0;
     for(integer i=0;i<16;i=i+1) program_registers[i]<='0;
   end else begin
     // Loader and host register writes are accepted only while the sequencer is idle.
     if(program_load && !program_active)
       program_memory[program_address] <= program_instruction;
     if(program_reg_write && !program_active)
       program_registers[program_reg_address] <= program_reg_data_in;

     if(program_start && !program_active) begin
       pc <= 9'd0;
       active_length <= program_length;
       program_done <= 1'b0;
       program_status <= (program_length==0 || program_length>9'd256) ? 2'd3 : 2'd0;
       if(program_length==0 || program_length>9'd256) begin
         program_active <= 1'b0;
         program_done <= 1'b1;
       end else begin
         program_active <= 1'b1;
       end
       out_valid <= 1'b0;
     end else if(program_active) begin
       out_valid <= 1'b1;
       saturation <= 1'b0;
       illegal <= 1'b0;
       if(pc >= active_length) begin
         program_active <= 1'b0;
         program_done <= 1'b1;
         program_status <= 2'd0;
         out_valid <= 1'b0;
       end else if(program_opcode==6'h3f) begin
         // HALT retires as one instruction and leaves the register file readable.
         pc <= pc + 9'd1;
         program_active <= 1'b0;
         program_done <= 1'b1;
         program_status <= 2'd1;
       end else if(program_opcode==6'h00) begin
         pc <= pc + 9'd1; // NOP
         if(pc + 9'd1 >= active_length) begin
           program_active <= 1'b0;
           program_done <= 1'b1;
           program_status <= 2'd0;
         end
       end else if(program_writeback_valid && ((program_opcode==6'h0a) || !program_alu_illegal)) begin
         program_registers[program_rd] <= program_writeback;
         result <= program_writeback;
         saturation <= program_opcode==6'h0a ? 1'b0 : program_alu_sat;
         pc <= pc + 9'd1;
         if(pc + 9'd1 >= active_length) begin
           program_active <= 1'b0;
           program_done <= 1'b1;
           program_status <= 2'd0;
         end
       end else begin
         result <= '0;
         illegal <= 1'b1;
         program_active <= 1'b0;
         program_done <= 1'b1;
         program_status <= 2'd2;
       end
     end else if(valid) begin
       result<=supported?candidate_result:'0;
       saturation<=supported&&candidate_sat;
       illegal<=!supported;
       out_valid<=1'b1;
     end else begin
       out_valid<=1'b0;
     end
   end
 end
endmodule
