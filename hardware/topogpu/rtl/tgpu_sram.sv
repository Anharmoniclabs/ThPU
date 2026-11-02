// 4KiB scratchpad: 2048 x 16-bit with per-byte parity.
// 1-cycle synchronous reads; bit-flip port for experimental fault injection.
// Parity does NOT detect all even-bit faults and is not ECC.
module tgpu_sram(
 input logic clk,rst_n,wr_en,
 input logic [10:0] wr_addr,
 input logic [15:0] wr_data,
 input logic rd_en,input logic [10:0] rd_addr,
 output logic rd_valid,output logic [15:0] rd_data,
 output logic parity_fault,
 input logic inject_en,input logic [10:0] inject_addr,
 input logic [15:0] inject_mask
);
 logic [15:0] mem[0:2047];
 logic [1:0] parity[0:2047];
 function automatic logic [1:0] byte_parity(input logic [15:0] data);
   byte_parity={^data[15:8],^data[7:0]};
 endfunction
 always_ff @(posedge clk) begin
   if(wr_en) begin mem[wr_addr]<=wr_data;parity[wr_addr]<=byte_parity(wr_data);end
   else if(inject_en) mem[inject_addr]<=mem[inject_addr]^inject_mask;
 end
 always_ff @(posedge clk or negedge rst_n) begin
   if(!rst_n) begin rd_valid<=1'b0;rd_data<=16'b0;parity_fault<=1'b0;end
   else begin
     rd_valid<=rd_en;
     if(rd_en) begin
       rd_data<=mem[rd_addr];
       parity_fault<=byte_parity(mem[rd_addr])!=parity[rd_addr];
     end
   end
 end
endmodule
