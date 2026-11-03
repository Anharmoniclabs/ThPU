// Single-input, one-entry, five-output functional torus router.
// No virtual channels; not a deadlock-proof multirouter NoC.
// No braid operation is permitted during physical packet routing.
// Flit[31:29]=dest_x; [28:26]=dest_y; [25:0]=payload.
// Output ports 0=local,1=east,2=west,3=south,4=north.
module tgpu_noc_router #(
 parameter logic [2:0] X=3'd0,Y=3'd0
)(
 input logic clk,rst_n,in_valid,
 output logic in_ready,
 input logic [31:0] in_flit,
 output logic [4:0] out_valid,
 input logic [4:0] out_ready,
 output logic [159:0] out_flits
);
 logic full;logic [31:0] buffered_flit;
 logic [2:0] dx,dy,dist_x,dist_y,port_sel;
 logic granted;integer p;
 always_comb begin
   dx=buffered_flit[31:29];dy=buffered_flit[28:26];
   dist_x=dx-X;dist_y=dy-Y;
   if(dx!=X) port_sel=(dist_x<=3'd4)?3'd1:3'd2;
   else if(dy!=Y) port_sel=(dist_y<=3'd4)?3'd3:3'd4;
   else port_sel=3'd0;
   out_valid=5'b0;out_flits=160'b0;
   for(p=0;p<5;p=p+1) begin
     if(full&&port_sel==p) begin
       out_valid[p]=1'b1;out_flits[p*32+:32]=buffered_flit;
     end
   end
   granted=full&&out_ready[port_sel];
   in_ready=!full||granted;
 end
 always_ff @(posedge clk or negedge rst_n)
   if(!rst_n) begin full<=1'b0;buffered_flit<=32'b0;end
   else if(in_ready) begin full<=in_valid;if(in_valid)buffered_flit<=in_flit;end
endmodule
