// One DUT and shared load, arithmetic, storage and readback states for all modes.
// mode 0: one direct packet at a time; 1: four simultaneous directed transfers
// per axis; 2: publish four centers then pipeline eight reads on one SRAM port.
module matched_mesh(input logic clk,rst_n,start,stress,
 input logic [1:0] mode, input logic [63:0] pixels,
 output logic [63:0] result, output logic [3:0] saturated,
 output logic done,fault, output logic [7:0] halo_cycles,
 output logic [7:0] local_rd,local_wr,pub_wr,halo_rd,injects,hops,deliveries,blocked);
 typedef enum logic [3:0] {IDLE,LOAD,READ_PIX,WAIT_PIX,SEND,LINK,EJECT,
                           PUBLISH,FETCH,COMPUTE,STORE,READ_OUT,WAIT_OUT,FINISH} state_t;
 state_t state;
 logic [1:0] route_mode;
 logic stalled;
 logic [63:0] submitted;
 logic [2:0] slot, pending_id;
 logic [3:0] fetch_count;
 logic [1:0] pub_idx,wait_age;
 logic [3:0] received;
 wire parallel_mode=route_mode==1;
 wire vertical=slot[0];
 wire [3:0] senders=parallel_mode ? 4'hf : (4'b1<<slot[2:1]);
 function automatic logic [1:0] peer(input logic [1:0] i,input logic v);
   return i ^ (v ? 2'd2 : 2'd1);
 endfunction
 function automatic logic [2:0] portid(input logic [1:0] i,input logic v);
   return v ? (i[1] ? 3'd4 : 3'd3) : (i[0] ? 3'd2 : 3'd1);
 endfunction
 wire [3:0] recipients=parallel_mode ? 4'hf : (4'b1<<peer(slot[2:1],vertical));
 logic [15:0] center[4],ns[4],ew[4],rd_data[4],tile_out[4];
 logic [31:0] packets[4],in_flit[4];
 logic [3:0] in_valid,in_ready,popped,delayed,local_valid,local_bad,tile_valid,illegal,tile_sat;
 logic [4:0] out_valid[4],out_ready[4];
 logic [159:0] out_flits[4];
 for(genvar i=0;i<4;i++) begin: tile
   wire [1:0] dst=peer(2'(i),vertical);
   assign packets[i]={2'b00,dst[0],2'b00,dst[1],7'd0,2'(i),vertical,center[i]};
   tgpu_noc_router #(.X(3'(i%2)),.Y(3'(i/2))) router(.clk,.rst_n,.in_valid(in_valid[i]),
     .in_ready(in_ready[i]),.in_flit(in_flit[i]),.out_valid(out_valid[i]),.out_ready(out_ready[i]),.out_flits(out_flits[i]));
   tgpu_sram mem(.clk,.rst_n,.wr_en(state==LOAD || state==STORE),.wr_addr(state==STORE?11'd1:11'd0),
     .wr_data(state==LOAD?submitted[i*16+:16]:tile_out[i]),.rd_en(state==READ_PIX || state==READ_OUT),
     .rd_addr(state==READ_OUT?11'd1:11'd0),.rd_valid(local_valid[i]),.rd_data(rd_data[i]),
     .parity_fault(local_bad[i]),.inject_en(1'b0),.inject_addr('0),.inject_mask('0));
   tgpu_compute_tile compute(.clk,.rst_n,.valid(state==COMPUTE),.instruction({6'h12,26'd0}),
     .a(center[i]),.b('0),.acc('0),.north(i/2==1?ns[i]:center[i]),.south(i/2==0?ns[i]:center[i]),
     .east(i%2==0?ew[i]:center[i]),.west(i%2==1?ew[i]:center[i]),.wn(16'h8000),.ws(16'h6000),
     .we(16'h7fff),.ww(16'hc000),.out_valid(tile_valid[i]),.result(tile_out[i]),.illegal(illegal[i]),.saturation(tile_sat[i]));
 end
 // For each wave the active links are a permutation. A full router can send
 // its buffered word while accepting its partner's word on that same edge.
 // Assert buffer readiness, handshake and exact flit identity on that edge.
 always_comb begin
   for(int i=0;i<4;i++) begin
     out_ready[i]='0;
     if(state==LINK && senders[i]) out_ready[i][portid(2'(i),vertical)]=1;
     if(state==EJECT && recipients[i] && !received[i])
       out_ready[i][0]=!stalled || wait_age>=2'(1+i%2);
   end
 end
 always_comb begin
   in_valid='0; popped='0; delayed='0;
   for(int i=0;i<4;i++) begin
     in_flit[i]='0;
     if(state==SEND && senders[i]) begin in_valid[i]=1;in_flit[i]=packets[i];end
     if(state==LINK && recipients[i]) begin
       in_valid[i]=out_valid[peer(2'(i),vertical)][portid(peer(2'(i),vertical),vertical)];
       in_flit[i]=out_flits[peer(2'(i),vertical)][32*portid(peer(2'(i),vertical),vertical)+:32];
     end
     if(state==EJECT && recipients[i] && !received[i]) begin
       popped[i]=out_ready[i][0] && out_valid[i][0];
       delayed[i]=!out_ready[i][0] && out_valid[i][0];
     end
   end
 end
 wire fetch_fire=state==FETCH && fetch_count<8;
 logic shared_valid,shared_bad;
 logic [15:0] returned;
 tgpu_sram shared(.clk,.rst_n,.wr_en(state==PUBLISH),.wr_addr({9'd0,pub_idx}),.wr_data(center[pub_idx]),
   .rd_en(fetch_fire),.rd_addr({9'd0,fetch_count[2:1]}),.rd_valid(shared_valid),.rd_data(returned),.parity_fault(shared_bad),
   .inject_en(1'b0),.inject_addr('0),.inject_mask('0));
 always_ff @(posedge clk or negedge rst_n) begin
   if(!rst_n) begin
     state<=IDLE;done<=0;fault<=0;slot<=0;received<=0;result<=0;saturated<=0;
     halo_cycles<=0;local_rd<=0;local_wr<=0;pub_wr<=0;halo_rd<=0;injects<=0;hops<=0;deliveries<=0;blocked<=0;
     route_mode<=0;stalled<=0;wait_age<=0;pending_id<=0;fetch_count<=0;pub_idx<=0;submitted<=0;
   end else begin
     done<=0;
     if(state inside {SEND,LINK,EJECT,PUBLISH,FETCH}) halo_cycles<=halo_cycles+1;
     if(state==LOAD || state==STORE) local_wr<=local_wr+4;
     if(state==READ_PIX || state==READ_OUT) local_rd<=local_rd+4;
     case(state)
       IDLE: if(start) begin
         route_mode<=mode;stalled<=stress;submitted<=pixels;state<=LOAD;fault<=mode>2;slot<=0;pub_idx<=0;fetch_count<=0;
         halo_cycles<=0;local_rd<=0;local_wr<=0;pub_wr<=0;halo_rd<=0;injects<=0;hops<=0;deliveries<=0;blocked<=0;
       end
       LOAD: state<=READ_PIX;
       READ_PIX: state<=WAIT_PIX;
       WAIT_PIX: if(&local_valid) begin
         for(int i=0;i<4;i++) center[i]<=rd_data[i];
         if(|local_bad) fault<=1;
         state<=route_mode==2 ? PUBLISH : SEND;
       end
       SEND: begin
         if((in_valid & in_ready)!=senders) fault<=1;
         injects<=injects+8'($countones(in_valid & in_ready));state<=LINK;
       end
       LINK: begin
         if((in_valid & in_ready)!=recipients) fault<=1;
         for(int i=0;i<4;i++) if(recipients[i] && in_flit[i]!=packets[peer(2'(i),vertical)]) fault<=1;
         hops<=hops+8'($countones(in_valid & in_ready));received<=0;wait_age<=0;state<=EJECT;
       end
       EJECT: begin
         if(wait_age<3) wait_age<=wait_age+1;
         for(int i=0;i<4;i++) if(popped[i]) begin
           if(out_flits[i][31:0]!=packets[peer(2'(i),vertical)]) fault<=1;
           if(vertical) ns[i]<=out_flits[i][15:0]; else ew[i]<=out_flits[i][15:0];
         end
         deliveries<=deliveries+8'($countones(popped));blocked<=blocked+8'($countones(delayed));
         received<=received|popped;
         if((received|popped)==recipients) begin
           state<=(parallel_mode ? slot==1 : slot==7) ? COMPUTE : SEND;slot<=slot+1;
         end
       end
       PUBLISH: begin
         pub_wr<=pub_wr+1;pub_idx<=pub_idx+1;
         if(pub_idx==3) state<=FETCH;
       end
       FETCH: begin
         if(fetch_fire) begin pending_id<=fetch_count[2:0];fetch_count<=fetch_count+1;halo_rd<=halo_rd+1;end
         if(shared_valid) begin
           if(shared_bad || returned!=center[pending_id[2:1]]) fault<=1;
           if(pending_id[0]) ns[peer(pending_id[2:1],1)]<=returned;
           else ew[peer(pending_id[2:1],0)]<=returned;
           deliveries<=deliveries+1;
           if(pending_id==7) state<=COMPUTE;
         end
       end
       COMPUTE: state<=STORE;
       STORE: begin if(!(&tile_valid) || (|illegal)) fault<=1;
         saturated<=tile_sat;state<=READ_OUT;end
       READ_OUT: state<=WAIT_OUT;
       WAIT_OUT: if(&local_valid) begin
         for(int i=0;i<4;i++) result[16*i+:16]<=rd_data[i];
         if(|local_bad) fault<=1;
         state<=FINISH;
       end
       FINISH: begin done<=1;state<=IDLE;end
       default: begin fault<=1;state<=IDLE;end
     endcase
   end
 end
endmodule
