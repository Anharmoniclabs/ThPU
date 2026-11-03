// Bounded two-by-two mesh. One SRAM pixel per tile, no-flux edges.
// Time-division schedule puts exactly one halo packet in flight at a time.
module fabric4(input logic clk,rst_n,start,stall_sinks,
  input logic [63:0] pixels, output logic [63:0] result,
  output logic [3:0] saturated, output logic done,
  output logic [7:0] injected,hops,delivered,blocked,
  output logic fault);
  typedef enum logic [3:0] {IDLE,LOAD,READ_PIX,WAIT_PIX,SEND,LINK,EJECT,
                            COMPUTE,STORE,READ_OUT,WAIT_OUT,FINISH} state_t;
  state_t state;
  logic [63:0] submitted;
  logic [2:0] slot;
  wire [1:0] src=slot[2:1];
  wire vertical=slot[0];
  wire [1:0] dst=src ^ (vertical ? 2'd2 : 2'd1);
  wire [2:0] port_id=vertical ? (src[1]?3'd4:3'd3) : (src[0]?3'd2:3'd1);
  logic [15:0] center[4], ns[4], ew[4];
  wire [31:0] flit={2'b00,dst[0],2'b00,dst[1],7'd0,slot,center[src]};
  logic [3:0] in_valid,in_ready,rd_valid,parity_fault,tile_valid,illegal,tile_sat;
  logic [31:0] in_flit[4];
  logic [4:0] out_valid[4],out_ready[4];
  logic [159:0] out_flits[4];
  logic [15:0] rd_data[4],tile_out[4];
  // Gate for one cycle at every ejection in the stalled setting.
  logic held;
  always_comb begin
    in_valid='0;
    for(int j=0;j<4;j++) begin in_flit[j]='0;out_ready[j]='0;end
    if(state==SEND) begin in_valid[src]=1;in_flit[src]=flit;end
    if(state==LINK) begin
      in_valid[dst]=out_valid[src][port_id];
      in_flit[dst]=out_flits[src][port_id*32+:32];
      // Only one packet is in flight. Its destination buffer is reserved
      // and empty at this point; check that invariant on the clock edge.
      out_ready[src][port_id]=1'b1;
    end
    if(state==EJECT) out_ready[dst][0]=!stall_sinks || held;
  end
  for(genvar i=0;i<4;i++) begin : tile
    tgpu_noc_router #(.X(3'(i%2)),.Y(3'(i/2))) router(
      .clk,.rst_n,.in_valid(in_valid[i]),.in_ready(in_ready[i]),.in_flit(in_flit[i]),
      .out_valid(out_valid[i]),.out_ready(out_ready[i]),.out_flits(out_flits[i]));
    tgpu_sram mem(.clk,.rst_n,.wr_en(state==LOAD || state==STORE),
      .wr_addr(state==STORE?11'd1:11'd0),
      .wr_data(state==LOAD?submitted[i*16+:16]:tile_out[i]),
      .rd_en(state==READ_PIX || state==READ_OUT),.rd_addr(state==READ_OUT?11'd1:11'd0),
      .rd_valid(rd_valid[i]),.rd_data(rd_data[i]),.parity_fault(parity_fault[i]),
      .inject_en(1'b0),.inject_addr('0),.inject_mask('0));
    tgpu_compute_tile compute(.clk,.rst_n,.valid(state==COMPUTE),
      .instruction({6'h12,26'd0}),.a(center[i]),.b('0),.acc('0),
      .north(i/2==1?ns[i]:center[i]),.south(i/2==0?ns[i]:center[i]),
      .east(i%2==0?ew[i]:center[i]),.west(i%2==1?ew[i]:center[i]),
      .wn(16'h8000),.ws(16'h6000),.we(16'h7fff),.ww(16'hc000),
      .out_valid(tile_valid[i]),.result(tile_out[i]),.illegal(illegal[i]),.saturation(tile_sat[i]));
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
      state<=IDLE;injected<=0;hops<=0;delivered<=0;blocked<=0;fault<=0;
      held<=0;done<=0;slot<=0;result<='0;saturated<='0;submitted<='0;
    end else begin
      done<=0;
      case(state)
        IDLE: if(start) begin submitted<=pixels;slot<=0;injected<=0;hops<=0;
          delivered<=0;blocked<=0;fault<=0;state<=LOAD;end
        LOAD: state<=READ_PIX;
        READ_PIX: state<=WAIT_PIX;
        WAIT_PIX: if(&rd_valid) begin for(int j=0;j<4;j++) center[j]<=rd_data[j];
          if(|parity_fault) fault<=1;state<=SEND;end
        SEND: if(in_valid[src] && in_ready[src]) begin injected<=injected+1'b1;state<=LINK;end
        LINK: if(out_valid[src][port_id] && out_ready[src][port_id]) begin
          if(!in_ready[dst]) fault<=1;
          hops<=hops+1'b1;held<=0;state<=EJECT;end
        EJECT: if(out_valid[dst][0]) begin
          if(!out_ready[dst][0]) begin held<=1;blocked<=blocked+1'b1;end
          else begin
            if(out_flits[dst][31:0]!=flit) fault<=1;
            if(vertical) ns[dst]<=out_flits[dst][15:0];else ew[dst]<=out_flits[dst][15:0];
            delivered<=delivered+1'b1;slot<=slot+1'b1;
            state<=slot==7?COMPUTE:SEND;
          end
        end
        COMPUTE: state<=STORE;
        STORE: begin if(!(&tile_valid) || (|illegal)) fault<=1;
          saturated<=tile_sat;state<=READ_OUT;end
        READ_OUT: state<=WAIT_OUT;
        WAIT_OUT: if(&rd_valid) begin
          for(int j=0;j<4;j++) result[j*16+:16]<=rd_data[j];
          if(|parity_fault) fault<=1;state<=FINISH;end
        FINISH: begin done<=1;state<=IDLE;end
        default: state<=IDLE;
      endcase
    end
  end
endmodule
