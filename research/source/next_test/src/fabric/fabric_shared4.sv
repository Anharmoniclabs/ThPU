// Central, single-ported SRAM baseline for the same four STENCIL4 tiles.
// The arithmetic, Q1.15 precision, weights, and boundary rule match fabric4.
module fabric_shared4(input logic clk,rst_n,start,
  input logic [63:0] pixels, output logic [63:0] result,
  output logic [3:0] saturated, output logic done, output logic fault,
  output logic [7:0] shared_reads,shared_writes,
  output logic [15:0] shared_data_bytes);
  typedef enum logic [3:0] {IDLE,LOAD,READ_REQ,READ_WAIT,COMPUTE,CAPTURE,
                            STORE,OUT_REQ,OUT_WAIT,FINISH} state_t;
  state_t state;
  logic [2:0] index;
  logic [63:0] submitted;
  logic [15:0] center[4],ns[4],ew[4],tile_out[4],computed[4];
  logic [3:0] tile_valid,illegal,tile_sat;
  logic mem_wr,mem_rd,mem_valid,parity_fault;
  logic [10:0] mem_addr;
  logic [15:0] mem_wdata,mem_rdata;

  function automatic logic [1:0] exchange_src(input logic [2:0] slot);
    exchange_src=slot[2:1];
  endfunction
  function automatic logic [1:0] exchange_dst(input logic [2:0] slot);
    exchange_dst=slot[2:1] ^ (slot[0] ? 2'd2 : 2'd1);
  endfunction

  always_comb begin
    mem_wr=1'b0;mem_rd=1'b0;mem_addr='0;mem_wdata='0;
    if(state==LOAD) begin
      mem_wr=1'b1;mem_addr={8'd0,index};mem_wdata=submitted[index*16+:16];
    end else if(state==READ_REQ) begin
      mem_rd=1'b1;mem_addr={9'd0,exchange_src(index)};
    end else if(state==STORE) begin
      mem_wr=1'b1;mem_addr=11'(4+index);mem_wdata=computed[index[1:0]];
    end else if(state==OUT_REQ) begin
      mem_rd=1'b1;mem_addr=11'(4+index);
    end
  end

  tgpu_sram shared(.clk,.rst_n,.wr_en(mem_wr),.wr_addr(mem_addr),.wr_data(mem_wdata),
    .rd_en(mem_rd),.rd_addr(mem_addr),.rd_valid(mem_valid),.rd_data(mem_rdata),
    .parity_fault,.inject_en(1'b0),.inject_addr('0),.inject_mask('0));

  for(genvar i=0;i<4;i++) begin : tile
    tgpu_compute_tile compute(.clk,.rst_n,.valid(state==COMPUTE),
      .instruction({6'h12,26'd0}),.a(center[i]),.b('0),.acc('0),
      .north(i/2==1?ns[i]:center[i]),.south(i/2==0?ns[i]:center[i]),
      .east(i%2==0?ew[i]:center[i]),.west(i%2==1?ew[i]:center[i]),
      .wn(16'h8000),.ws(16'h6000),.we(16'h7fff),.ww(16'hc000),
      .out_valid(tile_valid[i]),.result(tile_out[i]),.illegal(illegal[i]),
      .saturation(tile_sat[i]));
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if(!rst_n) begin
      state<=IDLE;index<=0;result<=0;submitted<=0;saturated<=0;done<=0;fault<=0;
      shared_reads<=0;shared_writes<=0;shared_data_bytes<=0;
      for(int j=0;j<4;j++) begin center[j]<=0;ns[j]<=0;ew[j]<=0;end
    end else begin
      done<=0;
      case(state)
        IDLE: if(start) begin
          state<=LOAD;index<=0;result<=0;submitted<=pixels;saturated<=0;fault<=0;
          shared_reads<=0;shared_writes<=0;shared_data_bytes<=0;
        end
        LOAD: begin
          center[index[1:0]]<=submitted[index*16+:16];
          shared_writes<=shared_writes+1'b1;shared_data_bytes<=shared_data_bytes+2;
          if(index==3) begin index<=0;state<=READ_REQ;end else index<=index+1'b1;
        end
        READ_REQ: state<=READ_WAIT;
        READ_WAIT: if(mem_valid) begin
          if(parity_fault) fault<=1;
          if(index[0]) ns[exchange_dst(index)]<=mem_rdata;
          else ew[exchange_dst(index)]<=mem_rdata;
          shared_reads<=shared_reads+1'b1;shared_data_bytes<=shared_data_bytes+2;
          if(index==7) begin index<=0;state<=COMPUTE;end
          else begin index<=index+1'b1;state<=READ_REQ;end
        end
        COMPUTE: state<=CAPTURE;
        CAPTURE: begin
          if(!(&tile_valid) || (|illegal)) fault<=1;
          for(int j=0;j<4;j++) begin computed[j]<=tile_out[j];saturated[j]<=tile_sat[j];end
          index<=0;state<=STORE;
        end
        STORE: begin
          shared_writes<=shared_writes+1'b1;shared_data_bytes<=shared_data_bytes+2;
          if(index==3) begin index<=0;state<=OUT_REQ;end else index<=index+1'b1;
        end
        OUT_REQ: state<=OUT_WAIT;
        OUT_WAIT: if(mem_valid) begin
          if(parity_fault) fault<=1;
          result[index*16+:16]<=mem_rdata;
          shared_reads<=shared_reads+1'b1;shared_data_bytes<=shared_data_bytes+2;
          if(index==3) state<=FINISH;
          else begin index<=index+1'b1;state<=OUT_REQ;end
        end
        FINISH: begin done<=1;state<=IDLE;end
        default: state<=IDLE;
      endcase
    end
  end
endmodule
