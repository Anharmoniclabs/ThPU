// Run from package root:
// iverilog -g2012 -s tb_tgpu_alu -o /tmp/tgpu_sim rtl/tgpu_alu.sv tb/tb_tgpu_alu.sv
// vvp /tmp/tgpu_sim
module tb_tgpu_alu;
  localparam integer VECTORS = 12525;
  logic [68:0] vectors [0:VECTORS-1];
  logic [3:0] op;
  logic signed [15:0] a, b, acc;
  logic signed [15:0] result;
  logic saturation, illegal_op;
  logic signed [15:0] expected;
  logic expect_sat;
  integer i;

  tgpu_alu dut (.op(op),.a(a),.b(b),.acc(acc),
                .result(result),.saturation(saturation),.illegal_op(illegal_op));
  initial begin
    $readmemh("alu_vectors.mem",vectors);
    for (i=0;i<VECTORS;i=i+1) begin
      {op,a,b,acc,expected,expect_sat} = vectors[i];
      #1;
      if (illegal_op !== 1'b0 || result !== expected || saturation !== expect_sat) begin
        $display("FAIL vector=%0d op=%0h a=%0d b=%0d acc=%0d expected=%0d got=%0d sat=%0b expected_sat=%0b",
                i,op,a,b,acc,expected,result,saturation,expect_sat);
        $fatal(1,"Reference/RTL mismatch");
      end
    end
    $display("PASS %0d ALU reference vectors",VECTORS);
    $finish;
  end
endmodule
