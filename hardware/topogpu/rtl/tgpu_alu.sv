// AnharmonicLabs TGPU v0.1 Q1.15 combinational arithmetic. No timing claim.
module tgpu_alu(
 input logic [3:0] op,
 input logic signed [15:0] a,b,acc,
 output logic signed [15:0] result,
 output logic saturation,illegal_op
);
 logic signed [31:0] add_tmp,mul_tmp,abs_mul,rounded_mul,qmul_tmp;
 logic signed [15:0] mul_sat16;
 logic mul_sat_flag;
 function automatic logic signed [15:0] sat16(input logic signed [31:0] x);
   if(x > 32'sd32767) sat16=16'sh7fff;
   else if(x < -32'sd32768) sat16=16'sh8000;
   else sat16=x[15:0];
 endfunction
 function automatic logic saturated(input logic signed [31:0] x);
   saturated=(x>32'sd32767)||(x< -32'sd32768);
 endfunction
 always_comb begin
   add_tmp=32'sd0;
   mul_tmp=$signed(a)*$signed(b);
   abs_mul=(mul_tmp<0)?-mul_tmp:mul_tmp;
   rounded_mul=(abs_mul+32'sd16384)>>>15;
   qmul_tmp=(mul_tmp<0)?-rounded_mul:rounded_mul;
   mul_sat16=sat16(qmul_tmp);
   mul_sat_flag=saturated(qmul_tmp);
   saturation=1'b0;illegal_op=1'b0;result=16'sd0;
   case(op)
     4'h1: begin
       add_tmp={{16{a[15]}},a}+{{16{b[15]}},b};
       result=sat16(add_tmp);saturation=saturated(add_tmp);
     end
     4'h2,4'h4: begin
       add_tmp=$signed({{16{a[15]}},a})-$signed({{16{b[15]}},b});
       result=sat16(add_tmp);saturation=saturated(add_tmp);
     end
     4'h3: begin
       result=mul_sat16;saturation=mul_sat_flag;
     end
     4'h5: begin
       add_tmp=$signed({{16{acc[15]}},acc})+$signed({{16{mul_sat16[15]}},mul_sat16});
       result=sat16(add_tmp);saturation=mul_sat_flag|saturated(add_tmp);
     end
     4'hb: begin
       // QSHL9 restores one Q1.15 multiply's /128 physical scaling.
       add_tmp=$signed({{16{a[15]}},a}) <<< 9;
       result=sat16(add_tmp);saturation=saturated(add_tmp);
     end
     default:illegal_op=1'b1;
   endcase
 end
endmodule
