// Four-neighbor 17-bit differences and WIDE accumulation; saturate only at end.
// Each weighted edge product Q1.15 rounds nearest with ties away from zero.
module tgpu_graph_accum(
 input logic signed [15:0] center,north,south,east,west,wn,ws,we,ww,
 output logic signed [15:0] result,output logic saturation
);
 logic signed [16:0] dn,ds,de,dw;
 logic signed [34:0] sum_wide;
 function automatic logic signed [34:0] q15mul_delta(
   input logic signed [16:0] difference,input logic signed [15:0] weight);
   logic signed [33:0] product,magnitude,rounded;
   logic signed [34:0] rounded_extended;
   begin
     product=$signed(difference)*$signed(weight);
     magnitude=(product<0)?-product:product;
     rounded=(magnitude+34'sd16384)>>>15;
     // Explicit sign-extension keeps the final term at accumulator width.
     rounded_extended=$signed({rounded[33],rounded});
     q15mul_delta=(product<0)?-rounded_extended:rounded_extended;
   end
 endfunction
 always_comb begin
   dn=$signed({center[15],center})-$signed({north[15],north});
   ds=$signed({center[15],center})-$signed({south[15],south});
   de=$signed({center[15],center})-$signed({east[15],east});
   dw=$signed({center[15],center})-$signed({west[15],west});
   sum_wide=q15mul_delta(dn,wn)+q15mul_delta(ds,ws)
           +q15mul_delta(de,we)+q15mul_delta(dw,ww);
   saturation=(sum_wide>35'sd32767)||(sum_wide< -35'sd32768);
   if(sum_wide>35'sd32767) result=16'sh7fff;
   else if(sum_wide< -35'sd32768) result=16'sh8000;
   else result=sum_wide[15:0];
 end
endmodule
