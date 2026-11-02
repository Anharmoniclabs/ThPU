# Research-only initial 20ns period. Not a measured clock frequency.
create_clock -name tgpu_clock -period 20 [get_ports clk]
set_input_delay 1.0 -clock tgpu_clock [get_ports {valid instruction* a* b* acc* north* south* east* west* wn* ws* we* ww* rst_n}]
set_output_delay 1.0 -clock tgpu_clock [all_outputs]
