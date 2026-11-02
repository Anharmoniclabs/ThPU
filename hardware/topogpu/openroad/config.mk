TOPGPU_HOME := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
export DESIGN_NAME = tgpu_compute_tile
export PLATFORM = nangate45
export VERILOG_FILES = $(TOPGPU_HOME)/rtl/tgpu_alu.sv \
                       $(TOPGPU_HOME)/rtl/tgpu_decoder.sv \
                       $(TOPGPU_HOME)/rtl/tgpu_graph_accum.sv \
                       $(TOPGPU_HOME)/rtl/tgpu_compute_tile.sv
export SDC_FILE = $(TOPGPU_HOME)/openroad/constraints.sdc
export CORE_UTILIZATION = 35
export PLACE_DENSITY = 0.55
