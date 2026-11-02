SHELL := /bin/bash
.ONESHELL:
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
PY := $(ROOT)/.venv/bin/python
.PHONY: all setup doctor reference cocotb lint synth garnet-setup garnet openroad clean
all: reference cocotb synth
setup:
	bash "$(ROOT)/scripts/setup_codespace.sh"
doctor:
	bash "$(ROOT)/scripts/doctor.sh"
reference:
	$(PY) "$(ROOT)/verify_tgpu.py"
cocotb:
	$(PY) "$(ROOT)/scripts/run_cocotb.py"
lint:
	verilator --lint-only --timing -Wno-fatal -sv --top-module tgpu_compute_tile \
	  "$(ROOT)/rtl/tgpu_alu.sv" "$(ROOT)/rtl/tgpu_decoder.sv" \
	  "$(ROOT)/rtl/tgpu_graph_accum.sv" "$(ROOT)/rtl/tgpu_compute_tile.sv"
synth:
	bash "$(ROOT)/scripts/run_synth.sh"
garnet-setup:
	bash "$(ROOT)/scripts/run_garnet.sh" setup
garnet:
	bash "$(ROOT)/scripts/run_garnet.sh" run
openroad:
	bash "$(ROOT)/scripts/run_openroad.sh" run
clean:
	rm -rf "$(ROOT)/build" "$(ROOT)/.pytest_cache"
