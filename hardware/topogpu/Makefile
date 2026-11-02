SHELL := /bin/bash
.ONESHELL:
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
PY := $(ROOT)/.venv/bin/python
.PHONY: all setup doctor reference cocotb lint synth host demo wasm bench-host garnet-setup garnet openroad clean
all: reference cocotb lint synth host
setup:
	bash "$(ROOT)/scripts/setup_codespace.sh"
doctor:
	bash "$(ROOT)/scripts/doctor.sh"
reference:
	$(PY) "$(ROOT)/verify_tgpu.py"
cocotb:
	$(PY) "$(ROOT)/scripts/run_cocotb.py"
lint:
	verilator --lint-only --timing -sv --top-module tgpu_compute_tile \
	  "$(ROOT)/rtl/tgpu_alu.sv" "$(ROOT)/rtl/tgpu_decoder.sv" \
	  "$(ROOT)/rtl/tgpu_graph_accum.sv" "$(ROOT)/rtl/tgpu_compute_tile.sv"
synth:
	bash "$(ROOT)/scripts/run_synth.sh"
host:
	$(PY) "$(ROOT)/host/tests/test_native.py"
bench-host:
	$(PY) "$(ROOT)/host/bench_native.py"
demo:
	$(PY) "$(ROOT)/host/demo.py"
wasm:
	bash "$(ROOT)/scripts/build_wasm.sh"
garnet-setup:
	bash "$(ROOT)/scripts/run_garnet.sh" setup
garnet:
	bash "$(ROOT)/scripts/run_garnet.sh" run
openroad:
	bash "$(ROOT)/scripts/run_openroad.sh" run
clean:
	rm -rf "$(ROOT)/build" "$(ROOT)/.pytest_cache"
