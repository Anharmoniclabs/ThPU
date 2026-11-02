"""Build and run independent cocotb RTL suites under Icarus or Verilator."""
import argparse
import os
from pathlib import Path
import sys
import shutil
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
RTL=ROOT/'rtl'
TESTS=ROOT/'tb'/'cocotb'
SUITES={
 'alu':('tgpu_alu',['tgpu_alu.sv'],'test_alu'),
 'graph':('tgpu_graph_accum',['tgpu_graph_accum.sv'],'test_graph'),
 'noc':('tgpu_noc_router',['tgpu_noc_router.sv'],'test_noc'),
 'sram':('tgpu_sram',['tgpu_sram.sv'],'test_sram'),
 'tile':('tgpu_compute_tile',['tgpu_alu.sv','tgpu_decoder.sv',
          'tgpu_graph_accum.sv','tgpu_compute_tile.sv'],'test_tile')
}
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--sim',default=os.getenv('SIM','icarus'),choices=['icarus','verilator'])
 parser.add_argument('--only',default='all',choices=['all',*SUITES])
 args=parser.parse_args()
 from cocotb_tools.runner import get_runner
 # Python headers/venv are not enough: cocotb embeds libpython into Icarus/Verilator.
 from find_libpython import find_libpython
 location=os.environ.get('LIBPYTHON_LOC') or find_libpython()
 if not location or not Path(location).is_file():
  raise SystemExit("cocotb requires a shared libpython. Fix: sudo apt-get install -y python3-dev libpython3-dev; then make cocotb")
 os.environ['LIBPYTHON_LOC']=str(Path(location).resolve())
 print('Using libpython:',os.environ['LIBPYTHON_LOC'],flush=True)
 path=os.pathsep.join([str(ROOT),str(TESTS),os.environ.get('PYTHONPATH','')])
 suites=[args.only] if args.only!='all' else list(SUITES)
 for name in suites:
  top,sources,test=SUITES[name]
  build=ROOT/'build'/f'{args.sim}_{name}'
  print(f'== AnharmonicLabs {name}: {args.sim} ==',flush=True)
  # The cocotb embedded Python interpreter starts in the simulator build dir.
  # Stage the test module and oracle alongside the simulation executable.
  build.mkdir(parents=True,exist_ok=True)
  shutil.copy2(TESTS/f'{test}.py',build/f'{test}.py')
  shutil.copy2(ROOT/'tgpu_reference.py',build/'tgpu_reference.py')
  os.environ['PYTHONPATH']=os.pathsep.join([str(build),str(TESTS),str(ROOT),os.environ.get('PYTHONPATH','')])
  runner=get_runner(args.sim)
  runner.build(sources=[RTL/x for x in sources],hdl_toplevel=top,
               build_dir=build,always=True,timescale=('1ns','1ps'))
  report=runner.test(hdl_toplevel=top,test_module=test,test_dir=build,
                     extra_env={'PYTHONPATH':os.environ['PYTHONPATH']})
  tree=ET.parse(report).getroot()
  failures=tree.findall('.//failure')+tree.findall('.//error')
  if failures or not tree.findall('.//testcase'):
   raise RuntimeError(f'{name} failed cocotb: see {report}')
 print(f'PASS: {len(suites)} RTL suites',flush=True)
if __name__=='__main__': main()
