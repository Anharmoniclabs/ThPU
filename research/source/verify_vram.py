import nbformat, json, tempfile, os, zipfile, pathlib
from IPython.core.interactiveshell import InteractiveShell
n=nbformat.read('AnharmonicLabs_ThPU_VRAM_Experiment.ipynb',as_version=4)
base=pathlib.Path(tempfile.mkdtemp(prefix='ThPU-vram-notebook-qa-'))
print(base,flush=True);os.chdir(base)
shell=InteractiveShell.instance()
for i,c in enumerate(n.cells):
 if c.cell_type=='code':
  print(i,flush=True)
  shell.run_cell(c.source).raise_error()
z=next(base.glob('thpu_vram_runs/*.zip'))
with zipfile.ZipFile(z) as f:
 assert f.testzip() is None
 j=json.loads(f.read('warp_torch.json'))
 print({k:j[k] for k in ('status','positions','top1_matches','max_abs_logit_error','worst_position_relative_logit_l2')})
 assert j['status']=='parity_pass'
 print(json.loads(f.read('experiment-status.json')))
