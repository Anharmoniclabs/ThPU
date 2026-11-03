import json, hashlib, sys, tempfile, zipfile
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

base=Path(__file__).resolve().parent
work=Path(tempfile.mkdtemp(prefix='thpu-notebook-clean-')).resolve()
print('Clean directory:',work,flush=True)
notebook=nbformat.read(base/'AnharmonicLabs_ThPU_Reproducible.ipynb',as_version=4)
nbformat.validate(notebook)
for c in notebook.cells:
 if c.cell_type=='code':
  compile(c.source,'<notebook>','exec')
def step(cell,cell_index,**kw):
 if cell.cell_type=='code':
  print('Executing',cell_index,cell.source.splitlines()[0][:70],flush=True)
import os
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
os.chdir(work)
shell=InteractiveShell.instance()
for idx,cell in enumerate(notebook.cells):
 if cell.cell_type != "code": continue
 step(cell,idx)
 with capture_output(display=True) as captured:
  result=shell.run_cell(cell.source,store_history=False)
  result.raise_error()
 if captured.stdout: print(captured.stdout[-350:],flush=True)
 cell.outputs=[nbformat.v4.new_output("stream",name="stdout",text=captured.stdout)]
 cell.execution_count=idx
nbformat.write(notebook,work/'qa_executed.ipynb')
archives=list((work/'thpu_runs').glob('*.zip'))
assert len(archives)==1,archives
with zipfile.ZipFile(archives[0]) as archive:
 assert archive.testzip() is None
 manifest=json.loads(archive.read('manifest.json'))
 for name,digest in manifest["files"].items(): assert hashlib.sha256(archive.read(name)).hexdigest()==digest
 for name in ['journal_cpu.json','stabilized_cpu.json']:
  data=json.loads(archive.read(name))
  assert data['seeds_requested']==2048 and data['passed_cases']==2048
 print(archive.read('pytest.log').decode().strip(),flush=True)
 print(archive.read('reuse.log').decode().strip(),flush=True)
 assert manifest['cpu_profiles']=='completed' and manifest['cuda_quick_replay']=='skipped'
 print('Verified exports and hashes:',len(manifest['files']),'reports and logs',flush=True)
