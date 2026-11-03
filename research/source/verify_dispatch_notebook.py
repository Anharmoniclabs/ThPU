import json, os, tempfile, hashlib, zipfile
from pathlib import Path
import nbformat
from IPython.core.interactiveshell import InteractiveShell
p=Path('AnharmonicLabs_ThPU_Application_Dispatch_Journal.ipynb').resolve()
n=nbformat.read(p,as_version=4)
nbformat.validate(n)
work=Path(tempfile.mkdtemp(prefix='thpu-actual-notebook-qa-'))
print("clean QA",work,flush=True);os.chdir(work)
ip=InteractiveShell.instance()
for i,c in enumerate(n.cells):
 if c.cell_type=="code":
  print("cell",i,flush=True);ip.run_cell(c.source).raise_error()
zip_path=next(work.glob('thpu_application_journals/*.zip'))
with zipfile.ZipFile(zip_path) as z:
 assert z.testzip() is None
 m=json.loads(z.read('manifest.json'))
 assert all(hashlib.sha256(z.read(k)).hexdigest()==h for k,h in m['files'].items())
 for name in ('python_packages','harness_unit_tests','compiled_host_operation','stock_ffmpeg_dispatch','scipy_green_gram','stock_encoder_cpu'):
  assert m['stages'][name]['state']=='completed',m['stages'][name]
 print("New-run evidence",len(m['files']),"files verified.",flush=True)
