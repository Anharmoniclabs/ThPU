from pathlib import Path
import os
import subprocess
import tempfile
from unittest.mock import patch
root=Path(__file__).resolve().parents[1]
p=root/'ThPU_CommandR_35B_Live_Tile_Cell.py'
src=root/'live35'
with tempfile.TemporaryDirectory() as td:
    os.chdir(td)
    with patch('subprocess.run') as run:
        exec(compile(p.read_bytes(),str(p),'exec'),{'__name__':'__main__'})
    args, kwargs=run.call_args
    extracted=Path(args[0][-1]).parent
    expected={x.relative_to(src):x.read_bytes() for x in [src/'runner.py',src/'audit35.cpp',*(src/'tile').rglob('*')] if x.is_file() and '__pycache__' not in x.parts}
    actual={x.relative_to(extracted):x.read_bytes() for x in extracted.rglob('*') if x.is_file()}
    assert actual==expected, (actual.keys(),expected.keys())
    assert args[0][1]=='-u' and kwargs['check'] is True and Path(kwargs['env']['THPU_BUNDLE_PATH']).name=='evidence.zip'
    print('Verified exact source extraction and invocation from the copy-paste cell.')
