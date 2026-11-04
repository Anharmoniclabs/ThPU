"""Package and restore the measured native engine; no model files are included."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--build',type=Path,required=True);ap.add_argument('--archive',type=Path,required=True);ap.add_argument('--install',type=Path,required=True);args=ap.parse_args()
    assert not args.archive.exists() and not args.install.exists()
    files=['libthpu_compute.so','test_compute','build.json']
    for mode in ('original','thpu-gram','thpu'):
        files += [mode+'/'+name for name in ('rftmwd','test_fast_canonical','rftmw_fast_canonical.hpp','rftmw_core.hpp','rftmwd.cpp')]
    args.archive.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='thpu-rft-package-') as name:
        folder=Path(name)
        for item in files:
            dest=folder/item;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(args.build/item,dest)
        shutil.copyfile(Path(__file__).parent/'vendor/LICENSE-SPX-PROPRIETARY.md',folder/'LICENSE-SPX-PROPRIETARY.md');files.append('LICENSE-SPX-PROPRIETARY.md')
        manifest={'backend':'thpu_cpu_toeplitz_fftw','platform':'Linux x86-64 AVX2/FMA, FFTW3 double runtime required','files':{item:sha(folder/item) for item in files}}
        (folder/'runtime.json').write_text(json.dumps(manifest,indent=2)+'\n')
        with tarfile.open(args.archive,'w:gz') as archive:
            for item in files+['runtime.json']:archive.add(folder/item,arcname=item)
    args.install.mkdir(parents=True)
    with tarfile.open(args.archive,'r:gz') as archive:archive.extractall(args.install,filter='data')
    for item,expected in manifest['files'].items():assert sha(args.install/item)==expected,item
    print(json.dumps({'archive':args.archive.name,'bytes':args.archive.stat().st_size,'sha256':sha(args.archive),'installed_files_verified':len(files)}))

if __name__=='__main__':main()
