"""Build beside the verified native FFTW backend, or in a private overlay."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import sys
import os

def build(source, compute, out):
    compute=Path(compute).resolve(strict=True)
    out=Path(out).resolve()
    out.parent.mkdir(parents=True,exist_ok=True)
    fabric = Path(__file__).resolve().parents[2] / "fabric180"
    subprocess.run([sys.executable, fabric/"build_structured.py", "--compute", compute,
                    "--out", out.parent/"libthpu_structured_tiles.so"], check=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        temp=Path(work)/out.name
        subprocess.run(["g++","-std=c++17","-O2","-shared","-fPIC",str(source),
                        "-L"+str(out.parent),"-l:libthpu_structured_tiles.so",
                        "-Wl,-rpath,$ORIGIN","-o",str(temp)],check=True)
        os.replace(temp,out)
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compute",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    build(Path(__file__).with_name("light.cpp"),args.compute,args.out)
