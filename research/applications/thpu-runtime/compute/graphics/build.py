"""Build beside the verified native FFTW backend, or in a private overlay."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import os

def build(source, compute, out):
    compute=Path(compute).resolve(strict=True)
    out=Path(out).resolve()
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        temp=Path(work)/out.name
        subprocess.run(["g++","-std=c++17","-O2","-shared","-fPIC",str(source),
                        "-L"+str(compute.parent),"-l:libthpu_compute.so",
                        "-Wl,-rpath,$ORIGIN","-o",str(temp)],check=True)
        os.replace(temp,out)
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compute",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    build(Path(__file__).with_name("light.cpp"),args.compute,args.out)
