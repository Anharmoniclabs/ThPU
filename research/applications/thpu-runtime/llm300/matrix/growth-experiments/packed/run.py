"""Run the native-format matrix slice against a pinned GGML CPU row-dot oracle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'projection'))
from check_projection import DIGEST, SIZE, START, REV, matrix_bytes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--release', type=Path, required=True, help='Extracted ThPU-Runtime')
    ap.add_argument('--llama', type=Path, required=True, help='Pinned vendor/llama.cpp directory')
    ap.add_argument('--out', type=Path, required=True, help='New JSON file')
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--tensor', type=Path, help='Local raw layer-0 V tensor payload')
    group.add_argument('--original-first-shard', type=Path, help='Original nine-shard IQ2_XXS first GGUF')
    args = ap.parse_args()
    if args.out.exists():
        ap.error('Choose a new output path')
    runtime = args.release.resolve()
    isa = runtime/'llm/functional'
    lib = runtime/'llm/bin/lib'
    include = args.llama.resolve()/'ggml/include'
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        matrix = folder/'value.q4k'
        if args.original_first_shard:
            with args.original_first_shard.open('rb') as shard:
                shard.seek(START)
                raw = shard.read(SIZE)
        else:
            raw = matrix_bytes(args.tensor).tobytes()
        if len(raw) != SIZE or hashlib.sha256(raw).hexdigest() != DIGEST:
            raise ValueError('Wrong matrix bytes')
        matrix.write_bytes(raw)
        exe = folder/'project'
        subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-fno-fast-math','-pthread',
                        '-I'+str(include),'-I'+str(isa),'-I'+str(runtime/'llm/tile/host/native'),
                        ROOT/'native_projection.cpp',isa/'isa.cpp','-L'+str(lib),
                        '-l:libggml-cpu.so.0','-l:libggml-base.so.0','-o',exe],check=True,
                       env={**os.environ,'LIBRARY_PATH':str(lib),'LD_LIBRARY_PATH':str(lib)})
        report = json.loads(subprocess.check_output([exe,matrix],env={**os.environ,'LD_LIBRARY_PATH':str(lib)}))
    report.update(model_revision=REV,tensor_name='blk.0.attn_v.weight',tensor_sha256=DIGEST,
                  synthetic_input='LCG32 seed 314, upper 24 bits scaled to [-1,1)',
                  system=platform.system(),architecture=platform.machine(),
                  cpu=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
                            if l.startswith('model name')), 'unspecified'))
    with args.out.open('x') as output:
        json.dump(report,output,indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
