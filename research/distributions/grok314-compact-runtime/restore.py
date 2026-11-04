"""Restore the checked-in Grok bridge into a fresh Linux/WSL directory; model weights are separate."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

root=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    release=json.loads((root/'release.json').read_text())
    archive=root/release['archive']
    with archive.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
    if archive.stat().st_size!=release['bytes'] or sha!=release['sha256']: raise ValueError('Runtime archive checksum mismatch')
    if args.out.exists(): raise ValueError('Use a fresh destination; existing runtimes are preserved')
    args.out.mkdir(parents=True)
    with tarfile.open(archive) as tar: tar.extractall(args.out,filter='data')
    runtime=args.out/'runtime'
    for name,expected in json.loads((runtime/'build.json').read_text())['files'].items():
        with (runtime/name).open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=expected: raise ValueError('Restored runtime checksum mismatch: '+name)
    print(runtime)

if __name__=='__main__': main()
