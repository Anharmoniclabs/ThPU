"""Build or verify the versioned OptiPlex development runtime from a verified release."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--verify-existing',action='store_true')
    args=parser.parse_args()
    source=Path(__file__).resolve().parent.parent/'thpu-runtime'
    changes=('blender/thpu_engine.py','thpu.py')
    listing=json.loads((args.release/'files.json').read_text())
    for row in listing['files']:
        assert sha(args.release/row['path'])==row['sha256'],row['path']
    if not args.verify_existing:
        shutil.copytree(args.release,args.out)
        for relative in changes: shutil.copyfile(source/relative,args.out/relative)
    overrides=[]
    for row in listing['files']:
        relative=row['path']
        expected=source/relative if relative in changes else args.release/relative
        actual=args.out/relative
        assert sha(actual)==sha(expected),f'Development file differs: {relative}'
        row.update(bytes=actual.stat().st_size,sha256=sha(actual))
        if relative in changes: overrides.append(dict(row))
    (args.out/'files.json').write_text(json.dumps(listing,indent=2)+'\n')
    manifest={'kind':'development','base_commit':'e5253db2b4d9240e0bfafa4ee19fbef3fb5e8fe7',
        'base_archive_sha256':'4885fb3b6f1318adfee6092ae91e6a336653a6c224a28d0283edde11da2f0bb5',
        'overrides':overrides,'native_libraries_changed':False}
    (args.out/'development.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__': main()
