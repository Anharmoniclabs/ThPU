"""Build or verify the versioned OptiPlex development runtime from a verified release."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--verify-existing',action='store_true')
    parser.add_argument('--fabric',choices=('classic','180'),default='classic')
    args=parser.parse_args()
    source=Path(__file__).resolve().parent.parent/'thpu-runtime'
    changes=['blender/thpu_engine.py','blender/structured_light.py','thpu.py']
    changes.append("blender/green_grid.py")
    def origin(relative):
        if relative == "blender/green_grid.py":
            return source.parents[1]/"green-gram/src/thpu_engine/geometries.py"
        return source/relative
    grouped=args.fabric=='180'
    native='gfx/bin/libthpu_scene.so'
    if grouped:
        if not sys.platform.startswith('linux'):
            parser.error('The Fabric180 development package currently targets Linux.')
        changes.extend(['gfx/thpu_raster_api.py','gfx/verify_fabric180.py'])
        gfx_inputs=[source/'fabric180/fabric180.hpp',source/'gfx/build.py',
                    *sorted(p for p in (source/'gfx/src').iterdir() if p.suffix in ('.cpp','.hpp','.h'))]
        input_hashes={p.relative_to(source).as_posix():sha(p) for p in gfx_inputs}
    listing=json.loads((args.release/'files.json').read_text())
    for row in listing['files']:
        assert sha(args.release/row['path'])==row['sha256'],row['path']
    if not args.verify_existing:
        shutil.copytree(args.release,args.out)
        for relative in changes: shutil.copyfile(origin(relative),args.out/relative)
        if grouped:
            subprocess.run([sys.executable,source/'gfx/build.py','--output',args.out/native],check=True)
            native_digest=sha(args.out/native)
    elif grouped:
        old=json.loads((args.out/'development.json').read_text())
        if old['gfx_source_sha256']!=input_hashes:
            raise ValueError('The installed Fabric180 native sources differ from this checkout.')
        native_digest=old['gfx_library_sha256']
    known={row['path'] for row in listing['files']}
    for relative in changes:
        if relative not in known:
            listing['files'].append({'path':relative})
    overrides=[]
    for row in listing['files']:
        relative=row['path']
        expected=origin(relative) if relative in changes else args.release/relative
        actual=args.out/relative
        expected_digest=native_digest if grouped and relative==native else sha(expected)
        assert sha(actual)==expected_digest,f'Development file differs: {relative}'
        row.update(bytes=actual.stat().st_size,sha256=sha(actual))
        if relative in changes or (grouped and relative==native): overrides.append(dict(row))
    (args.out/'files.json').write_text(json.dumps(listing,indent=2)+'\n')
    manifest={'kind':'development','base_commit':'e5253db2b4d9240e0bfafa4ee19fbef3fb5e8fe7',
        'base_archive_sha256':'4885fb3b6f1318adfee6092ae91e6a336653a6c224a28d0283edde11da2f0bb5',
        'overrides':overrides,'native_libraries_changed':grouped}
    if grouped:
        manifest.update(fabric='180',gfx_source_sha256=input_hashes,gfx_library_sha256=native_digest)
    (args.out/'development.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__': main()
