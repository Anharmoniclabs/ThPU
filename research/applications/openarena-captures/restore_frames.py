"""Restore exact original OpenArena RGBA frame bytes. Works with Python 3 standard library."""
import argparse
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

HERE=Path(__file__).resolve().parent
index=json.loads((HERE/'index.json').read_text())
width,height=index['dimensions']

def safe_name(name):
    if Path(name).name!=name or name in ('.','..') or '\\' in name:
        raise ValueError('Invalid file name in manifest')
    return name

def path_for(shard):
    return HERE/'pixels'/safe_name(index['shards'][shard]['name'])

@lru_cache(maxsize=180)
def frame(key):
    shard,offset,length,size,codec,parent=index['unique_frames'][key]
    if size!=width*height*4 or offset<0 or length<=0:raise ValueError('Invalid frame bounds')
    with path_for(shard).open('rb') as f:
        f.seek(offset);buf=zlib.decompress(f.read(length))
    if len(buf)!=size:raise ValueError('Invalid decoded length')
    if codec.endswith('-h'):
        try:
            import numpy as np
        except ImportError:
            dst=bytearray(size)
            for c in range(4):dst[c::4]=bytes((v&255 for v in accumulate(buf[c::4])))
            buf=dst
        else:
            buf=np.cumsum(np.frombuffer(buf,dtype='u1').reshape(-1,4),axis=0,dtype='u1').tobytes()
        codec=codec[:-2]
    if codec=='xor':
        if not parent:raise ValueError('Missing delta reference')
        other=frame(parent)
        buf=(int.from_bytes(buf,'little')^int.from_bytes(other,'little')).to_bytes(size,'little')
    elif codec!='raw' or parent is not None:raise ValueError('Unknown frame codec')
    if sha256(buf).hexdigest()!=key:raise ValueError(f'Frame hash mismatch: {key}')
    return bytes(buf)

def main():
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='op',required=True)
    subs.add_parser('list');subs.add_parser('verify');r=subs.add_parser('restore')
    r.add_argument('run');r.add_argument('mode');r.add_argument('new_directory',type=Path)
    a=p.parse_args()
    if a.op=='list':
        for name,modes in index['runs'].items():
            for mode,files in modes.items():print(f'{name}\t{mode}\t{len(files)} frames')
    elif a.op=='verify':
        for i,s in enumerate(index['shards']):
            file=path_for(i)
            if file.stat().st_size!=s['size'] or sha256(file.read_bytes()).hexdigest()!=s['sha256']:
                raise ValueError(f'Shard mismatch: {file.name}')
        for key in index['unique_frames']:frame(key)
        for state in index['other_files']:
            path=(HERE/state['path']).resolve()
            if not path.is_relative_to(HERE) or sha256(path.read_bytes()).hexdigest()!=state['sha256']:
                raise ValueError(f'Report mismatch: {state["path"]}')
        print(f'Verified {len(index["unique_frames"])} unique frames and {len(index["other_files"])} associated files.')
    else:
        frames=index['runs'][a.run][a.mode]
        dest=a.new_directory.absolute()
        if dest.exists():raise FileExistsError('Use a new destination directory')
        dest.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage=Path(tmp)/'frames';stage.mkdir()
            for name,key in frames:
                (stage/safe_name(name)).write_bytes(frame(key))
            stage.rename(dest)
        print(f'{len(frames)} checked RGBA frames restored to {dest}')

if __name__=='__main__': main()
