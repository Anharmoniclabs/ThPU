"""List, verify or restore archived ThPU run evidence using Python's standard library."""
import argparse
import functools
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import zlib

HERE=Path(__file__).resolve().parent

def digest(b): return hashlib.sha256(b).hexdigest()

class Store:
    def __init__(self):
        self.archives=json.loads((HERE/'originals.json').read_text())['archives']
        self.data=json.loads((HERE/'objects.json').read_text())
        self.shards=self.data['shards']
        self.chunks=self.data['chunks']
        self.objects=self.data['objects']

    def shard_path(self,index):
        name=self.shards[index]['name']
        if Path(name).name!=name: raise ValueError('Invalid shard filename')
        return HERE/'shards'/name

    @functools.lru_cache(maxsize=24)
    def read_chunk(self,key):
        no,offset,length,usize,codec,*base=self.chunks[key]
        if min(no,offset,length,usize)<0 or not 0<usize<=self.data['chunk_size']:
            raise ValueError('Invalid chunk bounds')
        with self.shard_path(no).open('rb') as f:
            f.seek(offset)
            b=zlib.decompress(f.read(length))
        if len(b)!=usize: raise ValueError('Invalid chunk length')
        if codec in ('p','x'):
            if len(b)%4: raise ValueError('Invalid byte-plane length')
            s=len(b)//4
            raw=bytearray(len(b))
            for i in range(4): raw[i::4]=b[i*s:(i+1)*s]
            b=bytes(raw)
        if codec=='x':
            if len(base)!=1 or self.chunks[base[0]][4]=='x':raise ValueError('Invalid chunk reference')
            a=self.read_chunk(base[0])
            if len(a)!=usize: raise ValueError('Invalid chunk reference length')
            b=(int.from_bytes(a,'little')^int.from_bytes(b,'little')).to_bytes(len(b),'little')
        elif codec not in ('z','p') or base: raise ValueError('Invalid chunk codec')
        if digest(b)!=key: raise ValueError(f'Chunk hash mismatch: {key}')
        return b

    def object_bytes(self,key):
        b=b''.join(self.read_chunk(c) for c in self.objects[key])
        if digest(b)!=key: raise ValueError(f'Object hash mismatch: {key}')
        return b

    def verify(self):
        for idx,s in enumerate(self.shards):
            p=self.shard_path(idx)
            if p.stat().st_size!=s['bytes'] or digest(p.read_bytes())!=s['sha256']:
                raise ValueError(f'Shard checksum mismatch: {s["name"]}')
        for key in self.objects: self.object_bytes(key)
        for a in self.archives:
            for name,size,key,category in a['members']:
                relative(name)
                if not category.startswith('excluded') and key not in self.objects:
                    raise ValueError(f'Missing object for {name}')
                if not category.startswith('excluded') and sum(self.chunks[k][3] for k in self.objects[key])!=size:
                    raise ValueError(f'Original byte size mismatch for {name}')
        print(f"Verified {len(self.shards)} shards and {len(self.objects)} original-file hashes.")

    def restore(self,key,output):
        a=next((r for r in self.archives if r['id']==key),None)
        if not a: raise KeyError(key)
        output=output.absolute()
        if output.exists():raise FileExistsError(f'Use a new output directory: {output}')
        output.parent.mkdir(parents=True,exist_ok=True)
        saved=skip=0
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            root=Path(tmp)/'files';root.mkdir()
            for name,size,h,category in a['members']:
                if category.startswith('excluded'):
                    skip+=1; continue
                b=self.object_bytes(h)
                if len(b)!=size: raise ValueError(f'Original byte size mismatch for {name}')
                p=root/relative(name);p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as f: f.write(b)
                saved+=1
            root.rename(output)
        print(f"Restored {saved} verified files to {output}. Excluded {skip} catalogued members.")

def relative(name):
    p=PurePosixPath(name)
    if p.is_absolute() or not p.parts or '..' in p.parts or '\\' in name or ':' in p.parts[0]:
        raise ValueError(f'Unsafe archived member path: {name}')
    return p

def main():
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='command',required=True)
    sub.add_parser('list'); sub.add_parser('verify')
    get=sub.add_parser('restore');get.add_argument('archive_id');get.add_argument('directory',type=Path)
    a=ap.parse_args();store=Store()
    if a.command=='list':
        for r in store.archives:print(f"{r['id']}\t{r['origin']}\t{len(r['members'])} files")
    elif a.command=='verify':store.verify()
    else:store.restore(a.archive_id,a.directory)

if __name__=='__main__':main()
