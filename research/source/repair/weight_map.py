"""Inspect GGUF v3 tensor-directory spans without loading matrix payloads."""
import argparse, json, os, re, struct
from pathlib import Path
from llm_run import DEFAULT_SHA,sha256

WIDTH={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def directory(path):
    with path.open('rb') as f:
        length=os.fstat(f.fileno()).st_size
        def read(n):
            b=f.read(n)
            if len(b)!=n:raise ValueError('Truncated GGUF')
            return b
        def num(fmt):return struct.unpack('<'+fmt,read(struct.calcsize('<'+fmt)))[0]
        def skip(n):
            if n<0 or n>length-f.tell():raise ValueError('Out-of-file metadata')
            f.seek(n,1)
        def string():return read(num('Q')).decode('utf-8')
        def discard(k):
            if k in WIDTH:skip(WIDTH[k])
            elif k==8:skip(num('Q'))
            elif k==9:
                kind=num('I');count=num('Q')
                if kind in WIDTH:skip(WIDTH[kind]*count)
                elif kind==8:
                    for _ in range(count):skip(num('Q'))
                else:raise ValueError('Unsupported metadata array')
            else:raise ValueError('Unsupported metadata type')
        if read(4)!=b'GGUF' or num('I')!=3:raise ValueError('Expected little-endian GGUF v3')
        n,nkv=num('Q'),num('Q');align=32
        for _ in range(nkv):
            key=string();k=num('I')
            if key=='general.alignment' and k==4:align=num('I')
            else:discard(k)
        if align<1 or align&(align-1):raise ValueError('Invalid alignment')
        tensors=[]
        for _ in range(n):
            name=string();nd=num('I');skip(nd*8);dtype=num('I');offset=num('Q')
            tensors.append((offset,name,dtype))
        start=((f.tell()+align-1)//align)*align
    tensors.sort();result=[]
    for i,(offset,name,dtype) in enumerate(tensors):
        stop=tensors[i+1][0] if i+1<len(tensors) else length-start
        if not 0<=offset<stop<=length-start:raise ValueError('Invalid tensor offsets')
        result.append(dict(name=name,type=dtype,padded_file_bytes=stop-offset))
    return result

def inventory(path):
    tensors=directory(path);blocks={};other={}
    for tensor in tensors:
        m=re.match(r'^blk\.(\d+)\.',tensor['name']);size=tensor['padded_file_bytes']
        if m:
            idx=int(m[1]);blocks[idx]=blocks.get(idx,0)+size
        else:other[tensor['name']]=size
    if sorted(blocks)!=list(range(len(blocks))):raise ValueError('Non-contiguous blocks')
    candidates={}
    for ngl in [28,24,20,12,8,4]:
        first=max(len(blocks)+1-ngl,0)
        candidates[ngl]=dict(first_gpu_block=first,cpu_prefix_block_file_mib=sum(blocks.get(i,0) for i in range(first))/2**20)
    return dict(schema='padded file spans; scheduled CPU prefix assumes pinned llama.cpp suffix-layer placement. Device allocation is measured separately.',
                blocks_mib={k:v/2**20 for k,v in blocks.items()},nonblock_mib={k:v/2**20 for k,v in other.items()},
                largest_tensors=sorted(tensors,key=lambda t:-t['padded_file_bytes'])[:10],planned_prefixes=candidates)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    if sha256(a.model)!=DEFAULT_SHA: raise ValueError('Wrong GGUF')
    r=inventory(a.model);a.out.write_text(json.dumps(r,indent=2));print(json.dumps(r['planned_prefixes'],indent=2))
