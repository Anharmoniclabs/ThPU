"""Losslessly regroup legacy Grok expert tensors into modern split GGUFs; preserve the original files."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import struct
import time
from inspect_gguf import inspect,FORMATS
from locking import acquire,atomic_json,atomic_replace
from run import verify

ROOT=Path(__file__).resolve().parent
# Only the types present in this pinned source checkpoint are supported.
BLOCKS={0:(1,4),10:(256,84),12:(256,144),13:(256,176),16:(256,66)}
EXPERT=re.compile(r'blk\.(\d+)\.ffn_(gate|up|down)\.(\d+)\.weight')
def string(value):
    value=value.encode('utf-8')
    return struct.pack('<Q',len(value))+value
def kv(key,kind,value):
    return string(key)+struct.pack('<I',kind)+struct.pack('<'+FORMATS[kind],value)
def metadata_entries(header,count):
    f=io.BytesIO(header); f.seek(24)
    def number(fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
    def skip(kind):
        if kind==8: f.seek(number('Q'),1)
        elif kind==9:
            subtype,n=number('I'),number('Q')
            if subtype in FORMATS: f.seek(n*struct.calcsize('<'+FORMATS[subtype]),1)
            else:
                for _ in range(n): skip(subtype)
        else: f.seek(struct.calcsize('<'+FORMATS[kind]),1)
    result=[]
    for _ in range(count):
        begin=f.tell(); name=f.read(number('Q')).decode('utf-8'); skip(number('I'))
        result.append((name,header[begin:f.tell()]))
    return result
def tensor_bytes(t):
    block,size=BLOCKS[t['type']]
    n=math.prod(t['shape'])
    if n%block: raise ValueError('Invalid quantized tensor dimensions')
    return n//block*size
def make_plan(source):
    tensors=[]; first_entries=None
    for path in sorted(source.glob('*.gguf')):
        info=inspect(path,True)
        with path.open('rb') as f: header=f.read(info['data_offset'])
        if first_entries is None:
            count=struct.unpack_from('<Q',header,16)[0]
            first_entries=[raw for name,raw in metadata_entries(header,count) if not name.startswith('split.')]
        for t in info['tensors']:
            t={**t,'file':path.name,'absolute_offset':info['data_offset']+t['offset']}
            t['bytes']=tensor_bytes(t)
            if t['absolute_offset']+t['bytes']>path.stat().st_size: raise ValueError('Source tensor exceeds file')
            tensors.append(t)
    groups={}
    for t in tensors:
        m=EXPERT.fullmatch(t['name'])
        if m: groups.setdefault((int(m[1]),m[2]),{})[int(m[3])]=t
    if len(groups)!=192: raise ValueError('Expected 64 layers times three expert matrices')
    output=[]; seen=set()
    for t in tensors:
        m=EXPERT.fullmatch(t['name'])
        if m:
            key=int(m[1]),m[2]
            if key in seen: continue
            seen.add(key); group=groups[key]
            if sorted(group)!=list(range(8)): raise ValueError('Missing expert index')
            rows=[group[i] for i in range(8)]
            if len({(r['type'],tuple(r['shape'])) for r in rows})!=1: raise ValueError('Mixed expert types/shapes')
            output.append({'name':f'blk.{key[0]}.ffn_{key[1]}_exps.weight','shape':t['shape']+[8],
                           'type':t['type'],'bytes':sum(r['bytes'] for r in rows),'sources':rows})
        else: output.append({k:t[k] for k in ('name','shape','type','bytes')}|{'sources':[t]})
    if len(output)!=770: raise ValueError('Unexpected grouped tensor count')
    if sum(math.prod(t['shape']) for t in output)!=sum(math.prod(t['shape']) for t in tensors):
        raise ValueError('Conversion changes parameter count')
    return first_entries,output
def make_header(entries,tensors,index,count,total):
    meta=(entries if index==0 else [])+[kv('split.no',2,index),kv('split.count',2,count),kv('split.tensors.count',5,total)]
    header=b'GGUF'+struct.pack('<IQQ',3,len(tensors),len(meta))+b''.join(meta)
    offset=0
    for t in tensors:
        t['output_offset']=offset
        header+=string(t['name'])+struct.pack('<I',len(t['shape']))
        header+=b''.join(struct.pack('<Q',d) for d in t['shape'])+struct.pack('<IQ',t['type'],offset)
        offset=(offset+t['bytes']+31)//32*32
    return header+b'\0'*((-len(header))%32)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--verified-download',action='store_true')
    ap.add_argument('--resume',action='store_true',help='Resume this exact conversion after verifying completed shards')
    args=ap.parse_args()
    source=args.source.resolve(); target=args.out.resolve()
    if target.exists() and not args.resume: raise ValueError('Use a fresh destination, or --resume for this conversion')
    previous=json.loads((target/'conversion.json').read_text()) if args.resume else None
    verify(source,args.verified_download)
    entries,tensors=make_plan(source)
    total_bytes=sum(t['bytes'] for t in tensors)
    if shutil.disk_usage(target.parent).free<total_bytes+(4<<30): raise OSError('Insufficient space for lossless copy')
    target.mkdir(parents=True,exist_ok=args.resume); lock=acquire(target/'conversion.lock')
    shards=[[]]; size=0
    for t in tensors:
        if shards[-1] and size+t['bytes']>8*(1<<30): shards.append([]); size=0
        shards[-1].append(t); size+=t['bytes']
    original=json.loads((ROOT/'checkpoint.json').read_text(encoding='utf-8-sig'))
    manifest={**original,'files':[],'total_bytes':0,'conversion':'lossless expert grouping; no requantization'}
    report={'state':'converting','source_manifest':original,'checkpoint':manifest,'started':time.time(),
            'parameters':sum(math.prod(t['shape']) for t in tensors),'source_tensors':2114,'output_tensors':len(tensors),
            'copied_payload_bytes':0,'total_payload_bytes':total_bytes,'tensor_payloads':[]}
    def save():
        atomic_json(target/'conversion.json',report)
    receipt={'state':'converting','revision':original['revision'],'files':[]}
    completed={}
    if previous:
        if previous['source_manifest']!=original or previous['output_tensors']!=len(tensors):
            raise ValueError('Cannot resume a different checkpoint conversion')
        report['prior_attempts']=[{'state':previous['state'],'error':previous.get('error'),'copied_payload_bytes':previous['copied_payload_bytes']}]
        completed={r['path']:r for r in previous['checkpoint']['files']}
    save()
    handles={p.name:p.open('rb') for p in source.glob('*.gguf')}
    try:
        for index,rows in enumerate(shards):
            name=f'grok-1-grouped-IQ2_XXS-{index+1:05d}-of-{len(shards):05d}.gguf'
            path=target/name; partial=path.with_suffix('.gguf.partial')
            header=make_header(entries,rows,index,len(shards),len(tensors))
            if name in completed:
                row=completed[name]
                with path.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
                if path.stat().st_size!=row['bytes'] or actual!=row['sha256']: raise ValueError('Completed shard changed: '+name)
                manifest['files'].append(row); manifest['total_bytes']+=row['bytes']
                receipt['files'].append({**row,'verified':True,'mtime_ns':path.stat().st_mtime_ns})
                names={t['name'] for t in rows}
                report['tensor_payloads'] += [r for r in previous['tensor_payloads'] if r['name'] in names]
                report['copied_payload_bytes']+=sum(t['bytes'] for t in rows)
                save(); print('Verified completed shard '+name,flush=True)
                continue
            if path.exists(): raise ValueError('Unrecorded completed output: '+name)
            if partial.exists():
                preserved=target/(partial.name+'.interrupted-'+str(time.time_ns()))
                assert partial.resolve().parent==target and preserved.resolve().parent==target
                atomic_replace(partial,preserved)
            report.update(current_file=name,current_state='copying'); save()
            digest=hashlib.sha256()
            with partial.open('xb') as f:
                f.write(header); digest.update(header)
                for t in rows:
                    payload=hashlib.sha256()
                    for src in t['sources']:
                        stream=handles[src['file']]; stream.seek(src['absolute_offset']); remaining=src['bytes']
                        while remaining:
                            data=stream.read(min(4<<20,remaining))
                            if not data: raise EOFError(src['name'])
                            if f.write(data)!=len(data): raise OSError('Short output write')
                            payload.update(data); digest.update(data); remaining-=len(data)
                            report['copied_payload_bytes']+=len(data)
                        report['heartbeat']=time.time(); save()
                    padding=b'\0'*((-t['bytes'])%32); f.write(padding); digest.update(padding)
                    report['tensor_payloads'].append({'name':t['name'],'bytes':t['bytes'],'sha256':payload.hexdigest(),
                        'source_tensors':[r['name'] for r in t['sources']]})
            report['current_state']='verifying_written_shard'; save()
            with partial.open('rb') as f: written=hashlib.file_digest(f,'sha256').hexdigest()
            if written!=digest.hexdigest(): raise ValueError('Written shard differs from copied source bytes')
            parsed=inspect(partial,True)
            if len(parsed['tensors'])!=len(rows) or parsed['data_offset']!=len(header): raise ValueError('Generated header mismatch')
            for a,b in zip(parsed['tensors'],rows):
                if any(a[k]!=b[k] for k in ('name','type','shape')) or a['offset']!=b['output_offset']:
                    raise ValueError('Generated tensor descriptor mismatch')
            atomic_replace(partial,path)
            row={'path':name,'bytes':path.stat().st_size,'sha256':written}
            manifest['files'].append(row); manifest['total_bytes']+=row['bytes']
            receipt['files'].append({**row,'verified':True,'mtime_ns':path.stat().st_mtime_ns})
            save(); print('Converted and verified '+name,flush=True)
        report.update(state='verified',finished=time.time()); save()
        atomic_json(target/'checkpoint.json',manifest)
        receipt.update(state='verified',finished=time.time(),total_bytes=manifest['total_bytes'])
        atomic_json(target/'download-status.json',receipt)
    except BaseException as error:
        report.update(state='failed',error=str(error)); save(); raise
    finally:
        for handle in handles.values(): handle.close()

if __name__=='__main__': main()
