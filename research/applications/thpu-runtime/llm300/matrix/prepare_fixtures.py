"""Read bounded real-matrix fixtures from the verified local converted Grok checkpoint."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from inspect_gguf import inspect
from run import verify

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    first,_=verify(args.directory,True,True)
    meta=inspect(first,True)
    wanted={'blk.0.attn_v.weight':('value.q4k',1024,144),
            'blk.0.ffn_gate_exps.weight':('gate.iq2',128,66),
            'blk.0.ffn_down_exps.weight':('down.q2k',128,84)}
    args.out.mkdir(parents=True,exist_ok=False); rows=[]
    with first.open('rb') as stream:
        for t in meta['tensors']:
            if t['name'] not in wanted: continue
            filename,nrows,block_bytes=wanted[t['name']]
            columns,original_rows,*experts=t['shape']; experts=experts[0] if experts else 1
            rowbytes=columns//256*block_bytes
            raw=bytearray()
            for expert in range(experts):
                stream.seek(meta['data_offset']+t['offset']+expert*original_rows*rowbytes)
                part=stream.read(nrows*rowbytes)
                if len(part)!=nrows*rowbytes: raise ValueError('Incomplete tensor slice')
                raw.extend(part)
            (args.out/filename).write_bytes(raw)
            rows.append({'file':filename,'tensor':t['name'],'type':t['type'],'columns':columns,'rows':nrows,
                         'experts':experts,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),
                         'source_shape':t['shape'],'source_shard':first.name,'source_data_offset':meta['data_offset']+t['offset']})
    if len(rows)!=3: raise ValueError('Required layer-zero matrices not found')
    (args.out/'fixtures.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows,indent=2))
if __name__=='__main__': main()
