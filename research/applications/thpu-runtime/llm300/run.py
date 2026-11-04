"""Run the pinned Grok-1 314B GGUF through ThPU NeoX RoPE, with optional CPU/fault controls."""
import argparse
import array
import base64
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import platform
import subprocess
import time
from inspect_gguf import inspect
from locking import acquire,atomic_json

ROOT=Path(__file__).resolve().parent

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def verify(directory,use_download_receipt=False,converted=False):
    manifest=json.loads((ROOT/'checkpoint.json').read_text(encoding='utf-8-sig'))
    if converted:
        conversion=json.loads((directory/'conversion.json').read_text())
        if conversion['source_manifest']!=manifest or conversion.get('state')!='verified':
            raise ValueError('Conversion is not verified against the pinned source checkpoint')
        manifest=conversion['checkpoint']
    if json.loads((directory/'checkpoint.json').read_text(encoding='utf-8-sig'))!=manifest:
        raise ValueError('Checkpoint manifest mismatch')
    receipt=directory/'download-status.json'
    saved=json.loads(receipt.read_text()) if receipt.exists() else {}
    if receipt.exists() and saved.get('state')!='verified':
        raise ValueError('Checkpoint download has not completed verification')
    cached={r['path']:r for r in saved.get('files',[])}
    if use_download_receipt and (saved.get('state')!='verified' or saved.get('revision')!=manifest['revision']):
        raise ValueError('No completed download receipt for this revision')
    for row in manifest['files']:
        path=directory/PurePosixPath(row['path']).name
        if not path.is_file() or path.stat().st_size!=row['bytes']:
            raise ValueError('Missing or incomplete checkpoint shard: '+path.name)
    for row in manifest['files']:
        path=directory/PurePosixPath(row['path']).name
        print('Verifying '+path.name,flush=True)
        cached_row=cached.get(path.name,{})
        if use_download_receipt:
            if (not cached_row.get('verified') or cached_row.get('sha256')!=row['sha256'] or
                cached_row.get('bytes')!=row['bytes'] or cached_row.get('mtime_ns')!=path.stat().st_mtime_ns):
                raise ValueError('Download receipt does not match current file: '+path.name)
        elif path.stat().st_size!=row['bytes'] or digest(path)!=row['sha256']:
            raise ValueError('Checkpoint verification failed: '+path.name)
    first=directory/PurePosixPath(manifest['files'][0]['path']).name
    meta=inspect(first)
    expected={'general.architecture':'grok','grok.block_count':64,'grok.embedding_length':6144,
              'grok.attention.head_count':48,'grok.attention.head_count_kv':8,
              'grok.rope.freq_base':10000.0,'grok.expert_count':8,'grok.expert_used_count':2}
    for key,value in expected.items():
        if meta['metadata'].get(key)!=value: raise ValueError('Unsupported metadata: '+key)
    return first,meta

def compare(reference,actual):
    a=array.array('f'); b=array.array('f')
    a.frombytes(reference.read_bytes()); b.frombytes(actual.read_bytes())
    count=min(len(a),len(b))
    if not count or count%131072: raise ValueError('Incomplete logit vectors')
    # Step 0 always uses the same prompt. Later steps are comparable only if token IDs agree.
    a,b=a[:131072],b[:131072]
    return {'compared_logits':len(a),'different_values':sum(x!=y for x,y in zip(a,b)),
            'max_abs_error':max(abs(x-y) for x,y in zip(a,b)),
            'reference_token':max(range(len(a)),key=a.__getitem__),
            'actual_token':max(range(len(b)),key=b.__getitem__)}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--runtime',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True,help='Fresh result directory; contains the prompt and output')
    prompts=ap.add_mutually_exclusive_group()
    prompts.add_argument('--prompt')
    prompts.add_argument('--prompt-base64',help='UTF-8 prompt encoded for Windows argument transport')
    ap.add_argument('--new-tokens',type=int,default=2)
    ap.add_argument('--threads',type=int,default=3)
    ap.add_argument('--mode',choices=['L','A'],default='L')
    ap.add_argument('--compare',action='store_true',help='Also run CPU and tile-0 fault controls')
    ap.add_argument('--verified-download',action='store_true',help='Reuse trusted local download SHA-256 receipts when size and modification time match')
    ap.add_argument('--converted',action='store_true',help='Use the lossless legacy-expert conversion in this directory')
    args=ap.parse_args()
    if args.prompt_base64 is not None:
        args.prompt=base64.b64decode(args.prompt_base64,validate=True).decode('utf-8')
    elif args.prompt is None: args.prompt='The meaning of life is'
    if platform.system()!='Linux' or platform.machine()!='x86_64': ap.error('Use Linux x86-64 / WSL Ubuntu')
    if not 1<=args.new_tokens<=256 or not 1<=args.threads<=min(4,os.cpu_count() or 1): ap.error('Invalid token or thread limit')
    if not args.prompt or len(args.prompt.encode())>65536 or '\0' in args.prompt: ap.error('Invalid prompt')
    runtime=args.runtime.resolve()
    process_lock=acquire(args.directory/'model-run.lock')
    build=json.loads((runtime/'build.json').read_text())
    for name,sha in build['files'].items():
        if digest(runtime/name)!=sha: raise ValueError('Runtime checksum mismatch: '+name)
    args.out=args.out.resolve(); args.out.mkdir(parents=True,exist_ok=False)
    started=time.time()
    status={'state':'verifying','started':started,'runs':{},'backend':'CPU-emulated ThPU four-tile functional ISA',
            'checkpoint_validation':'local SHA-256 download receipt plus size/mtime' if args.verified_download else 'full SHA-256 scan'}
    def save():
        atomic_json(args.out/'status.json',status)
    save()
    try:
        model,metadata=verify(args.directory.resolve(),args.verified_download,args.converted)
        (args.out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        (args.out/'prompt.txt').write_text(args.prompt,encoding='utf-8')
        modes=[('thpu','L'),('cpu','A'),('fault-tile0','L')] if args.compare else [('thpu' if args.mode=='L' else 'cpu',args.mode)]
        for label,mode in modes:
            folder=args.out/label; folder.mkdir()
            env=dict(os.environ)
            # libggml's CPU dependency is transitive; RUNPATH on generate alone is insufficient.
            env['LD_LIBRARY_PATH']=str(runtime/'lib')
            demand=runtime/'lib/libthpu_demand_mmap.so'
            if demand.exists():
                env['LD_PRELOAD']=str(demand)
                env['THPU_DEMAND_TRACE']='1'
            status['mapping_policy']='GGUF demand paging' if demand.exists() else 'upstream eager prefetch'
            env.pop('THPU_TEST_ZERO_TILE',None)
            if label=='fault-tile0': env['THPU_TEST_ZERO_TILE']='0'
            tokens=1 if label=='fault-tile0' else args.new_tokens
            status.update(state='running',current=label); save()
            print('Running '+label,flush=True)
            begin=time.perf_counter()
            with (folder/'generation.txt').open('wb') as output,(folder/'runner.log').open('wb') as log:
                process=subprocess.Popen([str(runtime/'generate'),mode,str(model),str(args.out/'prompt.txt'),
                                          str(tokens),str(args.threads)],cwd=folder,env=env,stdout=output,stderr=log)
                status['runs'][label]={'pid':process.pid,'started':time.time()}; save()
                try:
                    while process.poll() is None:
                        status['heartbeat']=time.time(); save(); time.sleep(2)
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try: process.wait(timeout=10)
                        except subprocess.TimeoutExpired: process.kill(); process.wait()
            run=status['runs'][label]
            run.update(exit_code=process.returncode,process_wall_seconds=time.perf_counter()-begin)
            save()
            if process.returncode: raise RuntimeError(f'{label} exited {process.returncode}; inspect {folder}/runner.log')
            run['summary']=json.loads((folder/'summary.json').read_text())
            run['text']=(folder/'generation.txt').read_text(errors='replace')
            print(label+': '+run['text'],flush=True)
            save()
        if args.compare:
            status['cpu_vs_thpu']=compare(args.out/'cpu/scores.f32',args.out/'thpu/scores.f32')
            status['thpu_vs_fault']=compare(args.out/'thpu/scores.f32',args.out/'fault-tile0/scores.f32')
            if not status['thpu_vs_fault']['different_values']: raise RuntimeError('Tile-0 perturbation did not change the model logits')
        status.update(state='completed',finished=time.time(),total_seconds=time.time()-started); save()
    except BaseException as error:
        status.update(state='failed',error=str(error),finished=time.time()); save(); raise

if __name__=='__main__': main()
