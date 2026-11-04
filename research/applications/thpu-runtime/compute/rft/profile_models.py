"""Bounded, read-only model operator profiles using deployed GGML libraries.

Uses existing local checkpoints/fixtures. Publishes timings and diagonal
counterexamples; never writes a checkpoint or exports weight arrays.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
sys.path.insert(0,str(HERE.parents[1]/'llm300'))
from inspect_gguf import inspect

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--build',type=Path,required=True);args=ap.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    share=Path('/home/anharoniclabs/.local/share')
    grok_source=share/'thpu-grok314-v2/source/llama_cpp_python-0.3.36/vendor/llama.cpp/ggml'
    ltx_source=share/'thpu-ltx-v1/source/ggml'
    libraries={'grok':share/'thpu-grok314-compact-v1/runtime/lib','ltx':share/'thpu-ltx-v1/installed/bin'}
    for model,source in [('grok',grok_source),('ltx',ltx_source)]:
        command=['g++','-std=c++17','-O3',str(HERE/'probe_model_matrix.cpp'),'-I'+str(source/'include'),'-L'+str(libraries[model]),
                 '-Wl,-rpath,'+str(libraries[model]),'-l:libggml-cpu.so.0','-l:libggml-base.so.0','-o',str(args.build/('profile-'+model))]
        subprocess.run(command,check=True)
    fixtures=Path('/mnt/e/AI-Models/GGUF/LLM/ThPU-matrix-fixtures-v1');metadata=json.loads((fixtures/'fixtures.json').read_text())
    cases=[]
    for meta in metadata:
        if meta['tensor'] not in ('blk.0.ffn_gate_exps.weight','blk.0.ffn_down_exps.weight'):continue
        path=fixtures/meta['file'];assert sha(path)==meta['sha256']
        checkpoint=Path('/mnt/e/AI-Models/GGUF/LLM/ThPU-Grok-1-314B-IQ2_XXS-modern')/meta['source_shard']
        size=meta['bytes']//meta['experts']
        with checkpoint.open('rb') as stream:
            stream.seek(meta['source_data_offset']);current=stream.read(size)
        with path.open('rb') as stream:assert current==stream.read(size), 'Current checkpoint differs from verified fixture'
        cases.append({'model':'grok','tensor':meta['tensor'],'expert':0,'source_shape':meta['source_shape'],'path':checkpoint,'offset':meta['source_data_offset'],'type':meta['type'],'columns':meta['columns'],'tokens':2,'read_source':'installed converted checkpoint, bounded rows also matched against verified fixture'})
    ltx=Path('/mnt/e/AI-Models/LTX/ThPU-LTX-2.3-22B/ltx-2.3-22b-distilled-Q4_K_M.gguf');meta=inspect(ltx,True)
    selected=[t for t in meta['tensors'] if t['name'].endswith('transformer_blocks.0.attn1.to_q.weight')];assert len(selected)==1
    t=selected[0];cases.append({'model':'ltx','tensor':t['name'],'source_shape':t['shape'],'path':ltx,'offset':meta['data_offset']+t['offset'],'type':t['type'],'columns':t['shape'][0],'tokens':192,'read_source':'installed full checkpoint, bounded 128-row read'})
    profiles=[]
    for c in cases:
        command=[str(args.build/('profile-'+c['model'])),str(c['path']),str(c['offset']),str(c['type']),str(c['columns']),'128',str(c['tokens']),'3']
        result=subprocess.run(command,capture_output=True,text=True,check=True);profile=json.loads(result.stdout)
        assert profile['exact_toeplitz_rejected'] and profile['diagonal_mismatches']>0
        with c['path'].open('rb') as f:f.seek(c['offset']);raw=f.read(profile['bytes_read'])
        profile.update({k:v for k,v in c.items() if k not in ('path','offset','type','columns','tokens')});profile['read_sha256']=hashlib.sha256(raw).hexdigest()
        profile['weights_modified']=False;profile['toeplitz_enabled']=False;profile['activations']='deterministic synthetic values; bounded operator profile, not a new whole-model run'
        profiles.append(profile);print(json.dumps({k:profile[k] for k in ('model','tensor','native_median_ms','diagonal_mismatches','counterexample')}),flush=True)
    (args.out/'model-profiles.json').write_text(json.dumps({'profiles':profiles,
        'ggml_library_sha256':{model:{name:sha(path/name) for name in ('libggml-cpu.so.0','libggml-base.so.0')} for model,path in libraries.items()},
        'probe_source_sha256':sha(HERE/'probe_model_matrix.cpp'),
        'scope':'128 output rows, actual input widths; synthetic activations; three CPU threads; deployed GGML',
        'conclusion':'Exact Toeplitz substitution rejected for the profiled projections. No learned-weight approximation enabled.'},indent=2)+'\n')

if __name__=='__main__':main()
