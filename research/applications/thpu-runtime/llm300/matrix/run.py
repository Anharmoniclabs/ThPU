"""Run the opt-in packed matrix backend through the existing Grok inference harness."""
import argparse,base64,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runtime',type=Path,required=True)
    ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--prompt',default='Hello')
    ap.add_argument('--prompt-base64')
    profile=os.environ.get('THPU_FABRIC')=='180'
    ap.add_argument('--tiles',type=int,choices=(4,8,144),default=144 if profile else 8)
    ap.add_argument('--workers',type=int,choices=(1,2,3,4),default=int(os.environ.get('THPU_WORKERS','3')) if profile else 3)
    ap.add_argument('--expert-layers',type=int,default=1)
    ap.add_argument('--cache-mib',type=int,default=512)
    ap.add_argument('--new-tokens',type=int,default=2)
    args=ap.parse_args()
    if not 0<=args.expert_layers<=64 or not 64<=args.cache_mib<=2048:
        ap.error('Unsupported layer or cache limit')
    build=json.loads((args.runtime/'build.json').read_text())
    if 'packed_backend.hpp' not in build.get('source_sha256',{}):
        raise ValueError('This runtime does not include the matrix backend')
    env=dict(os.environ,THPU_MATRIX_TILES=str(args.tiles),THPU_MATRIX_WORKERS=str(args.workers),
             THPU_EXPERT_LAYERS=str(args.expert_layers),THPU_MATRIX_CACHE_MIB=str(args.cache_mib),THPU_VALUE_PROJECTION='1')
    if args.tiles==144:
        if not build.get('fabric180_sha256'):
            ap.error('Rebuild the one-shot matrix runtime from fabric180 source first')
        env.update(THPU_FABRIC='180',THPU_WORKERS=str(args.workers))
    else:
        env.pop('THPU_FABRIC',None)
    prompt=args.prompt_base64 or base64.b64encode(args.prompt.encode()).decode()
    command=[sys.executable,'-B',str(ROOT.parent/'run.py'),'--runtime',str(args.runtime),
             '--directory',str(args.directory),'--out',str(args.out),'--prompt-base64',prompt,
             '--new-tokens',str(args.new_tokens),'--threads','3','--converted','--verified-download']
    result=subprocess.run(command,env=env)
    config={'logical_matrix_tiles':args.tiles,'matrix_workers':args.workers,'expert_layers':args.expert_layers,
            'value_projection':'blk.0.attn_v.weight','cache_limit_mib':args.cache_mib,
            'backend':'CPU functional ISA; '+str(args.tiles//4)+' independent four-address fabrics',
            'full_model_cpu_baseline':False,
            'live_native_operator_audit':bool(env.get('THPU_MATRIX_AUDIT')),
            'stop_after_four_operator_audits':bool(env.get('THPU_MATRIX_AUDIT_STOP'))}
    if args.tiles==144:
        config.update(fabric='180',compute_tiles=144,dispatch_controllers=18,completion_controllers=18,
                      fabric180_sha256=build['fabric180_sha256'])
    if args.out.exists(): (args.out/'matrix-config.json').write_text(json.dumps(config,indent=2)+'\n')
    raise SystemExit(result.returncode)
if __name__=='__main__':main()
