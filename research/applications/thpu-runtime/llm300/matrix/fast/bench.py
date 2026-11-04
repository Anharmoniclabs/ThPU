"""Paired reference/compact ISA matrix trials using bounded real-weight fixtures."""
import argparse,json,os,statistics,subprocess,time
from pathlib import Path
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runtime',type=Path,required=True);ap.add_argument('--fixtures',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);runs=[]
    for index,compact in enumerate((0,1,1,0,0,1)):
        folder=a.out/str(index);folder.mkdir();env=dict(os.environ,THPU_COMPACT_QMUL=str(compact),LD_LIBRARY_PATH=str(a.runtime/'lib'))
        with (folder/'stderr.log').open('w') as error:
            start=time.perf_counter();p=subprocess.run([str(a.runtime/'matrix-test'),str(a.fixtures)],cwd=folder,env=env,stdout=subprocess.PIPE,stderr=error,text=True,check=True)
        result=json.loads(p.stdout);(folder/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        runs.append({'compact':bool(compact),'seconds':time.perf_counter()-start,'result':result})
        print('PASS matrix trial',index,'compact',compact,flush=True)
    summary=[]
    for case in runs[0]['result']['cases']:
        key=(case['tensor'],case['tiles'],case['workers']);timing={}
        for mode in (False,True):
            samples=[c['warm_ms'] for r in runs if r['compact']==mode for c in r['result']['cases'] if (c['tensor'],c['tiles'],c['workers'])==key]
            timing['compact_ms' if mode else 'reference_ms']=statistics.median(samples)
        summary.append({'tensor':key[0],'tiles':key[1],'workers':key[2],**timing,'speedup':timing['reference_ms']/timing['compact_ms']})
    (a.out/'summary.json').write_text(json.dumps({'runs':runs,'median_warm':summary},indent=2)+'\n')
    print(json.dumps([r for r in summary if r['tiles']==8 and r['workers']==3],indent=2))
if __name__=='__main__':main()
