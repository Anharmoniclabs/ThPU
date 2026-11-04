"""Observe one native worker and job without accessing other process contents."""
import argparse,hashlib,json,time
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--job',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    proc=Path('/proc')/str(a.pid);report={'pid':a.pid,'worker_sha256':hashlib.sha256((proc/'exe').read_bytes()).hexdigest(),'samples':[]}
    try:
        while proc.exists():
            status={}
            for line in (proc/'status').read_text().splitlines():
                if line.startswith(('VmRSS:','VmHWM:','VmSwap:')):
                    key,value=line.split(':',1);status[key+'_KiB']=int(value.split()[0])
            job=json.loads(a.job.read_text(encoding='utf-8'));status.update(time=time.time(),state=job['state'],progress=job.get('progress'))
            report['samples'].append(status);a.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
            if job['state'] in {'completed','failed','cancelled'}:break
            time.sleep(5)
    except FileNotFoundError:report['worker_exited']=True
    report['peak_RSS_KiB']=max(s.get('VmHWM_KiB',0) for s in report['samples'])
    a.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print('OBSERVED',a.out,flush=True)
if __name__=='__main__':main()
