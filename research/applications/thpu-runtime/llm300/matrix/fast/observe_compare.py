"""Attribute benchmark processes without recording unrelated environment values."""
import argparse,hashlib,json,os,time
from pathlib import Path
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--comparison',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    rows={};deadline=time.monotonic()+14400
    while time.monotonic()<deadline:
        report=json.loads(a.comparison.read_text())
        candidates=[(str(t['index']),t['mode'],t['before']['worker_pid']) for t in report['trials']]
        if report.get('final'):candidates.append(('deployed',report['deployed'],report['final']['worker_pid']))
        for key,mode,pid in candidates:
            try:
                proc=Path(f'/proc/{pid}');exe=Path(os.readlink(proc/'exe'))
                if key not in rows:
                    env=dict(item.split(b'=',1) for item in (proc/'environ').read_bytes().split(b'\0') if b'=' in item)
                    option=env.get(b'THPU_COMPACT_QMUL',b'1').decode('ascii')
                    rows[key]={'mode':mode,'pid':pid,'runtime':exe.parent.parent.name,
                        'worker_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),
                        'compact_option':option if mode=='compact' else 'not implemented in reference',
                        'observed_at':time.time()}
                    if mode=='compact':assert option=='1','Compact path disabled by inherited environment'
                fields=(proc/'stat').read_text().rsplit(') ',1)[1].split()
                rows[key].update(last_observed=time.time(),process_cpu_seconds=(int(fields[11])+int(fields[12]))/os.sysconf('SC_CLK_TCK'),
                    major_faults=int(fields[9]),rss_mib=int(fields[21])*os.sysconf('SC_PAGE_SIZE')/1048576)
            except FileNotFoundError:pass
        a.out.write_text(json.dumps(rows,indent=2)+'\n')
        if report['state']=='completed':break
        time.sleep(2)
    else:raise TimeoutError('Comparison observation timed out')
    print('Attributed',len(rows),'benchmark/deployed workers',flush=True)
if __name__=='__main__':main()
