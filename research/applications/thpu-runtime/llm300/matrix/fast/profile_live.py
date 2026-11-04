"""Read-only sampling of an active worker; never records prompt or response text."""
import argparse,json,os,time,urllib.request
from pathlib import Path
def sample(pid):
    fields=Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split()
    vm={}
    for line in Path('/proc/vmstat').read_text().splitlines():
        k,v=line.split()
        if k in {'pgmajfault','workingset_refault_file','pgscan_kswapd','pgsteal_kswapd'}:vm[k]=int(v)
    return {'time':time.time(),'state':fields[0],'minor_faults':int(fields[7]),'major_faults':int(fields[9]),
            'cpu_ticks':int(fields[11])+int(fields[12]),'rss_bytes':int(fields[21])*os.sysconf('SC_PAGE_SIZE'),'vm':vm}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seconds',type=int,default=30);a=ap.parse_args()
    with urllib.request.urlopen('http://127.0.0.1:8741/api/status') as r:status=json.load(r)
    pid=status['worker_pid'];rows=[sample(pid)]
    for _ in range(a.seconds):time.sleep(1);rows.append(sample(pid))
    first,last=rows[0],rows[-1];elapsed=last['time']-first['time']
    report={'worker_pid':pid,'prompt_tokens':(status.get('job') or {}).get('prompt_tokens'),'elapsed_seconds':elapsed,
            'cpu_seconds':(last['cpu_ticks']-first['cpu_ticks'])/os.sysconf('SC_CLK_TCK'),
            'major_faults':last['major_faults']-first['major_faults'],
            'blocked_main_thread_samples':sum(r['state']=='D' for r in rows),'samples':rows}
    a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='samples'}))
if __name__=='__main__':main()
