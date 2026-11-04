"""Matched original/routed requests to the real rftmwd transform consumer."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import socket
import statistics
import subprocess
import tempfile
import time

def request(path, command):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(30);s.connect(str(path));s.sendall((command+'\n').encode());data=bytearray()
        while b'\n' not in data:
            part=s.recv(65536)
            if not part:raise RuntimeError('Daemon closed before reply')
            data.extend(part)
    result=json.loads(data.split(b'\n',1)[0]);assert result['ok'],result
    return result

def start(exe, path, log, *, fault=False):
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    env.pop('THPU_TEST_GRAM_SCALE',None)
    if fault:env['THPU_TEST_GRAM_SCALE']='1.01'
    p=subprocess.Popen([str(exe),'--socket',str(path)],stdout=log,stderr=log,env=env)
    for _ in range(200):
        if p.poll() is not None:raise RuntimeError('Daemon failed; inspect log')
        try:
            if request(path,'PING')['pong']:return p
        except (OSError,RuntimeError):pass
        time.sleep(.025)
    p.terminate();raise RuntimeError('Daemon startup timed out')

def error(a,b):
    delta=[complex(*x)-complex(*y) for x,y in zip(a,b)]
    return {'relative_l2':math.sqrt(sum(abs(v)**2 for v in delta)/max(sum(abs(complex(*v))**2 for v in b),1e-300)),
            'max_abs':max(map(abs,delta)), 'values':len(a)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--build',type=Path,required=True);ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--trials',type=int,default=31)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    samples=json.loads(args.input.read_text());assert len(samples)>=3072
    available=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{available[-1]})
    procs=[];rng=random.Random(492)
    with tempfile.TemporaryDirectory(prefix='thpu-rft-bench-') as name:
        folder=Path(name);paths={mode:folder/(mode+'.sock') for mode in ('original','thpu-gram','thpu')}
        try:
            for mode,path in paths.items():
                log=(args.out/(mode+'.log')).open('w');procs.append(start(args.build/mode/'rftmwd',path,log));log.close()
            cases=[]
            for n in (64,256,512,1024):
                setup={mode:request(path,f'RFT.PREPARE {n}')['setup_us'] for mode,path in paths.items()}
                trial=[];max_l2=0;max_abs=0
                commands=['RFT.FORWARD '+' '.join(format(x,'.17g') for x in samples[i*n:(i+1)*n]) for i in range(3)]
                for mode,path in paths.items():request(path,commands[0])
                before=request(paths['thpu'],f'THPU.STATS {n}')
                outputs={}
                for i in range(args.trials):
                    order=list(paths);rng.shuffle(order);entry={'order':order,'input_block':i%3}
                    for mode in order:
                        start_time=time.perf_counter();value=request(paths[mode],commands[i%3]);wall=(time.perf_counter()-start_time)*1e6
                        assert value['fallbacks']==0
                        entry[mode]={'engine_us':value['engine_us'],'caller_us':wall};outputs[mode]=value['coeffs']
                    e=error(outputs['thpu'],outputs['original']);max_l2=max(max_l2,e['relative_l2']);max_abs=max(max_abs,e['max_abs']);trial.append(entry)
                assert max_l2<1e-6 and max_abs<1e-6
                after=request(paths['thpu'],f'THPU.STATS {n}');assert after['preparations']==1 and after['gram_calls']>before['gram_calls'] and after['fallbacks']==0
                roundtrips={mode:[] for mode in paths}
                for _ in range(args.trials):
                    order=list(paths);rng.shuffle(order)
                    for mode in order:
                        value=request(paths[mode],f'RFT.SELFTEST {n}');assert value['roundtrip_max_abs_err']<1e-6;roundtrips[mode].append(value)
                medians={mode:{kind:statistics.median(t[mode][kind] for t in trial) for kind in ('engine_us','caller_us')} for mode in paths}
                case={'n':n,'setup_us':setup,'trials':trial,'medians':medians,'forward_relative_l2_max':max_l2,'forward_max_abs':max_abs,
                      'stats_before':before,'stats_after':after,'roundtrip_trials':roundtrips,
                      'roundtrip_us_median':{mode:statistics.median(v['roundtrip_us'] for v in values) for mode,values in roundtrips.items()}}
                for mode in outputs:(args.out/f'{mode}-{n}-coefficients.json').write_text(json.dumps(outputs[mode])+'\n')
                cases.append(case);print(json.dumps({k:case[k] for k in ('n','medians','setup_us','forward_relative_l2_max','roundtrip_us_median','stats_after')}),flush=True)
            # Isolated positive scaling fault proves that returned Gram values
            # affect the consumed forward result. Never alter the live worker.
            faultpath=folder/'fault.sock'
            with (args.out/'fault.log').open('w') as log:procs.append(start(args.build/'thpu/rftmwd',faultpath,log,fault=True))
            good=request(paths['thpu'],commands[0]);bad=request(faultpath,commands[0]);fault_error=error(bad['coeffs'],good['coeffs'])
            assert fault_error['relative_l2']>1e-4 and bad['fallbacks']==0
            report={'consumer':'rftmwd RFT.FORWARD -> RFTMWEngine.forward_fast_canonical -> Plan.apply_inverse_sqrt -> Gram',
                    'threads':1,'cpu_affinity':[available[-1]],'trials_each':args.trials,'sizes_preselected':[64,256,512,1024],
                    'primary_size':1024,'input':'robot audio channel 0, first 3072 valid samples','cases':cases,'fault_scale':1.01,'fault_error':fault_error,
                    'fallbacks':0,'tile_instructions_executed':False}
            (args.out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
        finally:
            for p in procs:
                p.terminate()
            for p in procs:
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:p.kill();p.wait()

if __name__=='__main__':main()
