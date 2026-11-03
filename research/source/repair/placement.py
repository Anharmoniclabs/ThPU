"""Find a verified ordinary hybrid placement within a physical cap and test the same placement with the hook."""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np
from llm_run import atomic_json, sha256
from phase_probe import compare_rows
HERE=Path(__file__).resolve().parent

def full_parity(logits,native,prompts,reference):
    rows=[];offset=0
    if logits.shape!=native.shape or len(prompts)!=len(reference): raise ValueError("Shape/prompt mismatch")
    greedy=True
    for p,r in zip(prompts,reference):
        if any(p[k]!=r[k] for k in ('name','prompt_token_ids','forced_token_ids')):raise ValueError("Different teacher inputs")
        greedy=greedy and p['greedy_token_ids']==r['greedy_token_ids']
        for tok in r['forced_token_ids']:
            rows.append(compare_rows(native[offset],logits[offset],tok));offset+=1
    if offset!=len(logits):raise ValueError("Row count mismatch")
    return dict(passed=bool(greedy and all(row['passed'] for row in rows)),same_greedy=greedy,
                worst_relative_l2=max(row['relative_l2'] for row in rows),worst_nll_difference=max(row['target_nll_difference'] for row in rows))

def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    baseline=json.loads((HERE/'full_reference.json').read_text())
    native=None
    if a.reference_logits is not None:
        if sha256(a.reference_logits)!=baseline['logit_sha256']: raise ValueError("Incorrect original full reference")
        native=np.load(a.reference_logits,allow_pickle=False)
    report=dict(results=[],classification="Placement is ordinary llama.cpp offload. Attribute only within-placement differences to the RoPE hook.")
    def save():atomic_json(a.out/'placement.json',report)
    for budget,layers_list in [(4096,[28,24,20]),(2048,[12,8,4])]:
        for layers in layers_list:
            dest=a.out/f'cap{budget}_layers{layers}'
            dest.mkdir(exist_ok=False)
            path=dest/'llm.json'
            cmd=[sys.executable,str(HERE/'llm_run.py'),'--model',str(a.model),'--out',str(path),'--layers',str(layers),'--budgets-mib','0',str(budget)]
            with (dest/'run.log').open('w') as f:
                p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
            if not path.exists():raise RuntimeError('Missing run report: '+str(dest))
            result=json.loads(path.read_text());group=next((g for g in result['budgets'] if g['budget_mib']==budget),{})
            hits=[r for r in result['results'] if r['budget_mib']==budget]
            row=dict(budget_mib=budget,gpu_layers=layers,runner_status=result.get('status'),returncode=p.returncode,
                     group_status=group.get('status'),arms={r['mode']:r['status'] for r in hits},error=group.get('error') or result.get('error'),
                     relative_to_full_gpu={},relative_to_same_placement_hook_pass=group.get('quality_passed'))
            for r in hits:
                if r['status']=='ok':
                    row.setdefault('measurements',{})[r['mode']]={k:r.get(k) for k in ('sampled_pid_peak_vram_mib','peak_host_rss_mib','aggregate_decode_tokens_per_second','placement','trace')}
                    if native is not None:
                        ary=np.load(dest/result['artifact_directory']/r['logits_file'],allow_pickle=False)
                        row['relative_to_full_gpu'][r['mode']]=full_parity(ary,native,r['prompts'],baseline['prompts'])
            report['results'].append(row);save()
            print(f"{budget} MiB / {layers} GPU layers:",row['arms'],flush=True)
            if row['group_status']!='completed' or set(row['arms'])!={'stock','native_optimized','hook'}:
                raise RuntimeError("Missing controls or enforcement. See "+str(dest))
            # Find the first sampled placement where both native controls run. Log *quality* independently.
            if all(row['arms'][k]=='ok' for k in ('stock','native_optimized')):break
            if not any(s=='device_allocation_failed' for s in row['arms'].values()):raise RuntimeError("Unclassified workload failure")
    report['completed']=True;save()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--reference-logits',type=Path)
    run(p.parse_args())
