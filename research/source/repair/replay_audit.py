"""Recompute original dispatch failures from the saved data, without a CUDA runtime."""
import argparse,hashlib,io,json,re,zipfile
from pathlib import Path
import numpy as np
from phase_probe import compare_rows

def audit(path):
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read('manifest.json'))
        if not all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest['files'].items()):
            raise ValueError("Run manifest checksum mismatch")
        data=json.loads(z.read('gguf/llm.json'))
        root='gguf/'+data['artifact_directory']+'/'
        def array(b,mode):
            return np.load(io.BytesIO(z.read(root+f'{b}_{mode}.npy')),allow_pickle=False)
        rows=data['results']
        stock=next(r for r in rows if r['budget_mib']==0 and r['mode']=='stock')
        native=array(0,'stock');host=array(0,'hook')
        detail=[];i=0
        for p in stock['prompts']:
            for j,t in enumerate(p['forced_token_ids']):
                detail.append(dict(prompt=p['name'],offset=j,**compare_rows(native[i],host[i],t)));i+=1
        assert i==len(native)==len(host)
        fits=[b['budget_mib'] for b in data['budgets'] if b.get('hook_completed')]
        allocs=[]
        for row in rows:
            if row['status']=='device_allocation_failed':
                log=z.read(root+row['worker_log']).decode()
                event=re.search(r'allocating ([\d.]+) MiB on device .+?out of memory',log)
                allocs.append(dict(mode=row['mode'],budget_mib=row['budget_mib'],
                                   failed_weight_mib=float(event[1]) if event else None))
        return dict(run_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),manifest_files=len(manifest['files']),
             tested_budgets=data['budgets_mib'],fits=fits,
             within_mode_identical_across_fitting_budgets={mode:all(np.array_equal(array(0,mode),array(b,mode)) for b in fits)
                  for mode in ['stock','native_optimized','hook']},
             validation_equal_to_hook=np.array_equal(array(0,'validation'),host),
             optimized_equal_to_stock=np.array_equal(array(0,'native_optimized'),native),
             accepted_teacher_positions=sum(r['passed'] for r in detail),teacher_positions=i,teacher_rows=detail,
             max_centered_relative_l2=max(np.linalg.norm((b-b.mean())-(a-a.mean()))/np.linalg.norm(a-a.mean())
                 for a,b in zip(native.astype('d'),host.astype('d'))),
             failed_allocations=allocs)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();result=audit(a.archive);a.out.write_text(json.dumps(result,indent=2));print('Teacher positions passing:',result['accepted_teacher_positions'],'/',result['teacher_positions'])
