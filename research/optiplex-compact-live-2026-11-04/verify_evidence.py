"""Verify the completed ABBA evidence without running a model."""
import array,csv,hashlib,json,math,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        sha,name=line.split('  ',1);assert digest(ROOT/name)==sha,name
    report=json.loads((ROOT/'comparison.json').read_text());assert report['state']=='completed'
    assert report['order']==['reference','compact','compact','reference'] and len(report['trials'])==4
    reference=(ROOT.parent/'optiplex-matrix-2026-11-04/thpu/scores.f32').read_bytes()
    observations=json.loads((ROOT/'process-observer.json').read_text());total=0
    for trial in report['trials']:
        index=trial['index'];mode=trial['mode'];folder=ROOT/f'{index}-{mode}'
        job=json.loads((folder/'job.json').read_text());assert job['state']=='completed' and job['text']==' World!'
        data=(folder/'scores.f32').read_bytes();assert data==reference and len(data)==1048576
        values=array.array('f');values.frombytes(data)
        if sys.byteorder!='little':values.byteswap()
        assert all(map(math.isfinite,values));total+=len(values)
        assert trial['logits_equal'] and trial['matrix_qmul']==3642753024
        assert trial['seconds']==job['elapsed_ns']/1e9
        assert job['worker_pid']==trial['before']['worker_pid']
        assert job['worker_session']==trial['before']['worker_session']
        events=[e for e in job['events'] if e['type']=='token'];assert len(events)==2
        for step,event in enumerate(events):
            scores=values[step*131072:(step+1)*131072]
            assert max(range(len(scores)),key=scores.__getitem__)==event['token']
            assert len(event['matrix_tiles'])==8 and all(n>0 for n in event['matrix_tiles'])
            assert len(event['rope_tiles'])==4 and all(n>0 for n in event['rope_tiles'])
        assert sum(sum(e['matrix_tiles']) for e in events)==trial['matrix_qmul']
        rows=list(csv.DictReader((folder/'matrix.tsv').open(),delimiter='\t'));assert len(rows)==8
        assert sum(int(r['elapsed_ns']) for r in rows)/1e9==trial['matrix_seconds']
        assert sum(sum(int(r[f'tile{i}']) for i in range(8)) for r in rows)==trial['matrix_qmul']
        assert {r['weight'] for r in rows}=={'blk.0.attn_v.weight','blk.0.ffn_gate_exps.weight','blk.0.ffn_up_exps.weight','blk.0.ffn_down_exps.weight'}
        native=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
        assert [e for e in native if e.get('id')==job['id']]==job['events']
        build=json.loads((ROOT/(mode+'-build.json')).read_text());seen=observations[str(index)]
        assert seen['worker_sha256']==build['files']['resident-worker']
        assert seen['pid']==trial['before']['worker_pid']
        if mode=='compact':assert seen['compact_option']=='1'
    for mode in ('reference','compact'):
        rows=[t for t in report['trials'] if t['mode']==mode]
        assert math.isclose(statistics.median(t['seconds'] for t in rows),report['summary'][mode]['seconds'])
        assert math.isclose(statistics.median(t['matrix_seconds'] for t in rows),report['summary'][mode]['matrix_seconds'])
    assert report['final']['state']=='ready' and report['final']['active'] is None
    deployment=json.loads((ROOT/'deployment-check.json').read_text())
    assert deployment['worker_pid']==report['final']['worker_pid']
    assert deployment['state']=='ready' and deployment['runtime_matches_comparison']
    for key in ('startup_link_present','startup_target_exists','startup_supervisor_arguments_match','supervisor_alive','supervisor_unchanged','graphics_dispatcher_preserved'):assert deployment[key],key
    assert not deployment['normal_windows_signin_observed']
    deployed=observations['deployed'];assert deployed['pid']==report['final']['worker_pid']
    assert deployed['mode']==report['deployed']
    final_build=json.loads((ROOT/(report['deployed']+'-build.json')).read_text())
    assert deployed['worker_sha256']==final_build['files']['resident-worker']
    if report['deployed']=='compact':assert deployed['compact_option']=='1'
    assert total==1048576
    release=json.loads((ROOT/'release.json').read_text())
    archive=ROOT.parent/'distributions/grok314-compact-runtime'/release['archive']
    assert digest(archive)==release['sha256'] and archive.stat().st_size==release['bytes']
    source=ROOT.parent/'applications/thpu-runtime/llm300/matrix/fast'
    for name,sha in release['source_sha256'].items():assert digest(source/name)==sha,name
    compact=json.loads((ROOT/'compact-build.json').read_text())
    for name,sha in compact['source_sha256'].items():assert digest(source/name)==sha,name
    restore=json.loads((ROOT/'restore-check.json').read_text());assert restore['all_files_match']
    assert restore['worker_sha256']==compact['files']['resident-worker']
    timing=json.loads((ROOT/'timing.json').read_text())
    for row,trial in zip(timing['trials'],report['trials']):
        job=json.loads((ROOT/f"{trial['index']}-{trial['mode']}"/'job.json').read_text())
        assert row['request_wall_seconds']==job['finished']-job['created']
    print('PASS: four matched runs, 1048576 exact logits, attributed native workers, tile work, timing and offline archive')
if __name__=='__main__':main()
