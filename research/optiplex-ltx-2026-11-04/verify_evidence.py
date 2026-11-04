"""Verify archived LTX video, tile work and deployment receipts without inference."""
import hashlib,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name):return json.loads((ROOT/name).read_text(encoding='utf-8'))
def main():
    for line in (ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest,name=line.split('  ',1);assert sha(ROOT/name)==digest,name
    job=read('job.json');native=read('native-result.json');browser=read('browser-test.json');rows=[json.loads(s) for s in (ROOT/'tiles.jsonl').read_text().splitlines()]
    assert job['state']=='completed' and native['frames']==job['frames']==17
    assert native['width']==native['height']==256 and native['fps']==24
    assert sha(ROOT/'video.mp4')==job['video_sha256']
    matrices=[r for r in rows if r['type']=='matrix'];audits=[r for r in rows if r['type']=='audit']
    assert len(matrices)==native['thpu_calls']==8 and len(audits)==1
    totals=[0]*8
    for row in matrices:
        assert row['weight']=='model.diffusion_model.transformer_blocks.0.attn1.to_q.weight' and row['quant']=='q5_K'
        assert row['rows']==row['columns']==4096 and row['tokens']==192
        assert len(row['tiles'])==8 and all(n>0 for n in row['tiles'])
        assert sum(row['tiles'])==row['rows']*row['columns']*row['tokens']
        totals=[a+b for a,b in zip(totals,row['tiles'])]
    assert totals==native['tiles'] and sum(totals)==25769803776
    assert audits[0]['values']==786432 and math.isfinite(audits[0]['relative_l2']) and audits[0]['relative_l2']<=1e-5
    cases=read('matrix-tests.json');assert cases==read('restored-matrix-tests.json') and len(cases)==6
    for case in cases:
        assert case['relative_l2']<=1e-5 and case['fault_changed']>0
        assert case['qmul']==case['k']*case['m']*case['n']
    assert not browser['browser_errors'] and browser['job']==job
    assert browser['media']['played_to_seconds']>=0.2 and browser['resumed']
    initial_browser=read('initial-browser-test.json')
    assert initial_browser['final']['worker_pid']==job['worker_pid']
    observed=read('process-observer.json');build=read('build.json')
    assert observed['pid']==job['worker_pid'] and observed['worker_sha256']==build['files']['thpu-ltx-worker']
    media=read('media-check.json');assert media['frame_count']==17 and media['distinct_rgb_frames']>1 and media['decoded_mp4_frames']==17
    raw=(ROOT/'frames.rgb').read_bytes();stride=256*256*3
    assert len(raw)==stride*17 and hashlib.sha256(raw).hexdigest()==media['raw_rgb_sha256']
    frames=[hashlib.sha256(raw[i:i+stride]).hexdigest() for i in range(0,len(raw),stride)]
    assert frames==media['frame_sha256'] and len(set(frames))==media['distinct_rgb_frames']
    assert read('compute-exclusion.json')['http_status']==409
    cancelled=read('cancellation.json');assert cancelled['cancellation']['state']=='cancelled'
    assert cancelled['initial']['worker_pid']==cancelled['after_cancel']['worker_pid']==job['worker_pid']
    recovery=read('recovery.json');assert recovery['worker_recovery']['worker_pid']!=recovery['initial']['worker_pid']
    assert recovery['service_recovery']['server_pid']!=recovery['worker_recovery']['server_pid'] and recovery['orphan_worker_terminated']
    deploy=read('deployment.json')
    for key in ('video_ready','chat_ready','video_startup_enabled','chat_startup_enabled','graphics_dispatcher_preserved','runtime_hashes_match','startup_target_exists'):assert deploy[key],key
    assert not deploy['normal_windows_signin_observed']
    repo=ROOT.parents[1]
    for name,digest in read('source-sha256.json').items():assert sha(repo/name)==digest,name
    release=read('release.json');archive=ROOT.parent/'distributions/ltx-native-runtime'/release['archive']
    assert sha(archive)==release['sha256'] and archive.stat().st_size==release['bytes']
    print('PASS: real 17-frame LTX clip, eight consumed Q5_K projections, native audit, tile fault tests, browser, recovery and offline restore')
if __name__=='__main__':main()
