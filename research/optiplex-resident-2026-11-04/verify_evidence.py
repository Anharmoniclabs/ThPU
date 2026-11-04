"""Verify published resident evidence without loading the checkpoint."""
import array,hashlib,json,math,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        sha,name=line.split('  ',1);assert digest(ROOT/name)==sha,name
    browser=json.loads((ROOT/'browser-test.json').read_text())
    life=json.loads((ROOT/'lifecycle.json').read_text())
    assert browser['same_loaded_worker'] and not browser['browser_errors']
    assert browser['initial']['worker_pid']==browser['final']['worker_pid']
    assert browser['initial']['load_count']==browser['final']['load_count']==1
    reference=(ROOT.parent/'optiplex-matrix-2026-11-04/thpu/scores.f32').read_bytes()
    for i,job in enumerate(browser['requests']):
        data=(ROOT/f'request-{i}-scores.f32').read_bytes();assert data==reference[:len(data)]
        floats=array.array('f');floats.frombytes(data);assert all(map(math.isfinite,floats))
        events=[e for e in job['events'] if e['type']=='token']
        assert len(floats)==131072*len(events)
        for step,event in enumerate(events):
            scores=floats[step*131072:(step+1)*131072]
            assert max(range(len(scores)),key=scores.__getitem__)==event['token']
            assert len(event['matrix_tiles'])==8 and all(n>0 for n in event['matrix_tiles'])
            assert len(event['rope_tiles'])==4 and all(n>0 for n in event['rope_tiles'])
    assert life['context_rejection']['state']=='failed'
    assert life['cancellation']['reason']=='cancelled'
    assert life['after_cancel_request']['text']==' World'
    assert life['after_cancel_request']['worker_pid']==life['initial']['worker_pid']
    assert (ROOT/'final-worker-scores.f32').read_bytes()==reference[:524288]
    assert life['worker_recovery']['worker_pid']!=life['initial']['worker_pid']
    assert life['service_recovery']['server_pid']!=life['worker_recovery']['server_pid']
    assert life['orphan_worker_terminated']
    status=json.loads((ROOT/'final-status.json').read_text());assert status['state']=='ready' and status['active'] is None and status['startup_enabled']
    release=json.loads((ROOT/'release.json').read_text())
    source=ROOT.parent/'applications/thpu-runtime/llm300/matrix/resident'
    # Later releases may evolve the service; verify the source that produced
    # this historical receipt without rewriting its recorded hashes.
    repo=ROOT.parents[1]
    for name,sha in release['source_sha256'].items():
        data=(source/name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=sha:
            relative=(source/name).relative_to(repo).as_posix()
            data=subprocess.check_output(['git','-C',str(repo),'show','c1bb1d8280fcb5785467fec2e88a97c1d69d42aa:'+relative])
        assert hashlib.sha256(data).hexdigest()==sha,name
    archive=ROOT.parent/'distributions/grok314-resident-runtime'/release['archive']
    assert archive.stat().st_size==release['bytes'] and digest(archive)==release['sha256']
    print('PASS: artifact hashes, 524288 exact logits, two requests/one load, tile work, cancellation and recovery receipts')
if __name__=='__main__':main()
