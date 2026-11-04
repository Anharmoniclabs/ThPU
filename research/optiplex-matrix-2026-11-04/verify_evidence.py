"""Verify the matrix-route evidence without running Grok or loading its weights."""
import csv,hashlib,json,math,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def table(name):
    with (ROOT/name).open() as stream:return list(csv.DictReader(stream,delimiter='\t'))
def main():
    manifest=json.loads((ROOT/'SHA256SUMS.json').read_text())
    for row in manifest['files']:
        path=(ROOT/row['path']).resolve()
        assert path.is_relative_to(ROOT)
        data=path.read_bytes()
        assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256'],row['path']
    status=json.loads((ROOT/'status.json').read_text())
    assert status['state']=='completed' and set(status['runs'])=={'thpu'}
    assert status['runs']['thpu']['exit_code']==0
    assert status['runs']['thpu']['summary']['parameters']==315684820992
    config=json.loads((ROOT/'matrix-config.json').read_text())
    assert config['logical_matrix_tiles']==8 and config['expert_layers']==1
    expected={'blk.0.attn_v.weight':6144,'blk.0.ffn_gate_exps.weight':6144,
              'blk.0.ffn_up_exps.weight':6144,'blk.0.ffn_down_exps.weight':32768}
    steps=table('thpu/steps.tsv');matrices=table('thpu/matrix.tsv');rotations=table('thpu/coverage.tsv')
    assert len(steps)==2 and len(matrices)==8 and len(rotations)==256
    for step in steps:
        rows=[r for r in matrices if r['step']==step['step']]
        assert len(rows)==4 and {r['weight'] for r in rows}==set(expected)
        for r in rows:
            counts=[int(r['tile'+str(i)]) for i in range(8)]
            assert min(counts)>0 and sum(counts)==int(r['output_values'])*expected[r['weight']]
            assert int(r['resident_cache_bytes'])<=config['cache_limit_mib']*1024*1024
            assert r['input_tokens']==step['input_tokens']
        r=[r for r in rotations if r['step']==step['step']]
        assert len(r)==128 and {(int(v['layer']),v['kind']) for v in r}=={(i,k) for i in range(64) for k in ('Q','K')}
        for v in r:assert int(v['pairs'])==int(step['input_tokens'])*(512 if v['kind']=='K' else 3072)
    raw=(ROOT/'thpu/scores.f32').read_bytes();assert len(raw)==len(steps)*131072*4
    values=struct.unpack('<'+'f'*(len(raw)//4),raw);assert all(math.isfinite(v) for v in values)
    for i,step in enumerate(steps):
        vector=values[i*131072:(i+1)*131072]
        assert max(range(len(vector)),key=vector.__getitem__)==int(step['next_token'])
    operators=json.loads((ROOT/'matrix-operator.json').read_text())['cases']
    assert len(operators)==12
    assert all(r['relative_l2']==0 and r['different_values']==0 and r['fault_changed']>0 for r in operators)
    audits=[json.loads(line) for line in (ROOT/'thpu/matrix-audit.jsonl').read_text().splitlines()]
    assert len(audits)==8 and all(r['different']==0 and r['max_abs']==0 for r in audits)
    archived=ROOT.parent/'optiplex-grok314-2026-11-04/thpu/scores.f32'
    assert raw==archived.read_bytes(),'Full logits differ from archived matching-history run'
    print('PASS: hashes, 8 matrix operators, 8 matrix tiles, all-layer RoPE, finite logits and selected tokens')
if __name__=='__main__':main()
