import numpy as np
from phase_probe import POLICIES,use_host,compare_rows
from placement import full_parity
def test_phase_switches():
    assert [[use_host(p,k) for k in ('prefill','decode')] for p in POLICIES]==[[False,False],[True,False],[False,True],[True,True]]
def test_top1_is_not_the_numeric_gate():
    r=compare_rows([.1,2.,1.],[.1,2.1,1.],1)
    assert r['same_top1'] and not r['passed'] and r['kl_native_to_candidate']>0
def test_identity_and_offset_control():
    r=compare_rows([.1,2.],[.1,2.],0);assert r['passed'] and r['kl_native_to_candidate']==0
    r=compare_rows([.1,2.],[1.1,3.],0);assert not r['passed'] and r['target_nll_difference']<1e-12
def test_greedy_diff_is_separate():
    p=dict(name='A',prompt_token_ids=[1],forced_token_ids=[2],greedy_token_ids=[1])
    a=np.array([[0.,1.,.3]])
    assert full_parity(a,a,[p],[p])['passed']
    assert not full_parity(a,a,[dict(p,greedy_token_ids=[0])],[p])['passed']
def test_gguf_tensor_spans(tmp_path):
    import struct
    from weight_map import directory
    def name(s):return struct.pack('<Q',len(s))+s
    f=tmp_path/'sample.gguf'
    header=b'GGUF'+struct.pack('<IQQ',3,2,1)+name(b'general.alignment')+struct.pack('<II',4,32)
    for s,o in [(b'blk.0.a',0),(b'output.weight',32)]:header+=name(s)+struct.pack('<IQIQ',1,8,0,o)
    f.write_bytes(header+b'\0'*((-len(header))%32)+bytes(64))
    assert [t['padded_file_bytes'] for t in directory(f)]==[32,32]
