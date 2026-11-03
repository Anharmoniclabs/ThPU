"""CPU reference parity for the actual PyTorch interception path."""
import pytest
import torch
from torch.nn import functional as F
from torch.nn.attention.bias import causal_lower_right

from attention.runtime import AttentionRuntime


def tensors(nq=9, nk=11, qheads=4, kvheads=4, dtype=torch.float64):
    gen = torch.Generator().manual_seed(123)
    return [torch.randn(b, h, n, d, generator=gen, dtype=dtype)
            for b,h,n,d in ((2,qheads,nq,8),(2,kvheads,nk,8),(2,kvheads,nk,5))]


def both(q,k,v,**options):
    with torch.inference_mode(), AttentionRuntime('math') as ref:
        gold = F.scaled_dot_product_attention(q,k,v,**options)
    with torch.inference_mode(), AttentionRuntime('tiled', q_tile=3, k_tile=4) as runtime:
        actual = F.scaled_dot_product_attention(q,k,v,**options)
    ref.require_calls()
    runtime.require_calls()
    tol = {torch.float64: 1e-12, torch.float32: 3e-6,
           torch.bfloat16: 9e-3, torch.float16: 1e-3}[q.dtype]
    torch.testing.assert_close(actual,gold, rtol=tol, atol=tol)
    row = runtime.trace[0]
    assert row['max_score_tile_elements'] <= q.shape[0]*q.shape[1]*3*4
    assert list(actual.shape) == [q.shape[0], q.shape[1], q.shape[2], v.shape[3]]
    return row, actual


@pytest.mark.parametrize('dtype', [torch.float64, torch.float32, torch.float16, torch.bfloat16])
def test_gqa_and_ragged_tiles(dtype):
    q,k,v=tensors(qheads=6,kvheads=2,dtype=dtype)
    row,_=both(q,k,v,enable_gqa=True,scale=0.25)
    assert row['visited_tiles']==9 and row['skipped_tiles']==0


def test_causal_triangle_is_actually_skipped():
    row,_=both(*tensors(13,13),is_causal=True)
    assert row['skipped_tiles'] > 0
    assert row['visited_tiles'] + row['skipped_tiles'] == 5*4
    assert row['max_score_tile_elements'] < row['conceptual_score_elements']


def test_upper_left_rectangular_and_cached_single_query_have_distinct_semantics():
    q,k,v=tensors(1,11)
    _, causal=both(q,k,v,is_causal=True)
    torch.testing.assert_close(causal, v[:,:,:1])
    _, cached=both(q,k,v)
    assert not torch.allclose(causal,cached)


@pytest.mark.parametrize("nq,nk", [(4,11), (9,5)])
def test_cached_symbolic_lower_right_bias(nq,nk):
    row,_=both(*tensors(nq,nk), attn_mask=causal_lower_right(nq,nk))
    assert row['causal_offset'] == nk-nq


def test_explicit_prefix_padding_and_fully_masked_rows():
    q,k,v=tensors()
    # A freely attending prefix, then shifted causal continuation and padding.
    i=torch.arange(q.shape[2])[:,None]
    j=torch.arange(k.shape[2])[None,:]
    mask=(j < 3) | (j <= i+2)
    mask=mask.expand(2,1,-1,-1).clone()
    mask[1,:,:,9:]=False
    mask[:,:,4,:]=False
    row,x=both(q,k,v,attn_mask=mask)
    assert row['mask']=='boolean' and (x[:,:,4]==0).all()
    bias=torch.zeros_like(mask,dtype=torch.float64).masked_fill(~mask,-torch.inf)
    bias[:,:,:,0]=0.25
    both(q,k,v,attn_mask=bias,scale=-0.5)


def test_masked_first_tile_then_finite_mass_and_noncontiguous():
    q,k,v=tensors(6,9)
    q=q.transpose(2,3).contiguous().transpose(2,3)
    k=k.transpose(2,3).contiguous().transpose(2,3)
    mask=torch.zeros(1,1,1,9,dtype=torch.bool)
    mask[...,6:]=True
    both(q,k,v,attn_mask=mask,scale=0.0)


def test_gradients_dropout_and_bypass_fail_closed():
    q,k,v=tensors()
    with AttentionRuntime('tiled') as runtime, pytest.raises(NotImplementedError,match="inference"):
        F.scaled_dot_product_attention(q.requires_grad_(True),k,v)
    with pytest.raises(RuntimeError):
        runtime.require_calls()
    with AttentionRuntime('tiled'), pytest.raises(NotImplementedError,match="dropout"):
        F.scaled_dot_product_attention(q.detach(),k,v,dropout_p=0.3)
    with pytest.raises(RuntimeError):
        AttentionRuntime().require_calls()


def test_stock_transformer_reaches_sdpa_without_model_rewrite():
    torch.manual_seed(42)
    model=torch.nn.TransformerEncoderLayer(24,4,48,dropout=0,batch_first=True).eval()
    x=torch.randn(2,11,24)
    mask=torch.ones(11,11,dtype=torch.bool).triu(1)
    old=torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        outputs=[]
        for name in ('native','math','tiled'):
            with torch.inference_mode(), AttentionRuntime(name,q_tile=3,k_tile=4) as rt:
                outputs.append(model(x,src_mask=mask,is_causal=True))
            rt.require_calls()
            assert rt.calls==1
        torch.testing.assert_close(outputs[0],outputs[2],rtol=3e-6,atol=3e-6)
        torch.testing.assert_close(outputs[1],outputs[2],rtol=3e-6,atol=3e-6)
    finally:
        torch.backends.mha.set_fastpath_enabled(old)

def test_autocast_cannot_silently_change_output_precision():
    q,k,v=tensors(dtype=torch.float32)
    with torch.autocast("cpu", dtype=torch.bfloat16), AttentionRuntime("tiled"), pytest.raises(NotImplementedError,match="autocast"):
        F.scaled_dot_product_attention(q,k,v)
