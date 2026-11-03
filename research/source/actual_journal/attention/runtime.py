"""Trace stock PyTorch SDPA and optionally substitute tiled online softmax in inference.

The tiled path reads every permitted dense attention edge. Only a known causal
triangle permits skipping whole key tiles. A caller-owned explicit mask may
itself be quadratic. Output storage and the original Q/K/V tensors remain live.
"""
import math
from types import FunctionType

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import CausalBias, CausalVariant
from torch.overrides import TorchFunctionMode


def _layout(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa):
    q, k, v = query, key, value
    if any(x.ndim != 4 for x in (q, k, v)):
        raise NotImplementedError("tiled attention expects [batch, heads, sequence, dim]")
    if any(type(x) is not torch.Tensor or x.layout != torch.strided for x in (q, k, v)):
        raise NotImplementedError("tiled attention requires ordinary strided tensors")
    if dropout_p != 0:
        raise NotImplementedError("tiled attention supports dropout_p=0 only")
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)):
        raise NotImplementedError("the tiled runtime supports inference only")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise NotImplementedError(f"unsupported SDPA precision {q.dtype}")
    if q.device.type in ("cpu", "cuda") and torch.is_autocast_enabled(q.device.type):
        target = torch.get_autocast_dtype(q.device.type)
        if q.dtype not in (target, torch.float64):
            raise NotImplementedError("cast Q/K/V to the autocast target dtype before tiled SDPA")
    if (q.device.type not in ("cpu", "cuda") or q.device != k.device or q.device != v.device
            or q.dtype != k.dtype or q.dtype != v.dtype):
        raise NotImplementedError("Q/K/V must share a dtype and CPU/CUDA device")
    batch, heads, nq, dim = q.shape
    nk = k.shape[2]
    if (min(*q.shape, *k.shape, *v.shape) < 1 or q.shape[0] != k.shape[0]
            or q.shape[-1] != k.shape[-1] or k.shape[:3] != v.shape[:3]):
        raise NotImplementedError("incompatible Q/K/V shapes or empty dimensions")
    if heads % k.shape[1] or (heads != k.shape[1] and not (enable_gqa or k.shape[1] == 1)):
        raise NotImplementedError("query heads must match KV heads or be grouped in GQA")
    if scale is not None and (not isinstance(scale, (int, float)) or not math.isfinite(scale)):
        raise NotImplementedError("scale must be a finite real number")
    if is_causal and attn_mask is not None:
        raise NotImplementedError("combine causal and explicit masking into a single mask")
    offset = 0 if is_causal else None
    kind = "causal_upper_left" if is_causal else "none"
    if isinstance(attn_mask, CausalBias):
        if (attn_mask.seq_len_q, attn_mask.seq_len_kv) != (nq, nk):
            raise ValueError("causal bias does not match the Q/K sequence lengths")
        if attn_mask.variant == CausalVariant.LOWER_RIGHT:
            offset, kind = nk - nq, "causal_lower_right"
        elif attn_mask.variant == CausalVariant.UPPER_LEFT:
            offset, kind = 0, "causal_upper_left"
        else:
            raise NotImplementedError("unsupported symbolic PyTorch CausalBias")
        attn_mask = None
    elif attn_mask is not None:
        if type(attn_mask) is not torch.Tensor or attn_mask.device != q.device:
            raise NotImplementedError("explicit masks must be ordinary tensors on the query device")
        if attn_mask.dtype not in (torch.bool, torch.float32, q.dtype):
            raise NotImplementedError("unsupported mask precision")
        if torch.is_grad_enabled() and attn_mask.requires_grad:
            raise NotImplementedError("the tiled runtime supports inference masks only")
        kind = "boolean" if attn_mask.dtype == torch.bool else "additive"
        # Expand a zero-stride view, then read only each tile. Never clone the full mask.
        attn_mask = attn_mask.expand(batch, heads, nq, nk)
    return offset, kind, attn_mask, dim ** -0.5 if scale is None else scale


def _tiled(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, q_tile, k_tile, row):
    offset, kind, mask, factor = _layout(query, key, value, attn_mask, dropout_p,
                                        is_causal, scale, enable_gqa)
    b, h, nq, d = query.shape
    hk, nk, dv = key.shape[1], key.shape[2], value.shape[-1]
    group = h // hk
    acc_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    out = torch.empty((b, h, nq, dv), dtype=query.dtype, device=query.device)
    key_scale = math.sqrt(abs(factor))
    row.update(mask=kind, causal_offset=offset, visited_tiles=0, skipped_tiles=0,
               max_score_tile_elements=0, conceptual_score_elements=b*h*nq*nk)
    with torch.autocast(query.device.type, enabled=False):
        for qs in range(0, nq, q_tile):
            qe = min(qs + q_tile, nq)
            nt = qe - qs
            qpart = query[:, :, qs:qe].to(acc_dtype) * math.copysign(key_scale, factor)
            qpart = qpart.reshape(b, hk, group*nt, d)
            maximum = torch.full((b,h,nt,1), -torch.inf, device=query.device, dtype=acc_dtype)
            total = torch.zeros_like(maximum)
            weighted = torch.zeros((b,h,nt,dv), device=query.device, dtype=acc_dtype)
            for ks in range(0, nk, k_tile):
                ke = min(ks + k_tile, nk)
                if offset is not None and ks >= qe + offset:
                    row["skipped_tiles"] += (nk - ks + k_tile - 1) // k_tile
                    break
                row["visited_tiles"] += 1
                kpart = key[:, :, ks:ke].to(acc_dtype) * key_scale
                scores = (qpart @ kpart.transpose(-2, -1)).reshape(b,h,nt,ke-ks)
                row["max_score_tile_elements"] = max(row["max_score_tile_elements"], scores.numel())
                if offset is not None and ke > qs + offset + 1:
                    qi = torch.arange(qs, qe, device=query.device)[:, None]
                    kj = torch.arange(ks, ke, device=query.device)[None, :]
                    scores.masked_fill_(kj > qi + offset, -torch.inf)
                if mask is not None:
                    tile = mask[..., qs:qe, ks:ke]
                    if mask.dtype == torch.bool:
                        scores.masked_fill_(~tile, -torch.inf)
                    else:
                        scores.add_(tile)
                new_max = torch.maximum(maximum, scores.amax(-1, keepdim=True))
                # Fully masked rows stay at mass zero, as in native SDPA.
                anchor = torch.where(torch.isneginf(new_max), 0.0, new_max)
                decay = (maximum - anchor).exp()
                weights = scores.sub_(anchor).exp_()
                total = total * decay + weights.sum(-1, keepdim=True)
                values = value[:, :, ks:ke].to(acc_dtype)
                increment = (weights.reshape(b,hk,group*nt,ke-ks) @ values).reshape(b,h,nt,dv)
                weighted = weighted * decay + increment
                maximum = new_max
            out[:, :, qs:qe] = weighted / total.masked_fill(total == 0, 1.0)
    return out


class AttentionRuntime(TorchFunctionMode):
    """Intercept Python-callable SDPA only. 'native' leaves dispatch automatic.

    'math' forces the stock SDPA math backend, 'tiled' replaces its evaluation.
    Inspect require_calls() after the workload to verify that it reached SDPA.
    This online-softmax implementation is a reference execution path. It does
    not claim a novel attention algorithm, reduced total model memory, or a
    Green-Gram equivalence.
    Modules that bypass this entry point need a different integration.
    """
    def __init__(self, mode="native", q_tile=32, k_tile=128):
        super().__init__()
        if mode not in ("native", "math", "tiled"):
            raise ValueError("mode must be native, math or tiled")
        if any(type(s) is not int or s < 1 for s in (q_tile, k_tile)):
            raise ValueError("tile sizes must be positive integers")
        self.mode, self.q_tile, self.k_tile = mode, q_tile, k_tile
        self.trace = []
        # Torch pops the mode while it runs an intercepted outer Python op.
        # Preserve stock MHA's exact code, signature and globals except for
        # its inner SDPA binding. Other modules/threads keep their own globals.
        stock = F.multi_head_attention_forward
        self._stock_mha = FunctionType(
            stock.__code__, {**stock.__globals__, "scaled_dot_product_attention": self._sdpa},
            stock.__name__, stock.__defaults__, stock.__closure__,
        )
        self._stock_mha.__kwdefaults__ = stock.__kwdefaults__

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func is F.multi_head_attention_forward:
            return self._stock_mha(*args, **kwargs)
        if func is not F.scaled_dot_product_attention:
            return func(*args, **kwargs)
        return self._sdpa(*args, **kwargs)

    def _sdpa(self, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
              *, scale=None, enable_gqa=False):
        row = {"device": str(query.device), "dtype": str(query.dtype), "q": list(query.shape),
               "k": list(key.shape), "v": list(value.shape), "is_causal": bool(is_causal),
               "enable_gqa": bool(enable_gqa), "dropout_p": dropout_p,
               "status": "started", "supplied_mask": type(attn_mask).__name__ if attn_mask is not None else None}
        self.trace.append(row)
        options = dict(attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
                       scale=scale, enable_gqa=enable_gqa)
        try:
            if self.mode == "tiled":
                output = _tiled(query, key, value, **options,
                                q_tile=self.q_tile, k_tile=self.k_tile, row=row)
            elif self.mode == "math":
                with sdpa_kernel(SDPBackend.MATH):
                    output = F.scaled_dot_product_attention(query, key, value, **options)
            else:
                output = F.scaled_dot_product_attention(query, key, value, **options)
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        row["status"] = "ok"
        return output

    @property
    def calls(self):
        return len(self.trace)

    def require_calls(self):
        if not self.calls or any(r["status"] != "ok" for r in self.trace):
            raise RuntimeError("no completed SDPA path or at least one failed call")

    def summary(self):
        return {"mode": self.mode, "q_tile": self.q_tile, "k_tile": self.k_tile,
                "calls": self.calls, "trace": self.trace}
