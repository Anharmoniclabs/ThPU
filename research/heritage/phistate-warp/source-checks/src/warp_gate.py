"""Compare complete FP32 optimizer updates on matched batches and frozen start state."""
import copy
import random
import statistics
import time

import numpy as np
import torch
from moe_model import MoEConfig, PhiStateMoELM
from warp_update import update


def restore(parent, device):
    model = PhiStateMoELM(MoEConfig(**parent["config"]))
    model.load_state_dict(parent["state_dict"], strict=True)
    model.to(device)
    args = parent["train_args"]
    opt = torch.optim.Adafactor(model.parameters(), lr=args["lr"],
                                weight_decay=args["weight_decay"], foreach=False)
    opt.load_state_dict(copy.deepcopy(parent["optimizer_state"]))
    return model, opt


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def parity_and_timing(parent, get_batches, device, repeats=7):
    arms = {k: restore(parent, device) for k in ("native", "warp")}
    old = {n:p.detach().cpu().clone() for n,p in arms["native"][0].named_parameters()}
    sample = get_batches(0)
    a,b = [update(*arms[k], sample, k, probe=True, clip=parent["train_args"]["clip"])
           for k in arms]
    if a[2].keys() != b[2].keys():
        raise ValueError("Active-gradient parameter sets differ")
    def compare(pairs, atol, rtol):
        diff, sq, base = 0., 0., 0.
        for name, x, y in pairs:
            delta = (x - y).double()
            if not torch.allclose(x,y,atol=atol,rtol=rtol):
                raise ValueError(f"Parity failed for {name}: max abs {float(delta.abs().max())}")
            diff = max(diff,float(delta.abs().max()))
            sq += float(delta.square().sum())
            base += float(x.double().square().sum())
        return {"max_abs":diff, "relative_l2":(sq / max(base,1e-30))**.5}
    logits = compare(((str(i),x,y) for i,(x,y) in enumerate(zip(a[1],b[1]))),5e-4,1e-4)
    grads = compare(((n,a[2][n],b[2][n]) for n in a[2]),1e-5,1e-3)
    weights = [dict(arm[0].named_parameters()) for arm in arms.values()]
    deltas = compare(((n,weights[0][n].detach().cpu()-p,weights[1][n].detach().cpu()-p)
                      for n,p in old.items()),2e-6,5e-3)
    if abs(a[0]-b[0]) > 5e-5 or grads["relative_l2"] > 1e-3 or deltas["relative_l2"] > 2e-3:
        raise RuntimeError("Failed full-update objective, gradient, or parameter-delta gate")
    del old, a, b, weights
    raw = []
    for i in range(2+repeats):
        batches=get_batches(i+1)
        order=list(arms); random.Random(8301+i).shuffle(order)
        for name in order:
            synchronize(device); start=time.perf_counter()
            update(*arms[name], batches, name, clip=parent["train_args"]["clip"])
            synchronize(device); ms=(time.perf_counter()-start)*1000
            if i>=2:
                raw.append(dict(round=i-2,backend=name,ms=ms,
                                input_tokens=sum(x.numel() for x,_ in batches),
                                supervised_tokens=sum(int((y!=-100).sum()) for _,y in batches)))
    totals={}
    for name in arms:
        rows=[r for r in raw if r["backend"]==name]
        times=[r["ms"] for r in rows]
        totals[name]={"median_ms":statistics.median(times),"p90_ms":float(np.quantile(times,.9)),
                      "input_tokens_per_s":1000*sum(r["input_tokens"] for r in rows)/sum(times),
                      "supervised_tokens_per_s":1000*sum(r["supervised_tokens"] for r in rows)/sum(times)}
    gain=totals["warp"]["input_tokens_per_s"]/totals["native"]["input_tokens_per_s"]
    return {"parity_pass":True, "logits":logits, "gradients":grads, "deltas":deltas,
            "device":str(device), "raw":raw, "summary":totals,
            "throughput_ratio":gain,"speed_gate_10pct":gain>=1.10,
            "scope":"synchronized full update including kernel preparation, backward, clipping and optimizer; batches resident"}
