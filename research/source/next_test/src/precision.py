"""Compare current and two-part Q1.15 tile multiplication in Qwen 3B."""
from __future__ import annotations
import hashlib
import json
import math
import os
import resource
import time
from pathlib import Path

import numpy as np

PROMPTS = [
    "Reply with only the number: what is two plus two?",
    "Complete with only the next number: 2, 4, 6, 8,",
    "Reply with one word: what is the opposite of cold?",
    "Reply with only the capital city of France.",
    "Reply with only the result of this Python expression: 7 * 6",
]


def _hash(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def _relative(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-30))


def _scale(x):
    maximum = float(np.max(np.abs(x)))
    return 2.0 ** math.ceil(math.log2(maximum * 32768 / 32767)) if maximum else 1.0


def _q15(x, scale):
    q = np.rint(np.asarray(x, np.float32) * (32768.0 / scale))
    if q.max(initial=0) > 32767 or q.min(initial=0) < -32768:
        raise ValueError("Q1.15 input exceeded its selected scale")
    return np.ascontiguousarray(q.astype(np.int16).reshape(-1))


def _split_q15(x):
    x = np.asarray(x, np.float32)
    scale = _scale(x)
    hi = _q15(x, scale)
    reconstructed = hi.astype(np.float32).reshape(x.shape) * (scale / 32768.0)
    lo = np.rint((x - reconstructed) * (32768.0 * 32768.0 / scale))
    if lo.max(initial=0) > 32767 or lo.min(initial=0) < -32768:
        raise ValueError("Residual Q1.15 encoding exceeded range")
    return hi, np.ascontiguousarray(lo.astype(np.int16).reshape(-1)), scale


def _oracle(a, b):
    product = a.astype(np.int64) * b.astype(np.int64)
    rounded = np.sign(product) * ((np.abs(product) + 16384) // 32768)
    return np.clip(rounded, -32768, 32767).astype(np.int16)


def _verified_mul(tile_mul, a, b, counters):
    expected = _oracle(a, b)
    actual = np.asarray(tile_mul(a, b))
    if actual.dtype != np.int16 or actual.shape != expected.shape or not np.array_equal(actual, expected):
        raise RuntimeError("Simulated tile disagreed with the independent integer multiplier")
    counters["tile_qmul_values"] += int(a.size)
    counters["tile_qmul_batches"] += 1
    return actual


def _block_q15_product(tile_mul, a, b, counters, block=256):
    """One tile multiply per value, with independent power-of-two scales per block."""
    a=np.asarray(a,np.float32); b=np.asarray(b,np.float32)
    if a.shape!=b.shape or a.shape[-1] % block:
        raise ValueError("Block-scaled operands require matching, divisible last dimensions")
    blocks_a=a.reshape(-1,a.shape[-1]//block,block)
    blocks_b=b.reshape(-1,b.shape[-1]//block,block)
    max_a=np.max(np.abs(blocks_a),axis=-1,keepdims=True)
    max_b=np.max(np.abs(blocks_b),axis=-1,keepdims=True)
    scale_a=np.where(max_a>0,2.0**np.ceil(np.log2(max_a*32768/32767)),1.0).astype(np.float32)
    scale_b=np.where(max_b>0,2.0**np.ceil(np.log2(max_b*32768/32767)),1.0).astype(np.float32)
    qa=np.rint(blocks_a*(32768.0/scale_a)).astype(np.int16)
    qb=np.rint(blocks_b*(32768.0/scale_b)).astype(np.int16)
    qz=_verified_mul(tile_mul,np.ascontiguousarray(qa.reshape(-1)),
                     np.ascontiguousarray(qb.reshape(-1)),counters)
    restored=qz.astype(np.float32).reshape(qa.shape)*(scale_a*scale_b/32768.0)
    return restored.reshape(a.shape)


def run_precision(model_dir, tile_mul, out, steps=2):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    torch.manual_seed(1)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager", low_cpu_mem_usage=True,
    ).eval()
    parameter_count = sum(p.numel() for p in model.parameters())
    if model.config.model_type != "qwen2" or model.config.num_hidden_layers != 36 or parameter_count != 3_085_938_688:
        raise ValueError(f"Unexpected 3B checkpoint: {parameter_count}")
    mlp = model.model.layers[0].mlp
    original = mlp.forward
    state = {"mode":"native", "trace":[], "counters":None}

    def replacement(x):
        gate = mlp.act_fn(mlp.gate_proj(x))
        up = mlp.up_proj(x)
        native = (gate * up).float().numpy()
        if state["mode"] == "q15":
            ga, ua = gate.detach().float().numpy(), up.detach().float().numpy()
            sg, su = _scale(ga), _scale(ua)
            g, u = _q15(ga,sg), _q15(ua,su)
            z = _verified_mul(tile_mul,g,u,state["counters"])
            restored = z.astype(np.float32).reshape(gate.shape) * (sg*su/32768.0)
            operations = 1
        elif state["mode"] in ("block256_q15","block64_q15"):
            block=256 if state["mode"]=="block256_q15" else 64
            restored = _block_q15_product(tile_mul,gate.detach().float().numpy(),
                                          up.detach().float().numpy(),state["counters"],block=block)
            operations = 1
        elif state["mode"] == "dual_q15":
            gh,gl,sg = _split_q15(gate.detach().float().numpy())
            uh,ul,su = _split_q15(up.detach().float().numpy())
            hh = _verified_mul(tile_mul,gh,uh,state["counters"]).astype(np.float32)
            hl = _verified_mul(tile_mul,gh,ul,state["counters"]).astype(np.float32)
            lh = _verified_mul(tile_mul,gl,uh,state["counters"]).astype(np.float32)
            ll = _verified_mul(tile_mul,gl,ul,state["counters"]).astype(np.float32)
            restored = (sg*su*(hh/32768.0 + (hl+lh)/(32768.0**2) + ll/(32768.0**3))).reshape(gate.shape)
            operations = 4
        else:
            raise RuntimeError("Unexpected hooked mode")
        state["trace"].append({"elements":int(native.size),"tile_muls_per_element":operations,
                                "before_down_projection_relative_l2":_relative(restored,native),
                                "restored_sha256":_hash(restored)})
        return mlp.down_proj(torch.from_numpy(restored).to(dtype=gate.dtype))

    prompts=[]
    started=time.monotonic()
    try:
        for prompt_index,prompt in enumerate(PROMPTS):
            ids=tokenizer.apply_chat_template([{"role":"user","content":prompt}],
                                               add_generation_prompt=True,return_tensors="pt")
            teacher=[]; mode_scores={}; mode_reports={}
            candidates=("q15","block256_q15","block64_q15","dual_q15")
            for mode in ("native",*candidates):
                state.update(mode=mode,trace=[],counters={"tile_qmul_values":0,"tile_qmul_batches":0})
                mlp.forward=original if mode=="native" else replacement
                cache=None; current=ids; rows=[]; top=[]
                mode_start=time.monotonic()
                with torch.inference_mode():
                    for step in range(steps):
                        result=model(input_ids=current,past_key_values=cache,use_cache=True)
                        logits=result.logits[0,-1].float().numpy().copy()
                        cache=result.past_key_values; del result
                        if not np.isfinite(logits).all(): raise RuntimeError("Nonfinite logits")
                        rows.append(logits); chosen=int(np.argmax(logits)); top.append(chosen)
                        if mode=="native": teacher.append(chosen)
                        current=torch.tensor([[teacher[step]]],dtype=torch.long)
                matrix=np.stack(rows)
                np.save(out/f"prompt_{prompt_index}_{mode}_logits.npy",matrix,allow_pickle=False)
                mode_scores[mode]=matrix
                mode_reports[mode]={"top1":top,"text":tokenizer.decode(top,skip_special_tokens=True),
                                    "seconds":time.monotonic()-mode_start,"trace":state["trace"],
                                    **state["counters"],"logits_sha256":_hash(matrix)}
                del cache
                print(f"3B precision prompt {prompt_index+1}/{len(PROMPTS)} {mode}: {top}",flush=True)
            def errors(name): return [_relative(a,b) for a,b in zip(mode_scores[name],mode_scores["native"])]
            prompts.append({"prompt":prompt,"prompt_ids":ids[0].tolist(),"teacher":teacher,
                            "runs":mode_reports,
                            "relative_l2":{name:errors(name) for name in candidates},
                            "top1_match":{name:mode_reports[name]["top1"]==teacher
                                          for name in candidates}})
    finally:
        mlp.forward=original
    aggregate={}
    for name in ("q15","block256_q15","block64_q15","dual_q15"):
        values=[v for p in prompts for v in p["relative_l2"][name]]
        aggregate[name]={"mean_relative_l2":float(np.mean(values)),"max_relative_l2":max(values),
                         "all_top1_match":all(p["top1_match"][name] for p in prompts),
                         "score_vectors":len(values),
                         "tile_qmul_values":sum(p["runs"][name]["tile_qmul_values"] for p in prompts)}
    winner=min(aggregate,key=lambda name:(not aggregate[name]["all_top1_match"],aggregate[name]["mean_relative_l2"]))
    report={"completed":True,"model":"Qwen2.5-Coder-3B-Instruct","revision":"488639f1ff808d1d3d0ba301aef8c11461451ec5",
            "parameter_count":parameter_count,"operator":"layer 0 SwiGLU elementwise multiplication",
            "prompts":prompts,"aggregate":aggregate,"recommended_for_35b":winner,
            "selection_rule":"all top-1 tokens match, then lowest mean full-logit relative L2",
            "target_relative_l2":1e-3,"total_seconds":time.monotonic()-started,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "torch":torch.__version__,"transformers":transformers.__version__}
    (out/"precision_report.json").write_text(json.dumps(report,indent=2))
    return report
