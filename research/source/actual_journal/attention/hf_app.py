"""Matched causal attention on stock HF Qwen2. Separate from the GGUF experiment.

GPU: python attention/hf_app.py --out reports/hf.json --budgets-mib 0 8192
Requires a CUDA PyTorch, transformers==4.57.6, accelerate, bitsandbytes and
huggingface_hub. Downloads official safetensors once for on-load NF4 conversion.
Offline integration check: python attention/hf_app.py --tiny-cpu --out reports/tiny.json
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm_run import atomic_json, reserved_device

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
REV = "916b56a44061fd5cd7d6a8fb632557ed4f724f60"
MODES = ("math", "native", "tiled")
TEXT = ("A notebook lists the street temperatures for three afternoons. On Monday the value "
        "was 24 degrees, on Tuesday it was 21, and on Wednesday it was 27. The observer "
        "checked the sensor against a second thermometer after each measurement. ")
SEED = 37


def fixture(args, tmp):
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    if args.tiny_cpu:
        torch.manual_seed(SEED)
        snapshot = tmp / "tiny-weights"
        config = Qwen2Config(vocab_size=257, hidden_size=64, num_hidden_layers=2,
                             intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=args.tokens, attention_dropout=0)
        Qwen2ForCausalLM(config).save_pretrained(snapshot)
        tokens = np.random.default_rng(SEED).integers(0, config.vocab_size, args.tokens).tolist()
    else:
        from huggingface_hub import snapshot_download
        snapshot = Path(snapshot_download(MODEL, revision=REV, allow_patterns=[
            "*.json", "*.safetensors", "tokenizer*", "merges.txt", "vocab.*", "*.model"]))
        if snapshot.name != REV:
            raise RuntimeError(f"unexpected resolved snapshot: {snapshot}")
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
        unit = tokenizer.encode(TEXT, add_special_tokens=False)
        tokens = (unit * ((args.tokens // len(unit)) + 1))[:args.tokens]
    token_file = tmp / "tokens.npy"
    np.save(token_file, np.array(tokens, dtype=np.int64), allow_pickle=False)
    return snapshot, token_file


def state_digest(torch, model):
    """Hash actual loaded parameters, including serialized bitsandbytes quant states."""
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if not value.is_contiguous():
            raise RuntimeError(f"cannot digest non-contiguous state without extra device allocation: {name}")
        h.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        raw = value.detach().reshape(-1).view(torch.uint8)
        for block in raw.split(4 << 20):
            h.update(block.cpu().numpy().tobytes())
    return h.hexdigest()


def snapshot_cuda(torch):
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "whole_device_used_snapshot_bytes": total-free, "total_bytes": total}


def worker(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from attention.runtime import AttentionRuntime

    device = "cpu" if args.tiny_cpu else "cuda:0"
    row = {"status": "failed", "phase": "preflight", "mode": args.mode, "device": device,
           "torch": str(torch.__version__), "transformers": transformers.__version__}
    runtime = None
    try:
        if transformers.__version__ != "4.57.6":
            raise RuntimeError("this benchmark requires transformers==4.57.6")
        torch.manual_seed(SEED)
        torch.set_num_threads(1)
        kwargs = {}
        if not args.tiny_cpu:
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("one visible CUDA device required")
            import bitsandbytes as bnb
            props = torch.cuda.get_device_properties(0)
            row.update(cuda_uuid=str(props.uuid), gpu=props.name, cuda_runtime=torch.version.cuda,
                       bitsandbytes=importlib.metadata.version("bitsandbytes"))
            kwargs.update(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True))
            torch.cuda.reset_peak_memory_stats()
            row["initialized"] = snapshot_cuda(torch)
        row["phase"] = "model_load"
        t0 = time.monotonic()
        model = AutoModelForCausalLM.from_pretrained(
            args.snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            attn_implementation="sdpa", dtype=torch.float32 if args.tiny_cpu else torch.float16, **kwargs).eval()
        if (model.config.model_type != "qwen2" or model.config._attn_implementation != "sdpa"
                or any(p.device != torch.device(device) for p in model.parameters())):
            raise RuntimeError("model architecture, attention path, or parameter placement mismatch")
        if not args.tiny_cpu:
            quantized = [m for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)]
            if not quantized or any(m.weight.quant_state.quant_type != "nf4" for m in quantized):
                raise RuntimeError("expected actual NF4-quantized CUDA layers")
            row["nf4_linear_layers"] = len(quantized)
            row["model_load"] = snapshot_cuda(torch)
        row["load_seconds"] = time.monotonic() - t0
        row["phase"] = "verify_quantized_state"
        row["state_sha256"] = state_digest(torch, model)
        ids = np.load(args.token_file, allow_pickle=False)
        row["input_sha256"] = hashlib.sha256(ids.tobytes()).hexdigest()
        positions = np.unique(np.linspace(0, len(ids)-2, 24, dtype=np.int64))
        indices = torch.as_tensor(positions, device=device)
        tokens = torch.tensor(ids, device=device)[None]
        # Standard tokenizer-style mask for this unpadded single sequence.
        padding_mask = torch.ones_like(tokens)
        runtime = AttentionRuntime(args.mode, q_tile=args.q_tile, k_tile=args.k_tile)
        if not args.tiny_cpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        row["phase"] = "forward"
        t0 = time.monotonic()
        with torch.inference_mode(), runtime:
            out = model(input_ids=tokens, attention_mask=padding_mask, use_cache=False,
                        logits_to_keep=indices).logits
        if not args.tiny_cpu:
            row["forward"] = snapshot_cuda(torch)
        row["forward_seconds"] = time.monotonic()-t0
        runtime.require_calls()
        if (runtime.calls != model.config.num_hidden_layers or
                any(not r["is_causal"] or r["device"] != device or r["q"][2] != len(ids)
                    for r in runtime.trace)):
            raise RuntimeError("expected one captured full causal prefill SDPA call per decoder layer")
        row["phase"] = "output_check"
        result = out[0].float().cpu().detach().numpy()
        if result.shape != (len(positions), model.config.vocab_size) or not np.isfinite(result).all():
            raise ArithmeticError("logits shape or finite check failed")
        target = ids[positions+1]
        np.savez(args.logits, logits=result, positions=positions, next_ids=target)
        row.update(status="completed", phase="complete", dtype=str(next(model.parameters()).dtype),
                   positions=positions.tolist(), teacher_next_ids=target.tolist(),
                   top_ids=result.argmax(axis=1).tolist())
    except Exception as exc:
        row.update(error=repr(exc))
        if isinstance(exc, torch.OutOfMemoryError):
            row["status"] = "out_of_memory"
        if not args.tiny_cpu and torch.cuda.is_available():
            row["at_failure"] = snapshot_cuda(torch)
    if runtime is not None:
        row["interception"] = runtime.summary()
    atomic_json(args.record, row)
    return 0 if row["status"] == "completed" else 10


def parity(output, ref, gates):
    with np.load(output) as a, np.load(ref) as b:
        if not all(np.array_equal(a[key], b[key]) for key in ("positions","next_ids")):
            raise ValueError("mismatched teacher-forced inputs")
        x, y, ids = a["logits"].astype(float), b["logits"].astype(float), a["next_ids"]
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("invalid candidate/reference logits")
    def losses(v):
        giants = v.max(axis=1)
        return giants + np.log(np.exp(v - giants[:, None]).sum(axis=1)) - v[np.arange(len(v)), ids]
    d = x-y
    lx, ly = losses(x), losses(y)
    out = {"relative_logits_l2": float(np.linalg.norm(d) / np.linalg.norm(y)),
           "max_abs_logits": float(np.max(np.abs(d))),
           "mean_abs_teacher_nll_delta_nats": float(np.abs(lx-ly).mean()),
           "mean_teacher_nll_nats": float(lx.mean()), "reference_mean_teacher_nll_nats": float(ly.mean()),
           "argmax_agreement": float((x.argmax(1)==y.argmax(1)).mean())}
    out["pass"] = (out["relative_logits_l2"] <= gates["max_relative_l2"]
                   and out["mean_abs_teacher_nll_delta_nats"] <= gates["max_mean_nll_delta_nats"]
                   and out["argmax_agreement"] >= gates["min_argmax_agreement"])
    return out


def experiment(args):
    if args.tokens is None:
        args.tokens = 55 if args.tiny_cpu else 1024
    budgets = ([0] if args.tiny_cpu else args.budgets_mib)
    if not 8 <= args.tokens <= 8192 or not budgets or budgets[0] != 0 or any(v < 0 for v in budgets):
        raise ValueError("use 8..8192 tokens; start with native capacity (budget 0)")
    if len(set(budgets)) != len(budgets) or min(args.q_tile, args.k_tile, args.timeout) < 1:
        raise ValueError("require unique budgets and positive tiles and timeout")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    gates = {"max_relative_l2": 2e-5 if args.tiny_cpu else .015,
             "max_mean_nll_delta_nats": 2e-5 if args.tiny_cpu else .075,
             "min_argmax_agreement": 1.0 if args.tiny_cpu else .9}
    report = {"model": "random tiny Qwen2" if args.tiny_cpu else MODEL,
              "revision": None if args.tiny_cpu else REV, "tokens": args.tokens,
              "quality_thresholds": gates, "budgets": [], "verified": False,
              "scope": "teacher-forced, single prefill, sampled positions; no KV cache, generation, or GGUF comparison"}
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
    env["CUDA_VISIBLE_DEVICES"] = "" if args.tiny_cpu else (
        args.gpu if args.gpu is not None else os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    with tempfile.TemporaryDirectory(prefix="thpu-hf-app-") as tmp:
        tmp = Path(tmp)
        try:
            if not args.tiny_cpu:
                # No checkpoint download or CUDA context in the orchestrator until the GPU
                # preflight passes in a disposable subprocess.
                preflight = subprocess.run([sys.executable, "-c",
                    "import torch,sys\n"
                    "if not torch.cuda.is_available() or torch.cuda.device_count()!=1:\n"
                    "    sys.exit('one visible CUDA device required')\n"
                    "import transformers,bitsandbytes,accelerate\n"
                    "if transformers.__version__!='4.57.6': sys.exit('requires transformers==4.57.6')"],
                    env=env, capture_output=True, text=True, timeout=60)
                if preflight.returncode:
                    raise RuntimeError("CUDA/Transformers/NF4 preflight failed: " + preflight.stderr[-1200:])
            snapshot, token_file = fixture(args, tmp)
            reference, reference_row = None, None
            for budget in budgets:
                group = {"budget_mib": budget, "rows": []}
                report["budgets"].append(group)
                try:
                    with reserved_device(budget, env) as (keeper, cert):
                        group["reservation"] = cert
                        for mode in MODES:
                            if keeper is not None and keeper.poll() is not None:
                                raise RuntimeError("reservation ended before worker")
                            key = f"{budget}-{mode}"
                            record, logits = tmp/f"{key}.json", tmp/f"{key}.npz"
                            command = [sys.executable, str(Path(__file__).resolve()), "--mode", mode,
                                       "--snapshot", str(snapshot), "--token-file", str(token_file),
                                       "--q-tile", str(args.q_tile), "--k-tile", str(args.k_tile),
                                       "--record", str(record), "--logits", str(logits)]
                            if args.tiny_cpu:
                                command.append("--tiny-cpu")
                            try:
                                child = subprocess.run(command, env=env, capture_output=True, text=True,
                                                       timeout=args.timeout)
                                row = json.loads(record.read_text()) if record.is_file() else {
                                    "mode": mode, "status": "worker_error", "error": child.stderr[-1200:]}
                            except subprocess.TimeoutExpired:
                                row = {"mode": mode, "status": "timeout"}
                            if keeper is not None:
                                if keeper.poll() is not None:
                                    raise RuntimeError("reservation ended during worker")
                                uuid = str(row.get("cuda_uuid", "")).lower().replace("gpu-", "").replace("-", "")
                                if row["status"] in ("completed", "out_of_memory") and uuid != cert["cuda_device_uuid"]:
                                    raise RuntimeError("reservation and worker GPU UUIDs differ")
                            group["rows"].append(row)
                            if row["status"] == "completed" and budget == 0 and mode == "math":
                                reference, reference_row = logits, row
                            if reference_row is not None and row.get("phase") in ("complete", "forward"):
                                if any(row.get(k) != reference_row[k] for k in ("input_sha256","state_sha256")):
                                    raise RuntimeError("materialized weights or tokens differ between workers")
                                if row["status"] == "completed":
                                    row["parity"] = parity(logits, reference, gates)
                                    row["forward_time_vs_roomy_math"] = row["forward_seconds"] / reference_row["forward_seconds"]
                            atomic_json(args.out, report)
                except Exception as exc:
                    group["error"] = repr(exc)
                atomic_json(args.out, report)
            checked = lambda r: r["status"] == "completed" and r.get("parity", {}).get("pass") is True
            native_group = report["budgets"][0]
            report["verified"] = (not native_group.get("error") and len(native_group["rows"]) == len(MODES)
                                  and all(checked(r) for r in native_group["rows"]))
            for group in report["budgets"][1:]:
                rows = {r["mode"]: r for r in group["rows"]}
                for other in ("math", "native"):
                    competitor = rows.get(other, {})
                    group["capacity_against_"+other] = bool(
                        report["verified"] and not group.get("error") and checked(rows.get("tiled", {"status":"missing"}))
                        and competitor.get("status") == "out_of_memory" and competitor.get("phase") == "forward"
                        and any(t["status"] == "failed" and "out of memory" in t.get("error","").lower()
                                for t in competitor.get("interception",{}).get("trace",[])))
        except Exception as exc:
            report["error"] = repr(exc)
    atomic_json(args.out, report)
    print(args.out, "native-capacity matched:", report["verified"])
    return 0 if report["verified"] else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("reports/hf_attention.json"))
    p.add_argument("--tiny-cpu", action="store_true", help="offline random CPU integration smoke; no quantization")
    p.add_argument("--tokens", type=int)
    p.add_argument("--budgets-mib", type=int, nargs="+", default=[0, 8192])
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--gpu", help="one CUDA visible device ordinal or UUID")
    p.add_argument("--q-tile", type=int, default=64)
    p.add_argument("--k-tile", type=int, default=128)
    p.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    for key in ("snapshot", "token-file", "logits", "record"):
        p.add_argument("--"+key, type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    return worker(args) if args.mode else experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())
