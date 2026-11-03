"""Linux/T4 benchmark for a locally supplied, single-file 7B-class GGUF.

Run: python gguf_baseline.py --model your.gguf --out results/gguf.json
Each mode loads the same file in a fresh process. CUDA modes require a recent
CUDA-enabled llama-cpp-python build and nvidia-smi per-process memory support.
The timer excludes model loading from TTFT. Decode measures tokens after the
first. This is fixed-length greedy evaluation, including tokens after EOS.
"""
import argparse
import csv
from contextlib import closing
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import time


PROMPT = "Explain in two sentences why leaves change color in autumn."
MODES = ("cpu", "partial", "full")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def worker(args):
    import llama_cpp as lc

    gpu = args.worker != "cpu"
    layers = {"cpu": 0, "partial": args.partial_layers, "full": -1}[args.worker]
    supported = inspect.signature(lc.Llama).parameters
    for option in ("op_offload", "offload_kqv", "type_k", "type_v", "n_ubatch"):
        if option not in supported:
            raise RuntimeError(f"Binding lacks explicit {option}; use a compatible llama-cpp-python build.")
    start = time.perf_counter()
    # GGML_TYPE_F16 = 1 in the GGML ABI; set it explicitly for both K and V.
    with closing(lc.Llama(model_path=str(args.model), n_gpu_layers=layers, offload_kqv=gpu,
                  op_offload=gpu, type_k=1, type_v=1, seed=37, n_ctx=args.ctx,
                  n_batch=args.batch, n_ubatch=args.batch, n_threads=args.threads,
                  n_threads_batch=args.threads, flash_attn=False, use_mmap=True,
                  use_mlock=False, verbose=True)) as llm:
        if gpu and not lc.llama_supports_gpu_offload():
            raise RuntimeError("Installed llama.cpp backend does not support GPU offload.")
        load_s = time.perf_counter() - start
        params = int(lc.llama_model_n_params(llm.model))
        if not 6_000_000_000 <= params < 8_000_000_000:
            raise ValueError(f"Expected a 7B-class model (6B <= parameters < 8B); got {params}.")
        ids = list(llm.tokenize(args.prompt.encode(), add_bos=True, special=False))
        if not ids or len(ids) + args.tokens > args.ctx:
            raise ValueError("Prompt and generated tokens must fit the context.")
        started = time.perf_counter()
        llm.eval(ids)
        first = int(llm.sample(temp=0.0, repeat_penalty=1.0))
        generated = [first]
        first_at = time.perf_counter()
        for _ in range(args.tokens - 1):
            llm.eval([generated[-1]])
            generated.append(int(llm.sample(temp=0.0, repeat_penalty=1.0)))
        ended = time.perf_counter()
        result = {
            "llama_cpp_python_version": lc.__version__, "parameters": params,
            "architecture": llm.metadata.get("general.architecture"),
            "quant_file_type": llm.metadata.get("general.file_type"),
            "load_s": load_s, "prompt_token_ids": ids, "generated_token_ids": generated,
            "generated_text": llm.detokenize(generated).decode(errors="replace"),
            "ttft_s_after_tokenization": first_at - started,
            "decode_tokens_per_s_after_first": (len(generated) - 1) / (ended - first_at),
            "inference_s": ended - started,
        }
    result["process_peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps(result, allow_nan=False))


def cuda_placement(log, mode, requested, peak_mib):
    counts = re.findall(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers to GPU", log, re.I)
    off, total = map(int, counts[-1]) if counts else (0, None)
    buffers = [float(x) for x in re.findall(
        r"\bCUDA\d+\s+model buffer size\s*=\s*([\d.]+)\s*MiB", log, re.I)]
    if mode == "cpu":
        if off or sum(buffers) or (peak_mib is not None and peak_mib > 0):
            raise ValueError("GPU allocation/offload observed in CPU control")
    elif (not total or not sum(buffers) or peak_mib is None or peak_mib <= 0
          or (mode == "partial" and not (off == requested and off < total))
          or (mode == "full" and off != total)):
        raise ValueError(f"Unverified {mode} placement: {off}/{total} layers, "
                         f"CUDA model buffers {buffers} MiB, sampled PID peak {peak_mib} MiB")
    return {"offloaded_layers": off, "offloadable_layers": total, "cuda_model_buffers_mib": buffers}


def nvidia(*args):
    result = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=5)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "nvidia-smi failed")
    return result.stdout.strip()


def pid_memory(text, pids):
    total = 0
    for row in csv.reader(io.StringIO(text)):
        if not row:
            continue
        if int(row[0]) in pids:
            total += int(row[1].strip())  # fail explicitly on unsupported [N/A]
    return total


def pid_aliases(pid):
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return {pid}
    match = re.search(r"^NSpid:\s*(.*)$", status, re.M)
    return {pid, *(int(s) for s in match[1].split())} if match else {pid}


def run_mode(args, mode, logdir):
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", mode,
               "--model", str(args.model), "--partial-layers", str(args.partial_layers),
               "--tokens", str(args.tokens), "--ctx", str(args.ctx), "--threads", str(args.threads),
               "--batch", str(args.batch), "--prompt", args.prompt]
    # Restrict GPU-enabled workers to one already-visible device, CPU to none.
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "" if mode == "cpu" else device}
    log = logdir / f"{mode}.log"
    out = {"mode": mode, "log": str(log), "status": "failed"}
    peak, rss_peak, samples, monitor_error = None, None, 0, None
    with tempfile.TemporaryFile(mode="w+") as stdout, log.open("w") as stderr:
        proc = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr)
        start = time.monotonic()
        try:
            pids = pid_aliases(proc.pid)
            while proc.poll() is None:
                try:
                    status = Path(f"/proc/{proc.pid}/status").read_text()
                    found = re.search(r"^VmHWM:\s*(\d+) kB$", status, re.M)
                    if found:
                        rss_peak = max(rss_peak or 0, int(found[1]) / 1024)
                except FileNotFoundError:
                    pass
                if monitor_error is None:
                    try:
                        used = pid_memory(nvidia("--query-compute-apps=pid,used_gpu_memory",
                                                 "--format=csv,noheader,nounits"), pids)
                        samples += 1
                        peak = max(peak or 0, used)
                    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                        monitor_error = str(exc)
                if time.monotonic() - start > args.timeout:
                    proc.kill()
                    out["error"] = "Mode timeout"
                    break
                time.sleep(args.poll_ms / 1000)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        out.update(pid_vram_sampled_peak_mib=peak, sampled_host_peak_rss_mib=rss_peak, vram_polls=samples,
                   vram_monitor_error=monitor_error, returncode=proc.returncode)
        if proc.returncode:
            stderr.flush()
            out.setdefault("error", log.read_text(errors="replace")[-1200:])
            return out
        stdout.seek(0)
        try:
            result = json.loads(stdout.read().strip().splitlines()[-1])
            out.update(result)
            if monitor_error and mode != "cpu":
                raise ValueError(f"Incomplete GPU telemetry: {monitor_error}")
            out.update(cuda_placement(log.read_text(errors="replace"), mode, args.partial_layers, peak))
            out["status"] = "ok"
        except (ValueError, IndexError) as exc:
            out["error"] = str(exc)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("gguf_baseline.json"))
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--partial-layers", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--poll-ms", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.ctx, args.batch, args.threads, args.partial_layers, args.poll_ms, args.timeout) < 1:
        parser.error("Sizes, threads, partial layers, timeout and polling interval must be positive.")
    if args.tokens < 2 or args.ctx < args.tokens or args.batch > args.ctx:
        parser.error("Need >=2 output tokens, and batch/output count <= context.")
    if args.worker:
        worker(args)
        return
    args.model = args.model.resolve(strict=True)
    if re.search(r"-\d{5}-of-\d{5}\.gguf$", args.model.name, re.I):
        parser.error("Provide a single-file GGUF; hashing only one shard would be insufficient.")
    signature = args.model.stat()
    with args.model.open("rb") as f:
        if f.read(4) != b"GGUF":
            parser.error("Model is not a GGUF")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    logdir = args.out.parent / f"{args.out.stem}_logs"
    logdir.mkdir(exist_ok=True)
    try:
        hardware = nvidia("--query-gpu=index,uuid,name,memory.total,driver_version", "--format=csv")
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        hardware = str(exc)
    report = {
        "experiment": "Existing llama.cpp GGUF CPU/partial/full baseline",
        "file": str(args.model), "file_bytes": signature.st_size, "sha256": digest(args.model),
        "gpu_inventory": hardware, "prompt": args.prompt, "tokens": args.tokens, "ctx": args.ctx,
        "batch": args.batch, "threads": args.threads, "seed": 37, "kv_dtype": "F16", "greedy": True,
        "partial_layers": args.partial_layers, "poll_ms_requested": args.poll_ms,
        "measurement": "Per-PID VRAM sampled across model load and generation, actual interval "
                       "includes nvidia-smi overhead. Samples can miss transient peaks. Linux peak "
                       "RSS includes resident mapped pages. Hashing reads the file before all modes; "
                       "load time does not represent a cold disk cache. All-layer offload can retain "
                       "host tensors. Token count is fixed even if EOS occurs.",
        "modes": [], "complete": False,
    }
    def save():
        temporary = args.out.with_suffix(args.out.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.out)
    save()
    for mode in args.modes:
        row = run_mode(args, mode, logdir)
        report["modes"].append(row)
        save()
        print(mode, row["status"], flush=True)
    ready = [r for r in report["modes"] if r["status"] == "ok"]
    cpu = next((r for r in ready if r["mode"] == "cpu"), None)
    if ready:
        report["common_prompt_tokens"] = all(r["prompt_token_ids"] == ready[0]["prompt_token_ids"]
                                             for r in ready)
    if cpu:
        for row in ready:
            row["same_greedy_tokens_as_cpu"] = row["generated_token_ids"] == cpu["generated_token_ids"]
    end = args.model.stat()
    report["file_unchanged"] = ((signature.st_dev, signature.st_ino, signature.st_size, signature.st_mtime_ns)
                               == (end.st_dev, end.st_ino, end.st_size, end.st_mtime_ns))
    report["complete"] = True
    report["passed"] = (len(ready) == len(args.modes) and report.get("common_prompt_tokens")
                        and report["file_unchanged"])
    save()
    print(f"Report: {args.out}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
