"""Paired 7B Q4 GGUF inference with the patched CUDA-dispatched host RoPE operation.

Build the pinned binding under ggml_hook first. Run on one Linux CUDA device:
python llm_run.py --model checkpoint.gguf --out results/llm.json --budgets-mib 0 8192 4096 2048
0 means native capacity. Positive budgets require a separate live CUDA driver
reservation, not a post-run threshold. All comparisons use the same model bytes.
"""

import argparse
from contextlib import closing, contextmanager
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import resource
import selectors
import subprocess
import sys
import tempfile
import time
import uuid

import numpy as np


CONTROLS = ("stock", "native_optimized")
DISABLE_FLAGS = ("GGML_CUDA_DISABLE_GRAPHS", "GGML_CUDA_DISABLE_FUSION")

DEFAULT_SHA = "731ece8d06dc7eda6f6572997feb9ee1258db0784827e642909d9b565641937b"
PROMPTS = [
    ("explanation", "Explain in two sentences why leaves change color in autumn.",
     " As daylight shortens, leaves produce less chlorophyll."),
    ("arithmetic", "A box contains four red pens and three blue pens. How many pens are there?",
     " There are seven pens in the box."),
    ("code", "Show a Python expression that returns the last item in a list named items.",
     " The expression is items[-1]."),
]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def hardware_query(query):
    p = subprocess.run(["nvidia-smi", *query, "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True, timeout=5)
    return list(csv.reader(p.stdout.splitlines(), skipinitialspace=True))


def pid_aliases(pid):
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except FileNotFoundError:
        return {pid}
    match = re.search(r"^NSpid:\s*(.*)$", status, re.M)
    return {pid, *(int(s) for s in match[1].split())} if match else {pid}


def device_snapshot(device_id):
    now = hardware_query([f"--id={device_id}", "--query-gpu=memory.free,memory.total"])
    entries = hardware_query([f"--id={device_id}", "--query-compute-apps=pid,used_gpu_memory"])
    return dict(free_mib=int(now[0][0]), total_mib=int(now[0][1]),
                other_compute_processes={pid: int(mib) for pid, mib in entries})


def selected_device_env():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if not visible or visible == "-1":
        raise RuntimeError("No CUDA device is visible")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=visible, CUDA_MANAGED_FORCE_DEVICE_ALLOC="1")
    # This knob is checked by presence, so setting it to '0' would enable it.
    env.pop("GGML_CUDA_ENABLE_UNIFIED_MEMORY", None)
    for key in (*DISABLE_FLAGS, "THPU_HOOK_TRACE", "THPU_HOOK_VALIDATE", "THPU_HOOK_MODE"):
        env.pop(key, None)
    return env


def arm_environment(base, mode, trace):
    env = dict(base)
    for key in (*DISABLE_FLAGS, "THPU_HOOK_VALIDATE"):
        env.pop(key, None)
    if mode != "native_optimized":
        env.update({key: "1" for key in DISABLE_FLAGS})
    env["THPU_HOOK_MODE"] = "off" if mode in CONTROLS else "on"
    env["THPU_HOOK_TRACE"] = str(trace.absolute())
    if mode == "validation":
        env["THPU_HOOK_VALIDATE"] = "1"
    return env


@contextmanager
def reserved_device(budget, env):
    if budget == 0:
        yield None, {"method": "native_capacity"}
        return
    helper = Path(__file__).with_name("device_budget.py")
    with tempfile.TemporaryFile(mode="w+") as err:
        proc = subprocess.Popen([sys.executable, str(helper), str(budget)], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=err, text=True, env=env)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                if not selector.select(timeout=120):
                    raise RuntimeError("Timed out obtaining the CUDA physical reservation")
                line = proc.stdout.readline()
            if not line:
                err.seek(0)
                raise RuntimeError("CUDA reservation failed: " + err.read()[-1500:])
            state = json.loads(line)
            if (proc.poll() is not None or state["budget_bytes"] != budget * 2**20
                    or state["reserved_device_bytes"] < state["device_total_bytes"] - state["budget_bytes"]
                    or state["free_after_bytes"] > state["budget_bytes"]):
                raise RuntimeError("CUDA reservation failed preflight")
            state["method"] = "separate cuMemAlloc+memset live physical device reservation"
            yield proc, state
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdout.close()


def loaded_binaries():
    names = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        path = line.split(maxsplit=5)[-1]
        if path.startswith("/") and re.search(r"/lib(?:llama|ggml)[^/]*\.so", path):
            names.add(Path(path))
    if not any("ggml-cuda" in f.name for f in names):
        raise RuntimeError("No loaded libggml-cuda shared library was visible")
    return {p.name: sha256(p) for p in sorted(names)}


def worker(args):
    import llama_cpp as lc

    if importlib.metadata.version("llama-cpp-python") != "0.3.36":
        raise RuntimeError("Expected instrumented llama-cpp-python 0.3.36")
    lc.llama_backend_init()
    if not lc.llama_supports_gpu_offload():
        raise RuntimeError("CUDA offload support required")
    system_info = lc.llama_print_system_info().decode(errors="replace")
    if not re.search(r"\bCUDA\s*:\s*(?:(?!\w+\s*:).)*?\bUSE_GRAPHS\s*=\s*1\b", system_info):
        raise RuntimeError("The loaded CUDA backend must advertise compiled USE_GRAPHS=1")
    execution = {key: os.environ.get(key) for key in (*DISABLE_FLAGS, "THPU_HOOK_MODE", "THPU_HOOK_VALIDATE")}
    atomic_json(args.identity, dict(pid=os.getpid(), binaries=loaded_binaries(), system_info=system_info,
                                    execution=execution))
    settings = dict(n_gpu_layers=args.layers, offload_kqv=True, op_offload=True,
                    type_k=1, type_v=1, n_ctx=args.ctx, n_batch=args.batch, n_ubatch=args.batch,
                    n_threads=args.threads, n_threads_batch=args.threads, seed=37,
                    flash_attn=False, use_mmap=True, use_mlock=False,
                    logits_all=False, verbose=True)
    logits, outputs = [], []
    started = time.perf_counter()
    with closing(lc.Llama(model_path=str(args.model), **settings)) as llm:
        load_s = time.perf_counter() - started
        params = int(lc.llama_model_n_params(llm.model))
        metadata = {key: str(llm.metadata.get(key)) for key in ("general.architecture", "general.file_type")}
        if (not 6_000_000_000 <= params < 8_000_000_000 or metadata["general.architecture"] != "qwen2"
                or metadata["general.file_type"] != "15"):
            raise RuntimeError(f"Expected a Qwen2 7B Q4_K_M GGUF. Got {params} parameters and {metadata}.")
        n_vocab = llm.n_vocab()

        def last():
            ptr = lc.llama_get_logits_ith(llm._ctx.ctx, -1)
            if not ptr:
                raise RuntimeError("Missing next-token logits")
            vec = np.ctypeslib.as_array(ptr, shape=(n_vocab,))
            if not np.isfinite(vec).all():
                raise ArithmeticError("Nonfinite logits")
            return vec

        for label, prompt, continuation in PROMPTS:
            ids = list(llm.tokenize(prompt.encode(), add_bos=True, special=False))
            forced = list(llm.tokenize(continuation.encode(), add_bos=False, special=False))[:args.forced]
            if not ids or not forced or len(ids) + max(args.tokens, len(forced)) > args.ctx:
                raise ValueError("Prompt and continuation must fit the context")
            llm.reset()
            start = time.perf_counter()
            llm.eval(ids)
            greedy = [int(np.argmax(last()))]
            first = time.perf_counter()
            for _ in range(args.tokens - 1):
                llm.eval([greedy[-1]])
                greedy.append(int(np.argmax(last())))
            elapsed = time.perf_counter() - first
            llm.reset()
            llm.eval(ids)
            for i, token in enumerate(forced):
                logits.append(last().copy())
                if i + 1 < len(forced):
                    llm.eval([token])
            outputs.append(dict(name=label, prompt_token_ids=ids, forced_token_ids=forced,
                                greedy_token_ids=greedy, greedy_text=llm.detokenize(greedy).decode(errors="replace"),
                                ttft_seconds=first-start, decode_seconds=elapsed,
                                decode_tokens_per_second=(len(greedy)-1)/elapsed))
        np.save(args.logits, np.stack(logits), allow_pickle=False)
        decode_tokens = sum(len(p["greedy_token_ids"]) - 1 for p in outputs)
        decode_seconds = sum(p["decode_seconds"] for p in outputs)
        binaries = loaded_binaries()
    result = dict(pid=os.getpid(), parameters=params, metadata=metadata, vocabulary_size=n_vocab,
                  settings=settings, model_load_seconds=load_s, prompts=outputs, binaries=binaries,
                  aggregate_decode_tokens_per_second=decode_tokens/decode_seconds,
                  median_ttft_seconds=float(np.median([p["ttft_seconds"] for p in outputs])),
                  teacher_logit_positions=len(logits),
                  peak_host_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    print(json.dumps(result, allow_nan=False))


def validate_trace(path, mode, pid):
    if mode in CONTROLS:
        if path.exists() and path.stat().st_size != 0:
            raise ValueError("Off-mode stock emitted hook calls")
        return dict(calls=0, rotation_pairs=0, transfer_d2h_bytes=0, transfer_h2d_bytes=0)
    from ggml_hook.check_trace import summarize
    return summarize(path, pid, verified=(mode == "validation"))


def placement(log, requested):
    layers = re.findall(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU", log, re.I)
    buffers = re.findall(r"\bCUDA\d+\s+model buffer size\s*=\s*([\d.]+)\s*MiB", log, re.I)
    if not layers or not buffers:
        raise ValueError("Cannot verify offloaded layers and CUDA weight buffers in worker log")
    off, total = map(int, layers[-1])
    if off <= 0 or off != (total if requested == -1 else requested):
        raise ValueError(f"Unexpected offloaded layer count {off}/{total} for request {requested}")
    return dict(offloaded_layers=off, total_layers=total, cuda_model_buffers_mib=list(map(float, buffers)))


def run_mode(args, env, cap_process, root, budget, mode, device_id):
    key = f"{budget}_{mode}"
    log, logits, trace, identity = (root / (key + ext) for ext in [".log", ".npy", ".jsonl", ".identity.json"])
    row = dict(mode=mode, budget_mib=budget, status="failed", worker_log=log.name,
               logits_file=logits.name, trace_file=trace.name)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--model", str(args.model),
           "--logits", str(logits), "--identity", str(identity), "--ctx", str(args.ctx), "--batch", str(args.batch),
           "--threads", str(args.threads), "--tokens", str(args.tokens), "--forced", str(args.forced),
           "--layers", str(args.layers)]
    env = arm_environment(env, mode, trace)
    row["device_before_worker"] = device_snapshot(device_id)
    with tempfile.TemporaryFile(mode="w+") as stdout, log.open("w") as stderr:
        proc = subprocess.Popen(cmd, stdout=stdout, stderr=stderr, env=env)
        aliases = pid_aliases(proc.pid)
        started = time.monotonic()
        peak, polls = 0, 0
        timestamps = []
        try:
            while proc.poll() is None:
                if cap_process is not None and cap_process.poll() is not None:
                    raise RuntimeError("Reservation process exited while a worker was active")
                if time.monotonic() - started > args.timeout:
                    raise TimeoutError("Worker exceeded its timeout")
                entries = hardware_query([f"--id={device_id}", "--query-compute-apps=pid,used_gpu_memory"])
                used = sum(int(mib) for pid, mib in entries if int(pid) in aliases)
                others = {pid: int(mib) for pid, mib in entries if int(pid) not in aliases}
                expected = row["device_before_worker"]["other_compute_processes"]
                if (set(others) != set(expected)
                        or sum(abs(others[pid] - expected[pid]) for pid in others) > 16):
                    raise RuntimeError("External GPU compute occupancy changed during this worker")
                timestamps.append(time.monotonic())
                peak, polls = max(peak, used), polls + 1
                time.sleep(args.poll_ms/1000)
            if cap_process is not None and cap_process.poll() is not None:
                raise RuntimeError("Reservation process ended before worker completion")
            row.update(returncode=proc.returncode, sampled_pid_peak_vram_mib=peak, polls=polls,
                       longest_poll_gap_seconds=max(np.diff(timestamps), default=0))
            stderr.flush()
            logtext = log.read_text(errors="replace")
            if not identity.is_file():
                raise RuntimeError("Worker did not verify the graph-enabled GPU binary before load: " + logtext[-1000:])
            identity_data = json.loads(identity.read_text())
            expected_env = {k: env.get(k) for k in (*DISABLE_FLAGS, "THPU_HOOK_MODE", "THPU_HOOK_VALIDATE")}
            if identity_data["pid"] != proc.pid or identity_data["execution"] != expected_env:
                raise RuntimeError("Incorrect worker execution flags or PID")
            row["preload_identity"] = identity_data
            if proc.returncode:
                row["error"] = logtext[-2000:]
                # Restrict OOM classification to device allocator diagnostics.
                if re.search(r"(?:CUDA|cudaMalloc|cuMemAlloc).{0,150}out of memory|cudaErrorMemoryAllocation|"
                             r"out of memory.{0,150}(?:CUDA|cudaMalloc|cuMemAlloc)", logtext, re.I):
                    row["status"] = "device_allocation_failed"
                return row
            if peak <= 0:
                raise ValueError("No sampled per-process GPU allocation")
            stdout.seek(0)
            payload = json.loads(stdout.read().strip().splitlines()[-1])
            if payload["pid"] != proc.pid:
                raise ValueError("Worker identity mismatch")
            row.update(payload)
            row["placement"] = placement(logtext, args.layers)
            row["trace"] = validate_trace(trace, mode, proc.pid)
            row["status"] = "ok"
        except (ValueError, RuntimeError, OSError, KeyError, IndexError, subprocess.SubprocessError) as exc:
            row["error"] = str(exc)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    return row


def compare(a, b, root, args):
    for key in ("parameters", "metadata", "vocabulary_size", "settings", "placement", "binaries"):
        if a[key] != b[key]:
            raise ValueError(f"Paired run settings differ: {key}")
    summaries = []
    truth = np.load(root / a["logits_file"], mmap_mode="r", allow_pickle=False)
    candidate = np.load(root / b["logits_file"], mmap_mode="r", allow_pickle=False)
    if truth.shape != candidate.shape or truth.dtype != np.float32 or candidate.dtype != np.float32:
        raise ValueError("Teacher logit arrays do not match")
    offset = 0
    for pa, pb in zip(a["prompts"], b["prompts"], strict=True):
        if any(pa[k] != pb[k] for k in ["name", "prompt_token_ids", "forced_token_ids"]):
            raise ValueError("Inputs to teacher-forced comparison differ")
        errors, abs_errors, nll_differences, top1 = [], [], [], []
        for tok in pa["forced_token_ids"]:
            x, y = truth[offset].astype(np.float64), candidate[offset].astype(np.float64)
            delta = x - y
            if not np.isfinite(delta).all():
                raise ValueError("Nonfinite teacher-forced logit comparison")
            errors.append(float(np.linalg.norm(delta) / max(np.linalg.norm(x), np.finfo(float).tiny)))
            abs_errors.append(float(np.max(np.abs(delta))))
            # Log-sum-exp after centering each vector avoids overflow.
            def nll(z):
                m = z.max()
                return float(np.log(np.exp(z-m).sum()) + (m-z[tok]))
            nll_differences.append(abs(nll(x) - nll(y)))
            top1.append(int(np.argmax(x)) == int(np.argmax(y)))
            offset += 1
        summaries.append(dict(name=pa["name"], teacher_positions=len(errors),
                              worst_logit_relative_l2=max(errors), worst_logit_max_abs=max(abs_errors),
                              worst_token_nll_delta_nats=max(nll_differences),
                              teacher_top1_agreement=sum(top1)/len(top1),
                              exact_greedy_ids=(pa["greedy_token_ids"]==pb["greedy_token_ids"])))
    if offset != len(truth) or offset != a["teacher_logit_positions"] or offset != b["teacher_logit_positions"]:
        raise ValueError("Logit file contains other or missing teacher positions")
    passed = all(p["worst_logit_relative_l2"] <= args.max_logit_rel and
                 p["worst_token_nll_delta_nats"] <= args.max_nll_delta and
                 p["teacher_top1_agreement"] == 1.0 and p["exact_greedy_ids"] for p in summaries)
    return dict(reference_mode=a["mode"], reference_budget_mib=a["budget_mib"], candidate_mode=b["mode"],
                candidate_budget_mib=b["budget_mib"], prompts=summaries, passed=passed)


def capacity_outcomes(budget, rows, roomy_ok, current):
    completed = {f"{name}_completed": rows[name]["status"] == "ok" for name in (*CONTROLS, "hook")}
    eligible = (bool(budget) and roomy_ok and current["status"] == "completed"
                and current["quality_passed"] and completed["hook_completed"])
    crossing = {f"crossing_vs_{name}": bool(eligible and rows[name]["status"] == "device_allocation_failed")
                for name in CONTROLS}
    return {**completed, **crossing, "unique_crossing_vs_both_controls": all(crossing.values())}


def run(args):
    args.out.parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=args.out.stem+"_evidence_", dir=args.out.parent))
    report = dict(experiment="same-checkpoint CUDA dispatch with host split-half RoPE",
                  complete=False, status="starting", artifact_directory=root.name,
                  checkpoint=str(args.model), budgets_mib=args.budgets_mib,
                  max_teacher_logit_relative_l2=args.max_logit_rel, max_token_nll_delta_nats=args.max_nll_delta,
                  requested_layers=args.layers, results=[], comparisons=[], budgets=[],
                  prompts=PROMPTS, poll_ms_requested=args.poll_ms,
                  control_settings={"stock": "Matched CUDA, graphs/fusion disabled, hook off",
                                    "native_optimized": "CUDA graphs/fusion permitted, hook off; same layers, KV and flash_attn=False",
                                    "hook": "Graphs/fusion disabled, measured CPU RoPE",
                                    "validation": "Same hook plus same-tensor native CUDA parity"},
                  measurement="PID GPU memory sampled, not an allocator high-water mark. Worker peak RSS "
                  "includes mmap resident pages and teacher-logit output buffers. Each mode is a fresh process. "
                  "TTFT excludes loading and tokenization. Throughput excludes teacher forcing. "
                  "Physical cap bounds the remaining device memory, not host RAM. CPU rotated tensors still "
                  "occupy CUDA storage. The parity gate requires identical greedy token sequences and "
                  "teacher-forced top-1 choices on every tested position plus numerical logit and NLL bounds.")
    atomic_json(args.out, report)
    try:
        args.model = args.model.resolve(strict=True)
        if re.search(r"-\d{5}-of-\d{5}\.gguf$", args.model.name, re.I):
            raise ValueError("Expected a single-file GGUF")
        with args.model.open("rb") as model:
            if model.read(4) != b"GGUF":
                raise ValueError("Expected a GGUF file")
        stat = args.model.stat()
        report.update(checkpoint=str(args.model), model_bytes=stat.st_size)
        report["sha256"] = sha256(args.model)
        if report["sha256"] != args.sha256.lower():
            raise ValueError("Checkpoint SHA-256 differs from the requested single Q4 file")
        env = selected_device_env()
        report["visible_cuda_device"] = env["CUDA_VISIBLE_DEVICES"]
        report["gpu_inventory"] = hardware_query(["--query-gpu=index,uuid,name,memory.total,driver_version"])
        identity = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("device_budget.py"))],
            env=env, capture_output=True, text=True, timeout=15)
        if identity.returncode:
            raise RuntimeError("CUDA device identity check failed: " + identity.stderr[-1000:])
        device = json.loads(identity.stdout)
        device_id = "GPU-" + str(uuid.UUID(hex=device["cuda_device_uuid"]))
        report.update(cuda_device_identity=device, nvml_device=device_id)
        roomy = {}
        if not report["gpu_inventory"]:
            raise RuntimeError("A visible CUDA device is required")
        for budget in args.budgets_mib:
            current = {"budget_mib": budget, "status": "starting"}
            report["budgets"].append(current)
            try:
                with reserved_device(budget, env) as (reservation, details):
                    current.update(reservation=details)
                    if budget and details["cuda_device_uuid"] != device["cuda_device_uuid"]:
                        raise RuntimeError("Reservation and inference target different CUDA devices")

                    arm_rows = {}
                    modes = (*CONTROLS, "hook", "validation") if budget == 0 else (*CONTROLS, "hook")
                    for mode in modes:
                        row = run_mode(args, env, reservation, root, budget, mode, device_id)
                        report["results"].append(row)
                        arm_rows[mode] = row
                        atomic_json(args.out, report)
                        print(f"{budget or 'native'} MiB {mode}: {row['status']}", flush=True)
                    if budget == 0:
                        roomy = arm_rows.copy()
                    hook = arm_rows["hook"]
                    # Check identities for failed allocations too. No OOM is a
                    # comparator outcome until the intended binary ran.
                    identity_rows = list(arm_rows.values()) + list(roomy.values())
                    if (any("preload_identity" not in r for r in identity_rows)
                            or any(r["preload_identity"]["binaries"] != identity_rows[0]["preload_identity"]["binaries"]
                                   for r in identity_rows)):
                        raise ValueError("Missing or mismatched pre-load binary identity")
                    # Both workers must start with comparable device availability. This
                    # guards the difference-of-fit claim from outside allocator churn.
                    before = [r["device_before_worker"] for r in arm_rows.values()]
                    free_span = max(s["free_mib"] for s in before) - min(s["free_mib"] for s in before)
                    pids = [set(s["other_compute_processes"]) for s in before]
                    current["initial_free_span_mib"] = free_span
                    if free_span > 16 or any(s != pids[0] for s in pids):
                        raise RuntimeError("Unmatched GPU occupancy across paired workers")
                    comparisons = []
                    for name in CONTROLS:
                        control = arm_rows[name]
                        if control["status"] == hook["status"] == "ok":
                            comparisons.append(compare(control, hook, root, args))
                            current[f"hook_minus_{name}_sampled_pid_peak_vram_mib"] = (
                                hook["sampled_pid_peak_vram_mib"] - control["sampled_pid_peak_vram_mib"])
                            current[f"hook_minus_{name}_peak_rss_mib"] = (
                                hook["peak_host_rss_mib"] - control["peak_host_rss_mib"])
                            current[f"hook_over_{name}_decode_throughput_ratio"] = (
                                hook["aggregate_decode_tokens_per_second"] / control["aggregate_decode_tokens_per_second"])
                        if budget and roomy.get(name, {}).get("status") == "ok":
                            if hook["status"] == "ok":
                                comparisons.append(compare(roomy[name], hook, root, args))
                            if control["status"] == "ok":
                                comparisons.append(compare(roomy[name], control, root, args))
                    if all(arm_rows[name]["status"] == "ok" for name in CONTROLS):
                        comparisons.append(compare(arm_rows["native_optimized"], arm_rows["stock"], root, args))
                    report["comparisons"].extend(comparisons)
                    current["quality_passed"] = bool(comparisons) and all(c["passed"] for c in comparisons)
                    current["status"] = ("completed" if all(r["status"] in ("ok", "device_allocation_failed")
                                                             for r in arm_rows.values()) else "incomplete")
                    roomy_ok = all(roomy.get(name, {}).get("status") == "ok"
                                   for name in (*CONTROLS, "hook", "validation"))
                    current.update(capacity_outcomes(budget, arm_rows, roomy_ok, current))
            except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                current.update(status="incomplete", error=str(exc))
            atomic_json(args.out, report)
        end = args.model.stat()
        report["file_unchanged"] = ((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) ==
                                     (end.st_dev, end.st_ino, end.st_size, end.st_mtime_ns))
        if not report["file_unchanged"]:
            raise RuntimeError("Checkpoint changed during the paired study")
        report["complete"] = True
        ready = (all(b["status"] == "completed" for b in report["budgets"]) and
                 all(r["status"] == "ok" for r in report["results"] if r["budget_mib"] == 0) and
                 all(c["passed"] for c in report["comparisons"]) and bool(report["comparisons"]))
        report["status"] = "complete" if ready else "failed_or_incomplete"
        for field in ("crossing_vs_stock", "crossing_vs_native_optimized", "unique_crossing_vs_both_controls"):
            report[field] = any(b.get(field, False) for b in report["budgets"]) if ready else None
        report["crossing_detected"] = report["unique_crossing_vs_both_controls"]
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        report.update(status="blocked", error=str(exc))
    atomic_json(args.out, report)
    return int(report["status"] != "complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("llm.json"))
    parser.add_argument("--sha256", default=DEFAULT_SHA, help="Expected digest; defaults to the pinned Qwen2 7B Q4_K_M.")
    parser.add_argument("--budgets-mib", type=int, nargs="+", default=[0, 8192, 4096, 2048],
                        help="0 first for the unrestricted baseline; other budgets in MiB.")
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--forced", type=int, default=6)
    parser.add_argument("--layers", type=int, default=-1, help="-1 for all layers; positive for a matched hybrid pair.")
    parser.add_argument("--poll-ms", type=int, default=75)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--max-logit-rel", type=float, default=1e-3)
    parser.add_argument("--max-nll-delta", type=float, default=0.02)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--logits", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--identity", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.budgets_mib[0] != 0 or len(set(args.budgets_mib)) != len(args.budgets_mib)
            or min(args.budgets_mib) < 0 or args.layers == 0 or args.layers < -1
            or min(args.threads, args.batch, args.forced, args.poll_ms, args.timeout) < 1 or args.tokens < 2
            or max(args.tokens, args.forced, args.batch) > args.ctx or not re.fullmatch(r"[0-9a-fA-F]{64}", args.sha256)
            or not all(np.isfinite(t) and t >= 0 for t in (args.max_logit_rel, args.max_nll_delta))):
        parser.error("Inconsistent sizes, device budgets, layers, digest, or thresholds.")
    if args.worker:
        worker(args)
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
