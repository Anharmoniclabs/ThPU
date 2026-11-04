"""Run Command-R 35B with live Q/K rotary math on four emulated ThPU tiles."""
import argparse
import array
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
NAME = "c4ai-command-r-v01-Q2_K.gguf"
MODEL_SHA = "7a1cc81d5f8cd99b11ed92ce1a70dfca257e81f8ace7b391f5a033b4c227a779"
SIZE = 13_817_386_816
URL = "https://huggingface.co/bartowski/c4ai-command-r-v01-GGUF/resolve/7ff1d6d10321b0219c9816e716e46354920792d4/" + NAME


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_checkpoint(path):
    if not path.is_file() or path.stat().st_size != SIZE or sha(path) != MODEL_SHA:
        raise ValueError(f"Expected {NAME} ({SIZE:,} bytes, SHA256 {MODEL_SHA}). Input preserved: {path}")
    return path


def checkpoint(opts):
    if opts.model:
        return validate_checkpoint(opts.model.expanduser().resolve())
    location = opts.cache.expanduser().resolve() / NAME
    if location.exists():
        return validate_checkpoint(location)
    if not opts.download_model:
        raise FileNotFoundError(f"Use --model /path/to/{NAME} or explicitly select --download-model.")
    import fcntl
    location.parent.mkdir(parents=True, exist_ok=True)
    with location.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if location.exists():
            return validate_checkpoint(location)
        partial = location.with_suffix(".partial")
        received = partial.stat().st_size if partial.exists() else 0
        if received > SIZE:
            raise ValueError(f"Oversized partial file; inspect {partial}")
        if shutil.disk_usage(location.parent).free < SIZE-received + (512 << 20):
            raise OSError("Insufficient free disk space for the checkpoint.")
        if received < SIZE:
            subprocess.run(["curl", "-fL", "--retry", "3", "-C", "-", "-o", str(partial), URL], check=True)
        validate_checkpoint(partial)
        os.replace(partial, location)
        return location


def rows(path):
    with path.open(newline="") as f:
        return [{k:int(v) for k,v in row.items()} for row in csv.DictReader(f, delimiter="\t")]


def summarize(folder):
    steps = rows(folder / "steps.tsv")
    if not steps:
        raise ValueError(f"No score steps in {folder}.")
    return {
        "text": (folder / "answer.txt").read_text(encoding="utf-8",errors="replace"),
        "tokens": [s["next_token"] for s in steps],
        "stop_reason": "end of generation" if steps[-1]["eog"] else "token budget",
        "prompt_tokens": steps[0]["input_tokens"],
        "prefill_seconds": steps[0]["eval_ns"] / 1e9,
        "decode_seconds": sum(s["eval_ns"] for s in steps[1:]) / 1e9,
        "model_evaluation_seconds": sum(s["eval_ns"] for s in steps) / 1e9,
        "rope_seconds": sum(s["rope_ns"] for s in steps) / 1e9,
        "scale_seconds": sum(s["scale_ns"] for s in steps) / 1e9,
        "tile_instructions": [sum(s[f"tile{t}"] for s in steps) for t in range(4)],
        "score_vectors": len(steps),
    }


def compare(tile, native):
    """Compare logits only at positions for which input histories agree."""
    left, right = rows(tile / "steps.tsv"), rows(native / "steps.tsv")
    aligned, distances, exact = 0, [], []
    with (tile / "scores.f32").open("rb") as a, (native / "scores.f32").open("rb") as b:
        for ts, ns in zip(left, right):
            u, v = array.array("f"), array.array("f")
            u.fromfile(a,256000); v.fromfile(b,256000)
            exact.append(u.tobytes()==v.tobytes())
            numerator = sum((x-y)**2 for x,y in zip(u,v))
            denominator = sum(y*y for y in v)
            if not math.isfinite(numerator) or not denominator:
                raise ValueError("Invalid logits for drift measurement.")
            distances.append(100*math.sqrt(numerator/denominator))
            if ts["next_token"] != ns["next_token"]:
                break
            aligned += 1
    return {
        "same_history_positions":len(distances),
        "same_history_top1_matches":aligned,
        "all_tokens_equal":len(left)==len(right)==aligned,
        "aligned_score_vectors_byte_exact":exact,
        "all_score_vectors_byte_exact":len(left)==len(right)==len(exact) and all(exact),
        "relative_l2_percent_by_position":distances,
        "mean_relative_l2_percent":sum(distances)/len(distances),
        "max_relative_l2_percent":max(distances),
    }


def run_one(binary, folder, prompt_file, model, opts, mode):
    folder.mkdir()
    env = dict(os.environ, LD_LIBRARY_PATH=str(binary.parent/"lib"),
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(opts.threads))
    command = [binary, mode, model, prompt_file, str(opts.max_tokens), str(opts.threads), str(opts.scale_width)]
    with (folder/"answer.txt").open("wb") as answer, (folder/"runtime.log").open("wb") as log:
        result = subprocess.run(command, cwd=folder, env=env, stdout=answer, stderr=log)
    if result.returncode:
        detail=(folder/"runtime.log").read_text(encoding="utf-8", errors="replace")[-2600:]
        raise RuntimeError(f"Generator exited {result.returncode}. See {folder/'runtime.log'}\n{detail}")
    return summarize(folder)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompt",required=True)
    ap.add_argument("--model",type=Path,default=os.environ.get("MODEL_PATH"))
    ap.add_argument("--download-model",action="store_true",help="Download pinned 13.82 GB GGUF to the cache if needed.")
    ap.add_argument("--cache",type=Path,default=Path.home()/".cache/thpu-command-r")
    ap.add_argument("--out",type=Path,default=Path.cwd()/"thpu-runs")
    ap.add_argument("--threads",type=int,default=min(os.cpu_count() or 1,4))
    ap.add_argument("--runtime",type=Path,default=ROOT/"bin",help="Directory with generate and lib/ (for an optional source rebuild).")
    ap.add_argument("--max-tokens",type=int,default=16)
    ap.add_argument("--scale-width",type=int,choices=[2,128],default=2)
    ap.add_argument("--precision",choices=["q15","limb"],default="limb",
                    help="q15 uses Verilated tiles; limb reconstructs binary32 products with four functional ISA tiles.")
    ap.add_argument("--compare",action="store_true",help="Also free-run native CPU; compare all same-history score vectors.")
    ap.add_argument("--keep-scores",action="store_true",help="Keep 1,024,000 bytes of raw logits per evaluated position/backend.")
    opts=ap.parse_args()
    if platform.system() != "Linux" or platform.machine() not in ("x86_64","amd64"):
        ap.error("Use Linux x86-64 or an x86-64 WSL2 Ubuntu shell for this build.")
    if not opts.prompt.strip() or not (1<=opts.max_tokens<=256 and 1<=opts.threads<=256):
        ap.error("Supply a nonempty prompt, 1..256 generated positions and 1..256 threads.")
    if sys.byteorder!="little":
        ap.error("Little-endian Linux x86-64 required.")
    binary=(opts.runtime.expanduser().resolve()/"generate")
    if not binary.is_file():
        ap.error("The runtime is missing. See llm/README.md to build it.")
    # ZIP extractors sometimes drop the executable bit. Invoking an existing
    # private copy with explicit execute permission avoids editing the package.
    opts.out.mkdir(parents=True,exist_ok=True)
    run=Path(tempfile.mkdtemp(prefix="command-r-",dir=opts.out.resolve()))
    print(f"Evidence directory: {run}",flush=True)
    report={"status":"started","prompt":opts.prompt,"model_sha256":MODEL_SHA,
            "model_parameters":34980831232,"scale_width":opts.scale_width,"threads":opts.threads,
            "cpu_llama_cpp":True,"layers_with_thpu_qk_rope":40,"all_other_operators":"llama.cpp CPU",
            "runtime_sha256":sha(binary),"host":platform.platform()}
    report["precision"]=opts.precision
    report["tile_backend"]="Verilated Q1.15" if opts.precision=="q15" else "binary32 products via functional ISA QMUL"
    if opts.precision=="limb":
        report["scale_width"]=None
    try:
        print("Verifying the pinned Command-R checkpoint...",flush=True)
        model=checkpoint(opts)
        if not os.access(binary,os.X_OK):
            install=run/"runtime"
            shutil.copytree(binary.parent,install)
            binary=install/"generate"
            binary.chmod(0o755)
        prompt_file=run/"prompt.txt"
        prompt_file.write_text(opts.prompt,encoding="utf-8")
        print("Generating with",report["tile_backend"],"on four tile instances...",flush=True)
        report["tile"]=run_one(binary,run/"tile",prompt_file,model,opts,"T" if opts.precision=="q15" else "L")
        print("ThPU reply:",report["tile"]["text"] or "[end of generation]",flush=True)
        if opts.compare:
            print("Generating native CPU control on the identical checkpoint...",flush=True)
            report["native"]=run_one(binary,run/"native",prompt_file,model,opts,"A")
            report["comparison"]=compare(run/"tile",run/"native")
            print("Native reply:",report["native"]["text"])
            print("Comparison:",json.dumps(report["comparison"]))
        report["status"]="complete"
        if not opts.keep_scores:
            for mode in ("tile","native"):
                p=run/mode/"scores.f32"
                if p.is_file(): p.unlink()
    except Exception as error:
        report.update(status="error",error=str(error))
        raise
    finally:
        (run/"report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        print("Report:",run/"report.json",flush=True)


if __name__=="__main__":
    main()
