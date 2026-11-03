"""Measure Q1.15 per-head versus per-pair Command-R RoPE in a live 40-layer graph."""
import csv
import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import base_runner as base

SRC = Path(__file__).resolve().parent
WORK = Path(os.getenv("THPU_PAIR_WORK", base.BASE / "thpu35_pairscale")).expanduser().resolve()
PREVIOUS = Path(os.getenv("THPU_PREVIOUS_WORK", base.WORK)).expanduser().resolve()
PARAMS, HEADS, VOCAB = 34_980_831_232, {"Q": 64, "K": 64}, 256_000
PASSES = (("A", "A", 128), ("R128", "R", 128), ("R2", "R", 2), ("T128a", "T", 128),
          ("T2a", "T", 2), ("T2b", "T", 2), ("T128b", "T", 128))


def libraries(folder):
    return {p.name: base.sha(p) for p in sorted(folder.glob("*.so"))}


def build():
    key = hashlib.sha256((base.ARCHIVE_SHA + base.PATCH).encode()).hexdigest()[:16]
    folder = PREVIOUS / "build" / key
    libs = folder / "llama/bin"
    tree = folder / "upstream"
    schedules = tree / "src/llama-context.cpp"
    if schedules.is_file() and base.PATCH in schedules.read_text():
        known = libraries(libs)
        reports = list((PREVIOUS / "results").glob("*/report.json"))
        if os.getenv("THPU_PRIOR_REPORT"):
            reports.insert(0, Path(os.environ["THPU_PRIOR_REPORT"]))
        for report in reports:
            p = json.loads(report.read_text()).get("provenance", {})
            if (set(known) != {"libllama.so", "libggml.so", "libggml-base.so", "libggml-cpu.so"}
                    or p.get("llama_libraries") != known or p.get("llama_source_sha256") != base.ARCHIVE_SHA):
                continue
            for tile in (PREVIOUS / "tile_build").glob("*/hardware/topogpu/build/native/*/libtgpu_host.so"):
                if base.sha(tile) != p.get("tile_sha256"):
                    continue
                exe = WORK / "audit_pair35"
                print("Reusing previously verified CPU libraries and tile. Compiling instrumented backend.", flush=True)
                base.run("g++", "-std=c++17", "-O2", "-ffp-contract=off", "-fno-fast-math", SRC/"audit35.cpp",
                         *["-I"+str(d) for d in (tree/"include", tree/"ggml/include", tree/"ggml/src", SRC/"tile/host/native")],
                         "-L"+str(libs), "-Wl,-rpath,"+str(libs), "-Wl,-rpath,"+str(tile.parent),
                         "-lllama", "-lggml", "-lggml-base", tile, "-o", exe)
                base.run(exe, "SELFTEST")
                return exe, tile, libs
    base.WORK = WORK
    print("Preparing pinned llama.cpp and verified tile simulator.", flush=True)
    return base.build()


def checkpoint():
    supplied = os.getenv("MODEL_PATH", "").strip()
    if supplied:
        model = Path(supplied).expanduser().resolve()
        base.require(model.is_file(), f"MODEL_PATH does not exist: {model}")
    else:
        model = base.CACHE/base.MODEL
        if not model.is_file():
            for existing in (base.BASE/base.MODEL, PREVIOUS/base.MODEL):
                if existing.is_file():
                    model = existing
                    break
    print("Verifying checkpoint" if model.is_file() else "Downloading pinned 13.82 GB GGUF", model, flush=True)
    return base.obtain(model, base.MODEL_URL, base.MODEL_SHA, base.MODEL_BYTES)


def parse_pass(d, mode, width):
    log = (d/"run.log").read_text(errors="replace")
    def integer(name):
        return int(base.field(log, rf"^{name} (\d+)$"))
    base.require(int(base.field(log, r"^MODEL_LOADED params=(\d+)")) == PARAMS, "Wrong parameter count")
    prompt = list(map(int, base.field(log, r"^PROMPT_IDS (.+)$").split()))
    ids = list(map(int,re.findall(r"^TOP1 (\d+)$",log,re.M)))
    scores = np.fromfile(d/"scores.bin", "<f4").reshape(3, VOCAB)
    base.require(np.isfinite(scores).all() and scores.argmax(1).tolist() == ids, "Invalid logits or top token")
    base.require(integer("THPU_FREE_GREEDY") == int(mode == "A") and integer("SCALE_WIDTH")==width and prompt,
                 "Unexpected execution mode, scale width, or prompt")
    with (d/"coverage.tsv").open() as f:
        rows = list(csv.DictReader(f,delimiter="\t"))
    totals = dict.fromkeys(("rows","pairs","scales","scale_ns","rope_ns"),0)
    per_step = [dict(scale_ns=0, rope_ns=0) for _ in range(3)]
    seen = set()
    for r in rows:
        step,layer,kind = int(r["step"]),int(r["layer"]),r["kind"]
        idx = step,layer,kind
        expected_rows = (len(prompt) if step==0 else 1)*HEADS[kind]
        base.require(idx not in seen and step in range(3) and layer in range(40)
                     and int(r["calls"])==1 and int(r["rows"])==expected_rows
                     and int(r["pairs"])==expected_rows*64 and int(r["scales"])==expected_rows*(128//width)
                     and 0<int(r["scale_ns"])<=int(r["rope_ns"]), f"Incorrect live counter at {idx}")
        seen.add(idx)
        for k in totals:
            totals[k] += int(r[k])
        for k in per_step[step]:
            per_step[step][k] += int(r[k])
    base.require(len(rows)==integer("THPU_ROPE_CALLS")==integer("SCALE_INTERVALS")==(0 if mode=="A" else 240),
                 "Missing or extra routed Q/K nodes")
    for k, tag in (("rows","SCALE_ROWS"),("pairs","ROTATED_PAIRS"),("scales","SCALE_COUNT"),
                   ("scale_ns","SCALE_NS"),("rope_ns","ROPE_NS")):
        base.require(totals[k]==integer(tag), f"Inconsistent {tag} counter")
    instructions=integer("RTL_INSTRUCTIONS")
    base.require(instructions==(6*totals["pairs"] if mode=="T" else 0) and integer("RTL_SATURATIONS")<=instructions,
                 "Invalid instruction count")
    return (dict(mode=mode,width=width,tokens=ids,prompt_ids=prompt,coverage_nodes=len(rows),scale_rows=totals["rows"],
                 scale_count=totals["scales"],scale_seconds=totals["scale_ns"]/1e9,rope_seconds=totals["rope_ns"]/1e9,
                 per_step_times=per_step,scale_timer_intervals=len(rows),rtl_instructions=instructions,
                 rtl_saturations=integer("RTL_SATURATIONS"),rss_kib=integer("PEAK_RSS_KIB"),
                 inference_seconds=float(base.field(log,r"^PROMPT_PLUS_GENERATION_SECONDS ([\d.]+)$")),
                 reply=(d/"reply.txt").read_text(errors="replace")),scores)


def one(exe, model, out, name, mode, width):
    d=out/name
    d.mkdir()
    env={**base.ENV,"THPU_SCALE_WIDTH":str(width),"THPU_FREE_GREEDY":str(int(mode=="A"))}
    print(f"Running {name} on live weights ({'native CPU' if mode=='A' else 'fixed reference' if mode=='R' else 'verified RTL'}).",flush=True)
    with (d/"reply.txt").open("wb") as reply,(d/"run.log").open("wb") as log:
        res=subprocess.run([exe,mode,model,d/"scores.bin"],cwd=d,stdout=reply,stderr=log,env=env)
    if res.returncode:
        raise RuntimeError(f"{name} exited {res.returncode}: "+(d/"run.log").read_text(errors="replace")[-2400:])
    return parse_pass(d,mode,width)


def compare(results,scores):
    drifts={}; timing={}
    for width in (128,2):
        label=f"T{width}a"
        base.require(scores[label].tobytes()==scores[f"T{width}b"].tobytes()==scores[f"R{width}"].tobytes(),
                     f"Independent fixed reference or repeat mismatch for width {width}.")
        err=[100*v for v in base.relative(scores[label],scores["A"])]
        drifts[str(width)]=dict(relative_l2_pct=err,mean_pct=statistics.mean(err),worst_pct=max(err),
                               greedy_matches=[a==b for a,b in zip(results[label]["tokens"],results["A"]["tokens"])],
                               oracle_and_repeats_bit_exact=True)
        rec=[results[label],results[f"T{width}b"]]
        timing[str(width)]={}
        for key in ("scale_seconds","rope_seconds","inference_seconds"):
            values=[r[key] for r in rec]
            timing[str(width)][key]=dict(repetitions=values,median=statistics.median(values),minimum=min(values),maximum=max(values))
    before,after=drifts["128"],drifts["2"]
    return dict(score_drift=drifts,rtl_timing_seconds=timing,
                per_pair_mean_drift_lower=after["mean_pct"]<before["mean_pct"],
                per_pair_worst_drift_lower=after["worst_pct"]<before["worst_pct"],
                per_pair_worst_meets_point_one_percent=after["worst_pct"]<=0.1,
                mean_change_percentage_points=after["mean_pct"]-before["mean_pct"],
                scale_time_delta_seconds=timing["2"]["scale_seconds"]["median"]-timing["128"]["scale_seconds"]["median"])


def package(out,target):
    tmp=target.with_suffix(".part")
    target.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(tmp,"w",ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p not in (target,tmp):
                z.write(p,p.relative_to(out))
        for p in (SRC/"runner.py",SRC/"audit35.cpp",SRC/"base_runner.py",*sorted((SRC/"tile").rglob("*"))):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p,"src/"+str(p.relative_to(SRC)))
    os.replace(tmp,target)


def experiment():
    WORK.mkdir(parents=True,exist_ok=True)
    base.CACHE.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix="session_",dir=WORK))
    target=Path(os.getenv("THPU_BUNDLE_PATH",out/"pair35_evidence.zip")).resolve()
    report=dict(status="running",model_sha256=base.MODEL_SHA,expected_parameters=PARAMS,host=platform.platform(),
                order=[p[0] for p in PASSES],threads=4,runs={},
                scope="One chat prompt, three scored token positions; CPU reference token histories. One simulated tile. "
                      "Scale time measures host scale computation and stores per routed node, excluding quantization and tile execution. "
                      "Full inference timing excludes model load and includes simulator verification and instrumentation.")
    print("Run folder:",out,flush=True)
    try:
        exe,tile,libs=build()
        report["provenance"]=dict(llama_source=base.ARCHIVE_SHA,libs=libraries(libs),tile_sha256=base.sha(tile),binary_sha256=base.sha(exe))
        if "--build-only" in sys.argv[1:]:
            report["status"]="build_only"
            return
        model=checkpoint()
        scores={}
        for name,mode,width in PASSES:
            r,s=one(exe,model,out,name,mode,width)
            if mode=="A":
                (out/"teacher.txt").write_text(" ".join(map(str,r["tokens"]))+"\n")
            else:
                base.require(r["prompt_ids"]==report["runs"]["A"]["prompt_ids"],"Prompt changed")
            report["runs"][name]=r; scores[name]=s
            base.save_json(out/"report.json",report)
            print(f"  {name}: {r['coverage_nodes']} routed nodes, {r['scale_count']:,} scales, "
                  f"{r['scale_seconds']:.6f} s scale computation, {r['inference_seconds']:.3f} s inference.",flush=True)
        report.update(compare(report["runs"],scores))
        report["status"]="completed"
        for w in ("128","2"):
            score=report["score_drift"][w]; t=report["rtl_timing_seconds"][w]
            print(f"Width {w}: token-score drift (%) {score['relative_l2_pct']}, mean {score['mean_pct']:.7f}%, "
                  f"worst {score['worst_pct']:.7f}%. Host scale seconds {t['scale_seconds']['repetitions']}; "
                  f"inference seconds {t['inference_seconds']['repetitions']}.",flush=True)
    except BaseException:
        report["status"]="incomplete"; report["error"]=traceback.format_exc()
        raise
    finally:
        base.save_json(out/"report.json",report)
        package(out,target)
        print("Evidence ZIP:",target,flush=True)


if __name__=="__main__":
    base.require(sys.platform=="linux" and platform.machine()=="x86_64" and sys.version_info>=(3,11),
                 "Use x86-64 Linux with Python 3.11+.")
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/"experiment.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        experiment()
