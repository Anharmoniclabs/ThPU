"""Run the pinned Command-R 35B checkpoint through native and simulated-tile rotary math."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import traceback
import zipfile

import numpy as np

SRC = Path(__file__).resolve().parent
BASE = Path("/content") if Path("/content").is_dir() else Path.cwd()
WORK = Path(os.getenv("THPU_WORK", BASE / "anharmonic_live35")).expanduser().resolve()
CACHE = Path(os.getenv("THPU_CACHE", BASE / "thpu35_cache")).expanduser().resolve()
MODEL = "c4ai-command-r-v01-Q2_K.gguf"
MODEL_SHA = "7a1cc81d5f8cd99b11ed92ce1a70dfca257e81f8ace7b391f5a033b4c227a779"
MODEL_BYTES = 13_817_386_816
MODEL_URL = "https://huggingface.co/bartowski/c4ai-command-r-v01-GGUF/resolve/7ff1d6d10321b0219c9816e716e46354920792d4/" + MODEL
ARCHIVE = "llama_cpp_python-0.3.36.tar.gz"
ARCHIVE_SHA = "832db0699007f1be95a7e41ef12e88926b02ba836461e36a36372db2760c1a2e"
ARCHIVE_URL = "https://files.pythonhosted.org/packages/ec/e9/e7de2b0463ea3ffbf0ede6cb21b58c1258a8f6521aae45ca773a59fe7cf3/" + ARCHIVE
PATCH_MARKER = "        // - norm may be automatically assigned"
PATCH = """        if (cur->op == GGML_OP_ROPE) {
            for (const auto & backend : backends) {
                if (strcmp(ggml_backend_name(backend.get()), "ThPU") == 0 &&
                    ggml_backend_supports_op(backend.get(), cur)) {
                    ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                    break;
                }
            }
        }
"""
LABELS = {"A": "native float CPU, free greedy", "F": "explicit FMA float host",
          "R": "Q1.15 host reference", "T": "live verified Q1.15 RTL", "Z": "RTL with layer-0 query return zeroed"}
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(*args, **kwargs):
    return subprocess.run([str(a) for a in args], check=True, **kwargs)


def obtain(path, url, digest, size=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".live35.part")
        seen = tmp.stat().st_size if tmp.exists() else 0
        if size:
            require(shutil.disk_usage(path.parent).free >= max(size - seen, 0) + 512 * 1024**2,
                    f"Insufficient free disk for {path.name}. Supply MODEL_PATH to reuse the verified GGUF.")
        print("Downloading", path.name, "(resumable)", flush=True)
        if size is None or seen != size:
            run("curl", "--fail", "--location", "--retry", "4", "--retry-all-errors",
                "--connect-timeout", "30", "--continue-at", "-", "--output", tmp, url)
        if (size and tmp.stat().st_size != size) or sha(tmp) != digest:
            tmp.unlink()  # Only this runner's invalid partial, never the supplied checkpoint.
            raise ValueError(f"Download checksum failed for {path.name}. Rerun for a fresh download.")
        os.replace(tmp, path)
    else:
        require((not size or path.stat().st_size == size) and sha(path) == digest,
                f"Incorrect file size or SHA-256: {path}. The supplied file has been preserved.")
    return path


def build():
    archive = obtain(CACHE / ARCHIVE, ARCHIVE_URL, ARCHIVE_SHA)
    key = hashlib.sha256((ARCHIVE_SHA + PATCH).encode()).hexdigest()[:16]
    folder = WORK / "build" / key
    folder.mkdir(parents=True, exist_ok=True)
    tree = folder / "upstream"
    if not tree.is_dir():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            with tarfile.open(archive) as tar:
                tar.extractall(temp, filter="data")
            unpacked = Path(temp) / ARCHIVE.removesuffix(".tar.gz") / "vendor/llama.cpp"
            p = unpacked / "src/llama-context.cpp"
            s = p.read_text()
            require(s.count(PATCH_MARKER) == 1, "Pinned scheduler patch location changed.")
            p.write_text(s.replace(PATCH_MARKER, PATCH + PATCH_MARKER))
            os.rename(unpacked, tree)
    cache_build = folder / "llama"
    if not shutil.which("cmake"):
        run(sys.executable, "-m", "pip", "install", "-q", "cmake>=3.18,<5")
    run("cmake", "-S", tree, "-B", cache_build, "-DGGML_NATIVE=OFF", "-DGGML_CUDA=OFF",
        "-DBUILD_SHARED_LIBS=ON", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_TOOLS=OFF", "-DCMAKE_BUILD_TYPE=Release")
    run("cmake", "--build", cache_build, "--target", "llama", "--parallel", "2")
    out = subprocess.check_output([sys.executable, SRC / "tile/build_tile.py", WORK / "tile_build"], text=True)
    print(out, end="", flush=True)
    tile = Path(out.splitlines()[-1]).resolve(strict=True)
    require(tile.name == "libtgpu_host.so", "RTL library build did not return the expected shared library")
    libs = cache_build / "bin"
    exe = folder / "audit35"
    run("g++", "-std=c++17", "-O2", "-ffp-contract=off", "-fno-fast-math", SRC / "audit35.cpp",
        *["-I" + str(p) for p in (tree / "include", tree / "ggml/include", tree / "ggml/src",
                                 SRC / "tile/host/native")],
        "-L" + str(libs), "-Wl,-rpath," + str(libs), "-Wl,-rpath," + str(tile.parent),
        "-lllama", "-lggml", "-lggml-base", tile, "-o", exe)
    run(exe, "SELFTEST")
    return exe, tile, libs


def field(log, pattern):
    hits = re.findall(pattern, log, re.M)
    require(len(hits) == 1, "Missing or duplicate log field: " + pattern)
    return hits[0]


def modesummary(label, d, free=False):
    log = (d / "run.log").read_text(errors="replace")
    require(int(field(log, r"^MODEL_LOADED params=(\d+)")) == 34980831232, "Unexpected parameter count")
    ids = list(map(int, re.findall(r"^TOP1 (\d+)$", log, re.M)))
    prompt = list(map(int, field(log, r"^PROMPT_IDS (.+)$").split()))
    calls = int(field(log, r"^THPU_ROPE_CALLS (\d+)$"))
    pairs = int(field(log, r"^ROTATED_PAIRS (\d+)$"))
    cycles = int(field(log, r"^RTL_INSTRUCTIONS (\d+)$"))
    sat = int(field(log, r"^RTL_SATURATIONS (\d+)$"))
    zeros = int(field(log, r"^ZEROED_VALUES (\d+)$"))
    changed = int(field(log, r"^TILE_WRITEBACK_CHANGES (\d+)$"))
    require(len(ids) == 3 and prompt and all(0 <= i < 256000 for i in ids + prompt), "Invalid tokens")
    require(int(field(log, r"^THPU_FREE_GREEDY (\d+)$")) == int(free), "Unexpected token-history mode")
    require(calls == (0 if label == "A" else 240), "Missing live query/key dispatches")
    if label == "A":
        expected_pairs = 0
    else:
        with (d / "coverage.tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        observed = {(int(r["step"]), int(r["layer"]), r["kind"]): (int(r["calls"]), int(r["pairs"])) for r in rows}
        expected = {(s, l, k): (1, (len(prompt) if s == 0 else 1) * 64 * 64)
                    for s in range(3) for l in range(40) for k in ("Q", "K")}
        require(len(rows) == 240 and observed == expected, "Incomplete per-layer or per-step rotary coverage")
        expected_pairs = sum(n for _, n in expected.values())
    require(pairs == expected_pairs and cycles == (6 * pairs if label in ("T", "Z") else 0),
            "Tile instruction or rotated pair count is inconsistent with the graph")
    require(0 <= sat <= cycles and (changed > 0 if label == "Z" else changed == 0),
            "Missing tile writeback or invalid saturation counters")
    require(zeros > 0 if label == "Z" else zeros == 0, "Perturbation coverage mismatch")
    scores = np.fromfile(d / "scores.bin", dtype="<f4")
    require(scores.size == 3 * 256000 and np.isfinite(scores).all(), "Missing, malformed, or nonfinite full logits")
    require(np.argmax(scores.reshape(3, -1), axis=1).tolist() == ids, "Recorded IDs disagree with saved full logits")
    return {"mode": LABELS[label], "tokens": ids, "reply": (d / "reply.txt").read_text(errors="replace"),
            "prompt_ids": prompt, "rope_calls": calls, "rotated_pairs": pairs, "rtl_instructions": cycles,
            "rtl_saturations": sat, "tile_writeback_changes": changed, "zeroed_values": zeros,
            "seconds_instrumented": float(field(log, r"^PROMPT_PLUS_GENERATION_SECONDS ([\d.]+)$")),
            "rss_kib": int(field(log, r"^PEAK_RSS_KIB (\d+)$"))}


def relative(a, b):
    x = a.astype(np.float64)
    y = b.astype(np.float64)
    return (np.linalg.norm(x - y, axis=1) / np.maximum(np.linalg.norm(y, axis=1), 1e-30)).tolist()


def save_json(p, obj):
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    os.replace(tmp, p)


def package(out, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p not in (target, tmp):
                z.write(p, p.relative_to(out))
        for p in [SRC / "runner.py", SRC / "audit35.cpp", *sorted((SRC / "tile").rglob("*"))]:
            if p.is_file() and not {"__pycache__", "build"}.intersection(p.relative_to(SRC).parts):
                z.write(p, "src/" + str(p.relative_to(SRC)))
    os.replace(tmp, target)
    print("Evidence ZIP:", target, flush=True)


def benchmark(exe, tile, libs, model):
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    provenance = {"checkpoint_sha256": MODEL_SHA, "checkpoint_bytes": MODEL_BYTES, "checkpoint_url": MODEL_URL,
                  "llama_source_sha256": ARCHIVE_SHA, "llama_source_url": ARCHIVE_URL,
                  "tile_sha256": sha(tile), "audit_binary_sha256": sha(exe), "driver_sha256": sha(SRC / "runner.py"),
                  "llama_libraries": {p.name: sha(p) for p in sorted(libs.glob("*.so"))},
                  "cpu": re.findall(r"^(?:model name|flags)\s*:\s*(.+)$", cpu, re.M), "host": platform.platform(),
                  "threads": 4}
    key = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:20]
    out = WORK / "results" / key
    out.mkdir(parents=True, exist_ok=True)
    target = Path(os.getenv("THPU_BUNDLE_PATH", out / "evidence.zip")).expanduser().resolve()
    print("Progress and resumable output:", out, flush=True)
    scores = {}
    report = {"status": "running", "provenance": provenance, "runs": {}, "comparisons": {},
              "token_history": "A generates three greedy tokens. F, R, T and Z use the same A token prefixes. If T selects different tokens, T_FREE generates its own three-token reply.",
              "scope": "One prompt; 40 layers, query and key; host angle generation/scaling, all other operators on host.",
              "float_relative_l2_threshold": 1e-6}
    try:
        for name in [*LABELS, "T_FREE"]:
            if name == "T_FREE" and report["runs"]["T"]["tokens"] == report["runs"]["A"]["tokens"]:
                report["tile_greedy"] = {"method": "all three selected tokens equal the supplied prefix, so the tile would follow its own choices", "tokens": report["runs"]["T"]["tokens"], "reply": report["runs"]["T"]["reply"]}
                break
            label = "T" if name == "T_FREE" else name
            free = name in ("A", "T_FREE")
            description = "tile with independently generated greedy history" if name == "T_FREE" else LABELS[label]
            d = out / name
            d.mkdir(exist_ok=True)
            marker = d / "complete.json"
            items = ["run.log", "reply.txt", "scores.bin"] + ([] if label == "A" else ["coverage.tsv"])
            hashes = json.loads(marker.read_text()) if marker.is_file() else {}
            reuse = all((d / n).is_file() and hashes.get(n) == sha(d / n) for n in items)
            print(("Resuming" if reuse else "Running"), name, description, flush=True)
            if not reuse:
                marker.unlink(missing_ok=True)
                with (d / "reply.txt").open("wb") as reply, (d / "run.log").open("wb") as log:
                    try:
                        run(exe, label, model, d / "scores.bin", cwd=d, stdout=reply, stderr=log, env={**ENV, "THPU_FREE_GREEDY": "1" if free else "0"})
                    except subprocess.CalledProcessError:
                        print((d / "run.log").read_text(errors="replace")[-1600:], flush=True)
                        raise
            result = modesummary(label, d, free)
            result["mode"] = description
            if label == "A":
                (out / "teacher.txt").write_text(" ".join(map(str, result["tokens"])) + "\n")
            else:
                require(result["prompt_ids"] == report["runs"]["A"]["prompt_ids"], "Tokenized prompt changed")
            if not reuse:
                save_json(marker, {n: sha(d / n) for n in items})
            scores[name] = np.fromfile(d / "scores.bin", "<f4").reshape(3, 256000)
            report["runs"][name] = result
            if name == "T_FREE":
                report["tile_greedy"] = {"method": "free rollout", "tokens": result["tokens"], "reply": result["reply"]}
            save_json(out / "report.json", report)
            print("  tokens", result["tokens"], "calls", result["rope_calls"], "RTL instructions", result["rtl_instructions"],
                  "time (s)", result["seconds_instrumented"], flush=True)
        for x, y in [("F","A"), ("T","R"), ("R","A"), ("T","A"), ("Z","T")]:
            report["comparisons"][f"{x}_vs_{y}"] = {
                "relative_l2": relative(scores[x], scores[y]),
                "byte_exact": scores[x].tobytes() == scores[y].tobytes(),
                "greedy_ids_match": report["runs"][x]["tokens"] == report["runs"][y]["tokens"]}
        comp = report["comparisons"]
        passes = lambda v: max(v["relative_l2"]) <= report["float_relative_l2_threshold"]
        report["gates"] = {
            "fused_float_host_matches_native_within_threshold": passes(comp["F_vs_A"]),
            "rtl_matches_software_fixed_reference_bitwise": comp["T_vs_R"]["byte_exact"],
            "zeroing_tile_return_changes_first_full_score_vector": comp["Z_vs_T"]["relative_l2"][0] > 0,
            "rtl_full_scores_match_native_float_within_threshold": passes(comp["T_vs_A"]),
            "rtl_top_tokens_match_native_on_shared_history": comp["T_vs_A"]["greedy_ids_match"]}
        report["live_integration_pass"] = (
            report["gates"]["rtl_matches_software_fixed_reference_bitwise"]
            and report["gates"]["zeroing_tile_return_changes_first_full_score_vector"])
        report["status"] = "completed"
        print(json.dumps({k: report[k] for k in ("tile_greedy", "gates", "comparisons")}, indent=2), flush=True)
        result_label = lambda flag: "PASS" if flag else "FAIL"
        percent = lambda values: ", ".join(f"{value * 100:.7g}%" for value in values)
        print("LIVE TILE INTEGRATION:", result_label(report["live_integration_pass"]))
        print("FUSED FLOAT VS NATIVE:", result_label(passes(comp["F_vs_A"])),
              "| full-score relative L2:", percent(comp["F_vs_A"]["relative_l2"]))
        print("TILE VS NATIVE relative L2 (%):", percent(comp["T_vs_A"]["relative_l2"]),
              "| threshold:", percent([report["float_relative_l2_threshold"]]),
              "|", result_label(passes(comp["T_vs_A"])))
        print("TILE GREEDY REPLY (3 tokens):", repr(report["tile_greedy"]["reply"]), flush=True)
    except BaseException:
        report["status"], report["error"] = "incomplete", traceback.format_exc()
        raise
    finally:
        save_json(out / "report.json", report)
        package(out, target)


def main():
    require(sys.platform == "linux" and platform.machine() == "x86_64" and sys.version_info >= (3, 11),
            "Use an x86-64 Linux CPU runtime with Python 3.11+")
    WORK.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    with (WORK / "run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        build_only = "--build-only" in sys.argv[1:]
        override = os.getenv("MODEL_PATH", "").strip()
        model = Path(override).expanduser().resolve() if override else CACHE / MODEL
        checked_checkpoint = not build_only and (bool(override) or model.exists())
        if checked_checkpoint:
            require(model.is_file(), f"MODEL_PATH does not exist: {model}")
            print("Verifying existing GGUF before building:", model, flush=True)
            obtain(model, MODEL_URL, MODEL_SHA, MODEL_BYTES)
        elif not build_only:
            part = model.with_name(model.name + ".live35.part")
            missing = MODEL_BYTES - (part.stat().st_size if part.is_file() else 0)
            require(shutil.disk_usage(CACHE).free >= max(0, missing) + 2 * 1024**3,
                    "Insufficient cache disk for the pinned GGUF and build. Set MODEL_PATH to reuse an existing checkpoint.")
        exe, tile, libs = build()
        if build_only:
            print("Build and RTL self-test succeeded; no model was loaded.", flush=True)
            return
        if not checked_checkpoint:
            print(f"Acquiring pinned model ({MODEL_BYTES / 1e9:.2f} GB). Set MODEL_PATH to reuse an existing copy.", flush=True)
            obtain(model, MODEL_URL, MODEL_SHA, MODEL_BYTES)
        benchmark(exe, tile, libs, model)


if __name__ == "__main__":
    main()
