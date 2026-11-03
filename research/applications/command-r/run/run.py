"""Run pinned Command-R in separate CPU and ThPU emulation processes, on the same token."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

import numpy as np

SRC = Path(__file__).resolve().parents[1]
BASE = Path("/content") if Path("/content").is_dir() else Path.cwd()
CACHE = Path(os.environ.get("THPU_CACHE", BASE / "thpu35_cache")).resolve()
PREVIOUS = Path(os.environ.get("THPU_PREVIOUS_WORK", BASE / "anharmonic_live35")).resolve()
WORK = Path(os.environ.get("THPU_PROJECTION_WORK", BASE / "thpu_projection")).resolve()
MODEL = "c4ai-command-r-v01-Q2_K.gguf"
MODEL_SHA = "7a1cc81d5f8cd99b11ed92ce1a70dfca257e81f8ace7b391f5a033b4c227a779"
ARCHIVE = "llama_cpp_python-0.3.36.tar.gz"
ARCHIVE_SHA = "832db0699007f1be95a7e41ef12e88926b02ba836461e36a36372db2760c1a2e"
MODEL_URL = "https://huggingface.co/bartowski/c4ai-command-r-v01-GGUF/resolve/7ff1d6d10321b0219c9816e716e46354920792d4/" + MODEL
ARCHIVE_URL = "https://files.pythonhosted.org/packages/ec/e9/e7de2b0463ea3ffbf0ede6cb21b58c1258a8f6521aae45ca773a59fe7cf3/" + ARCHIVE


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def obtain(path, url, sha, size, allow_download=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        if not allow_download:
            raise FileNotFoundError(f"Supplied path does not exist: {path}")
        # Lock is per cache path, including when other cells use the projection cache.
        tmp = path.with_name(path.name + ".projection.part")
        received = tmp.stat().st_size if tmp.exists() else 0
        if shutil.disk_usage(path.parent).free < max(0, size - received) + 100 * 1024**2:
            raise RuntimeError(f"Insufficient disk space for {path.name} under {path.parent}")
        print(f"Downloading {path.name} to {path.parent}", flush=True)
        if received != size:
            subprocess.run(["curl", "-fL", "--retry", "3", "--retry-all-errors", "-C", "-",
                            "-o", tmp, url], check=True)
        if tmp.stat().st_size != size or digest(tmp) != sha:
            tmp.unlink()
            raise ValueError(f"Incorrect download checksum for {path.name}; rerun to retry.")
        os.replace(tmp, path)
    elif path.stat().st_size != size or digest(path) != sha:
        raise ValueError(f"Incorrect size or checksum for {path}. File preserved.")
    return path


def checkpoint():
    supplied = os.getenv("MODEL_PATH", "").strip()
    if supplied:
        path = Path(supplied).expanduser().resolve()
    else:
        candidates = [CACHE/MODEL, BASE/MODEL, PREVIOUS/MODEL, BASE/"drive/MyDrive"/MODEL]
        path = next((p for p in candidates if p.is_file()), candidates[0])
    print("Checking Command-R checkpoint", path, flush=True)
    return obtain(path, MODEL_URL, MODEL_SHA, 13_817_386_816, not supplied)


def previous_cpu():
    reports = sorted((PREVIOUS/"results").glob("*/report.json"))
    if os.getenv("THPU_PRIOR_REPORT"):
        reports.insert(0, Path(os.environ["THPU_PRIOR_REPORT"]))
    expected = []
    for p in reports:
        prov = json.loads(p.read_text()).get("provenance", {})
        if ARCHIVE_SHA in (prov.get("llama_source_sha256"), prov.get("llama_source")):
            expected.append(prov.get("llama_libraries") or prov.get("libs"))
    for tree in sorted((PREVIOUS/"build").glob("*/upstream")):
        libs = tree.parent/"llama/bin"
        known = {p.name: digest(p) for p in libs.glob("*.so")}
        if set(known) == {"libllama.so","libggml-base.so","libggml-cpu.so","libggml.so"} and known in expected:
            print("Using CPU libraries verified against prior Command-R run", flush=True)
            return tree, libs
    return None


def cpu_libraries():
    previous = previous_cpu()
    if previous is not None:
        return previous
    tar_path = obtain(CACHE/ARCHIVE, ARCHIVE_URL, ARCHIVE_SHA, 76_589_250)
    folder = WORK/ARCHIVE_SHA[:16]
    folder.mkdir(exist_ok=True)
    tree = folder/"upstream"
    if not tree.exists():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            with tarfile.open(tar_path) as tar:
                tar.extractall(tmp, filter="data")
            (Path(tmp)/ARCHIVE.removesuffix(".tar.gz")/"vendor/llama.cpp").rename(tree)
    build = folder/"llama"
    if not shutil.which("cmake"):
        subprocess.run([sys.executable,"-m","pip","install","cmake>=3.18,<5"], check=True)
    print("Building the pinned CPU libraries", flush=True)
    subprocess.run(["cmake","-S",tree,"-B",build,"-DGGML_NATIVE=OFF","-DGGML_CUDA=OFF",
                    "-DBUILD_SHARED_LIBS=ON","-DLLAMA_BUILD_TESTS=OFF","-DLLAMA_BUILD_EXAMPLES=OFF",
                    "-DLLAMA_BUILD_TOOLS=OFF","-DCMAKE_BUILD_TYPE=Release"],check=True)
    subprocess.run(["cmake","--build",build,"--target","llama","--parallel","2"], check=True)
    return tree, build/"bin"


def build(out):
    tree, libs = cpu_libraries()
    cache = WORK/"tile_build"
    # Reuse the verified wheel and original tile build when present in this runtime.
    if (PREVIOUS/"tile_build/wheels").is_dir():
        cache = PREVIOUS/"tile_build"
    result = subprocess.run([sys.executable,SRC/"tile/build_tile.py",cache],check=True,
                            text=True,stdout=subprocess.PIPE)
    tile = Path(result.stdout.splitlines()[-1]).resolve(strict=True)
    if tile.name != "libtgpu_host.so":
        raise RuntimeError("Pinned tile builder returned an unexpected library.")
    cpp = ["g++","-std=c++17","-O2","-ffp-contract=off","-fno-fast-math",
           "-I"+str(tree/"include"),"-I"+str(tree/"ggml/include"),"-I"+str(SRC/"kernel"),
           "-I"+str(SRC/"tile/host/native"),"-L"+str(libs),"-Wl,-rpath,"+str(libs)]
    exe, shim = out/"score", out/"offload.so"
    subprocess.run([*cpp,SRC/"run/score.cpp","-lllama","-o",exe],check=True)
    if (SRC/"chat/generate.cpp").is_file():
        subprocess.run([*cpp,SRC/"chat/generate.cpp","-lllama","-ldl","-o",out/"generate"],check=True)
    subprocess.run([*cpp,"-shared","-fPIC",SRC/"graph/offload.cpp",SRC/"kernel/projection.cpp",
                    "-Wl,-rpath,"+str(tile.parent),"-lggml-base",tile,"-ldl","-o",shim],check=True)
    return exe, shim, tile, libs


def expected_shapes(n):
    if n == 0:
        return {"blk.0.attn_v.weight": (8192, 8192)}
    shapes = {f"attn_{q}": (8192, 8192) for q in ("q","k","v","output")}
    shapes.update(ffn_up=(8192, 22528), ffn_gate=(8192, 22528), ffn_down=(22528, 8192))
    return {f"blk.{i}.{q}.weight": shape for i in range(n) for q,shape in shapes.items()}


def score(mode, exe, shim, model, out, n):
    stdout = out/f"{mode}.log"
    binary = out/f"{mode}.f32"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
               LD_PRELOAD=str(shim), THPU_VPROJ=mode, THPU_DECODER_LAYERS=str(n))
    print(f"Executing {mode} on the full 35B checkpoint. Log: {stdout}", flush=True)
    with stdout.open("w") as log:
        rc = subprocess.run([exe,model,binary],env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    log = stdout.read_text(errors="replace")
    if rc:
        raise RuntimeError(f"{mode} exited {rc}\n{log[-3500:]}")
    def field(name):
        values = re.findall("^"+name+" (.+)$", log, re.M)
        if len(values) != 1:
            raise ValueError(f"Expected one {name} record in {stdout}")
        return values[0]
    rows = [dict(field.split("=",1) for field in ln.split()[1:]) for ln in log.splitlines()
            if ln.startswith("THPU_VPROJ ")]
    shapes = {} if mode=="A" else expected_shapes(n)
    if len(rows) != len(shapes) or {r["name"] for r in rows} != set(shapes):
        raise RuntimeError(f"Wrong offload coverage for {mode}. Wanted {list(shapes)}, observed {rows}")
    for r in rows:
        k, m = shapes[r["name"]]
        if (r["mode"] != mode or int(r["width"]) != k or int(r["rows"]) != m or
            int(r["tokens"]) != 1 or int(r["products"]) != m*k or int(r["instructions"]) < m*k//4 or
            int(r["nonzero_before_control"]) <= 0 or float(r["ms"]) <= 0):
            raise ValueError(f"Invalid graph or RTL counters: {r}")
    scores = np.fromfile(binary, dtype="<f4")
    if (scores.size != 256000 or not np.isfinite(scores).all() or int(scores.argmax()) != int(field("TOP1"))
        or field("MODEL_LOADED") != "params=34980831232" or field("PROMPT_IDS") != "28339"):
        raise RuntimeError(f"Invalid checkpoint, prompt, or final scores in {mode}")
    return scores.astype(np.float64), dict(mode=mode, prompt_id=28339,top1=int(scores.argmax()),
        scores_sha256=digest(binary),decode_seconds=float(field("DECODE_SECONDS")),
        peak_rss_kib=int(field("PEAK_RSS_KIB")),offloaded_ops=rows)


def compare(values, ref):
    return dict(relative_l2_pct=float(100*np.linalg.norm(values-ref)/np.linalg.norm(ref)),
                max_absolute_logit_difference=float(np.max(np.abs(values-ref))),
                top1_match=bool(values.argmax()==ref.argmax()))


def main():
    n = int(os.environ.get("THPU_DECODER_LAYERS", "0"))
    if not 0 <= n <= 40:
        raise ValueError("THPU_DECODER_LAYERS must be an integer in 0..40.")
    WORK.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="projection_", dir=WORK))
    print("Run directory:", out, flush=True)
    with (WORK/"build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model = checkpoint()
        exe, shim, tile, libs = build(out)
    report = dict(input="Hello",model_sha256=MODEL_SHA,weights_bytes=model.stat().st_size,
                  prompt_tokens=1,score_positions=1,decoder_layers=n,pinned_llama_archive_sha256=ARCHIVE_SHA,
                  llama_libraries={p.name:digest(p) for p in libs.glob("*.so")}, tile_sha256=digest(tile),
                  shim_sha256=digest(shim),score_exe_sha256=digest(exe),runs={},comparisons={})
    ref = hybrid = None
    for mode in (("A","T","Z") if n==0 else ("A","T")):
        values, result = score(mode,exe,shim,model,out,n)
        report["runs"][mode] = result
        print(f"{mode}: top token {result['top1']} | decode {result['decode_seconds']:.3f}s | "
              f"{len(result['offloaded_ops'])} projection(s) offloaded", flush=True)
        if mode=="A":
            ref = values
        else:
            report["comparisons"][f"{mode}_vs_A"] = compare(values,ref)
        if mode=="T":
            hybrid=values
        if mode=="Z":
            if np.array_equal(hybrid,values):
                raise RuntimeError("Zeroing the emulated return did not change final logits.")
            report["comparisons"]["Z_vs_T"] = compare(values,hybrid)
    report_path = out/"report.json"
    report_path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report["comparisons"],indent=2), flush=True)
    target = out/"evidence.zip"
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.suffix in {".log",".json",".f32"}:
                z.write(p, p.name)
        for sub in ("run","kernel","graph","tile","chat"):
            for p in sorted((SRC/sub).rglob("*")):
                if p.is_file() and p.suffix in {".cpp",".py",".h",".sv",".json"} and "build" not in p.parts:
                    z.write(p, str(p.relative_to(SRC)))
    print("Evidence ZIP:", target, flush=True)
    return target


if __name__=="__main__":
    main()
