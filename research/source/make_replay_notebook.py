from pathlib import Path
from hashlib import sha256
import base64
import textwrap
import nbformat as nf

root = Path(__file__).resolve().parent
source = (root/'AnharmonicLabs_ThPU_Validation.zip').read_bytes()
digest = sha256(source).hexdigest()
nb = nf.v4.new_notebook(metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "colab": {"name": "AnharmonicLabs_ThPU_Reproducible.ipynb", "provenance": []},
    "accelerator": "GPU",
})
def md(s):
    nb.cells.append(nf.v4.new_markdown_cell(textwrap.dedent(s).strip()))
def code(s, **metadata):
    nb.cells.append(nf.v4.new_code_cell(textwrap.dedent(s).strip(), metadata=metadata))
md("""
# AnharmonicLabs · Reproduce the ThPU Green–Gram experiments

Open this file in Google Colab and choose **Runtime → Run all**. To measure CUDA, first choose **Runtime → Change runtime type → GPU**. The notebook includes the complete validation package, its original journal, and the uploaded T4 evidence. No ZIP upload, Git checkout, or Drive mount is needed.

The default run checks 2,048 deterministic seeds per CPU solver, the historical driver, five grid geometries, and the isolated-vertex failure. It measures 1 and 16 distinct input batches. On a CUDA runtime it also repeats the original five-backend journal experiment and runs the independent 2,048-seed CUDA accuracy check. New measurements go in a fresh folder and a downloadable results ZIP. Seed counts refer to the same seed IDs across implementations.
""")
md("## 1. Choose the run")
code('''
SEEDS = 2048              # Use 24 for a smoke test. Use 2048 to match the journal validation.
START_SEED = 0
REQUIRE_CUDA = False      # True stops immediately if this runtime has no CUDA device.
RUN_CPU_PROFILES = True   # Factorization timings, fresh-process memory, 3D/4D FFT scaling
DOWNLOAD_RESULTS = True   # Offer the result ZIP as a download in Colab
OUTPUT_ROOT = "thpu_runs" # May also be a directory on an already-mounted Google Drive.

if type(SEEDS) is not int or SEEDS <= 0 or type(START_SEED) is not int or START_SEED < 0:
    raise ValueError("SEEDS must be positive and START_SEED must be nonnegative.")
''')
md("""
## 2. Restore the exact source

The collapsed cell holds the validation package as compressed bytes. It checks the package’s SHA-256 before extracting it to a new directory. Its `benchmarks/profiles` folder contains earlier evidence. All subsequent cells write new results to a separate directory.
""")
encoded = '\n'.join(textwrap.wrap(base64.b64encode(source).decode(), 120))
restore = '''#@title Restore verified validation source
import base64, hashlib, io, json, os, sys, tempfile, zipfile
from pathlib import Path
from datetime import datetime, timezone

PACKAGE_SHA256 = "%%DIGEST%%"
PACKAGE_B64 = """%%BYTES%%"""
payload = base64.b64decode("".join(PACKAGE_B64.split()), validate=True)
if hashlib.sha256(payload).hexdigest() != PACKAGE_SHA256:
    raise ValueError("Embedded source failed its SHA-256 check.")
work = Path(tempfile.mkdtemp(prefix="thpu_source_")).resolve()
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for member in archive.namelist():
        if not (work / member).resolve().is_relative_to(work):
            raise ValueError("Unexpected archive member")
    archive.extractall(work)
PROJECT = work / "ThPU"
if not (PROJECT / "src/thpu_engine/journal.py").is_file():
    raise FileNotFoundError("Journal module missing from the extracted package")
output_root = Path(OUTPUT_ROOT).expanduser().resolve()
output_root.mkdir(parents=True, exist_ok=True)
run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
RESULTS = Path(tempfile.mkdtemp(prefix="ThPU_" + run_id + "_", dir=output_root))
print("Verified source SHA-256:", PACKAGE_SHA256)
print("New run folder:", RESULTS)
'''.replace('%%DIGEST%%', digest).replace('%%BYTES%%', encoded)
code(restore,cellView="form",jupyter={"source_hidden":True})
md("""
## 3. Record the runtime

The CPU checks use NumPy, SciPy, pytest and threadpoolctl. The dependency cell keeps installed versions that satisfy the package requirements. For CUDA it uses the runtime’s PyTorch build. Runtime library versions, device identity, source hash, seeds and timing settings are recorded with the results. Wall times can vary between machines and runs.
""")
code('''
import subprocess, csv, platform, shutil, statistics, importlib.metadata as metadata
from collections import defaultdict
from IPython.display import display, Markdown

env = os.environ.copy()
env.update({key: "1" for key in
            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")})
env["PYTHONPATH"] = str(PROJECT / "src")
env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
env.pop("PYTEST_ADDOPTS", None)
commands = []

def launch(name, args, show=True):
    command = [sys.executable, *map(str, args)]
    commands.append({"name": name, "command": command, "cwd": str(PROJECT)})
    (RESULTS / "commands.json").write_text(json.dumps(commands, indent=2))
    proc = subprocess.run(command, cwd=PROJECT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (RESULTS / (name + ".log")).write_text(proc.stdout)
    if show or proc.returncode:
        print(proc.stdout.rstrip())
    proc.check_returncode()
    return proc.stdout

launch("dependencies", ["-m", "pip", "--disable-pip-version-check", "install",
                        "numpy>=1.24", "scipy>=1.10", "threadpoolctl>=3", "pytest>=7"], show=False)

def read_json(path):
    return json.loads(path.read_text())

def table(headers, rows):
    lines = ["| " + " | ".join(map(str, row)) + " |" for row in [headers, ["---"] * len(headers), *rows]]
    display(Markdown("\\n".join(lines)))

probe = """
import json, platform, sys
from importlib.metadata import version
from thpu_engine import journal
from threadpoolctl import threadpool_info
t = journal.torch
gpu = bool(t is not None and t.cuda.is_available())
print(json.dumps(dict(platform=platform.platform(), python=sys.version,
    packages={name:version(name) for name in ('numpy','scipy','pytest','threadpoolctl')},
    torch=str(t.__version__) if t is not None else None, cuda_available=gpu,
    cuda_runtime=t.version.cuda if t is not None else None,
    cuda_device=t.cuda.get_device_name(0) if gpu else None,
    cuda_capability=t.cuda.get_device_capability(0) if gpu else None,
    blas=threadpool_info())))
"""
runtime = json.loads(launch("runtime_probe", ["-c", probe], show=False))
HAVE_CUDA = runtime["cuda_available"]
runtime.update(package_sha256=PACKAGE_SHA256, start_seed=START_SEED, seeds_per_backend=SEEDS,
               strict_tolerance=1e-10, cpu_profiles=RUN_CPU_PROFILES,
               reuse_sides=[8,32], reuse_defects=[0,16], reuse_seeds=[37,71],
               distinct_batches=[1,16], reuse_repeats=3, reuse_warmups=1)
(RESULTS / "runtime.json").write_text(json.dumps(runtime, indent=2))
packages = dict(runtime["packages"])
if runtime["torch"]:
    packages["torch"] = runtime["torch"]
(RESULTS / "runtime-versions.txt").write_text("".join(f"{p}=={v}\\n" for p, v in packages.items()))
print("Runtime:", runtime["platform"], "| CUDA:", runtime["cuda_device"] or "unavailable")
if REQUIRE_CUDA and not HAVE_CUDA:
    raise RuntimeError("A CUDA GPU is required for this run. Switch to a GPU runtime, then Run all.")
''')
md("""
## 4. Audit the original T4 evidence

This cell verifies the archived rows and reconstructs their modeled totals. It identifies the hardware from the archived environment file. Fresh timings appear in sections 6 and 7.
""")
code('''
launch("audit_archive", ["benchmarks/audit_journal.py", "evidence/thpu_cuda_journal_quick.zip",
                         "--json", RESULTS / "archived_t4_audit.json"], show=False)
archived = read_json(RESULTS / "archived_t4_audit.json")
print("Archived device:", archived["cuda_device"], "| rows:", archived["rows"])
print("Maximum relative error:", archived["max_relative_error"])
print("Maximum relative residual:", archived["max_relative_residual"])
''')
md("""
## 5. Run the regression suite and reproduce the numerical limit

Pytest runs both CPU implementations on the same seeds against an independently assembled sparse system. It also runs the historical `run(args)`, grid, memory and singularity tests. A seed must pass both the relative solution error and equation residual thresholds. The separate conditioning report retains cases that exceed either threshold.
""")
code('''
launch("pytest", ["-m", "pytest", "-q", "-rs", "--thpu-seeds", SEEDS,
                  "--thpu-start-seed", START_SEED,
                  "--thpu-report", RESULTS / "journal_cpu.json",
                  "--thpu-stabilized-report", RESULTS / "stabilized_cpu.json"])
rows = []
for filename in ["journal_cpu.json", "stabilized_cpu.json"]:
    report = read_json(RESULTS / filename)
    assert report["passed"] and report["passed_cases"] == SEEDS
    m = report["maxima"]
    rows.append([report["backend"], report["passed_cases"], f"{m['max_rhs_relative_error']:.3e}",
                 f"{m['max_rhs_relative_residual']:.3e}"])
table(["CPU implementation", "Seeds passed", "Worst RHS solution error", "Worst RHS residual"], rows)
''')
code('''
launch("conditioning", ["-m", "thpu_engine.conditioning", RESULTS / "conditioning.csv"], show=False)
with (RESULTS / "conditioning.csv").open() as handle:
    stress = [r for r in csv.DictReader(handle) if float(r["shift"]) == 1e-8 and
              r["case"] == "constants_plus_fluctuations"]
assert len(stress) == 3
print("One isolated vertex on a 6 × 6 grid; shift 1e−8; mixed forcing.")
table(["Solver", "Solution error", "Residual", "Passed both limits"],
      [[r["solver"], f"{float(r['relative_error']):.3e}", f"{float(r['relative_residual']):.3e}",
        r["passes_journal_gate"]] for r in stress])
''')
md("""
## 6. Repeat the five-backend CUDA journal and check new seeds

On a GPU this cell uses the exact quick configuration recorded inside the T4 archive, including seed 37 and four complex right-hand sides. It then runs the independent CUDA seed sweep. On a CPU runtime the cell records a skip. The original T4 numbers stay in the separate archive audit.
""")
code('''
if HAVE_CUDA:
    replay = """
import json, sys, zipfile
from thpu_engine import journal
with zipfile.ZipFile('evidence/thpu_cuda_journal_quick.zip') as archive:
    settings = json.loads(archive.read('environment.json'))['config']
settings['out_dir'] = sys.argv[1]
journal.configure_journal_runtime()
journal.run_benchmark(journal.Config(**settings), require_cuda=True)
"""
    launch("cuda_quick_replay", ["-c", replay, RESULTS / "cuda_quick"], show=False)
    with (RESULTS / "cuda_quick/results.csv").open() as handle:
        fresh = list(csv.DictReader(handle))
    assert len(fresh) == archived["rows"]
    launch("cuda_seeds", ["-m", "thpu_engine.validation", "--backend", "cuda",
                          "--seeds", SEEDS, "--start-seed", START_SEED,
                          "--report", RESULTS / "cuda_seeds.json"], show=False)
    cuda_check = read_json(RESULTS / "cuda_seeds.json")
    assert cuda_check["passed"] and cuda_check["passed_cases"] == SEEDS
    print("Fresh journal rows:", len(fresh), "| CUDA seeds passed:", cuda_check["passed_cases"])
else:
    print("Skipped both CUDA experiments. This run has no CUDA device.")
''')
md("""
## 7. Measure factor reuse directly

Each backend receives the same distinct inputs. **Host setup and solves** includes factorization, every solve, and, on CUDA, every host-to-device and device-to-host transfer. **Ready solves** starts with factors and inputs already on the target device and stops before returning results to the host. The CSV keeps all three timed trials, their median and the numerical errors. The table shows the 1,024-vertex case with 16 edits, taking the median of the per-seed medians.
""")
code('''
reuse_path = RESULTS / ("reuse_cuda.csv" if HAVE_CUDA else "reuse_cpu_only.csv")
args = ["benchmarks/cuda_reuse.py", "--sides", 8, 32, "--defects", 0, 16, "--seeds", 37, 71,
        "--reuse", 1, 16, "--repeats", 3, "--warmups", 1, "--csv", reuse_path]
if not HAVE_CUDA:
    args.append("--cpu-only")
launch("reuse", args)
with reuse_path.open() as handle:
    timings = list(csv.DictReader(handle))
assert len(timings) == (96 if HAVE_CUDA else 64)
grouped = defaultdict(list)
for r in timings:
    if int(r["vertices"]) == 1024 and int(r["defects"]) == 16:
        grouped[r["scope"], int(r["distinct_batches"]), r["backend"]].append(float(r["elapsed_median_ms"]))
table(["Scope", "Distinct batches", "Backend", "Median ms"],
      [[*key, f"{statistics.median(values):.3f}"] for key, values in sorted(grouped.items())])
''')
md("""
## 8. Measure CPU scaling and memory

On Linux this runs the defect-count sweep, fresh-process memory traces and higher-dimensional FFT timings. Hardware cache counts depend on the host’s performance-counter access. The output records availability. Existing benchmark tables remain in the extracted source package.
""")
code('''
profiles_ran = RUN_CPU_PROFILES and sys.platform.startswith("linux")
if profiles_ran:
    launch("cpu_profiles", ["benchmarks/profile_cpu.py", "--out", RESULTS / "cpu_profiles"], show=False)
    launch("fft_scaling", ["benchmarks/geometry_scaling.py"], show=False)
    shutil.copyfile(RESULTS / "fft_scaling.log", RESULTS / "fft_scaling.csv")
    hardware = read_json(RESULTS / "cpu_profiles/profile_env.json")
    print("CPU:", hardware["cpu"])
    print("Cache counters:", hardware["cache_profiling"]["status"])
else:
    print("Skipped Linux CPU profiles.", "Enabled in settings:", RUN_CPU_PROFILES)
''')
md("""
## 9. Export this run

The archive contains fresh reports, per-seed errors, command logs and the runtime description. The original T4 audit is labeled separately. Save the ZIP to keep measurements after the runtime closes.
""")
code('''
manifest = {"package_sha256": PACKAGE_SHA256, "run_folder": RESULTS.name,
            "cpu_seed_gate": "passed", "seeds_per_implementation": SEEDS,
            "cuda_quick_replay": "completed" if HAVE_CUDA else "skipped",
            "cuda_seed_gate": "passed" if HAVE_CUDA else "skipped",
            "reuse_data": reuse_path.name, "cpu_profiles": "completed" if profiles_ran else "skipped",
            "files": {p.relative_to(RESULTS).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(RESULTS.rglob("*")) if p.is_file() and p != RESULTS / "manifest.json"}}
(RESULTS / "manifest.json").write_text(json.dumps(manifest, indent=2))
output_zip = Path(shutil.make_archive(str(RESULTS), "zip", root_dir=RESULTS))
print("Result ZIP:", output_zip)
print("SHA-256:", hashlib.sha256(output_zip.read_bytes()).hexdigest())
if DOWNLOAD_RESULTS:
    try:
        from google.colab import files
    except ImportError:
        from IPython.display import FileLink
        display(FileLink(os.path.relpath(output_zip)))
    else:
        files.download(str(output_zip))
''')
nf.validate(nb)
dest=root/'AnharmonicLabs_ThPU_Reproducible.ipynb'
nf.write(nb, dest)
print(dest, dest.stat().st_size, len(nb.cells))
