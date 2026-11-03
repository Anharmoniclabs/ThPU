from pathlib import Path
import csv, hashlib, json, os, re, shutil, subprocess, tempfile
import numpy as np

root = Path("/content")
old = root / "anharmonic_live35"
model = Path(os.environ.get("MODEL_PATH") or root/"thpu35_cache/c4ai-command-r-v01-Q2_K.gguf")
def need(paths, description):
    item = next(iter(sorted(paths)), None)
    if item is None:
        raise FileNotFoundError(f"Missing {description}. Use the runtime that completed the live 35B test.")
    return item

src = need(root.glob("thpu35_live_sources/*/audit35.cpp"), "35B source")
tree = need(old.glob("build/*/upstream"), "llama.cpp build")
libs = tree.parent / "llama/bin"
tile = need(old.glob("tile_build/*/hardware/topogpu/build/native/*/libtgpu_host.so"), "tile library")
print("Checking the cached model:", model, flush=True)
with model.open("rb") as f:
    if hashlib.file_digest(f,"sha256").hexdigest() != "7a1cc81d5f8cd99b11ed92ce1a70dfca257e81f8ace7b391f5a033b4c227a779":
        raise ValueError("This is not the tested Command-R Q2_K checkpoint.")
out = Path(tempfile.mkdtemp(prefix="thpu_5x8_", dir=root))
print("Evidence directory:", out, flush=True)
cpp, exe = out/"audit.cpp", out/"audit"
cpp.write_text(patched_audit(src.read_text()))
includes = [tree/"include", tree/"ggml/include", tree/"ggml/src", src.parent/"tile/host/native"]
subprocess.run(["g++","-std=c++17","-O2","-ffp-contract=off","-fno-fast-math",str(cpp),
                *["-I"+str(p) for p in includes],"-L"+str(libs),"-Wl,-rpath,"+str(libs),
                "-Wl,-rpath,"+str(tile.parent),"-lllama","-lggml","-lggml-base",str(tile),"-o",str(exe)],check=True)
subprocess.run([exe,"SELFTEST"],check=True)

prompts = [
    "Explain in two sentences how a bicycle stays balanced while moving.",
    "Describe three steps for finding a missing key in a crowded apartment.",
    "Write a short Python function that counts vowels in a string.",
    "Explain in two sentences why a metal spoon feels colder than a wooden spoon.",
    "Write the opening two sentences of a story set on a rainy train platform.",
]
results = []
for index, prompt in enumerate(prompts, 1):
    folder = out/f"prompt_{index}"
    folder.mkdir()
    row = {"prompt":prompt}
    for mode in (["A","T128","T2"] if index%2 else ["A","T2","T128"]):
        work = folder/mode
        work.mkdir()
        width = 2 if mode=="T2" else 128
        env = dict(os.environ, THPU_PROMPT=prompt, THPU_SCALE_WIDTH=str(width), THPU_FREE_GREEDY="0")
        print(f"Prompt {index}/5 | {mode}", flush=True)
        with (work/"run.log").open("w") as log, (work/"reply.txt").open("w") as reply:
            rc = subprocess.run([exe,mode[0],model,"scores.bin"],cwd=work,env=env,stdout=reply,stderr=log).returncode
        log = (work/"run.log").read_text(errors="replace")
        if rc: raise RuntimeError(f"{mode} exited {rc}\n"+log[-2500:])
        assert "MODEL_LOADED params=34980831232 " in log
        values = np.fromfile(work/"scores.bin","<f4").reshape(8,256000).astype("float64")
        tokens = values.argmax(1).tolist()
        assert np.isfinite(values).all() and tokens==list(map(int,re.findall(r"^TOP1 (\d+)$",log,re.M)))
        ids = re.search(r"^PROMPT_IDS (.+)$", log, re.M)[1].split()
        if mode=="A":
            reference, history = values, tokens
            row["prompt_ids"] = ids
            row["native_eog_positions"] = [i for i,x in enumerate(re.findall(r"^EOG ([01])$",log,re.M),1) if x=="1"]
            (folder/"teacher.txt").write_text(" ".join(map(str,history))+"\n")
        else:
            assert row["prompt_ids"]==ids
            with (work/"coverage.tsv").open() as f: coverage=list(csv.DictReader(f,delimiter="\t"))
            observed={(int(c["step"]),int(c["layer"]),c["kind"]) for c in coverage}
            assert len(coverage)==640 and observed=={(s,l,k) for s in range(8) for l in range(40) for k in "QK"}
            assert all(int(c["calls"])==1 and int(c["pairs"])==4096*(len(ids) if c["step"]=="0" else 1) for c in coverage)
            assert int(re.search(r"^RTL_INSTRUCTIONS (\d+)$",log,re.M)[1])==6*sum(int(c["pairs"]) for c in coverage)
            drift=100*np.linalg.norm(values-reference,axis=1)/np.linalg.norm(reference,axis=1)
            row[mode] = {"drift_pct":drift.tolist(),"top1_matches":sum(a==b for a,b in zip(tokens,history))}
            print(f"  mean {drift.mean():.4f}% | worst {drift.max():.4f}% | top-1 {row[mode]['top1_matches']}/8",flush=True)
    results.append(row)
    (out/"prompts.json").write_text(json.dumps(results,indent=2))

errors={m:np.array([r[m]["drift_pct"] for r in results]) for m in ("T128","T2")}
head,pair=errors.values()
wins=int(((pair.mean(1)<head.mean(1)) & (pair.max(1)<head.max(1))).sum())
for m,e in errors.items():
    print(f"{m}: mean {e.mean():.4f}% | worst {e.max():.4f}% | top-1 {sum(r[m]['top1_matches'] for r in results)}/40")
print(f"Per-pair improved BOTH mean and worst drift on {wins}/5 prompts.")
print("0.1% target at all 40 positions:", bool(pair.max()<=0.1))
print("Native stop-token positions (later scores are forced diagnostics):",[r["native_eog_positions"] for r in results])
bundle=shutil.make_archive(str(out)+"_evidence","zip",out)
print("Evidence:",bundle)
from google.colab import files
files.download(bundle)
