"""Run an actual greedy Command-R completion through selected ThPU projections."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run"))
import run as rt


def main():
    layers = int(os.environ.get("THPU_DECODER_LAYERS", "1"))
    tokens = int(os.environ.get("THPU_NEW_TOKENS", "2"))
    prompt = os.environ.get("THPU_PROMPT", "Hello")
    style = os.environ.get("THPU_INPUT_STYLE", "raw")
    if not (0 <= layers <= 40 and 1 <= tokens <= 256 and style in {"raw", "chat"}):
        raise ValueError("Choose 0..40 decoder blocks, 1..256 tokens, and raw or chat.")
    if not prompt.strip():
        raise ValueError("Enter a prompt before running.")
    rt.WORK.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="completion_", dir=rt.WORK))
    (out/"prompt.txt").write_text(prompt, encoding="utf-8")
    print("Run directory:", out, flush=True)
    with (rt.WORK/"build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model = rt.checkpoint()
        _, shim, _, _ = rt.build(out)

    env = dict(os.environ, LD_PRELOAD=str(shim), CUDA_VISIBLE_DEVICES="", THPU_VPROJ="T",
               THPU_DECODER_LAYERS=str(layers), OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
    command = [out/"generate", model, out/"prompt.txt", str(tokens), style]
    log_path, answer = out/"trace.log", out/"completion.txt"
    with answer.open("wb") as output, log_path.open("w") as log:
        with subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.PIPE,
                              text=True, errors="replace", bufsize=1) as job:
            for line in job.stderr:
                log.write(line)
                log.flush()
                if line.startswith("THPU_VPROJ "):
                    stats = dict(word.split("=", 1) for word in line.split()[1:])
                    print(f"  {stats['name']}  {int(stats['products']):,} products  "
                          f"{float(stats['ms'])/1000:.2f}s", flush=True)
                elif line.strip():
                    print(line.rstrip(), flush=True)
            if job.wait():
                raise RuntimeError(f"Generation failed. Full trace is in {log_path}.")
    print("\nGenerated continuation:", flush=True)
    print(answer.read_text(encoding="utf-8", errors="replace") or "[end-of-generation token]")
    print("Saved text and trace in", out, flush=True)
    return out


if __name__ == "__main__":
    main()
