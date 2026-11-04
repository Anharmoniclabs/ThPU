"""Run the existing graphics dispatcher in a private Linux session directory."""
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
import time
import urllib.request


BLENDER_DIST = "blender-5.2.3-linux-x64"
BLENDER_URL = f"https://mirror.blender.org/release/Blender5.2/{BLENDER_DIST}.tar.xz"
BLENDER_SHA = "78486c018b4443efe5e75ab54c290ed8c15abafd249b862c2c9ce2530a918eec"


def checked_blender(path):
    path = path.expanduser().resolve(strict=True)
    version = subprocess.check_output([path, "--version"], text=True, timeout=30)
    if not re.match(r"^Blender 5\.2\.3(?:\s|$)", version):
        raise RuntimeError(f"Expected Blender 5.2.3 at {path}, got {version.splitlines()[:1]}")
    return path


def blender_binary():
    if os.environ.get("BLENDER_BIN"):
        return checked_blender(Path(os.environ["BLENDER_BIN"]))
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "thpu-cloud"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = cache / BLENDER_DIST
    with (cache / "blender-install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=cache) as temp:
                stage = Path(temp)
                archive = stage / "blender.tar.xz"
                print("Downloading Blender 5.2.3 for the headless graphics dispatcher...", flush=True)
                with urllib.request.urlopen(BLENDER_URL, timeout=90) as stream, archive.open("xb") as f:
                    shutil.copyfileobj(stream, f, 1024 * 1024)
                with archive.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != BLENDER_SHA:
                        raise ValueError("Blender archive checksum mismatch")
                with tarfile.open(archive, "r:xz") as tar:
                    tar.extractall(stage, filter="data")
                checked_blender(stage / BLENDER_DIST / "blender")
                (stage / BLENDER_DIST).rename(target)
    return checked_blender(target / "blender")


def command(root, state):
    service = root / "research/applications/always-on-thpu/windows/thpu_service.py"
    return [sys.executable, "-B", str(service.resolve()), "--state-dir", str(state.resolve())]


def invoke(cmd, *args):
    result = subprocess.run([*cmd, *args], capture_output=True, text=True, timeout=20)
    if result.returncode:
        raise RuntimeError(f"ThPU graphics {args[0]}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def owns_worker(worker, cmd):
    pid = worker.get("pid")
    if not isinstance(pid, int) or pid < 1 or not 0 <= time.time() - worker.get("heartbeat", 0) < 90:
        return False
    expected = [os.fsencode(x) for x in [*cmd, "serve"]]
    def matches(entry):
        try:
            if (entry / "cmdline").read_bytes().split(b"\0")[:-1] != expected:
                return False
            if not (entry / "ns/pid").samefile("/proc/self/ns/pid"):
                return False
            ids = next(l for l in (entry / "status").read_text().splitlines() if l.startswith("NSpid:"))
            return int(ids.split()[-1]) == pid
        except (OSError, StopIteration):
            return False
    if matches(Path("/proc") / str(pid)):
        return True
    # Some nested containers share the outer procfs mount. Resolve the worker's namespace PID.
    if int(Path("/proc/self").readlink().name) != os.getpid():
        return any(matches(p) for p in Path("/proc").glob("[0-9]*"))
    return False


def ensure_worker(cmd, home):
    status = invoke(cmd, "status")["worker"]
    if status["state"] == "draining" and owns_worker(status, cmd):
        raise RuntimeError("Graphics dispatcher is draining; retry after shutdown")
    if status["state"] == "running" and owns_worker(status, cmd):
        return status
    log_path = home / "dispatcher.log"
    with log_path.open("ab") as log:
        proc = subprocess.Popen([*cmd, "serve"], stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(40):
        status = invoke(cmd, "status")["worker"]
        if status["state"] == "running" and owns_worker(status, cmd):
            return status
        if proc.poll() is not None:
            raise RuntimeError(f"Graphics dispatcher exited; inspect {log_path}")
        time.sleep(0.25)
    raise TimeoutError(f"Graphics dispatcher did not report a heartbeat; inspect {log_path}")


def start(root, runtime, state):
    home = state / "graphics"
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    cmd = command(root, home)
    blender = blender_binary()
    with (home / "startup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = invoke(cmd, "configure", "--runtime", str(runtime / "graphics"),
                        "--blender", str(blender))
        ensure_worker(cmd, home)
        marker = home / "startup-selftest.json"
        previous = json.loads(marker.read_text()) if marker.is_file() else {}
        job = previous.get("job")
        if not job or previous.get("config") != config:
            job = None
        if job:
            row = invoke(cmd, "status", "--job", job)["jobs"][0]
            if row["state"] not in ("queued", "running", "passed") or (
                    row["state"] == "passed" and not (Path(row["directory"]) / "frame.png").is_file()):
                job = None
        if not job:
            job = invoke(cmd, "selftest")["job"]
            pending = marker.with_suffix(".tmp")
            pending.write_text(json.dumps({"job": job, "config": config}), encoding="utf-8")
            pending.replace(marker)
        limit = time.monotonic() + 180
        while time.monotonic() < limit:
            result = invoke(cmd, "status", "--job", job)
            row = result["jobs"][0]
            if not owns_worker(result["worker"], cmd):
                raise RuntimeError(f"Lost graphics dispatcher during selftest {job}")
            folder = Path(row["directory"])
            if row["state"] == "passed":
                return {"state": "ready", "pid": result["worker"]["pid"], "job": job,
                        "frame": str(folder / "frame.png"), "receipt": str(folder / "frame.png.json"),
                        "state_dir": str(home)}
            if row["state"] not in ("queued", "running"):
                raise RuntimeError(f"Graphics selftest {row['state']}: {row['detail']}. See {folder}")
            time.sleep(0.5)
        raise TimeoutError(f"Graphics selftest {job} still pending; inspect {home}/jobs/{job}")
