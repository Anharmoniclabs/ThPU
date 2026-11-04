"""Per-user ThPU graphics/audio queue; optional audio workers use NumPy/SciPy."""
import argparse
import importlib.util
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import uuid


HERE = Path(__file__).resolve()
SESSION = HERE.parents[1] / "blender" / "session.py"
DEMO = Path("blender/demo/thpu-lab-demo.blend")
TOEPLITZ = HERE.parents[2] / "thpu-runtime" / "toeplitz"


def audio_media():
    spec = importlib.util.spec_from_file_location("thpu_audio_media", TOEPLITZ / "media.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def default_state():
    base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / ".local/share")))
    return base / "AnharmonicLabs" / "ThPU-AlwaysOn"


def connect(home):
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    db = sqlite3.connect(home / "queue.sqlite3", timeout=10)
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, kind TEXT NOT NULL, scene TEXT, state TEXT NOT NULL,
            submitted REAL NOT NULL, started REAL, finished REAL, detail TEXT
        );
    """)
    with db:
        db.execute("BEGIN IMMEDIATE")
        if "parameters" not in {row[1] for row in db.execute("PRAGMA table_info(jobs)")}:
            db.execute("ALTER TABLE jobs ADD COLUMN parameters TEXT")
    return db


def get(db, key, default=None):
    row = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def put(db, key, value):
    db.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, json.dumps(value)))


@contextmanager
def exclusive(path):
    with path.open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Worker already running for this state directory.") from error
        yield  # Closing the file releases the lock, including on process exit.


def configuration(db):
    cfg = get(db, "config")
    if not cfg:
        raise ValueError("Configure the runtime and Blender executable first.")
    return cfg


def configure(db, args):
    runtime, blender = (item.expanduser().resolve() for item in (args.runtime, args.blender))
    native = "thpu_scene.dll" if os.name == "nt" else "libthpu_scene.so"
    for path in (runtime / "thpu.py", runtime / "open_in_blender.py", runtime / "gfx/bin" / native,
                 runtime / "blender/thpu_engine.py", runtime / "gfx/thpu_raster_api.py",
                 runtime / DEMO, blender, SESSION, SESSION.with_name("thpu_session.py")):
        if not path.is_file():
            raise ValueError(f"Required file missing: {path}")
    cfg = {"runtime": str(runtime), "blender": str(blender)}
    if getattr(args, "fabric", "classic") == "180":
        cfg["fabric"] = "180"
    with db:
        db.execute("BEGIN IMMEDIATE")
        if cfg != get(db, "config") and db.execute(
                "SELECT 1 FROM jobs WHERE state IN ('queued', 'running')").fetchone():
            raise RuntimeError("Finish or cancel pending work before changing the runtime.")
        put(db, "config", cfg)
    return cfg


def enqueue(db, home, args):
    parameters = None
    if args.command == "toeplitz-filter":
        parameters = audio_media().prepare(args.input, args.block_samples, args.threads, args.filter)
    db.execute("BEGIN IMMEDIATE")
    cfg = configuration(db)
    scene = getattr(args, "scene", None)
    if args.command == "selftest":
        scene = Path(cfg["runtime"]) / DEMO
    if scene is not None:
        scene = scene.expanduser().resolve()
        if scene.suffix.lower() != ".blend" or not scene.is_file():
            raise ValueError(f"Expected an existing .blend file: {scene}")
    job = uuid.uuid4().hex
    with db:
        db.execute("INSERT INTO jobs(id, kind, scene, state, submitted, parameters) VALUES(?,?,?,'queued',?,?)",
                   (job, args.command, str(scene) if scene else None, time.time(), json.dumps(parameters) if parameters else None))
    return {"job": job, "state": "queued", "directory": str(home / "jobs" / job)}


def console_python():
    exe = Path(sys.executable)
    if os.name == "nt" and exe.name.lower() == "pythonw.exe":
        return str(exe.with_name("python.exe"))
    return str(exe)


def viewport_worker(runtime, blender, receipt, scene):
    # Use the same verified, private Mesa staging helper as the public release.
    sys.path.insert(0, str(runtime))
    import thpu
    env = os.environ.copy()
    env.update(THPU_RUNTIME_ROOT=str(runtime), THPU_ROUTING_STATUS=str(receipt),
               THPU_FRAME_HASH="1",
               LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe")
    for key in ("MESA_GL_VERSION_OVERRIDE", "MESA_GLSL_VERSION_OVERRIDE", "THPU_STILL_OUT"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix="ThPU-session-") as folder:
        work = Path(folder)
        config = work / "profile/config"
        config.mkdir(parents=True)
        env.update(BLENDER_USER_CONFIG=str(config), BLENDER_USER_RESOURCES=str(config.parent))
        if os.name == "nt":
            mesa = runtime / "display/mesa/opengl32.dll"
            if not mesa.is_file():
                mesa = Path.home() / "Documents/AnharmonicLabs/ThPU-OptiPlex/windows-build/mesa/opengl32.dll"
            blender = thpu.staged_blender(blender, work / "Blender", mesa)
        cmd = [str(blender), "--factory-startup", "--disable-autoexec", "--gpu-backend", "opengl"]
        project = scene if scene else runtime / DEMO
        env["THPU_INITIAL_SCENE"] = str(project)
        # Register the engine before a project that may already use it is opened.
        cmd += ["--python-exit-code", "11", "--python", str(SESSION), str(project)]
        cmd += ["--python-expr", "import bpy, os; from pathlib import Path; "
                "assert Path(bpy.data.filepath).resolve() == Path(os.environ['THPU_INITIAL_SCENE']), "
                "'Blender did not open the submitted project'"]
        # Explicit developer opt-in, inherited only by a deliberately launched worker.
        # Normal sign-in startup has no QA hook and opens the requested project alone.
        if env.get("THPU_VIEWPORT_QA"):
            qa = Path(env["THPU_VIEWPORT_QA"]).resolve(strict=True)
            cmd += ["--python", str(qa)]
            if env.get("THPU_QA_EVENT_SIMULATE") == "1":
                cmd += ["--enable-event-simulate"]
        return subprocess.call(cmd, env=env)


def start_job(cfg, folder, job):
    folder.mkdir(parents=True, exist_ok=False)
    if job["kind"] == "toeplitz-filter":
        parameters = json.loads(job["parameters"])
        parameters["dispatcher_job_id"] = job["id"]
        (folder / "parameters.json").write_text(json.dumps(parameters, indent=2), encoding="utf-8")
        cmd = [console_python(), "-B", str(TOEPLITZ / "job.py"), "--parameters", str(folder / "parameters.json"), "--out", str(folder)]
    elif job["kind"] == "viewport":
        cmd = [console_python(), str(HERE), "_viewport", "--runtime", cfg["runtime"],
               "--blender", cfg["blender"], "--receipt", str(folder / "view.json")]
    else:
        cmd = [console_python(), str(Path(cfg["runtime"]) / "thpu.py"), "render",
               "--blender", cfg["blender"], "--out", str(folder / "frame.png")]
    if job["scene"]:
        cmd.extend(["--scene", job["scene"]])
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    env = {**os.environ, "THPU_FABRIC": cfg.get("fabric", "classic")}
    if job["kind"] == "selftest":
        env["THPU_GRAPHICS_LIGHT"] = "off"  # Archived frame is the base raster.
    with (folder / ("audio.log" if job["kind"] == "toeplitz-filter" else "blender.log")).open("xb") as log:
        return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, creationflags=flags,
                                env=env)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_frame(frame, kind, require_work=False, fabric="classic"):
    native = frame["native"]
    tiles = native["tiles"]
    grouped = fabric == "180"
    if (frame["kind"] != kind or native["mode"] != ("grouped_tile_isa" if grouped else "four_tile_isa")
            or len(tiles) != (144 if grouped else 4)
            or not re.fullmatch(r"[0-9a-f]{64}", frame["rgba_sha256"])):
        raise ValueError(f"Invalid {fabric} fabric frame receipt.")
    if grouped:
        groups = native.get("groups", [])
        if len(groups) != 18 or any((g["dispatched"],g["completed"],g["published"]) != (8,8,1)
                                    for g in groups):
            raise ValueError("Incomplete Fabric180 groups in frame receipt.")
        if require_work and not any(t["completed"] > 0 and t["color_writes"] > 0 for t in tiles):
            raise ValueError("Calibration scene has no visible Fabric180 work.")
    elif require_work and any(t["completed"] <= 0 or t["color_writes"] <= 0 for t in tiles):
        raise ValueError("Calibration scene did not exercise every tile.")


def finish_job(cfg, folder, job, code):
    if job["kind"] == "toeplitz-filter":
        if code: raise RuntimeError(f"Audio worker exited {code}; inspect audio.log")
        parameters = json.loads(job["parameters"])
        parameters["dispatcher_job_id"] = job["id"]
        report = audio_media().validate(folder, parameters)
        return f"CPU Toeplitz FFT: {report['block_count']} audio blocks; validated filtered.wav" + (" and filtered.mp4" if report['video'] else "")
    if code:
        raise RuntimeError(f"Blender launcher exited {code}; inspect blender.log")
    if job["kind"] == "viewport":
        status = read_json(folder / "view.json")
        frame = status.get("last_native_frame")
        if (not status.get("routing_enabled") or status.get("selected_engine") != "THPU_RASTER"
                or status.get("file_generation", 0) < 2
                or not frame or frame.get("kind") != "viewport"):
            raise ValueError("Viewport closed without a current native viewport frame receipt.")
        validate_frame(frame, "viewport", fabric=cfg.get("fabric", "classic"))
        if not any(t["completed"] > 0 and t["color_writes"] > 0 for t in frame["native"]["tiles"]):
            raise ValueError("Viewport receipt contains no completed tile color writes.")
        return f"Viewport closed; verified frame for {status.get('file')!r} in view.json"
    png = folder / "frame.png"
    with png.open("rb") as file:
        header = file.read(24)
    frame = read_json(folder / "frame.png.json")
    calibrate = job["kind"] == "selftest"
    validate_frame(frame, "final", calibrate, cfg.get("fabric", "classic"))
    if (len(header) != 24 or header[:16] != b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"
            or struct.unpack(">II", header[16:24]) != (frame["width"], frame["height"])):
        raise ValueError("PNG dimensions or signature do not match frame receipt.")
    if calibrate:
        ref = read_json((Path(cfg["runtime"]) / DEMO).with_suffix(".json"))["stats"]
        for key in ("width", "height", "vertices", "triangles", "rgba_sha256"):
            if frame[key] != ref[key]:
                raise ValueError(f"Calibration frame differs from released reference in {key}.")
    return "Native Fabric180 frame in frame.png.json" if cfg.get("fabric") == "180" else "Native four-tile frame in frame.png.json"


def finish(db, job, state, detail):
    with db:
        db.execute("UPDATE jobs SET state=?, finished=?, detail=? WHERE id=?",
                   (state, time.time(), detail, job["id"]))


def run_worker(db, home):
    configuration(db)
    active = {}
    with exclusive(home / "worker.lock"):
        with db:
            db.execute("UPDATE jobs SET state='interrupted', finished=?, detail=? WHERE state='running'",
                       (time.time(), "Worker ended before recording completion. Inspect the job directory before retrying.",))
            put(db, "stop", False)
        last_beat = 0
        last_mode = None
        try:
            while True:
                stopping = get(db, "stop", False)
                if stopping and not active:
                    break
                if stopping != last_mode or time.monotonic() - last_beat >= 30:
                    with db:
                        put(db, "worker", {"state": "draining" if stopping else "running",
                                           "pid": os.getpid(), "heartbeat": time.time()})
                    last_beat = time.monotonic()
                    last_mode = stopping
                for slot in ("render", "viewport", "audio"):
                    if slot in active:
                        proc, cfg, folder, job = active[slot]
                        code = proc.poll()
                        if code is None:
                            continue
                        try:
                            detail = finish_job(cfg, folder, job, code)
                            finish(db, job, "passed", detail)
                        except (OSError, KeyError, ValueError, TypeError, RuntimeError) as e:
                            finish(db, job, "failed", str(e))
                        del active[slot]
                    if stopping:
                        continue
                    with db:
                        db.execute("BEGIN IMMEDIATE")
                        if get(db, "stop", False):
                            continue
                        kinds = {"viewport": ("viewport", "viewport"), "render": ("render", "selftest"),
                                 "audio": ("toeplitz-filter", "toeplitz-filter")}[slot]
                        job = db.execute("SELECT * FROM jobs WHERE state='queued' AND kind IN (?,?) "
                                         "ORDER BY submitted, id LIMIT 1", kinds).fetchone()
                        if job is None:
                            continue
                        cfg = configuration(db)
                        db.execute("UPDATE jobs SET state='running', started=? WHERE id=?",
                                   (time.time(), job["id"]))
                    folder = home / "jobs" / job["id"]
                    try:
                        proc = start_job(cfg, folder, job)
                        active[slot] = (proc, cfg, folder, job)
                    except (OSError, ValueError, RuntimeError) as e:
                        finish(db, job, "failed", str(e))
                time.sleep(0.5)
        finally:
            with db:
                put(db, "worker", {"state": "offline", "pid": None, "heartbeat": time.time()})
    return {"state": "offline"}


def status(db, home, job_id):
    worker = get(db, "worker", {"state": "offline", "pid": None})
    if time.time() - worker.get("heartbeat", 0) > 90:
        worker = {**worker, "state": "offline", "pid": None}
    if job_id:
        row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown job ID.")
        rows = [row]
    else:
        rows = db.execute("SELECT * FROM jobs ORDER BY submitted DESC LIMIT 12")
    jobs = [{**dict(row), "directory": str(home / "jobs" / row["id"])} for row in rows]
    return {"worker": worker, "config": get(db, "config"), "jobs": jobs}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state-dir", type=Path, default=default_state())
    subs = ap.add_subparsers(dest="command", required=True)
    p = subs.add_parser("configure")
    p.add_argument("--fabric", choices=("classic", "180"), default="classic")
    p.add_argument("--runtime", required=True, type=Path)
    p.add_argument("--blender", required=True, type=Path)
    for c in ("render", "viewport"):
        subs.add_parser(c).add_argument("--scene", type=Path)
    for c in ("serve", "stop", "selftest"):
        subs.add_parser(c)
    p = subs.add_parser("toeplitz-filter")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--filter", type=Path)
    p.add_argument("--block-samples", type=int, default=4096)
    p.add_argument("--threads", type=int, default=1)
    subs.add_parser("status").add_argument("--job")
    subs.add_parser("cancel").add_argument("job")
    p = subs.add_parser("_viewport", help=argparse.SUPPRESS)
    for k in ("runtime", "blender", "receipt"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--scene", type=Path)
    args = ap.parse_args()
    if args.command == "_viewport":
        return viewport_worker(args.runtime, args.blender, args.receipt, args.scene)
    home = args.state_dir.expanduser().resolve()
    db = connect(home)
    try:
        if args.command == "configure":
            result = configure(db, args)
        elif args.command in ("selftest", "render", "viewport", "toeplitz-filter"):
            result = enqueue(db, home, args)
        elif args.command == "serve":
            result = run_worker(db, home)
        elif args.command == "stop":
            with db:
                put(db, "stop", True)
            result = {"stop_requested": True, "behavior": "finish active jobs, retain queued jobs"}
        elif args.command == "cancel":
            with db:
                changed = db.execute("UPDATE jobs SET state='cancelled',finished=? "
                                     "WHERE id=? AND state='queued'", (time.time(), args.job)).rowcount
            if not changed:
                raise ValueError("Only queued jobs can be cancelled; check status.")
            result = {"cancelled": args.job}
        else:
            result = status(db, home, args.job)
        if sys.stdout is not None:
            print(json.dumps(result, indent=2))
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        if sys.stderr is not None:
            print(error, file=sys.stderr)
        sys.exit(1)
