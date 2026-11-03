"""Colab and headless input/display for the native Freedoom + ThPU process."""
import atexit
import base64
import ctypes
from dataclasses import dataclass
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import uuid

FORWARD, BACK, LEFT, RIGHT, FIRE, USE, STRAFE_LEFT, STRAFE_RIGHT, RUN = [1 << n for n in range(9)]
DOOM_KEYS = (0xad, 0xaf, 0xac, 0xae, 0xa3, 0xa2, 0xa0, 0xa1, 0xb6)
_REQUEST = struct.Struct("<II")
_HEADER = struct.Struct("<IIIiiiiIiQQQQQ")
_QUIT = 0xffffffff


def _read(sock, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        n = sock.recv_into(view)
        if not n:
            raise EOFError("Game worker closed its connection.")
        view = view[n:]
    return data


@dataclass
class Frame:
    width: int
    height: int
    ingame: int
    map: int
    player_x: int
    player_y: int
    tics: int
    angle: int
    ammo: int
    frames: int
    shade_instructions: int
    shade_ns: int
    geometry_calls: int
    geometry_edges: int
    rgba: bytes

    def image(self):
        from PIL import Image
        return Image.frombytes("RGBA", (self.width, self.height), self.rgba)


def _worker(libpath, wad, mode, fd):
    s = socket.socket(fileno=int(fd))
    lib = ctypes.CDLL(str(libpath))
    lib.tdoom_start.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.tdoom_key.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.tdoom_frame.restype = ctypes.c_void_p
    lib.tdoom_player_angle.restype = ctypes.c_uint32
    for name in ["tdoom_frames", "tdoom_instructions", "tdoom_shade_ns",
                 "thpu_geometry_calls", "thpu_geometry_edges"]:
        getattr(lib, name).restype = ctypes.c_uint64
    if lib.tdoom_start(os.fsencode(wad), int(mode)):
        raise RuntimeError("The native game failed to start.")
    w, h = lib.tdoom_width(), lib.tdoom_height()
    if not (16 <= w <= 2048 and 16 <= h <= 2048):
        raise RuntimeError(f"Unexpected game resolution {w} × {h}.")
    s.sendall(b"RDY1")
    mask = tics = 0
    s.settimeout(300)
    while True:
        try:
            newmask, ticks = _REQUEST.unpack(_read(s, _REQUEST.size))
        except (EOFError, TimeoutError):
            break
        if newmask == _QUIT:
            break
        if newmask > 511 or not 1 <= ticks <= 64:
            raise ValueError("Invalid game input.")
        for n, code in enumerate(DOOM_KEYS):
            bit = 1 << n
            if (newmask ^ mask) & bit and lib.tdoom_key(int(bool(newmask & bit)), code):
                raise RuntimeError("Doom input queue rejected a key event.")
        mask = newmask
        for _ in range(ticks):
            if lib.tdoom_tick():
                raise RuntimeError("Doom or the emulated ThPU failed during this tick.")
        tics += ticks
        pointer = lib.tdoom_frame()
        if not pointer or not lib.tdoom_frames():
            raise RuntimeError("Doom did not present a frame.")
        s.sendall(_HEADER.pack(w, h, lib.tdoom_ingame(), lib.tdoom_map(),
                  lib.tdoom_player_x(), lib.tdoom_player_y(), tics, lib.tdoom_player_angle(),
                  lib.tdoom_player_ammo(), lib.tdoom_frames(), lib.tdoom_instructions(), lib.tdoom_shade_ns(),
                  lib.thpu_geometry_calls(), lib.thpu_geometry_edges()))
        s.sendall(ctypes.string_at(pointer, w * h * 4))


class Game:
    """One actual game instance. Rendering stays in an isolated Linux child."""

    def __init__(self, library, wad, mode=1):
        library, wad = Path(library).resolve(strict=True), Path(wad).resolve(strict=True)
        self.temp = tempfile.TemporaryDirectory(prefix="thpu_freedoom_")
        self.log = Path(self.temp.name)/"game.log"
        self.sock, child = socket.socketpair()
        self.sock.settimeout(90)
        self.process = None
        try:
            with self.log.open("wb") as log:
                self.process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker",
                     str(library), str(wad), str(mode), str(child.fileno())], cwd=self.temp.name,
                     pass_fds=(child.fileno(),), stdout=log, stderr=log)
            child.close()
            if _read(self.sock, 4) != b"RDY1":
                raise RuntimeError("Invalid game handshake.")
        except Exception as error:
            child.close()
            detail = self.log.read_text(errors="replace")[-2200:] if self.log.exists() else ""
            self.close()
            raise RuntimeError(f"Cannot start Freedoom.\n{detail}") from error

    def step(self, mask=0, ticks=1):
        if not (isinstance(mask, int) and 0 <= mask <= 511 and isinstance(ticks, int) and 1 <= ticks <= 64):
            raise ValueError("Use a key mask in 0..511 and 1..64 ticks.")
        if self.sock is None:
            raise RuntimeError("Game is stopped.")
        try:
            self.sock.sendall(_REQUEST.pack(mask, ticks))
            fields = _HEADER.unpack(_read(self.sock, _HEADER.size))
            return Frame(*fields, bytes(_read(self.sock, fields[0]*fields[1]*4)))
        except (EOFError, OSError) as error:
            detail = self.log.read_text(errors="replace")[-2200:]
            self.close()
            raise RuntimeError(f"Game process stopped.\n{detail}") from error

    def close(self):
        if self.sock is not None:
            try:
                self.sock.sendall(_REQUEST.pack(_QUIT, 0))
            except OSError:
                pass
            self.sock.close()
            self.sock = None
        if self.process is not None:
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.temp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def demo(library, wad, mode=1, ticks=48):
    """Reproducible movement and firing through the same path as live play."""
    if not 1 <= ticks <= 1000:
        raise ValueError("Choose a replay length in 1..1000 ticks.")
    samples = []
    with Game(library, wad, mode) as game:
        for i in range(ticks):
            mask = 0 if i < 4 else FORWARD if i < 18 else RIGHT if i < 26 else FIRE
            frame = game.step(mask)
            if i in {0, 3, 17, 25, ticks - 1}:
                samples.append({k: v for k, v in vars(frame).items() if k != "rgba"})
    return frame, samples


_active = None


def _close_active():
    global _active
    if _active:
        _active.close()
        _active = None


atexit.register(_close_active)


def start(library, wad):
    """Show keyboard and touch controls in this connected Colab output."""
    from google.colab import output
    from IPython.display import display, Javascript, JSON
    _close_active()
    session = uuid.uuid4().hex
    def command(token, op, mask=0, ticks=1):
        global _active
        if token != session:
            return JSON({"error":"This output is old. Use the most recently run game cell."})
        try:
            if op == "stop":
                _close_active()
                return JSON({"stopped":True})
            if op == "start":
                _close_active()
                _active = Game(library, wad)
            elif op != "step" or _active is None:
                raise RuntimeError("Game is stopped. Press Start to begin.")
            f = _active.step(mask, ticks)
            enc = BytesIO()
            f.image().convert("RGB").save(enc, format="JPEG", quality=82)
            return JSON({"jpg":base64.b64encode(enc.getvalue()).decode("ascii"), "w":f.width, "h":f.height,
                     "map":f.map, "tics":f.tics, "frames":f.frames, "instructions":f.shade_instructions,
                     "geometry":f.geometry_calls, "geometry_edges":f.geometry_edges, "ammo":f.ammo})
        except Exception as ex:
            _close_active()
            return JSON({"error":str(ex)})
    output.register_callback("thpu_freedoom.control", command)
    script = (Path(__file__).parent/"controls.js").read_text()
    display(Javascript(script.replace('"__SESSION__"', json.dumps(session))))


if __name__ == "__main__" and len(sys.argv) == 6 and sys.argv[1] == "--worker":
    _worker(*sys.argv[2:])
