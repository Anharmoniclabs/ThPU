#!/usr/bin/env python3
"""Dependency-free local HTTP launcher for the Neon District game loop."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading


HERE = Path(__file__).resolve().parent


class State:
    def __init__(self, game):
        self.game = game
        self.lock = threading.Lock()


def handler_for(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send(self, data, content_type, status=200, headers=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            files = {"/": ("web/index.html", "text/html; charset=utf-8"),
                     "/app.js": ("web/app.js", "text/javascript; charset=utf-8"),
                     "/style.css": ("web/style.css", "text/css; charset=utf-8")}
            if self.path == "/state":
                with state.lock:
                    body = json.dumps(state.game.telemetry()).encode()
                return self._send(body, "application/json")
            if self.path not in files:
                return self._send(b"not found\n", "text/plain", 404)
            path, mime = files[self.path]
            return self._send((HERE / path).read_bytes(), mime)

        def do_POST(self):
            if self.path != "/frame":
                return self._send(b"not found\n", "text/plain", 404)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > 4096:
                    raise ValueError("request too large")
                request = json.loads(self.rfile.read(length) or b"{}")
                keys = request.get("keys", [])
                if not isinstance(keys, list) or any(not isinstance(k, str) for k in keys):
                    raise ValueError("keys must be strings")
                mode = request.get("mode", "tile")
                if mode not in ("tile", "cpu"):
                    raise ValueError("mode must be tile or cpu")
                dt = min(.1, max(0.001, float(request.get("dt", 1/30))))
                with state.lock:
                    state.game.mode = mode
                    state.game.apply_input(keys, dt)
                    body = state.game.png()
                    telemetry = json.dumps(state.game.telemetry(), separators=(",", ":"))
                return self._send(body, "image/png", headers={"X-ThPU-State": telemetry})
            except Exception as exc:
                return self._send((str(exc)+"\n").encode(), "text/plain", 400)
    return Handler


def serve(game, host="127.0.0.1", port=8765):
    server = ThreadingHTTPServer((host, port), handler_for(State(game)))
    print(f"Neon District launcher: http://{host}:{server.server_port}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

