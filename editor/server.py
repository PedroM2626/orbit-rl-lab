#!/usr/bin/env python3
"""Local, dependency-free level editor server. Run: python editor/server.py."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import tempfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

EDITOR = Path(__file__).resolve().parent
DEFAULT_LEVELS = EDITOR.parent / "levels"
MAX_BODY = 256 * 1024 * 1024


class Simulation:
    """One interactive environment; training stays outside this HTTP server."""
    def __init__(self):
        self.lock = threading.Lock()
        self.library = None
        self.handle = None
        self.path = None

    def load_library(self):
        if self.library is not None:
            return
        name = {"Windows": "mario_rl.dll", "Darwin": "libmario_rl.dylib"}.get(platform.system(), "libmario_rl.so")
        configured = os.environ.get("MARIO_RL_LIBRARY")
        release = EDITOR.parent / "target" / "release"
        published = [release / name,*release.glob(f"{Path(name).stem}-native-*{Path(name).suffix}")]
        published = sorted((p for p in published if p.is_file()),key=lambda p:p.stat().st_mtime_ns,reverse=True)
        candidates = [Path(configured)] if configured else [*published,EDITOR.parent / "target" / "debug" / name]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise ValueError("Build the simulator first: cargo build --release")
        lib = ctypes.CDLL(str(path))
        float_pointer = ctypes.POINTER(ctypes.c_float)
        lib.mrl_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64]
        lib.mrl_create.restype = ctypes.c_void_p
        lib.mrl_destroy.argtypes = [ctypes.c_void_p]
        lib.mrl_destroy.restype = None
        lib.mrl_step.argtypes = [ctypes.c_void_p, float_pointer, float_pointer, float_pointer, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8)]
        lib.mrl_step.restype = ctypes.c_int
        if hasattr(lib, "mrl_step_extended"):
            lib.mrl_step_extended.argtypes = lib.mrl_step.argtypes
            lib.mrl_step_extended.restype = ctypes.c_int
        lib.mrl_reset.argtypes = [ctypes.c_void_p, ctypes.c_uint64, float_pointer]
        lib.mrl_reset.restype = ctypes.c_int
        lib.mrl_state_json.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_char), ctypes.c_size_t]
        lib.mrl_state_json.restype = ctypes.c_size_t
        if hasattr(lib, "mrl_last_error"):
            lib.mrl_last_error.argtypes = []
            lib.mrl_last_error.restype = ctypes.c_char_p
        self.library = lib

    def last_error(self, default):
        if hasattr(self.library, "mrl_last_error"):
            error = self.library.mrl_last_error()
            if error:
                return error.decode("utf-8", errors="replace")
        return default

    def state(self):
        needed = self.library.mrl_state_json(self.handle, 0, None, 0)
        if not 0 < needed <= MAX_BODY:
            raise ValueError(self.last_error("Could not read the simulation state"))
        buffer = ctypes.create_string_buffer(needed)
        self.library.mrl_state_json(self.handle, 0, buffer, needed)
        return json.loads(buffer.value)

    def close(self):
        if self.handle:
            self.library.mrl_destroy(self.handle)
            self.handle = None
        if self.path:
            self.path.unlink(missing_ok=True)
            self.path = None

    def start(self, document, variant):
        self.load_library()
        self.close()
        runtime = EDITOR / ".runtime"
        runtime.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=runtime, suffix=".json", delete=False) as file:
            self.path = Path(file.name)
            json.dump(document, file, allow_nan=False)
        self.handle = self.library.mrl_create(str(self.path).encode("utf-8"), variant.encode("utf-8"), 1, 0)
        if not self.handle:
            message = self.last_error("Invalid level or unknown variant")
            self.close()
            raise ValueError(message)
        observation = (ctypes.c_float * 64)()
        if self.library.mrl_reset(self.handle, 0, observation) != 0:
            message = self.last_error("Failed to reset the environment")
            self.close()
            raise ValueError(message)
        return self.state()

    def step(self, actions, count):
        if not self.handle:
            raise ValueError("No active simulation")
        if len(actions) not in (5, 8) or any(not isinstance(x, (int, float)) or not -1 <= x <= 1 for x in actions):
            raise ValueError("actions must contain five or eight finite numbers in [-1, 1]")
        step = self.library.mrl_step
        if len(actions) == 8:
            if not hasattr(self.library,"mrl_step_extended"):
                raise ValueError("Rebuild the simulator for extended Sunshine controls")
            step = self.library.mrl_step_extended
        action = (ctypes.c_float * len(actions))(*actions)
        observation = (ctypes.c_float * 64)()
        reward = ctypes.c_float()
        terminated, truncated = ctypes.c_uint8(), ctypes.c_uint8()
        total_reward = 0.0
        for _ in range(max(1, min(int(count), 8))):
            if step(self.handle, action, observation, ctypes.byref(reward), ctypes.byref(terminated), ctypes.byref(truncated)) != 0:
                raise ValueError(self.last_error("Failed to advance the simulation"))
            total_reward += reward.value
            if terminated.value or truncated.value:
                break
        return {"state": self.state(), "reward": total_reward}


SIMULATION = Simulation()


class EditorHandler(SimpleHTTPRequestHandler):
    """Only JSON levels beneath the configured directory can be written."""
    levels_dir = DEFAULT_LEVELS
    # Windows registry MIME mappings can classify .mjs as text/plain. Module
    # imports must have a JavaScript type, especially with nosniff enabled.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "application/javascript", ".mjs": "application/javascript"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(EDITOR), **kwargs)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_request(self, code="-", size="-"):
        if urlsplit(self.path).path == "/api/sim/step" and str(code) == "200":
            return
        super().log_request(code, size)

    def json_response(self, status, data):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def level_path(self):
        request_path = unquote(urlsplit(self.path).path)
        name = request_path.removeprefix("/api/levels/")
        if not name or Path(name).suffix.lower() != ".json" or "\\" in name:
            raise ValueError("A JSON level filename is required")
        destination = (self.levels_dir / name).resolve()
        if not destination.is_relative_to(self.levels_dir.resolve()):
            raise ValueError("Path must stay inside the levels directory")
        return destination

    def read_json_body(self):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= MAX_BODY:
            raise ValueError("JSON body must be between 1 byte and 256 MB")
        return json.loads(self.rfile.read(length), parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Non-finite JSON number")))

    def same_origin(self):
        origin = self.headers.get("Origin")
        return not origin or urlsplit(origin).netloc == self.headers.get("Host")

    def do_GET(self):
        route = urlsplit(self.path).path
        if route == "/api/levels":
            levels = []
            for path in sorted(self.levels_dir.rglob("*.json")):
                try:
                    doc = json.loads(path.read_text(encoding="utf-8"))
                    levels.append({"file": path.relative_to(self.levels_dir).as_posix(), "id": doc.get("id", path.stem), "name": doc.get("name", path.stem)})
                except (ValueError, OSError):
                    continue
            return self.json_response(200, {"levels": levels})
        if route.startswith("/api/levels/"):
            try:
                return self.json_response(200, json.loads(self.level_path().read_text(encoding="utf-8")))
            except (ValueError, OSError) as exc:
                return self.json_response(404, {"error": str(exc)})
        if route.startswith("/api/"):
            return self.json_response(404, {"error": "Unknown endpoint"})
        super().do_GET()

    def do_PUT(self):
        # Browser writes are same-origin. No CORS headers are emitted.
        if not self.same_origin():
            return self.json_response(403, {"error": "Only same-origin writes are accepted"})
        if not urlsplit(self.path).path.startswith("/api/levels/"):
            return self.json_response(404, {"error": "Unknown endpoint"})
        try:
            doc = self.read_json_body()
            if not isinstance(doc, dict):
                raise ValueError("A level must be a JSON object")
            destination = self.level_path()
            destination.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            # Atomic replacement avoids partially-written levels during training.
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=destination.parent, delete=False, suffix=".tmp") as handle:
                temporary = Path(handle.name)
                handle.write(serialized)
            try:
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
            return self.json_response(200, {"saved": destination.name})
        except (ValueError, OSError) as exc:
            return self.json_response(400, {"error": str(exc)})

    def do_POST(self):
        if not self.same_origin():
            return self.json_response(403, {"error": "Only same-origin writes are accepted"})
        try:
            data = self.read_json_body()
            if not isinstance(data, dict):
                raise ValueError("Request body must be a JSON object")
            route = urlsplit(self.path).path
            with SIMULATION.lock:
                if route == "/api/sim/start":
                    if not isinstance(data.get("level"), dict):
                        raise ValueError("level must be a JSON object")
                    state = SIMULATION.start(data["level"], str(data.get("variant", "")))
                    return self.json_response(200, {"state": state})
                if route == "/api/sim/step":
                    return self.json_response(200, SIMULATION.step(data.get("actions", []), data.get("steps", 1)))
                if route == "/api/sim/stop":
                    SIMULATION.close()
                    return self.json_response(200, {"stopped": True})
            return self.json_response(404, {"error": "Unknown endpoint"})
        except (ValueError, OSError, TypeError) as exc:
            return self.json_response(400, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--levels", type=Path, default=DEFAULT_LEVELS)
    args = parser.parse_args()
    EditorHandler.levels_dir = args.levels.resolve()
    server = ThreadingHTTPServer((args.host, args.port), EditorHandler)
    print(f"Editor: http://{args.host}:{args.port}/", flush=True)
    print(f"Levels: {EditorHandler.levels_dir}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with SIMULATION.lock:
            SIMULATION.close()
        server.server_close()


if __name__ == "__main__":
    main()
