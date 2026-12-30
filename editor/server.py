#!/usr/bin/env python3
"""Local, dependency-free level editor server. Run: python editor/server.py."""
from __future__ import annotations

import argparse
import ctypes
import json
import importlib.util
from functools import lru_cache
import math
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

EDITOR = Path(__file__).resolve().parent
DEFAULT_LEVELS = EDITOR.parent / "levels"
MAX_BODY = 256 * 1024 * 1024
MAX_STEPS_PER_REQUEST = 64
MAX_RAYS = 1024
MAX_REPLAY_STEPS = 200_000
VISUAL_PACK = EDITOR / "visual_pack"


@lru_cache(maxsize=1)
def actor_catalog():
    path = EDITOR.parent / "tools" / "enemy_ai_catalog.py"
    if not path.is_file():
        return {}
    spec = importlib.util.spec_from_file_location("enemy_ai_catalog", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BEHAVIOR_SPECS


@lru_cache(maxsize=1024)
def level_label(path, mtime_ns, size):
    """Only cache small labels. Edits invalidate the key without retaining meshes."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    variants = [{"id": v["id"], "name": v.get("name") or v["id"]} for v in doc.get("variants") or []]
    stars = any(c.get("kind") in ("star", "grand_star", "finish") for c in doc.get("collectibles") or [])
    return {"id": doc.get("id", path.stem), "name": doc.get("name", path.stem), "game": doc.get("physics_profile", ""),
            "variants": variants, "variant": doc.get("default_variant", ""), "joinable": stars and "joined" not in doc}


@lru_cache(maxsize=1)
def join_tool():
    spec = importlib.util.spec_from_file_location("join_stages", EDITOR.parent / "tools" / "join_stages.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def edited_tool():
    """The tool that reads the level editor's stages, or None in an installation without the importers."""
    path = EDITOR.parent / "tools" / "edited_levels.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("edited_levels", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EDITED = threading.Lock()  # the importers are not made to run twice at once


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
        # Optional capabilities: older libraries still run the editor without them.
        if hasattr(lib, "mrl_adopt"):
            lib.mrl_snapshot.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            lib.mrl_snapshot.restype = ctypes.c_void_p
            lib.mrl_snapshot_destroy.argtypes = [ctypes.c_void_p]
            lib.mrl_snapshot_destroy.restype = None
            lib.mrl_adopt.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, float_pointer]
            lib.mrl_adopt.restype = ctypes.c_int
        if hasattr(lib, "mrl_raycast"):
            lib.mrl_raycast.argtypes = [ctypes.c_void_p, float_pointer, ctypes.c_size_t, ctypes.c_float, float_pointer]
            lib.mrl_raycast.restype = ctypes.c_int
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

    def _write_level(self, document):
        # Only enrich the simulation copy. Never embed private clips in editor saves.
        if "game_visuals" not in document and (EDITOR.parent / "local_assets/motion_profiles.json").is_file():
            from importlib.util import module_from_spec, spec_from_file_location
            spec = spec_from_file_location("game_visuals", EDITOR.parent / "python/mario_rl/game_visuals.py")
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            document = module.enable(dict(document), textures=False)
        runtime = EDITOR / ".runtime"
        runtime.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=runtime, suffix=".json", delete=False) as file:
            path = Path(file.name)
            json.dump(document, file, allow_nan=False)
        return path

    def _create(self, path, variant):
        handle = self.library.mrl_create(str(path).encode("utf-8"), variant.encode("utf-8"), 1, 0)
        if not handle:
            message = self.last_error("Invalid level or unknown variant")
            path.unlink(missing_ok=True)
            raise ValueError(message)
        observation = (ctypes.c_float * 64)()
        if self.library.mrl_reset(handle, 0, observation) != 0:
            message = self.last_error("Failed to reset the environment")
            self.library.mrl_destroy(handle)
            path.unlink(missing_ok=True)
            raise ValueError(message)
        return handle

    def start(self, document, variant):
        self.load_library()
        self.close()
        self.path = self._write_level(document)
        try:
            self.handle = self._create(self.path, variant)
        except ValueError:
            self.path = None
            raise
        return self.state()

    def reload(self, document, variant):
        """Hot-swap the running environment for one built from an edited level.

        The old environment keeps running if the edited level is rejected, so a
        half-typed value never ends the session. Progress carries over with
        mrl_adopt (position, clock, score, per-object tables of unchanged size);
        a library without it restarts from the spawn point and says so.
        """
        if not self.handle:
            raise ValueError("No active simulation")
        started = time.perf_counter()
        path = self._write_level(document)
        try:
            handle = self._create(path, variant)
        except ValueError:
            raise
        adopted = False
        if hasattr(self.library, "mrl_adopt"):
            snapshot = self.library.mrl_snapshot(self.handle, 0)
            if snapshot:
                try:
                    observation = (ctypes.c_float * 64)()
                    adopted = self.library.mrl_adopt(handle, 0, snapshot, observation) == 0
                finally:
                    self.library.mrl_snapshot_destroy(snapshot)
        previous, previous_path = self.handle, self.path
        self.handle, self.path = handle, path
        self.library.mrl_destroy(previous)
        if previous_path:
            previous_path.unlink(missing_ok=True)
        return {"state": self.state(), "adopted": adopted, "milliseconds": round((time.perf_counter() - started) * 1000, 1)}

    def rays(self, rays, distance):
        """Read-only geometric ray distances for the editor's sensor overlay."""
        if not self.handle:
            raise ValueError("No active simulation")
        if not hasattr(self.library, "mrl_raycast"):
            raise ValueError("This simulator library has no ray sensors")
        if not isinstance(rays, list) or not 0 < len(rays) <= MAX_RAYS:
            raise ValueError(f"rays must be a list of 1..{MAX_RAYS} entries")
        flat = []
        for ray in rays:
            if not isinstance(ray, list) or len(ray) != 6 or any(not isinstance(x, (int, float)) or x != x or abs(x) > 1e7 for x in ray):
                raise ValueError("Each ray is [ox, oy, oz, dx, dy, dz]")
            flat.extend(float(x) for x in ray)
        distance = float(distance)
        if not 0 < distance <= 10000:
            raise ValueError("range must be in (0, 10000]")
        origin = (ctypes.c_float * len(flat))(*flat)
        out = (ctypes.c_float * len(rays))()
        if self.library.mrl_raycast(self.handle, origin, len(rays), distance, out) != 0:
            raise ValueError(self.last_error("Ray cast failed"))
        return [float(x) for x in out]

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
        for _ in range(max(1, min(int(count), MAX_STEPS_PER_REQUEST))):
            if step(self.handle, action, observation, ctypes.byref(reward), ctypes.byref(terminated), ctypes.byref(truncated)) != 0:
                raise ValueError(self.last_error("Failed to advance the simulation"))
            total_reward += reward.value
            if terminated.value or truncated.value:
                break
        return {"state": self.state(), "reward": total_reward}

    def replay(self, document, variant, actions):
        """Start a fresh simulation and fast-forward it through recorded actions.

        Runs inside one request so a long recorded route does not cost one HTTP round
        trip per action. Stops early if the episode ends; `steps` reports how many
        actions were applied. The same native stepping as /api/sim/step is used, so the
        result matches live play when the level and variant are the ones that were
        recorded (the editor always starts at seed 0).
        """
        if not isinstance(actions, list) or len(actions) > MAX_REPLAY_STEPS:
            raise ValueError(f"actions must be a list of at most {MAX_REPLAY_STEPS} entries")
        width = len(actions[0]) if actions else 5
        if width not in (5, 8):
            raise ValueError("actions must contain five or eight numbers")
        for action in actions:
            if not isinstance(action, list) or len(action) != width or any(
                    not isinstance(x, (int, float)) or isinstance(x, bool) or not -1 <= x <= 1 for x in action):
                raise ValueError("every action needs the same length (5 or 8) with values in [-1, 1]")
        self.start(document, variant)
        step = self.library.mrl_step
        if width == 8:
            if not hasattr(self.library, "mrl_step_extended"):
                raise ValueError("Rebuild the simulator for extended Sunshine controls")
            step = self.library.mrl_step_extended
        observation = (ctypes.c_float * 64)()
        reward = ctypes.c_float()
        terminated, truncated = ctypes.c_uint8(), ctypes.c_uint8()
        done, total_reward = 0, 0.0
        for values in actions:
            action = (ctypes.c_float * width)(*values)
            if step(self.handle, action, observation, ctypes.byref(reward), ctypes.byref(terminated), ctypes.byref(truncated)) != 0:
                raise ValueError(self.last_error("Failed to advance the simulation"))
            done += 1
            total_reward += reward.value
            if terminated.value or truncated.value:
                break
        return {"state": self.state(), "steps": done, "reward": total_reward}


SIMULATION = Simulation()


class VisualPack:
    """The optional detailed-visuals pack (high resolution textures, sky, sprites).

    It is generated on demand by tools/visual_pack.py into editor/visual_pack/ and is
    never required: the editor's Training and Standard looks, and the Detailed look's
    lighting, shadows, effects and animation, work without it.
    """
    def __init__(self):
        self.lock = threading.Lock()
        self.job = None

    def status(self):
        manifest_path = VISUAL_PACK / "manifest.json"
        info = {"installed": False, "job": self.job_state()}
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return info
        files = manifest.get("files", {})
        info.update({
            "installed": True,
            "resolution": manifest.get("resolution"),
            "bytes": sum(entry.get("bytes", 0) for entry in files.values() if isinstance(entry, dict)),
            "files": len(files),
            "materials": manifest.get("materials", {}),
            "sky": manifest.get("sky"),
            "sprites": manifest.get("sprites"),
        })
        return info

    def job_state(self):
        job = self.job
        if not job:
            return None
        return {"running": job["thread"].is_alive(), "lines": job["lines"][-12:], "returncode": job.get("returncode")}

    def build(self, resolution):
        resolution = int(resolution)
        if resolution not in (256, 512, 1024, 2048):
            raise ValueError("resolution must be 256, 512, 1024 or 2048")
        script = EDITOR.parent / "tools" / "visual_pack.py"
        if not script.is_file():
            raise ValueError("tools/visual_pack.py is missing from this installation")
        with self.lock:
            if self.job and self.job["thread"].is_alive():
                raise ValueError("A visual pack is already being generated")
            job = {"lines": [], "returncode": None}

            def run():
                try:
                    process = subprocess.Popen(
                        [sys.executable, "-I", str(script), "build", "--resolution", str(resolution), "--output", str(VISUAL_PACK), "--force"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
                    for line in process.stdout:
                        job["lines"].append(line.rstrip())
                    job["returncode"] = process.wait()
                except OSError as exc:
                    job["lines"].append(str(exc))
                    job["returncode"] = -1

            job["thread"] = threading.Thread(target=run, daemon=True)
            self.job = job
            job["thread"].start()

    def remove(self):
        import shutil
        with self.lock:
            if self.job and self.job["thread"].is_alive():
                raise ValueError("Wait for the running generation to finish")
            if VISUAL_PACK.is_dir() and (VISUAL_PACK / "manifest.json").is_file():
                shutil.rmtree(VISUAL_PACK)
            self.job = None


VISUALS = VisualPack()


class CourseJob:
    """One background run of tools/editor_courses.py. A new request replaces the one before it."""
    def __init__(self):
        self.lock = threading.Lock()
        self.job = {"id": 0, "running": False, "events": [], "levels": {}, "error": None, "process": None}

    def start(self, request):
        script = EDITOR.parent / "tools" / "editor_courses.py"
        if not script.is_file():
            raise ValueError("tools/editor_courses.py is missing from this installation")
        body = json.dumps(request, allow_nan=False).encode("utf-8")
        with self.lock:
            self._kill()
            process = subprocess.Popen([sys.executable, str(script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            job = {"id": self.job["id"] + 1, "running": True, "events": [], "levels": {}, "error": None, "process": process}
            self.job = job
        threading.Thread(target=self._read, args=(job, body), daemon=True).start()
        return self.status()

    @staticmethod
    def _read(job, body):
        process, last = job["process"], ""
        try:
            process.stdin.write(body)
            process.stdin.close()
        except OSError:
            pass  # the process ended early; its output says why
        for line in process.stdout:
            try:
                event = json.loads(line)
                kind = event["type"]
            except (ValueError, KeyError, TypeError):
                last = line.decode("utf-8", errors="replace").strip() or last
                continue
            if kind == "error":
                job["error"] = event["error"]
            else:
                if kind == "candidate":
                    job["levels"][event["index"]] = event.pop("level")
                job["events"].append(event)
        if process.wait() and not job["error"] and not job.get("stopped"):
            job["error"] = last or "The course tool ended unexpectedly"
        job["running"] = False

    def _kill(self):
        if self.job["running"] and self.job["process"].poll() is None:
            self.job["stopped"] = True
            self.job["process"].kill()

    def stop(self):
        with self.lock:
            self._kill()
        return self.status()

    def status(self):
        job = self.job
        # Read the flag first: events that arrive later are then in the next answer.
        running = job["running"]
        return {"id": job["id"], "running": running, "stopped": bool(job.get("stopped")), "error": job["error"], "events": list(job["events"])}


COURSES = {"/api/generate": CourseJob(), "/api/measure": CourseJob(), "/api/section": CourseJob()}


def training_summary(path):
    """Expose only numeric metrics, never checkpoints, paths or trainer arguments."""
    keys = ("update", "sps", "transitions", "best_m", "highest_landing_m", "frontier", "archive_cells",
            "spawn_succ", "rollout_s", "optimize_s", "cuda_peak_mib", "controls", "reached", "died",
            "missed", "seconds_per_target", "stars", "difficulty")
    if path.name == "log.jsonl":
        # Read a bounded tail. A producer may be halfway through its final line.
        with path.open("rb") as stream:
            start = max(0, stream.seek(0, 2) - 2_000_000)
            stream.seek(start)
            if start:
                stream.readline()
            lines = stream.readlines()
        rows = [json.loads(line) for line in lines if line.endswith(b"\n") and line.strip()]
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))["history"]
    result = []
    for row in rows[-1000:]:
        if row.get("eval") or "update" not in row:
            continue
        item = {key: row[key] for key in keys if isinstance(row.get(key), (float, int)) and math.isfinite(row[key])}
        if row.get("phase") in ("explore", "backward", "pure"):
            item["phase"] = row["phase"]
        result.append(item)
    return {"name": path.parent.name, "rows": result}


class EditorHandler(SimpleHTTPRequestHandler):
    """Only JSON levels beneath the configured directory can be written."""
    levels_dir = DEFAULT_LEVELS
    training_log = None
    # Windows registry MIME mappings can classify .mjs as text/plain. Module
    # imports must have a JavaScript type, especially with nosniff enabled.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "application/javascript", ".mjs": "application/javascript"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(EDITOR), **kwargs)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        # Generated textures are large and immutable until the pack is rebuilt.
        pack = urlsplit(self.path).path.startswith("/visual_pack/")
        self.send_header("Cache-Control", "max-age=600" if pack else "no-store")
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
        if route == "/api/training":
            if not self.training_log:
                return self.json_response(404, {"error": "Start the editor with --training-log or open a local log."})
            try:
                return self.json_response(200, training_summary(self.training_log))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                return self.json_response(400, {"error": "Waiting for a readable training log."})
        if route == "/api/actors":
            return self.json_response(200, actor_catalog())
        if route == "/api/levels":
            levels = []
            for path in sorted(self.levels_dir.rglob("*.json")):
                try:
                    stat = path.stat()
                    label = level_label(path, stat.st_mtime_ns, stat.st_size)
                    levels.append({"file": path.relative_to(self.levels_dir).as_posix(), **label})
                except (ValueError, OSError, KeyError, TypeError, AttributeError):
                    continue
            return self.json_response(200, {"levels": levels})
        if route == "/api/edited":
            tool = edited_tool()
            return self.json_response(200, {"stages": tool.listing(tool.editor_folder()) if tool else []})
        if route == "/api/visual":
            return self.json_response(200, VISUALS.status())
        if route in COURSES:
            return self.json_response(200, COURSES[route].status())
        if route.startswith("/api/generate/"):
            level = COURSES["/api/generate"].job["levels"].get(int(route.rpartition("/")[2]) if route.rpartition("/")[2].isdecimal() else -1)
            return self.json_response(200, level) if level else self.json_response(404, {"error": "Unknown candidate"})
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
            if route == "/api/visual/build":
                VISUALS.build(data.get("resolution", 1024))
                return self.json_response(200, VISUALS.status())
            if route in COURSES:
                return self.json_response(200, COURSES[route].start({**data, "mode": route.rpartition("/")[2]}))
            if route.removesuffix("/stop") in COURSES:
                return self.json_response(200, COURSES[route.removesuffix("/stop")].stop())
            if route == "/api/join":
                try:
                    file, stages = join_tool().join_files(self.levels_dir, data["stages"], data.get("name", ""),
                                                          data.get("body", 0), data.get("replace") is True)
                except (KeyError, AttributeError, StopIteration) as exc:
                    raise ValueError(f"These stages cannot be joined: {exc}") from exc
                return self.json_response(200, {"file": file, "stages": stages})
            if route == "/api/edited":
                if edited_tool() is None:
                    raise ValueError("tools/edited_levels.py is missing from this installation")
                with EDITED:
                    file, notes = edited_tool().convert(self.levels_dir, data.get("file", ""))
                stat = (self.levels_dir / file).stat()
                return self.json_response(200, {"file": file, "notes": notes, **level_label(self.levels_dir / file, stat.st_mtime_ns, stat.st_size)})
            if route == "/api/visual/remove":
                VISUALS.remove()
                return self.json_response(200, VISUALS.status())
            with SIMULATION.lock:
                if route == "/api/sim/reload":
                    if not isinstance(data.get("level"), dict):
                        raise ValueError("level must be a JSON object")
                    return self.json_response(200, SIMULATION.reload(data["level"], str(data.get("variant", ""))))
                if route == "/api/sim/rays":
                    return self.json_response(200, {"distances": SIMULATION.rays(data.get("rays"), data.get("range", 30))})
                if route == "/api/sim/start":
                    if not isinstance(data.get("level"), dict):
                        raise ValueError("level must be a JSON object")
                    state = SIMULATION.start(data["level"], str(data.get("variant", "")))
                    return self.json_response(200, {"state": state})
                if route == "/api/sim/replay":
                    if not isinstance(data.get("level"), dict):
                        raise ValueError("level must be a JSON object")
                    return self.json_response(200, SIMULATION.replay(data["level"], str(data.get("variant", "")), data.get("actions")))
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
    parser.add_argument("--training-log", type=Path, help="optional log.jsonl or history.json to follow in Training")
    parser.add_argument("--levels", type=Path, default=DEFAULT_LEVELS)
    args = parser.parse_args()
    if args.training_log:
        if args.training_log.name not in ("log.jsonl", "history.json"):
            parser.error("--training-log expects log.jsonl or history.json")
        EditorHandler.training_log = args.training_log.resolve()
    EditorHandler.levels_dir = args.levels.resolve()
    server = ThreadingHTTPServer((args.host, args.port), EditorHandler)
    print(f"Editor: http://{args.host}:{args.port}/", flush=True)
    print(f"Levels: {EditorHandler.levels_dir}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for job in COURSES.values():
            job.stop()
        with SIMULATION.lock:
            SIMULATION.close()
        server.server_close()


if __name__ == "__main__":
    main()
