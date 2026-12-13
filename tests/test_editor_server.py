import importlib.util
from http.server import ThreadingHTTPServer
from pathlib import Path
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def load_server():
    spec = importlib.util.spec_from_file_location("editor_server_test", ROOT / "editor/server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Served:
    def __init__(self, module):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), module.EditorHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def call(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.base + path, data=data, method="GET" if body is None else "POST",
                                         headers={"Content-Type": "application/json", "Origin": self.base})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())


class EditorServerTests(unittest.TestCase):
    def test_editor_actor_catalog_includes_tunings(self):
        with Served(load_server()) as server:
            status, actors = server.call("/api/actors")
            self.assertEqual(status, 200)
            self.assertFalse(actors["thwomp"]["stompable"])
            self.assertEqual(actors["yumbo"]["behavior"], "yumbo")
            self.assertGreater(actors["snowman"]["detect_radius"], 0)

    def test_training_metrics_require_an_explicit_log_and_hide_training_paths(self):
        module = load_server()
        with tempfile.TemporaryDirectory() as temp, Served(module) as server:
            self.assertEqual(server.call("/api/training")[0], 404)
            log = Path(temp) / "log.jsonl"
            log.write_text('{"update":1,"sps":42,"extra":"private"}\n{"update":2,"eval":"final"}\n{"upd')
            module.EditorHandler.training_log = log
            status, result = server.call("/api/training?path=other.log")
            self.assertEqual(status, 200)
            self.assertEqual(result["rows"], [{"update": 1, "sps": 42}])
            history = Path(temp) / "history.json"
            history.write_text('{"arguments":{"base":"local"},"history":[{"update":7,"reached":0.4}]}')
            module.EditorHandler.training_log = history
            self.assertEqual(server.call("/api/training")[1]["rows"], [{"update": 7, "reached": 0.4}])

    def test_module_scripts_have_javascript_mime_type_with_nosniff(self):
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            "editor_server_test", root / "editor/server.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with ThreadingHTTPServer(("127.0.0.1", 0), module.EditorHandler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{server.server_port}/runtime.mjs"
                ) as response:
                    self.assertEqual(
                        response.headers.get_content_type(), "application/javascript"
                    )
                    self.assertEqual(
                        response.headers["X-Content-Type-Options"], "nosniff"
                    )
                    self.assertIn(
                        b"export function collectibleVisible", response.read()
                    )
            finally:
                server.shutdown()
                thread.join(timeout=3)


    def test_new_editor_modules_are_served_as_javascript(self):
        module = load_server()
        with Served(module) as served:
            for name in ("history.mjs", "playback.mjs", "reloader.mjs", "looks.mjs", "look.mjs"):
                with urllib.request.urlopen(f"{served.base}/{name}") as response:
                    self.assertEqual(response.headers.get_content_type(), "application/javascript", name)

    def test_visual_pack_is_reported_absent_and_removal_is_safe(self):
        module = load_server()
        with tempfile.TemporaryDirectory() as folder:
            module.VISUAL_PACK = Path(folder) / "visual_pack"
            with Served(module) as served:
                status, body = served.call("/api/visual")
                self.assertEqual(status, 200)
                self.assertFalse(body["installed"])
                status, body = served.call("/api/visual/build", {"resolution": 77})
                self.assertEqual(status, 400)
                self.assertIn("resolution", body["error"])
                self.assertEqual(served.call("/api/visual/remove", {})[0], 200)
                # Only a directory holding a manifest is ever deleted.
                module.VISUAL_PACK.mkdir()
                (module.VISUAL_PACK / "notes.txt").write_text("keep")
                self.assertEqual(served.call("/api/visual/remove", {})[0], 200)
                self.assertTrue((module.VISUAL_PACK / "notes.txt").is_file())

    def test_visual_pack_status_reads_the_manifest(self):
        module = load_server()
        with tempfile.TemporaryDirectory() as folder:
            module.VISUAL_PACK = Path(folder) / "pack"
            module.VISUAL_PACK.mkdir()
            (module.VISUAL_PACK / "manifest.json").write_text(json.dumps({
                "resolution": 512, "files": {"a.png": {"bytes": 10}, "b.png": {"bytes": 5}}, "materials": {}}))
            with Served(module) as served:
                body = served.call("/api/visual")[1]
                self.assertTrue(body["installed"])
                self.assertEqual((body["resolution"], body["bytes"], body["files"]), (512, 15, 2))
                served.call("/api/visual/remove", {})
                self.assertFalse(served.call("/api/visual")[1]["installed"])

    def test_cross_origin_posts_to_new_endpoints_are_rejected(self):
        module = load_server()
        with Served(module) as served:
            for path in ("/api/sim/reload", "/api/sim/rays", "/api/visual/build", "/api/visual/remove"):
                request = urllib.request.Request(served.base + path, data=b"{}", method="POST",
                                                 headers={"Origin": "http://evil.example"})
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    urllib.request.urlopen(request)
                self.assertEqual(caught.exception.code, 403, path)

    def test_live_reload_and_rays_on_a_running_simulation(self):
        module = load_server()
        try:
            module.SIMULATION.load_library()
        except (ValueError, OSError):
            self.skipTest("Needs a built native library")
        if not hasattr(module.SIMULATION.library, "mrl_adopt"):
            self.skipTest("Native library predates mrl_adopt; rebuild it")
        level = json.loads((ROOT / "levels/tutorial.json").read_text(encoding="utf-8"))
        idle = [0, 0, 0, 0, 0]
        with Served(module) as served:
            try:
                self.assertEqual(served.call("/api/sim/reload", {"level": level})[0], 400)   # nothing running yet
                self.assertEqual(served.call("/api/sim/start", {"level": level})[0], 200)
                for _ in range(3):
                    served.call("/api/sim/step", {"actions": idle, "steps": 10})
                before = served.call("/api/sim/step", {"actions": idle, "steps": 1})[1]
                edited = json.loads(json.dumps(level))
                edited["platforms"][0]["material"] = "ice"
                status, reloaded = served.call("/api/sim/reload", {"level": edited})
                self.assertEqual(status, 200, reloaded)
                self.assertTrue(reloaded["adopted"])
                self.assertIn("milliseconds", reloaded)
                self.assertEqual(reloaded["state"]["position"], before["state"]["position"])
                # A broken edit leaves the running simulation alone.
                broken = json.loads(json.dumps(level))
                broken["platforms"][0]["size"] = "not a size"
                self.assertEqual(served.call("/api/sim/reload", {"level": broken})[0], 400)
                self.assertEqual(served.call("/api/sim/step", {"actions": idle, "steps": 1})[0], 200)
                if hasattr(module.SIMULATION.library, "mrl_raycast"):
                    pos = reloaded["state"]["position"]
                    status, body = served.call("/api/sim/rays", {"rays": [[pos[0], pos[1] + 1, pos[2], 0, -1, 0]], "range": 20})
                    self.assertEqual(status, 200)
                    self.assertEqual(len(body["distances"]), 1)
                    self.assertEqual(served.call("/api/sim/rays", {"rays": [], "range": 20})[0], 400)
                    self.assertEqual(served.call("/api/sim/rays", {"rays": [[0, 0, 0, 0, -1, 0]], "range": 0})[0], 400)
                    self.assertEqual(served.call("/api/sim/rays", {"rays": [[0, 0, 0, 0, -1]], "range": 5})[0], 400)
                    self.assertEqual(served.call("/api/sim/rays", {"rays": [[0, 0, 0, 0, -1, 0]] * 2000, "range": 5})[0], 400)
            finally:
                served.call("/api/sim/stop", {})


    def test_replay_matches_stepping_and_validates_actions(self):
        module = load_server()
        try:
            module.SIMULATION.load_library()
        except (ValueError, OSError):
            self.skipTest("Needs a built native library")
        level = json.loads((ROOT / "levels/tutorial.json").read_text(encoding="utf-8"))
        walk = [0, -1, 0, 0, 0]
        jump = [0, -1, 1, 0, 0]
        actions = [walk] * 20 + [jump] + [walk] * 29
        with Served(module) as served:
            try:
                self.assertEqual(served.call("/api/sim/start", {"level": level})[0], 200)
                for action in actions:
                    stepped = served.call("/api/sim/step", {"actions": action, "steps": 1})[1]
                status, replayed = served.call("/api/sim/replay", {"level": level, "actions": actions})
                self.assertEqual(status, 200, replayed)
                self.assertEqual(replayed["steps"], 50)
                self.assertEqual(replayed["state"]["position"], stepped["state"]["position"])
                # The replayed simulation stays live for further stepping.
                self.assertEqual(served.call("/api/sim/step", {"actions": walk, "steps": 1})[0], 200)
                self.assertEqual(served.call("/api/sim/replay", {"level": level, "actions": []})[1]["steps"], 0)
                for bad in ([[0, 0, 0]], [[0, 0, 0, 0, 5]], [walk, [0] * 8], "nope", [[True, 0, 0, 0, 0]]):
                    self.assertEqual(served.call("/api/sim/replay", {"level": level, "actions": bad})[0], 400, bad)
                self.assertEqual(served.call("/api/sim/replay", {"actions": actions})[0], 400)
            finally:
                served.call("/api/sim/stop", {})


if __name__ == "__main__":
    unittest.main()
