import importlib.util
from http.server import ThreadingHTTPServer
from pathlib import Path
import threading
import unittest
import urllib.request


class EditorServerTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
